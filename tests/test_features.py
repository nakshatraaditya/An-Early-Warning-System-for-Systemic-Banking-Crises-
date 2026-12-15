from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from financial_crisis_ews.features import (
    JST_REQUIRED_COLUMNS,
    MedianImputer,
    apply_causal_cleaning,
    build_feature_frame,
    create_target,
    detect_equity_column,
    engineer_macro_features,
)
from tests.conftest import make_raw


class TestDetectEquityColumn:
    def test_prefers_eq_tr(self, raw):
        assert detect_equity_column(raw) == "eq_tr"

    def test_falls_back_to_later_candidate(self, raw):
        assert detect_equity_column(raw.rename(columns={"eq_tr": "eq_tr_interp"})) == "eq_tr_interp"

    def test_ignores_an_empty_column(self, raw):
        df = raw.assign(eq_tr=np.nan, eq_tr_interp=1.0)
        assert detect_equity_column(df) == "eq_tr_interp"

    def test_returns_none_when_absent(self, raw):
        assert detect_equity_column(raw.drop(columns=["eq_tr"])) is None


class TestMacroFeatures:
    def test_uses_jst_r6_column_names(self, raw):
        """Regression: the package used to require `hp` and `real_credit`,
        which do not exist in JST R6, so it could not run on the real file."""
        for col in ["hpnom", "tloans", "lev", "noncore", "ltd"]:
            assert col in JST_REQUIRED_COLUMNS
        with pytest.raises(KeyError, match="tloans"):
            engineer_macro_features(raw.drop(columns=["tloans"]))

    def test_creates_every_declared_feature(self, raw):
        df, features = engineer_macro_features(raw)
        for feature in features:
            assert feature in df.columns

    def test_yield_curve_is_long_minus_short(self, raw):
        df, _ = engineer_macro_features(raw)
        df = df.set_index(["country", "year"])
        expected = raw.set_index(["country", "year"]).eval("ltrate - stir")
        assert np.allclose(df["yield_curve"], expected.loc[df.index])

    def test_sovereign_spread_is_zero_for_the_us_benchmark(self, raw):
        df, _ = engineer_macro_features(raw)
        assert np.allclose(df.loc[df["country"] == "USA", "sovereign_spread"], 0.0)

    def test_credit_growth_is_real_loan_growth_within_country(self, raw):
        df, _ = engineer_macro_features(raw)
        usa = df[df["country"] == "USA"].set_index("year")
        real = usa["tloans"] / usa["cpi"]
        assert usa.loc[1900, "credit_growth"] == pytest.approx(real[1900] / real[1899] - 1, rel=1e-6)
        first_rows = df.sort_values("year").groupby("country").head(1)
        assert first_rows["credit_growth"].isna().all()

    def test_expanding_zscores_do_not_look_ahead(self, raw):
        """Changing a future value must not change today's fragility index."""
        base, _ = engineer_macro_features(raw)
        shocked_raw = raw.copy()
        shocked_raw.loc[shocked_raw["year"] > 1950, "noncore"] = 99.0
        shocked, _ = engineer_macro_features(shocked_raw)
        early = base["year"] <= 1950
        assert np.allclose(
            base.loc[early, "banking_fragility"], shocked.loc[early, "banking_fragility"],
            equal_nan=True,
        )


class TestBuildFeatureFrame:
    def test_keeps_only_keys_and_features(self, raw):
        df, features = build_feature_frame(raw)
        assert set(df.columns) == {"country", "year", "crisisJST", *features}

    def test_replaces_infinities_with_nan(self):
        df_raw = make_raw(countries=("USA",), start=1900, end=1910)
        df_raw.loc[df_raw.index[0], "hpnom"] = np.inf
        df, _ = build_feature_frame(df_raw)
        assert not np.isinf(df.select_dtypes("number")).any().any()

    def test_row_count_is_preserved(self, raw):
        df, _ = build_feature_frame(raw)
        assert len(df) == len(raw)


class TestCausalCleaning:
    def test_excludes_both_world_wars(self, raw):
        df, features = build_feature_frame(raw)
        clean = apply_causal_cleaning(df, features)
        assert clean[clean["year"].between(1914, 1918)].empty
        assert clean[clean["year"].between(1939, 1945)].empty

    def test_without_train_end_gaps_are_left_for_the_fold_imputer(self, raw):
        df, features = build_feature_frame(raw)
        assert apply_causal_cleaning(df, features)[features].isna().any().any()

    def test_with_train_end_leaves_no_missing_values(self, raw):
        df, features = build_feature_frame(raw)
        clean = apply_causal_cleaning(df, features, train_end_year=1950)
        assert not clean[features].isna().any().any()

    def test_missing_flags_are_binary_and_recorded_before_filling(self, raw):
        df, features = build_feature_frame(raw)
        clean = apply_causal_cleaning(df, features, train_end_year=1950)
        flags = clean[[f"{f}_missing" for f in features]]
        assert set(np.unique(flags.to_numpy())) <= {0, 1}
        # The first year of credit growth is undefined, so it must be flagged.
        first = clean.sort_values("year").groupby("country").head(1)
        assert (first["credit_growth_missing"] == 1).all()


class TestMedianImputer:
    def _frame(self):
        return pd.DataFrame({
            "country": ["USA", "USA", "USA", "UK", "UK"],
            "year": [1, 2, 3, 1, 2],
            "x": [1.0, 3.0, np.nan, np.nan, np.nan],
        })

    def test_uses_country_median_then_global_then_zero(self):
        df = self._frame()
        out = MedianImputer(["x"]).fit(df).transform(df)
        assert out.loc[2, "x"] == 2.0  # USA median
        assert out.loc[3, "x"] == 2.0  # UK has no data: global median

    def test_only_training_rows_move_the_fill_value(self):
        df = self._frame()
        imputer = MedianImputer(["x"]).fit(df.iloc[:2])
        test = pd.DataFrame({"country": ["USA"], "year": [9], "x": [np.nan]})
        assert imputer.transform(test).loc[0, "x"] == 2.0

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            MedianImputer(["x"]).transform(self._frame())


class TestCreateTarget:
    def _target(self, horizon=2, crises=None, countries=("USA",), start=2000, end=2010):
        raw = make_raw(countries=countries, start=start, end=end,
                       crisis_years=crises if crises is not None else {"USA": [2008]})
        df, _ = build_feature_frame(raw)
        return create_target(df, horizon=horizon)

    def test_flags_the_two_years_before_a_crisis(self):
        out = self._target()
        assert set(out.loc[out["target"] == 1, "year"]) == {2006, 2007}

    def test_horizon_one_flags_only_the_prior_year(self):
        out = self._target(horizon=1)
        assert set(out.loc[out["target"] == 1, "year"]) == {2007}

    def test_target_does_not_leak_across_countries(self):
        out = self._target(countries=("USA", "UK"))
        assert out.loc[out["country"] == "UK", "target"].sum() == 0

    def test_crisis_year_itself_is_not_flagged(self):
        out = self._target()
        assert out.loc[out["year"] == 2008, "target"].iloc[0] == 0

    def test_years_with_unknown_outcome_are_dropped(self):
        """2009 and 2010 cannot be labelled: 2011/2012 are not in the data."""
        out = self._target(crises={})
        assert out["year"].max() == 2008

    def test_known_positive_near_the_end_is_kept(self):
        out = self._target(crises={"USA": [2010]})
        assert out.loc[out["year"] == 2009, "target"].iloc[0] == 1

    def test_lookup_is_by_calendar_year_across_war_gaps(self):
        """A 1914 crisis must label 1912-1913 even though war years get removed."""
        raw = make_raw(countries=("USA",), start=1905, end=1925, crisis_years={"USA": [1914]})
        df, features = build_feature_frame(raw)
        target = create_target(df, horizon=2)
        clean = apply_causal_cleaning(target, features)
        assert set(clean.loc[clean["target"] == 1, "year"]) == {1912, 1913}
        assert clean.loc[clean["year"] == 1919, "target"].iloc[0] == 0
