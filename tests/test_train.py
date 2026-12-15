from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from financial_crisis_ews.train import pooled_summary, prepare_dataset, rolling_train_eval
from tests.conftest import JST_CRISES, make_raw


@pytest.fixture(scope="module")
def prepared() -> tuple[pd.DataFrame, list[str]]:
    raw = make_raw(crisis_years=JST_CRISES, seed=3, signal=0.15)
    return prepare_dataset(raw, horizon=2)


@pytest.fixture(scope="module")
def run(prepared):
    df_target, features = prepared
    return rolling_train_eval(df_target, features, "crisisJST", budget=0.20, horizon=2,
                              return_predictions=True)


class TestFoldStructure:
    def test_produces_folds(self, run):
        folds, _ = run
        assert not folds.empty

    def test_cutoffs_are_strictly_increasing(self, run):
        folds, _ = run
        assert folds["cutoff_year"].is_monotonic_increasing and folds["cutoff_year"].is_unique

    def test_confusion_matrix_sums_to_test_size(self, run):
        folds, _ = run
        assert (folds[["tp", "fp", "tn", "fn"]].sum(axis=1) == folds["n_test"]).all()

    def test_predictions_match_folds(self, run):
        folds, preds = run
        assert len(preds) == folds["n_test"].sum()
        assert preds["prob"].between(0, 1).all()


class TestNoLeakage:
    def test_training_ends_a_full_horizon_before_the_test_window(self, run):
        """Labels look `horizon` years ahead, so the last training year must be
        before cutoff - horizon or its label would use test-window crises."""
        folds, _ = run
        assert (folds["train_last_year"] < folds["cutoff_year"] - 2).all()

    def test_test_window_information_cannot_change_a_folds_predictions(self, prepared):
        """Perturbing years after a fold's test window leaves that fold untouched."""
        df_target, features = prepared
        folds, preds = rolling_train_eval(df_target, features, "crisisJST", 0.2, horizon=2,
                                          return_predictions=True)
        first = folds.iloc[0]
        shocked = df_target.copy()
        later = shocked["year"] >= first["test_end_year"]
        shocked.loc[later, features] = 1e6
        shocked.loc[later, "target"] = 1 - shocked.loc[later, "target"]
        _, preds2 = rolling_train_eval(shocked, features, "crisisJST", 0.2, horizon=2,
                                       return_predictions=True)
        a = preds[preds["cutoff_year"] == first["cutoff_year"]]["prob"].to_numpy()
        b = preds2[preds2["cutoff_year"] == first["cutoff_year"]]["prob"].to_numpy()
        assert np.allclose(a, b)

    def test_threshold_does_not_depend_on_test_probabilities(self, prepared):
        """The threshold is frozen from training, so the realised alert rate can
        differ from the budget (it used to be forced to match it exactly)."""
        df_target, features = prepared
        folds = rolling_train_eval(df_target, features, "crisisJST", 0.2, horizon=2)
        assert not np.allclose(folds["alert_rate"], 0.2)

    def test_first_cutoff_respects_min_train_years(self, prepared):
        df_target, features = prepared
        out = rolling_train_eval(df_target, features, "crisisJST", 0.2, min_train_years=40)
        assert out["cutoff_year"].min() >= df_target["year"].min() + 40


class TestBudgetAndSignal:
    def test_tighter_budget_alerts_less(self, prepared):
        df_target, features = prepared
        tight = rolling_train_eval(df_target, features, "crisisJST", budget=0.10)
        loose = rolling_train_eval(df_target, features, "crisisJST", budget=0.40)
        assert tight["alert_rate"].mean() < loose["alert_rate"].mean()

    def test_model_finds_a_planted_credit_boom_signal(self, run):
        _, preds = run
        summary = pooled_summary(preds, "crisisJST", horizon=2)
        assert summary["pr_auc"] > 2 * summary["base_rate"]

    def test_crisis_recall_is_nan_when_no_crisis_is_scored(self, run):
        folds, _ = run
        no_crisis = folds[folds["crises_scored"] == 0]
        assert no_crisis["crisis_recall"].isna().all()


class TestDegenerateInputs:
    def test_no_crises_yields_no_folds(self):
        df_target, features = prepare_dataset(make_raw(seed=5))
        assert rolling_train_eval(df_target, features, "crisisJST", budget=0.20).empty

    def test_short_history_yields_no_folds(self):
        df_target, features = prepare_dataset(
            make_raw(start=2000, end=2010, crisis_years={"USA": [2007]})
        )
        assert rolling_train_eval(df_target, features, "crisisJST", budget=0.20).empty

    def test_pooled_summary_of_nothing(self):
        assert pooled_summary(pd.DataFrame(), "crisisJST", 2) == {"n_oos": 0}


class TestCalendarCutoffs:
    def test_test_windows_are_contiguous_across_the_war_gap(self, run):
        """1939-45 are dropped; folds must still tile the calendar so no
        post-war year goes unscored (positional steps skipped 1946-51)."""
        folds, preds = run
        assert (folds["test_end_year"].iloc[:-1].to_numpy()
                == folds["cutoff_year"].iloc[1:].to_numpy()).all()
        assert set(range(1946, 1952)) <= set(preds["year"])

    def test_cutoffs_sit_on_the_step_grid(self, prepared):
        df_target, features = prepared
        first = int(df_target["year"].min())
        out = rolling_train_eval(df_target, features, "crisisJST", 0.2, min_train_years=35)
        assert ((out["cutoff_year"] - first) % 10 == 0).all()
        assert out["cutoff_year"].min() >= first + 35


def test_single_country_run_keeps_the_us_benchmark():
    raw = make_raw(crisis_years=JST_CRISES, seed=3, signal=0.15)
    df_uk, _ = prepare_dataset(raw, horizon=2, countries=["UK"])
    assert set(df_uk["country"]) == {"UK"}
    assert df_uk["sovereign_spread"].notna().mean() > 0.9
