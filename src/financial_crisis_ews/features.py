"""Feature engineering for the early warning system.

The definitions follow the dissertation notebook and the Streamlit dashboard,
and use the column names of the JST Macrohistory Database (Release 6):
``hpnom``, ``tloans``, ``lev``, ``noncore``, ``ltd`` and so on. This module is
the single source of truth; the dashboard imports from it.

Every transformation uses only information available at time ``t``
(within-country lags, expanding windows shifted by one year, trailing rolling
windows). Imputation is fitted on training rows only, see ``MedianImputer``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CRISIS_COL_DEFAULT = "crisisJST"
DEFAULT_COUNTRIES = ("USA", "UK")

# JST R6 columns the macro features need.
JST_REQUIRED_COLUMNS = [
    "country", "year", "lev", "noncore", "ltd", "hpnom", "cpi", "tloans",
    "ltrate", "stir", "money", "gdp", "ca",
]

MACRO_FEATURES = [
    "housing_bubble",
    "credit_growth",
    "banking_fragility",
    "sovereign_spread",
    "yield_curve",
    "money_expansion",
    "ca_gdp",
]
BEHAVIOURAL_FEATURES = ["market_volatility", "risk_appetite", "debt_service_risk"]

WAR_YEARS = ((1914, 1918), (1939, 1945))
_EPS = 1e-9


def detect_equity_column(df: pd.DataFrame) -> str | None:
    """First populated equity total-return column, as in the notebook."""
    for c in ["eq_tr", "eq_tr_interp", "eq_tr_total", "eq_tr_ann"]:
        if c in df.columns and df[c].notna().any():
            return c
    return None


def _expanding_z_causal(s: pd.Series) -> pd.Series:
    """z-score against the series' own history up to ``t-1``."""
    mu = s.expanding().mean().shift(1)
    sd = s.expanding().std().shift(1).replace(0, np.nan)
    return (s - mu) / (sd + _EPS)


def engineer_macro_features(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = [c for c in JST_REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing:
        raise KeyError(f"Missing JST columns for macro features: {missing}")

    df = df_raw.sort_values(["country", "year"]).copy()
    by_country = df.groupby("country")

    # Banking fragility: composite of non-core funding, loan-to-deposit and
    # inverse leverage, each z-scored against its own past (notebook weights).
    df["leverage_risk"] = 1 / (df["lev"].astype(float) + 0.01)
    df["noncore_z"] = by_country["noncore"].transform(_expanding_z_causal)
    df["ltd_z"] = by_country["ltd"].transform(_expanding_z_causal)
    df["leverage_z"] = df.groupby("country")["leverage_risk"].transform(_expanding_z_causal)
    df["banking_fragility"] = 0.4 * df["noncore_z"] + 0.3 * df["ltd_z"] + 0.3 * df["leverage_z"]

    # Housing: real house prices relative to their trailing 10-year mean.
    df["hp_real"] = df["hpnom"].astype(float) / (df["cpi"].astype(float) + _EPS)
    df["hp_trend"] = df.groupby("country")["hp_real"].transform(
        lambda s: s.rolling(10, min_periods=5).mean()
    )
    df["housing_bubble"] = (df["hp_real"] - df["hp_trend"]) / (df["hp_trend"] + _EPS)

    # Real credit growth (bank loans deflated by CPI).
    df["real_credit"] = df["tloans"].astype(float) / (df["cpi"].astype(float) + _EPS)
    df["credit_growth"] = df.groupby("country")["real_credit"].pct_change(fill_method=None)

    df["yield_curve"] = df["ltrate"].astype(float) - df["stir"].astype(float)

    # Long rate relative to the US long rate in the same year.
    us_ltrate = (
        df[df["country"] == "USA"].drop_duplicates("year").set_index("year")["ltrate"].to_dict()
    )
    df["us_ltrate"] = df["year"].map(us_ltrate)
    df["sovereign_spread"] = df["ltrate"].astype(float) - df["us_ltrate"].astype(float)

    df["money_gdp"] = df["money"].astype(float) / (df["gdp"].astype(float) + _EPS)
    df["money_expansion"] = df.groupby("country")["money_gdp"].pct_change(fill_method=None)

    df["ca_gdp"] = df["ca"].astype(float) / (df["gdp"].astype(float) + _EPS)

    return df, list(MACRO_FEATURES)


def engineer_behavioral_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.sort_values(["country", "year"]).copy()
    eq_col = detect_equity_column(df)

    if eq_col:
        df["market_volatility"] = df.groupby("country")[eq_col].transform(
            lambda s: s.rolling(5, min_periods=3).std().shift(1)
        )
    else:
        df["market_volatility"] = np.nan

    if "risky_tr" in df.columns and "safe_tr" in df.columns:
        df["risk_appetite"] = (
            (df["risky_tr"].astype(float) - df["safe_tr"].astype(float))
            .groupby(df["country"]).shift(1)
        )
    else:
        df["risk_appetite"] = np.nan

    if "debtgdp" in df.columns and "stir" in df.columns:
        df["debt_service_risk"] = (
            (df["debtgdp"].astype(float) * df["stir"].astype(float))
            .groupby(df["country"]).shift(1)
        )
    else:
        df["debt_service_risk"] = np.nan

    return df, list(BEHAVIOURAL_FEATURES)


def build_feature_frame(
    df_raw: pd.DataFrame, crisis_col: str = CRISIS_COL_DEFAULT
) -> tuple[pd.DataFrame, list[str]]:
    df, macro = engineer_macro_features(df_raw)
    df, behav = engineer_behavioral_features(df)
    base_features = macro + behav
    keep_cols = ["country", "year", crisis_col] + base_features
    df = df[keep_cols].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    return df, base_features


def apply_causal_cleaning(
    df: pd.DataFrame,
    base_features: list[str],
    train_end_year: int | None = None,
    ffill_limit: int = 3,
) -> pd.DataFrame:
    """Drop war years, add missingness flags and forward-fill short gaps.

    If ``train_end_year`` is given, remaining gaps are also filled with medians
    fitted on rows before that year (suitable for a single fixed split). For
    rolling evaluation leave it ``None`` and fit a ``MedianImputer`` inside each
    fold, otherwise early folds would be imputed with later data.
    """
    df = df.copy()
    for start, end in WAR_YEARS:
        df = df[~df["year"].between(start, end)]

    flags = {f"{col}_missing": df[col].isna().astype(int) for col in base_features}
    df = pd.concat([df, pd.DataFrame(flags, index=df.index)], axis=1)

    df[base_features] = df.groupby("country")[base_features].transform(
        lambda x: x.ffill(limit=ffill_limit)
    )

    if train_end_year is not None:
        imputer = MedianImputer(base_features).fit(df[df["year"] < train_end_year])
        df = imputer.transform(df)
    return df


class MedianImputer:
    """Fill gaps with the training rows' per-country median, then the global
    median, then 0. Fit on training data only."""

    def __init__(self, features: list[str]):
        self.features = list(features)
        self.country_medians_: pd.DataFrame | None = None
        self.global_medians_: pd.Series | None = None

    def fit(self, train_df: pd.DataFrame) -> MedianImputer:
        self.country_medians_ = train_df.groupby("country")[self.features].median()
        self.global_medians_ = train_df[self.features].median()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.country_medians_ is None:
            raise RuntimeError("MedianImputer.transform called before fit")
        out = df.copy()
        per_country = self.country_medians_.reindex(out["country"]).set_axis(out.index)
        filled = out[self.features].fillna(per_country[self.features])
        filled = filled.fillna(self.global_medians_).fillna(0.0)
        out[self.features] = filled.astype(float)
        return out


def create_target(
    df: pd.DataFrame, crisis_col: str = CRISIS_COL_DEFAULT, horizon: int = 2
) -> pd.DataFrame:
    """Label year ``t`` positive if a crisis starts in years ``t+1 .. t+horizon``.

    The look-up is by calendar year, not by row position, so it stays correct
    across gaps (for example after war years are removed). Call it before
    ``apply_causal_cleaning`` so crises during excluded years still label the
    years before them. A row is dropped when its outcome is unknown: no crisis
    found and at least one year of the window missing from the data (the end
    of the sample).
    """
    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    crisis = df.drop_duplicates(["country", "year"]).set_index(["country", "year"])[crisis_col]
    future = np.column_stack([
        crisis.reindex(pd.MultiIndex.from_arrays([df["country"], df["year"] + h])).to_numpy(float)
        for h in range(1, horizon + 1)
    ])
    any_crisis = np.nan_to_num(future, nan=0.0).max(axis=1) > 0
    fully_known = ~np.isnan(future).any(axis=1)
    keep = any_crisis | fully_known
    out = df.loc[keep].copy()
    out["target"] = any_crisis[keep].astype(int)
    return out.reset_index(drop=True)
