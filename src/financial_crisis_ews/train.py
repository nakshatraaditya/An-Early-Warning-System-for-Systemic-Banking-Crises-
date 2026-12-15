"""Rolling-origin evaluation of the logistic-regression early warning model.

For each cutoff year ``c`` the model is trained on years ``< c - horizon`` and
tested on ``[c, c + step)``. The ``horizon``-year embargo matters: the label of
year ``t`` looks at crises in ``t+1 .. t+horizon``, so without it the last
training rows would be labelled with crises that happen inside the test
window. Imputation medians, scaling and the alert threshold are all fitted on
the training rows of the fold, so nothing from the test window is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from financial_crisis_ews.evaluation import (
    budget_threshold_topk,
    compute_prob_metrics,
    event_capture,
)
from financial_crisis_ews.features import (
    CRISIS_COL_DEFAULT,
    DEFAULT_COUNTRIES,
    JST_REQUIRED_COLUMNS,
    MedianImputer,
    apply_causal_cleaning,
    build_feature_frame,
    create_target,
)
from financial_crisis_ews.io import load_data, require_columns


def prepare_dataset(
    df_raw: pd.DataFrame, crisis_col: str = CRISIS_COL_DEFAULT, horizon: int = 2
) -> tuple[pd.DataFrame, list[str]]:
    """Features, then target (by calendar year), then war-year removal and flags."""
    df_feat, base_features = build_feature_frame(df_raw, crisis_col=crisis_col)
    df_target = create_target(df_feat, crisis_col=crisis_col, horizon=horizon)
    df_clean = apply_causal_cleaning(df_target, base_features)  # no imputation yet
    return df_clean.reset_index(drop=True), base_features


def _design_matrix(df, base_features, missing_features, scaler, fit=False):
    cont = df[base_features].to_numpy(float)
    cont = scaler.fit_transform(cont) if fit else scaler.transform(cont)
    if missing_features:
        return np.hstack([cont, df[missing_features].to_numpy(float)])
    return cont


def rolling_train_eval(
    df_target: pd.DataFrame,
    base_features: list[str],
    crisis_col: str,
    budget: float,
    horizon: int = 2,
    step_years: int = 10,
    min_train_years: int = 30,
    return_predictions: bool = False,
):
    """Return one row of metrics per fold (and, optionally, the pooled
    out-of-sample predictions)."""
    df_target = df_target.sort_values(["country", "year"]).reset_index(drop=True)
    years = sorted(df_target["year"].unique())
    missing_features = [f"{f}_missing" for f in base_features if f"{f}_missing" in df_target]

    rows, predictions = [], []
    for i in range(0, len(years), step_years):
        cutoff = int(years[i])
        if cutoff < int(years[0]) + min_train_years:
            continue
        test_end = cutoff + step_years

        train_df = df_target[df_target["year"] < cutoff - horizon]
        test_df = df_target[(df_target["year"] >= cutoff) & (df_target["year"] < test_end)]
        if train_df.empty or test_df.empty or train_df["target"].nunique() < 2:
            continue

        imputer = MedianImputer(base_features).fit(train_df)
        train_df, test_df = imputer.transform(train_df), imputer.transform(test_df)

        scaler = StandardScaler()
        Xtr = _design_matrix(train_df, base_features, missing_features, scaler, fit=True)
        Xte = _design_matrix(test_df, base_features, missing_features, scaler)
        ytr = train_df["target"].to_numpy(int)
        yte = test_df["target"].to_numpy(int)

        model = LogisticRegression(max_iter=8000, class_weight="balanced")
        model.fit(Xtr, ytr)

        # The threshold is frozen from the training period: flag a test year if
        # its risk is in the top `budget` share of what the model produced in
        # training. The realised test alert rate is reported, not forced.
        thr = budget_threshold_topk(model.predict_proba(Xtr)[:, 1], budget)
        probs = model.predict_proba(Xte)[:, 1]
        alerts = (probs >= thr).astype(int)

        prob_metrics = compute_prob_metrics(yte, probs)
        captured, total = event_capture(test_df, alerts, crisis_col, horizon)
        rows.append({
            "cutoff_year": cutoff,
            "test_end_year": test_end,
            "train_last_year": int(train_df["year"].max()),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "base_rate": float(yte.mean()),
            "pr_auc": prob_metrics["pr_auc"],
            "brier": prob_metrics["brier"],
            "alert_threshold": float(thr),
            "alert_rate": float(alerts.mean()),
            "crises_scored": total,
            "crises_warned": captured,
            "crisis_recall": captured / total if total else np.nan,
            "tp": int(((alerts == 1) & (yte == 1)).sum()),
            "fp": int(((alerts == 1) & (yte == 0)).sum()),
            "tn": int(((alerts == 0) & (yte == 0)).sum()),
            "fn": int(((alerts == 0) & (yte == 1)).sum()),
        })
        pred = test_df[["country", "year", crisis_col, "target"]].copy()
        pred["prob"], pred["alert"], pred["cutoff_year"] = probs, alerts, cutoff
        predictions.append(pred)

    folds = pd.DataFrame(rows)
    if not return_predictions:
        return folds
    preds = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    return folds, preds


def pooled_summary(preds: pd.DataFrame, crisis_col: str, horizon: int) -> dict:
    """Metrics over all out-of-sample years at once.

    Per-fold PR-AUC on ~20 rows with one or two positives is very noisy, so the
    pooled numbers are the ones to quote.
    """
    if preds.empty:
        return {"n_oos": 0}
    y, p = preds["target"].to_numpy(int), preds["prob"].to_numpy(float)
    m = compute_prob_metrics(y, p)
    captured, total = event_capture(preds, preds["alert"].to_numpy(), crisis_col, horizon)
    return {
        "n_oos": len(preds),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "pr_auc": m["pr_auc"],
        "brier": m["brier"],
        "alert_rate": float(preds["alert"].mean()),
        "crises_scored": total,
        "crises_warned": captured,
        "crisis_recall": captured / total if total else float("nan"),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Rolling-origin evaluation of the EWS model")
    p.add_argument("--raw-file", required=True, help="Path to JSTdatasetR6.xlsx")
    p.add_argument("--target-col", default=CRISIS_COL_DEFAULT, help="Crisis onset column")
    p.add_argument("--countries", nargs="+", default=list(DEFAULT_COUNTRIES),
                   help="JST country names to include, or 'all' (default: USA UK)")
    p.add_argument("--budget", type=float, default=0.20, help="Alert budget (0.20 = 20%%)")
    p.add_argument("--horizon", type=int, default=2, help="Warning horizon (years ahead)")
    p.add_argument("--step-years", type=int, default=10, help="Rolling window step size")
    p.add_argument("--min-train-years", type=int, default=30, help="Minimum training span")
    p.add_argument("--reports-dir", default="reports", help="Where to write outputs")
    args = p.parse_args(argv)

    if not 0 < args.budget < 1:
        p.error("--budget must be between 0 and 1")
    countries = None if [c.lower() for c in args.countries] == ["all"] else args.countries

    df_raw = load_data(args.raw_file, countries=countries, crisis_col=args.target_col)
    require_columns(df_raw, JST_REQUIRED_COLUMNS + [args.target_col])

    df_target, base_features = prepare_dataset(df_raw, args.target_col, args.horizon)
    folds, preds = rolling_train_eval(
        df_target, base_features, args.target_col, args.budget,
        horizon=args.horizon, step_years=args.step_years,
        min_train_years=args.min_train_years, return_predictions=True,
    )

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(reports_dir / "rolling_metrics.csv", index=False)
    preds.to_csv(reports_dir / "oos_predictions.csv", index=False)

    summary = pooled_summary(preds, args.target_col, args.horizon)
    print(f"folds: {len(folds)}")
    for key, value in summary.items():
        print(f"pooled_{key}: {value}")
    print(f"reports: {reports_dir.resolve()}")


if __name__ == "__main__":
    main()
