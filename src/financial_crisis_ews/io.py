from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def load_data(
    path: str,
    countries: Iterable[str] | None = ("USA", "UK"),
    crisis_col: str = "crisisJST",
) -> pd.DataFrame:
    """Load the JST Excel file, keep ``countries`` (``None`` keeps all) and
    clean the crisis indicator to 0/1."""
    df = pd.read_excel(path)
    require_columns(df, ["country", "year"])
    df["country"] = df["country"].astype(str).str.strip()
    if countries is not None:
        wanted = list(countries)
        df = df[df["country"].isin(wanted)].copy()
        if df.empty:
            raise ValueError(f"No rows for countries {wanted}")
    if crisis_col in df.columns:
        df[crisis_col] = df[crisis_col].fillna(0).astype(int)
    return df.sort_values(["country", "year"]).reset_index(drop=True)


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
