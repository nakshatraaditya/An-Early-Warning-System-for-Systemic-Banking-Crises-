from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# Real JST Macrohistory R6 crisis onset years for the two dissertation countries.
JST_CRISES = {"USA": [1873, 1893, 1907, 1929, 1984, 2007], "UK": [1890, 1974, 1991, 2007]}


def make_raw(
    countries: tuple[str, ...] = ("USA", "UK"),
    start: int = 1870,
    end: int = 2020,
    crisis_years: dict[str, list[int]] | None = None,
    seed: int = 0,
    signal: float = 0.0,
) -> pd.DataFrame:
    """A synthetic frame with the JST R6 column names the pipeline uses.

    With ``signal > 0`` bank lending accelerates in the two years before each
    crisis, so a working model should rank those years higher.
    """
    rng = np.random.default_rng(seed)
    crisis_years = crisis_years or {}
    rows = []
    for country in countries:
        crises = set(crisis_years.get(country, []))
        loans = 100.0
        for year in range(start, end + 1):
            boom = any(0 < c - year <= 2 for c in crises)
            loans *= 1 + rng.normal(0.02, 0.02) + (signal if boom else 0.0)
            t = year - start
            rows.append({
                "country": country,
                "year": year,
                "crisisJST": int(year in crises),
                "hpnom": 100 + t + rng.normal(0, 5),
                "cpi": 50 + 0.5 * t + rng.normal(0, 2),
                "tloans": loans,
                "lev": 10 + rng.normal(0, 1),
                "noncore": 0.2 + rng.normal(0, 0.02),
                "ltd": 0.8 + rng.normal(0, 0.05),
                "debtgdp": 0.5 + rng.normal(0, 0.05),
                "gdp": 1000 + 10 * t + rng.normal(0, 50),
                "ltrate": 4 + rng.normal(0, 1),
                "stir": 3 + rng.normal(0, 1),
                "money": 200 + rng.normal(0, 20),
                "ca": rng.normal(0, 2),
                "eq_tr": rng.normal(0.06, 0.15),
                "risky_tr": rng.normal(0.06, 0.1),
                "safe_tr": rng.normal(0.03, 0.02),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def raw_with_crises() -> pd.DataFrame:
    return make_raw(crisis_years=JST_CRISES)


@pytest.fixture
def raw_xlsx(tmp_path, raw) -> str:
    path = tmp_path / "jst.xlsx"
    raw.to_excel(path, index=False)
    return str(path)
