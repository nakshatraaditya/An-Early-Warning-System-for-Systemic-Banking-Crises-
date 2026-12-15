"""Smoke test: the dashboard renders and every on-demand button runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import JST_CRISES, make_raw

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    path = tmp_path_factory.mktemp("jst") / "JSTdatasetR6.xlsx"
    make_raw(crisis_years=JST_CRISES, seed=11, signal=0.15).to_excel(path, index=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("EWS_JST_XLSX", str(path))
    at = AppTest.from_file(str(APP), default_timeout=600)
    at.run()
    yield at
    mp.undo()


def test_renders_without_exceptions(app):
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Event-level recall" in labels and "PR-AUC" in labels


@pytest.mark.parametrize("label", [
    "Run robustness: Horizon sensitivity (H=1,2,3)",
    "Run robustness: Budget sensitivity (10%,20%,30%)",
    "Run ablation",
    "Run SHAP summary",
])
def test_on_demand_buttons_run(app, label):
    button = next(b for b in app.button if b.label == label)
    button.click().run()
    assert not app.exception
    assert not app.error
