from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Run the app in a folder holding a small, made-up incident table."""
    folder = tmp_path / "data"
    (folder / "processed").mkdir(parents=True)
    (folder / "reference").mkdir()
    rows = [("A", 20)] * 10 + [("A", 6)] * 30 + [("B", 7)] * 3
    incidents = pd.DataFrame(rows, columns=["Code", "Min Delay"]).assign(
        Date="2025-01-01", Time="08:00:00", canonical_line="YU", Station="UNION"
    )
    held_out = incidents.head(5).assign(Date="2026-01-01")
    pd.concat([incidents, held_out]).to_csv(
        folder / "processed/ttc-subway-2024-2026.csv", index=False
    )
    pd.DataFrame(
        {
            "code": ["A", "B"],
            "description": ["Common", "Not in codebook"],
            "group": ["Medical", "Signals"],
        }
    ).to_csv(folder / "reference/cause_groups.csv", index=False)
    path = Path(__file__).parents[1] / "app.py"
    monkeypatch.chdir(tmp_path)
    return AppTest.from_file(str(path), default_timeout=60)


def test_page_shows_counts_without_2026(app):
    app.run()
    assert not app.exception
    assert [metric.value for metric in app.metric][1:] == ["40", "10"]
    assert not app.warning


def test_rare_type_shows_a_warning(app):
    app.run()
    app.selectbox[0].select("B").run()
    assert not app.exception
    assert app.metric[1].value == "3"
    assert "Only 3 past delays" in app.warning[0].value


def test_missing_data_shows_instructions(app, tmp_path):
    (tmp_path / "data/processed/ttc-subway-2024-2026.csv").unlink()
    app.run()
    assert not app.exception
    assert "hasn't been built" in app.error[0].value
