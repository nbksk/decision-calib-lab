"""Verify the public release works from published tables alone."""

from pathlib import Path

from decision_calib_lab.config import METRICS_DIR
from scripts.public_report import Row, publish, read

DATA = METRICS_DIR / "extended-20261218"


def test_offline_public_report(tmp_path: Path) -> None:
    """Exercise the standalone renderer without a project or raw responses.

    Verify the held-out calibration scores and each comparison table.
    Ensure every generated figure is present in the output directory.
    """
    publish(DATA, tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "|decision|q01|isotonic|240|0.0321|0.0403|" in text
    assert "|individual|450|" in text
    assert "|100000|q01b|" in text
    assert len(tuple(tmp_path.glob("*.png"))) == text.count(".png)") == 8


def test_box_summaries() -> None:
    """Verify the five-number summaries against the published IQR values.

    Model, mode and input ID jointly identify an observation group.
    Compare the full range as well as the interquartile distance.
    """
    summaries = condition_index()
    rows = read(DATA, "B_box")
    assert len(rows) == 54
    for r in rows:
        expected = summaries[r["model"], r["mode"], r["id"]]
        assert abs(float(r["q3"]) - float(r["q1"]) - float(expected["iqr"])) < 1e-9
        assert abs(float(r["max"]) - float(r["min"]) - float(expected["range"])) < 1e-9


def condition_index() -> dict[tuple[str, str, str], Row]:
    """Index published rows by model, presentation and input."""
    return {(r["model"], r["mode"], r["id"]): r for r in read(DATA, "B")}
