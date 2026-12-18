"""Verify exclusion accounting and replay against synthetic JSONL."""

from math import isclose
from pathlib import Path

from PIL import Image
from pydantic import TypeAdapter

from decision_calib_lab.config import DECISION, GENERATE, PROJECT_ROOT, prices
from decision_calib_lab.metrics.summary import Group, Summary, select
from decision_calib_lab.result import Ok
from decision_calib_lab.runners.analysis import compute, load, reference_root
from decision_calib_lab.runners.run import inputs
from decision_calib_lab.visualize.plots import render
from decision_calib_lab.visualize.report import publish


def test_reference_roots(tmp_path: Path) -> None:
    """Keep production inputs for every run except the checked-in demo."""
    fixtures = PROJECT_ROOT / "tests" / "fixtures"
    assert reference_root(fixtures, "demo") == fixtures / "synthetic" / "data"
    assert reference_root(fixtures, "other") == PROJECT_ROOT / "data"
    assert reference_root(tmp_path, "demo") == PROJECT_ROOT / "data"


def summaries(tmp_path: Path) -> tuple[Summary, ...]:
    """Replay test data and reload the JSON consumed by the reporting CLI."""
    result = compute(Path(__file__).parent / "fixtures", tmp_path, "demo")
    assert isinstance(result, Ok)
    return TypeAdapter(tuple[Summary, ...]).validate_json(result.value.read_bytes())


def sample(tmp_path: Path, model: str) -> Summary:
    """Select the experiment A sample for a model."""
    return next(s for s in summaries(tmp_path) if s.exp == "exp_a" and s.model == model)


def test_exclusions(tmp_path: Path) -> None:
    """Reject negative, oversized and absent probabilities before scoring.

    The only valid sample has probability 0.8 and positive label.
    Ordinal rows are separate and do not increase the excluded total.
    """
    row = sample(tmp_path, DECISION)
    assert (row.valid, row.total, row.excluded) == (1, 4, 3)
    assert (row.null_count, row.outside_count) == (1, 2)
    assert isclose(row.ece or 0, 0.2)
    assert isclose(row.brier or 0, 0.04)


def test_endpoints(tmp_path: Path) -> None:
    """Include exact zero and one probabilities in the comparison group."""
    row = sample(tmp_path, GENERATE)
    assert row.valid == 4
    assert (row.bins[0].mean_probability, row.bins[-1].mean_probability) == (0, 1)


def test_charts(tmp_path: Path) -> None:
    """Verify four distinct PNG exports from the synthetic run.

    Decode each file locally so truncated outputs fail the test.
    Keep all generated images in the test temporary directory.
    """
    folder = tmp_path / "figures"
    render(summaries(tmp_path), folder)
    assert len(tuple(folder.glob("*.png"))) == 4
    for path in folder.glob("*.png"):
        with Image.open(path) as image:
            image.verify()


def test_report(tmp_path: Path) -> None:
    """Render an explicitly synthetic Markdown report in a temporary root.

    Verify traceable exclusion counts, linked plots and human review fields.
    No real logs or project output directories are touched.
    """
    compute(Path(__file__).parent / "fixtures", tmp_path / "metrics", "demo")
    result = publish(tmp_path, "demo")
    assert isinstance(result, Ok)
    text = result.value.read_text()
    assert "合成データ" in text
    assert "| 3 | 1 | 2 |" in text
    check_links(text)


def check_links(text: str) -> None:
    """Keep the human decision section and image references."""
    assert "採用判断" in text
    assert text.count(".png)") == 4


def test_no_valid_probabilities() -> None:
    """Keep both calibration metrics undefined when every answer is invalid.

    Use the invalid fixture rows alone, retaining their labels and metadata.
    A zero would misleadingly imply perfect calibration.
    """
    fixture = Path(__file__).parent / "fixtures/demo"
    data = load(fixture, inputs(fixture.parent / "synthetic" / "data"))
    assert isinstance(data, Ok)
    subset = data.value._replace(
        rows=tuple(r for r in data.value.rows if r.input_id != "a_001")
    )
    row = select(subset, Group("exp_a", DECISION, None), prices(DECISION))
    assert (row.valid, row.excluded, row.ece, row.brier) == (0, 3, None, None)
