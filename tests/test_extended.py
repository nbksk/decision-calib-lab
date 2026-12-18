"""Test the extended experiment with synthetic one-shot responses."""

from pathlib import Path
from unittest.mock import Mock, patch

from decision_calib_lab.clients.common import ClientError, RequestOutcome
from decision_calib_lab.metrics.extended import (
    Point,
    auroc,
    metrics,
    summary,
    thresholds,
)
from decision_calib_lab.result import Err, Ok
from decision_calib_lab.runners.extended import (
    STAGES,
    jobs,
    load_study,
    positioned,
    run_one,
)


def test_plan() -> None:
    """Check the approved request counts and the single question protocol.

    Every question is dispatched separately in B. All logical identifiers
    must remain distinct across models, variants and target sizes.
    """
    result = load_study()
    assert isinstance(result, Ok)
    planned = tuple(j for k in STAGES for j in jobs(result.value, k))
    assert len(planned) == len({j.key for j in planned}) == 3780


def test_individual() -> None:
    """Keep every B question in its own batch."""
    result = load_study()
    assert isinstance(result, Ok)
    assert all(len(j.qs.questions) == 1 for j in jobs(result.value, "B"))


def test_positions() -> None:
    """Keep identical noise while moving only the marked target.

    Both directions must conserve the exact input text.
    The middle position returns the unmodified noise window.
    """
    t = "【判定対象ここから】\nX\n【判定対象ここまで】"
    assert positioned("a" + t + "b", "start") == t + "ab"
    assert positioned("a" + t + "b", "end") == "ab" + t
    assert positioned("a" + t + "b", "middle") == "a" + t + "b"


def test_recovery(tmp_path: Path) -> None:
    """Verify a recorded 429 allows one more attempt and replay skips it.

    A durable claim with no response cannot be treated as a rejection.
    This exercises both paths without ever constructing a live SDK.
    """
    data = load_study()
    assert isinstance(data, Ok)
    j = jobs(data.value, "A")[0]
    api = Mock()
    out = RequestOutcome(
        request_id="test",
        raw="{}",
        answers=(),
        latency_ms=5,
        input_tokens=1,
        output_tokens=0,
    )
    api.evaluate.side_effect = (Err(ClientError(429, "limit")), Ok(out))
    with patch("decision_calib_lab.runners.extended.sleep"):
        assert run_one(data.value, tmp_path, j, api) == ""
    assert run_one(data.value, tmp_path, j, api) == ""
    assert api.evaluate.call_count == 2


def test_unknown_claim(tmp_path: Path) -> None:
    """Leave uncertain sends untouched on restart.

    Without a recorded HTTP rejection there is no permission to retry.
    A mock verifies no new network attempt occurs.
    """
    data = load_study()
    assert isinstance(data, Ok)
    k = jobs(data.value, "A")[1]
    api = Mock()
    (tmp_path / f"{k.key}.0").touch()
    assert run_one(data.value, tmp_path, k, api) == "Ambiguous claim"
    api.evaluate.assert_not_called()


def test_auc_and_exclusions() -> None:
    """Check tie handling, direction and eligibility on a tiny cohort.

    An equal score contributes half a win. Out-of-range values and
    missing predictions must not alter the eligible denominator.
    """
    assert auroc(((0.5, 0), (0.5, 1), (1.0, 1))) == 0.75
    assert auroc(((1.0, 0), (0.0, 1))) == 0.0
    assert auroc(((1.0, 1),)) is None


def test_exclusions() -> None:
    """Exclude invalid probabilities before any metric.

    Two eligible predictions remain.
    Verify counts and each metric on the same rows.
    """
    values = (0.0, 1.0, None, -0.1, 1.1, float("nan"))
    rows = tuple(
        Point("m", "q01", str(i), 0, "start", i % 2, p) for i, p in enumerate(values)
    )
    assert metrics(rows) == (6, 2, 4, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0)


def test_thresholds_and_groups() -> None:
    """Keep different questions and position cohorts independent.

    The inclusive threshold at one half must count an exact tie.
    Missing predictions remain excluded at both endpoint thresholds.
    """
    rows = (
        Point("m", "q01", "a", 0, "start", 0, 0.5),
        Point("m", "q01", "b", 0, "end", 1, 0.4),
        Point("m", "q01b", "a", 0, "start", 0, None),
    )
    counts = thresholds(rows)
    assert len(counts) == 42
    assert counts[10][-4:] == (0.5, 2, 1, 1)
    assert counts[-1][-4:] == (1.0, 0, 0, 0)
    assert len(summary(rows)) == 5
