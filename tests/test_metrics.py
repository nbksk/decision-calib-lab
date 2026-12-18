"""Verify offline calibration, stability, threshold, and operational metrics."""

from math import isclose

from decision_calib_lab.domain import RequestRecord
from decision_calib_lab.metrics.calibration import (
    brier_score,
    calibration_bins,
    expected_calibration_error,
    normalize_score,
)
from decision_calib_lab.metrics.operational import (
    failure_rates,
    latency_percentiles,
    mean_absolute_drift,
    request_cost,
)
from decision_calib_lab.metrics.stability import (
    normalize_probability,
    pair_consistency,
    stability,
)
from decision_calib_lab.metrics.thresholds import evaluate_threshold, threshold_results


def test_perfect_calibration() -> None:
    """Verify zero error for perfect binary predictions."""
    samples = ((0.0, 0), (1.0, 1))
    assert expected_calibration_error(samples) == 0
    assert brier_score(samples) == 0


def test_bin_boundaries() -> None:
    """Assign edges to the interval beginning at that edge."""
    bins = calibration_bins(((0.0, 0), (0.1, 1), (0.3, 0), (1.0, 1)))
    assert tuple(b.lower for b in bins) == (0.0, 0.1, 0.3, 0.9)
    assert tuple(b.count for b in bins) == (1, 1, 1, 1)


def test_calibration_arithmetic() -> None:
    """Check weighted ECE and Brier against hand calculations.

    Two predictions share the first bin. The remaining prediction occupies
    the final bin, leaving all intermediate bins empty.
    """
    samples = ((0.02, 0), (0.08, 1), (1.0, 1))
    assert isclose(expected_calibration_error(samples) or 0, 0.3)
    assert isclose(brier_score(samples) or 0, (0.02**2 + 0.92**2) / 3)
    assert (expected_calibration_error(()), brier_score(())) == (None, None)


def test_normalized_score() -> None:
    """Scale ordinal values independently of calibration."""
    assert normalize_score(2, 5) == 0.5


def test_stability_and_pairs() -> None:
    """Check polarity correction and constant-sample spread.

    An inverted probability of 0.2 agrees with a positive value of 0.8.
    An unpaired answer contributes to the missing-pair count.
    """
    assert isclose(normalize_probability(0.2, True), 0.8)
    spread = stability((0.8, 0.8, 0.8))
    assert spread is not None
    assert spread.standard_deviation == spread.iqr == spread.range == 0


def test_pair_agreement() -> None:
    """Count incomplete pairs separately from agreement.

    A matching pair contributes full agreement.
    A lone answer contributes one missing pair.
    """
    agreement = pair_consistency(
        (("p", False, 0.8), ("p", True, 0.2), ("q", False, 0.4)),
        frozenset(("p", "q")),
    )
    assert isclose(agreement.consistency or 0, 1)
    assert agreement.missing_pairs == 1


def test_pair_missing_and_unknown_ids() -> None:
    """Count missing and duplicate polarities once per expected pair.

    Unknown IDs never contribute to the result. A wholly missing pair and
    a pair with only one answer both count as incomplete.
    """
    answers = (
        ("unknown", False, 0.8),
        ("unknown", True, 0.2),
        ("partial", False, 0.8),
        ("duplicate", False, 0.8),
        ("duplicate", False, 0.7),
        ("duplicate", True, 0.2),
    )
    result = pair_consistency(answers, frozenset(("absent", "partial", "duplicate")))
    assert (result.consistency, result.complete_pairs, result.missing_pairs) == (
        None,
        0,
        3,
    )


def test_all_pairs_missing() -> None:
    """Report every expected pair as missing when no answers were received.

    No agreement can be calculated without complete pairs.
    The missing count still reflects the question definition.
    """
    result = pair_consistency((), frozenset(("a", "b")))
    assert (result.consistency, result.complete_pairs, result.missing_pairs) == (
        None,
        0,
        2,
    )


def test_thresholds() -> None:
    """Report confusion counts and error IDs at inclusive thresholds.

    The threshold itself counts as positive. Undefined ratios remain None.
    Misclassified input IDs retain their original order.
    """
    samples = (("a", 0.5, 1), ("b", 0.7, 0), ("c", 0.2, 1), ("d", 0.1, 0))
    result = evaluate_threshold(samples, 0.5)
    assert (result.true_positive, result.false_positive) == (1, 1)
    assert (result.true_negative, result.false_negative) == (1, 1)
    assert (result.false_positive_ids, result.false_negative_ids) == (("b",), ("c",))
    assert result.precision == result.recall == 0.5


def test_threshold_candidates() -> None:
    """Include all default threshold candidates."""
    samples = (("a", 0.5, 1),)
    assert len(threshold_results(samples)) == 21


def test_empty_threshold() -> None:
    """Leave precision undefined for an empty sample."""
    assert evaluate_threshold((), 0.5).precision is None


def test_operational_metrics() -> None:
    """Check interpolated latency, rates, and paired drift.

    The p95 of four equally spaced observations lies at 2.85.
    Empty populations have undefined rates and drift.
    """
    p50, p95 = latency_percentiles((0.0, 1.0, 2.0, 3.0))
    assert (p50, round(p95 or 0, 2)) == (1.5, 2.85)
    rates = failure_rates((True, False), (False, False, True, False))
    assert (rates.parse_failure_rate, rates.block_rate) == (0.5, 0.25)


def test_drift() -> None:
    """Average absolute changes from the baseline."""
    assert isclose(mean_absolute_drift(((0.2, 0.3), (0.8, 0.6))) or 0, 0.15)
    assert mean_absolute_drift(()) is None


def test_request_cost_deduplicates() -> None:
    """Count repeated request metadata only once.

    Two copies of a request must incur the cost of one API call.
    Input and output prices both use per-million-token units.
    """
    request = RequestRecord(
        run_id="r",
        request_id="q",
        exp="exp_a",
        input_id="a",
        model="m",
        input_tokens=1000,
        output_tokens=100,
    )
    assert request_cost((request, request), 1.0, 2.0) == 0.0012
