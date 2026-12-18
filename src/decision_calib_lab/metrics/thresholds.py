"""Evaluate binary decisions at candidate probability thresholds."""

from dataclasses import dataclass

ThresholdSample = tuple[str, float, int]
DEFAULT_THRESHOLDS = tuple(i / 20 for i in range(21))


@dataclass(frozen=True)
class ThresholdResult:
    """Store a confusion matrix and error identifiers for one threshold."""

    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float | None
    recall: float | None
    false_positive_ids: tuple[str, ...]
    false_negative_ids: tuple[str, ...]


def ratio(numerator: int, denominator: int) -> float | None:
    """Return an undefined ratio as None when the denominator is zero."""
    return numerator / denominator if denominator else None


def evaluate_threshold(
    samples: tuple[ThresholdSample, ...], threshold: float
) -> ThresholdResult:
    """Evaluate a positive decision at or above the supplied threshold.

    Each sample contains an input ID, a probability, and a binary label.
    Undefined precision or recall is represented by None. Error IDs retain
    their input order for review.
    """
    cells = tuple((p >= threshold, y) for _, p, y in samples)
    tp = cells.count((True, 1))
    tn = cells.count((False, 0))
    fp = cell_ids(samples, cells, (True, 0))
    fn = cell_ids(samples, cells, (False, 1))
    return ThresholdResult(
        threshold,
        tp,
        len(fp),
        tn,
        len(fn),
        ratio(tp, tp + len(fp)),
        ratio(tp, tp + len(fn)),
        fp,
        fn,
    )


def cell_ids(
    samples: tuple[ThresholdSample, ...],
    cells: tuple[tuple[bool, int], ...],
    target: tuple[bool, int],
) -> tuple[str, ...]:
    """Extract input identifiers belonging to a confusion matrix cell."""
    return tuple(
        sample[0] for sample, cell in zip(samples, cells, strict=True) if cell == target
    )


def threshold_results(
    samples: tuple[ThresholdSample, ...],
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> tuple[ThresholdResult, ...]:
    """Evaluate candidates in the supplied order, using 0.05 steps by default."""
    return tuple(evaluate_threshold(samples, threshold) for threshold in thresholds)
