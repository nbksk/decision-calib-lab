"""Compute calibration metrics for binary probability-label pairs."""

from dataclasses import dataclass

Sample = tuple[float, int]


@dataclass(frozen=True)
class CalibrationBin:
    """Summarize one occupied probability interval."""

    lower: float
    upper: float
    count: int
    mean_probability: float
    positive_rate: float


def summarize_bin(
    lower: float, upper: float, samples: tuple[Sample, ...]
) -> CalibrationBin:
    """Summarize a nonempty interval from its binary observations.

    The caller supplies only samples belonging to this interval. Both means
    use the same sample count. The final interval includes its upper endpoint.
    """
    return CalibrationBin(
        lower,
        upper,
        len(samples),
        sum(p for p, _ in samples) / len(samples),
        sum(y for _, y in samples) / len(samples),
    )


def in_bin(probability: float, index: int) -> bool:
    """Test membership in one of ten intervals, including 1 in the last."""
    return index / 10 <= probability < (index + 1) / 10 or (
        index == 9 and probability == 1
    )


def calibration_bins(samples: tuple[Sample, ...]) -> tuple[CalibrationBin, ...]:
    """Group valid binary observations into occupied deciles.

    Probabilities must be in the closed unit interval and labels must be binary.
    Empty intervals are omitted so that all returned means are defined.
    Intervals are ordered by their lower endpoint.
    """
    return tuple(
        summarize_bin(index / 10, (index + 1) / 10, members)
        for index in range(10)
        if (members := tuple(s for s in samples if in_bin(s[0], index)))
    )


def expected_calibration_error(samples: tuple[Sample, ...]) -> float | None:
    """Compute the count-weighted calibration gap over occupied deciles.

    Empty samples have no defined error and return None. Inputs must contain
    valid probabilities and binary labels. The bins match calibration_bins.
    """
    bins = calibration_bins(samples)
    if not bins:
        return None
    return sum(b.count * abs(b.mean_probability - b.positive_rate) for b in bins) / len(
        samples
    )


def brier_score(samples: tuple[Sample, ...]) -> float | None:
    """Average squared probability errors for binary observations.

    Each observation has equal weight. Probabilities must be in [0, 1] and
    labels must be zero or one. Empty samples have no defined score.
    """
    return sum((p - y) ** 2 for p, y in samples) / len(samples) if samples else None


def normalize_score(score: float, levels: int) -> float | None:
    """Scale a score to the unit interval when its scale is valid."""
    return score / (levels - 1) if levels >= 2 and 0 <= score <= levels - 1 else None
