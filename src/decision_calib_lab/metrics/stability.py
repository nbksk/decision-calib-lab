"""Measure variation and agreement across paraphrased questions."""

from dataclasses import dataclass
from statistics import pstdev

PairAnswer = tuple[str, bool, float]


@dataclass(frozen=True)
class Stability:
    """Summarize the spread of a nonempty probability sample."""

    standard_deviation: float
    iqr: float
    range: float


@dataclass(frozen=True)
class PairConsistency:
    """Report agreement and the number of incomplete pairs."""

    consistency: float | None
    missing_pairs: int
    complete_pairs: int


def normalize_probability(probability: float, inverted: bool) -> float:
    """Orient a yes probability toward the positive target concept."""
    return 1 - probability if inverted else probability


def percentile(values: tuple[float, ...], fraction: float) -> float | None:
    """Interpolate a percentile using the sorted sample endpoints.

    The fraction must lie in [0, 1]. Linear interpolation uses the index
    fraction times n minus one. Empty samples and invalid fractions return None.
    """
    if not values or not 0 <= fraction <= 1:
        return None
    ordered = tuple(sorted(values))
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def stability(values: tuple[float, ...]) -> Stability | None:
    """Calculate population standard deviation, IQR, and range.

    The sample contains probabilities in a common orientation. Quartiles use
    linear interpolation. An empty sample has no defined spread.
    """
    if not values:
        return None
    q1 = percentile(values, 0.25)
    q3 = percentile(values, 0.75)
    return Stability(
        pstdev(values),
        (q3 or 0) - (q1 or 0),
        max(values) - min(values),
    )


def pair_difference(answers: tuple[PairAnswer, ...]) -> float | None:
    """Measure the normalized gap for exactly one answer of each polarity.

    Duplicate or missing polarities make the pair incomplete. Both values
    must be valid probabilities. Return None when a pair cannot be compared.
    """
    positive = polarity_values(answers, False)
    negative = polarity_values(answers, True)
    if (len(positive), len(negative)) != (1, 1):
        return None
    return abs(positive[0] - normalize_probability(negative[0], True))


def polarity_values(
    answers: tuple[PairAnswer, ...], inverted: bool
) -> tuple[float, ...]:
    """Extract probabilities with a specified question polarity."""
    return tuple(p for _, polarity, p in answers if polarity == inverted)


def pair_consistency(
    answers: tuple[PairAnswer, ...], expected_pair_ids: frozenset[str]
) -> PairConsistency:
    """Average normalized gaps over the pairs in the question definition.

    An expected ID with missing or duplicate polarities counts once as incomplete.
    Answers for IDs outside the question definition are ignored.
    Agreement is one minus the mean gap of complete pairs. No complete pairs
    produces an undefined consistency value.
    """
    gaps = complete_gaps(answers, expected_pair_ids)
    return PairConsistency(
        1 - sum(gaps) / len(gaps) if gaps else None,
        len(expected_pair_ids) - len(gaps),
        len(gaps),
    )


def complete_gaps(
    answers: tuple[PairAnswer, ...], ids: frozenset[str]
) -> tuple[float, ...]:
    """Collect gaps for complete pairs in deterministic identifier order.

    Each pair is evaluated independently. Incomplete pairs are omitted from
    the gap collection.
    """
    return tuple(
        gap
        for pair_id in sorted(ids)
        if (gap := pair_difference(tuple(a for a in answers if a[0] == pair_id)))
        is not None
    )
