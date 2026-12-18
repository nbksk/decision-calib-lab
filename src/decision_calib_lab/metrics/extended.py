"""Compute paired binary metrics and stratified tables without I/O."""

from dataclasses import dataclass
from statistics import mean
from typing import Iterable

from decision_calib_lab.metrics.calibration import (
    Sample,
    brier_score,
    expected_calibration_error,
)
from decision_calib_lab.metrics.thresholds import DEFAULT_THRESHOLDS, evaluate_threshold


def auroc(samples: tuple[Sample, ...]) -> float | None:
    """Compute empirical AUROC as concordance between opposite classes.

    Each positive-negative tie receives half credit. With one class
    missing, the curve is undefined. Inputs must already be validated.

    Args:
        samples: Finite probabilities and binary reference labels.

    Returns:
        The probability of a positive outranking a negative, counting ties.
    """
    pos = tuple(p for p, y in samples if y == 1)
    neg = tuple(p for p, y in samples if y == 0)
    return concordance(pos, neg)


def concordance(pos: tuple[float, ...], neg: tuple[float, ...]) -> float | None:
    """Average pairwise wins with half credit for a tie.

    The empty product contains no comparisons.
    Integer win counts avoid unnecessary rounding.
    """
    if not pos or not neg:
        return None
    return sum((a > b) + (a >= b) for a in pos for b in neg) / (2 * len(pos) * len(neg))


@dataclass(frozen=True)
class Point:
    """Represent a binary answer and its immutable analysis stratum.

    Include a pooled row alongside all observed subgroups.
    Do not pool probabilities across questions.
    """

    model: str
    question: str
    name: str
    target: int
    group: str
    label: int
    prob: float | None


Points = tuple[Point, ...]
Cells = tuple[str | int | float | None, ...]


def valid(points: Points) -> tuple[Sample, ...]:
    """Remove missing, nonfinite and out-of-range values for all metrics."""
    return tuple(
        (r.prob, r.label) for r in points if r.prob is not None and 0 <= r.prob <= 1
    )


def average(values: Iterable[float]) -> float | None:
    """Preserve an undefined average for a group without usable scores."""
    seq = tuple(values)
    return mean(seq) if seq else None


def class_mean(samples: tuple[Sample, ...], label: int) -> float | None:
    """Average probabilities for one reference class."""
    return average(p for p, y in samples if y == label)


def metrics(rows: Points) -> Cells:
    """Summarize counts and means using identical eligible samples.

    The unconditional mean is reported alongside both class means.
    q01b uses the original reference label for comparability.
    """
    samples = valid(rows)
    return (
        len(rows),
        len(samples),
        len(rows) - len(samples),
        average(p for p, _ in samples),
        class_mean(samples, 1),
        class_mean(samples, 0),
        expected_calibration_error(samples),
        brier_score(samples),
        auroc(samples),
    )


def partitions(points: Points) -> tuple[tuple[str, int, str, Points], ...]:
    """Keep the zero condition separate for every C placement.

    The position at zero denotes the assigned comparison stratum.
    Also produce a pooled reference for every length.
    """
    keys = sorted({(p.model, p.target, p.question) for p in points})
    return tuple(
        (
            m,
            t,
            q,
            tuple(r for r in points if (r.model, r.target, r.question) == (m, t, q)),
        )
        for m, t, q in keys
    )


def strata(rows: Points) -> tuple[tuple[str, Points], ...]:
    """Return the whole sample and each nonoverlapping subgroup."""
    return (("all", rows),) + tuple(
        (g, tuple(r for r in rows if r.group == g))
        for g in sorted({p.group for p in rows})
    )


def summary(points: Points) -> tuple[Cells, ...]:
    """Produce rows for every model, length, question and stratum.

    Include a pooled row alongside all observed subgroups.
    Do not pool probabilities across questions.
    """
    return tuple(
        (m, t, q, g, *metrics(group))
        for m, t, q, rows in partitions(points)
        for g, group in strata(rows)
    )


def errors(rows: Points, threshold: float) -> Cells:
    """Count misclassifications using the inclusive positive threshold.

    Evaluate each threshold against exactly the same eligible IDs.
    Report the denominator for auditability.
    """
    samples = tuple(
        (p.name, p.prob, p.label)
        for p in rows
        if p.prob is not None and 0 <= p.prob <= 1
    )
    matrix = evaluate_threshold(samples, threshold)
    return (threshold, len(samples), matrix.false_positive, matrix.false_negative)


def thresholds(points: Points) -> tuple[Cells, ...]:
    """Report errors for both questions at all 21 cutoffs.

    Use the same fixed grid for both models.
    Keep each length separate for the C sweep.
    """
    return tuple(
        (m, t, q, *errors(rows, k))
        for m, t, q, rows in partitions(points)
        for k in DEFAULT_THRESHOLDS
    )


def drift_table(points: Points) -> tuple[Cells, ...]:
    """Pair each C prediction with its own marked zero-length reference.

    Keep position strata even though the baseline contains no noise.
    Report missing pairs separately from valid comparisons.
    """
    base = {(p.model, p.question, p.name): p.prob for p in points if not p.target}
    return tuple(
        (m, t, q, g, *changes(rows, base))
        for m, t, q, group in partitions(points)
        for g, rows in strata(group)
    )


def changes(rows: Points, base: dict[tuple[str, str, str], float | None]) -> Cells:
    """Use only pairs with two successful probability measurements.

    Count changes in classification at the same inclusive 0.5 threshold.
    A mean signed shift may hide changes in opposite directions.
    """
    pairs = tuple(
        (p.prob, b)
        for p in rows
        if p.prob is not None
        and (b := base.get((p.model, p.question, p.name))) is not None
    )
    return change_stats(pairs)


def change_stats(pairs: tuple[tuple[float, float], ...]) -> Cells:
    """Describe the signed change, absolute change and decision flips.

    The first value is the observed probability at the target.
    The second value comes from that input's marked baseline.
    """
    return (
        len(pairs),
        average(a - b for a, b in pairs),
        average(abs(a - b) for a, b in pairs),
        sum((a >= 0.5) != (b >= 0.5) for a, b in pairs),
    )
