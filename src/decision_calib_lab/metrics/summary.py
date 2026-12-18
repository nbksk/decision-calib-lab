"""Compute offline results from committed answer records and frozen labels."""

from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, StrictFloat

from decision_calib_lab.domain import QuestionSet, Record, RequestRecord
from decision_calib_lab.metrics.calibration import (
    CalibrationBin,
    brier_score,
    calibration_bins,
    expected_calibration_error,
    normalize_score,
)
from decision_calib_lab.metrics.operational import (
    Rates,
    failure_rates,
    latency_percentiles,
    mean_absolute_drift,
    request_cost,
)
from decision_calib_lab.metrics.stability import (
    PairConsistency,
    Stability,
    normalize_probability,
    pair_consistency,
    stability,
)
from decision_calib_lab.metrics.thresholds import ThresholdResult, threshold_results


class Observation(BaseModel):
    """Read untrusted log probabilities before enforcing the unit interval."""

    model_config = ConfigDict(frozen=True)
    request_id: str
    input_id: str
    question_id: str
    model: str
    exp: str
    target_tokens: int | None = None
    parse_ok: bool
    blocked: bool = False
    prob: StrictFloat | None = None
    score: float | None = None
    score_levels: int | None = None


class Point(NamedTuple):
    """Identify a valid binary prediction."""

    id: str
    prob: float
    label: int


class Group(NamedTuple):
    """Keep experimental conditions separate."""

    exp: str
    model: str
    target: int | None


class Spread(Record):
    """Describe normalized paraphrase results for one input."""

    input_id: str
    values: tuple[float, ...]
    stats: Stability | None
    agreement: PairConsistency


class Summary(Record):
    """Keep comparison metrics and eligibility counts for one condition."""

    exp: str
    model: str
    target: int | None
    total: int
    valid: int
    excluded: int
    null_count: int
    outside_count: int
    ece: float | None
    brier: float | None
    bins: tuple[CalibrationBin, ...]
    thresholds: tuple[ThresholdResult, ...]
    spreads: tuple[Spread, ...]
    normalized_scores: tuple[float, ...]
    drift: float | None
    p50: float | None
    p95: float | None
    cost: float | None
    parse_failure_rate: float | None
    block_rate: float | None
    tokens: float | None


Rows = tuple[Observation, ...]


def eligible(r: Observation) -> bool:
    """Exclude parse failures and blocks even when stale values exist."""
    return r.parse_ok and not r.blocked


def usable(r: Observation) -> bool:
    """Reject null, NaN, infinite and out-of-range values before any metric."""
    return eligible(r) and r.prob is not None and 0 <= r.prob <= 1


def outside(r: Observation) -> bool:
    """Count range errors separately from absent predictions."""
    return r.prob is not None and not 0 <= r.prob <= 1


def points(rows: Rows, labels: dict[str, int]) -> tuple[Point, ...]:
    """Pair eligible predictions with labels without inventing a default label.

    Require a usable prediction and a known input ID. Values outside
    the unit interval never reach either calibration metric.
    """
    return tuple(
        Point(r.input_id, float(r.prob), labels[r.input_id])
        for r in rows
        if r.prob is not None and usable(r) and r.input_id in labels
    )


def spread(name: str, rows: Rows, qs: QuestionSet) -> Spread:
    """Compute spread and paired agreement for one gray-zone input.

    Use the complete question definition, including unobserved pairs.
    Normalize only valid probabilities before computing dispersion.
    """
    by_id = {r.question_id: r.prob for r in rows if usable(r)}
    pairs = frozenset(q.pair_id for q in qs.questions if q.pair_id)
    return distribution(name, qs, pairs, by_id)


def distribution(
    name: str, qs: QuestionSet, ids: frozenset[str], values: dict[str, float | None]
) -> Spread:
    """Orient observed answers while retaining raw polarity for agreement.

    Missing pairs contribute only to counts. Empty distributions keep
    their undefined statistics instead of fabricating zero spread.
    """
    answers = tuple(
        (q.pair_id, q.inverted, p)
        for q in qs.questions
        if q.pair_id and (p := values.get(q.id)) is not None
    )
    oriented = tuple(normalize_probability(p, i) for _, i, p in answers)
    return Spread(
        input_id=name,
        values=oriented,
        stats=stability(oriented),
        agreement=pair_consistency(answers, ids),
    )


def by_input(rows: Rows, qs: QuestionSet) -> tuple[Spread, ...]:
    """Group paraphrases by input ID in deterministic order.

    Each group contains a single model and condition.
    Keep entirely blocked inputs visible in the report.
    """
    names = sorted(frozenset(r.input_id for r in rows))
    return tuple(
        spread(name, tuple(r for r in rows if r.input_id == name), qs) for name in names
    )


def ordinal(r: Observation) -> float | None:
    """Normalize a valid ordinal observation using its original scale."""
    if r.score is None or not eligible(r):
        return None
    return normalize_score(r.score, r.score_levels or 0)


def scores(rows: Rows) -> tuple[float, ...]:
    """Keep normalized ordinal values separate from binary calibration."""
    return tuple(v for v in map(ordinal, rows) if v is not None)


def group(r: Observation | RequestRecord) -> Group:
    """Derive the aggregation key for either log format."""
    return Group(r.exp, r.model, r.target_tokens)


def mean_tokens(reqs: tuple[RequestRecord, ...]) -> float | None:
    """Average known measurements only."""
    counts = tuple(r.input_tokens for r in reqs if r.input_tokens is not None)
    return sum(counts) / len(counts) if counts else None


def drift(sample: tuple[Point, ...], base: tuple[Point, ...]) -> float | None:
    """Compare only inputs with a valid baseline and target prediction."""
    lookup = {p.id: p.prob for p in base}
    return mean_absolute_drift(
        tuple((lookup[p.id], p.prob) for p in sample if p.id in lookup)
    )


class Dataset(NamedTuple):
    """Collect the validated inputs used for all condition summaries."""

    rows: Rows
    requests: tuple[RequestRecord, ...]
    labels: dict[str, int]
    basic: QuestionSet
    paraphrases: QuestionSet
    context: QuestionSet | None = None
    marked_baselines: frozenset[tuple[str, str]] = frozenset()


def binary_ids(qs: QuestionSet) -> frozenset[str]:
    """Select binary question identifiers from the reference definition."""
    return frozenset(q.id for q in qs.questions if q.type == "noul")


def selected_rows(data: Dataset, g: Group) -> Rows:
    """Keep only observations belonging to this condition."""
    return tuple(r for r in data.rows if group(r) == g)


def question_set(data: Dataset, exp: str) -> QuestionSet | None:
    """Return the question set associated with the experiment."""
    return {"exp_b": data.paraphrases, "exp_c": data.context}.get(exp, data.basic)


def binary_rows(data: Dataset, g: Group) -> Rows:
    """Select only binary questions for the requested model and length.

    Ordinal responses have no probability by design. They must not
    inflate the exclusion counters or enter the calibration bins.
    """
    questions = question_set(data, g.exp)
    if questions is None:
        return ()
    ids = binary_ids(questions)
    return tuple(r for r in selected_rows(data, g) if r.question_id in ids)


def marked_base(data: Dataset, g: Group) -> Rows:
    """Use only C baselines whose saved input contains target markers.

    Filter the matching model's zero-target observations.
    Unmarked legacy records cannot establish drift.
    """
    if g.exp != "exp_c":
        return ()
    return tuple(
        r
        for r in binary_rows(data, Group("exp_c", g.model, 0))
        if (g.model, r.input_id) in data.marked_baselines
    )


def select(data: Dataset, g: Group, price: tuple[float, float]) -> Summary:
    """Choose the condition and the matching baseline for experiment C.

    Experiment B has no labels. Calibration for A and C always uses
    the same binary question and corresponding labeled inputs.
    """
    rows = binary_rows(data, g)
    base = marked_base(data, g)
    reqs = tuple(r for r in data.requests if group(r) == g)
    all_rows = selected_rows(data, g)
    sample = points(rows, data.labels) if g.exp != "exp_b" else ()
    return summarize(
        g,
        rows,
        all_rows,
        reqs,
        sample,
        drift(sample, points(base, data.labels)),
        data.paraphrases,
        price,
    )


def summarize(
    g: Group,
    rows: Rows,
    all_rows: Rows,
    reqs: tuple[RequestRecord, ...],
    sample: tuple[Point, ...],
    change: float | None,
    qs: QuestionSet,
    price: tuple[float, float],
) -> Summary:
    """Combine request metrics with a prefiltered binary sample.

    Count excluded binary answers once, even if several checks fail.
    Null and range counts are disjoint subsets of that total.
    """
    pairs = tuple((p.prob, p.label) for p in sample)
    valid = sum(map(usable, rows)) if g.exp == "exp_b" else len(sample)
    spreads = by_input(rows, qs) if g.exp == "exp_b" else ()
    rates = operational_rates(all_rows, reqs)
    p50, p95 = latency_percentiles(latencies(reqs))
    return Summary(
        exp=g.exp,
        model=g.model,
        target=g.target,
        total=len(rows),
        valid=valid,
        excluded=len(rows) - valid,
        null_count=sum(r.prob is None for r in rows),
        outside_count=sum(map(outside, rows)),
        ece=expected_calibration_error(pairs),
        brier=brier_score(pairs),
        bins=calibration_bins(pairs),
        thresholds=threshold_results(sample),
        spreads=spreads,
        normalized_scores=scores(all_rows),
        drift=change,
        p50=p50,
        p95=p95,
        cost=request_cost(reqs, *price),
        tokens=mean_tokens(reqs),
        parse_failure_rate=rates.parse_failure_rate,
        block_rate=rates.block_rate,
    )


def latencies(reqs: tuple[RequestRecord, ...]) -> tuple[float, ...]:
    """Retain only observed request durations."""
    return tuple(r.latency_ms for r in reqs if r.latency_ms is not None)


def operational_rates(rows: Rows, reqs: tuple[RequestRecord, ...]) -> Rates:
    """Use separate populations for parsing and blocking.

    A blocked request cannot contribute any eligible parse attempts.
    Count its block flag only once across all questions.
    """
    return failure_rates(
        tuple(r.parse_ok for r in rows if not r.blocked),
        tuple(r.status == "blocked" for r in reqs),
    )
