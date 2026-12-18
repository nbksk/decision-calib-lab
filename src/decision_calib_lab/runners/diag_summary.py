"""Aggregate saved C diagnostic records without contacting a model."""

from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from pydantic import ValidationError

from decision_calib_lab.cost import MICRO
from decision_calib_lab.diagnostic import DiagRecord, Position
from decision_calib_lab.domain import Record
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.storage import valid_name


class Group(NamedTuple):
    """Identify a model, position, length and label in the diagnostic."""

    model: str
    target: int
    position: Position
    label: int


class DiagSummary(Record):
    """Report probability, brand accuracy and usage for one condition."""

    model: str
    target: int
    position: Position
    label: int
    requests: int
    successful: int
    q01_mean: float | None
    q01b_mean: float | None
    read_correct: int
    read_valid: int
    input_tokens: int | None
    output_tokens: int | None
    cost_jpy: float | None
    latency_p50_ms: float | None


def group(record: DiagRecord) -> Group:
    """Identify the grouping fields from a saved request."""
    return Group(record.model, record.target, record.position, record.label)


def average(values: tuple[float, ...]) -> float | None:
    """Return the mean of available values without imputing missing data."""
    return mean(values) if values else None


def total(values: tuple[int | None, ...]) -> int | None:
    """Sum usage only when every request has a known count."""
    return None if None in values else sum(v for v in values if v is not None)


def summarize(key: Group, rows: tuple[DiagRecord, ...]) -> DiagSummary:
    """Summarize one group using successful answers and all usage.

    Missing usage remains unknown. Correctness is counted only for
    valid brand answers.
    """
    good = successful(rows)
    return DiagSummary(
        model=key.model,
        target=key.target,
        position=key.position,
        label=key.label,
        requests=len(rows),
        successful=len(good),
        q01_mean=probability_mean(good, False),
        q01b_mean=probability_mean(good, True),
        read_correct=count_correct(good),
        read_valid=count_valid(good),
        input_tokens=total(tuple(r.input_tokens for r in rows)),
        output_tokens=total(tuple(r.output_tokens for r in rows)),
        cost_jpy=cost_in_jpy(rows),
        latency_p50_ms=latency_median(good),
    )


def successful(rows: tuple[DiagRecord, ...]) -> tuple[DiagRecord, ...]:
    """Select successful diagnostic records."""
    return tuple(r for r in rows if r.status == "ok")


def probability_mean(rows: tuple[DiagRecord, ...], second: bool) -> float | None:
    """Average known binary probabilities for one question."""
    values = tuple(r.q01b_prob if second else r.q01_prob for r in rows)
    return average(tuple(v for v in values if v is not None))


def count_correct(rows: tuple[DiagRecord, ...]) -> int:
    """Count correct brand answers."""
    return sum(r.read_correct is True for r in rows)


def count_valid(rows: tuple[DiagRecord, ...]) -> int:
    """Count brand answers with known correctness."""
    return sum(r.read_correct is not None for r in rows)


def cost_in_jpy(rows: tuple[DiagRecord, ...]) -> float | None:
    """Convert a complete set of measured charges to yen."""
    cost = total(tuple(r.cost_microjpy for r in rows))
    return cost / MICRO if cost is not None else None


def latency_median(rows: tuple[DiagRecord, ...]) -> float | None:
    """Return the median known successful request latency."""
    times = tuple(r.latency_ms for r in rows if r.latency_ms is not None)
    return median(times) if times else None


def read_summaries(root: Path, rid: str) -> Result[tuple[DiagSummary, ...], str]:
    """Read only committed records for a validated run ID.

    Reject corrupt files and empty runs rather than producing partial
    summaries without an explicit indication.
    """
    rows = read_records(root, rid)
    if isinstance(rows, Err):
        return rows
    groups = sorted(frozenset(map(group, rows.value)))
    return Ok(tuple(summarize_group(g, rows.value) for g in groups))


def read_records(root: Path, rid: str) -> Result[tuple[DiagRecord, ...], str]:
    """Read committed records belonging to one validated run.

    Read committed JSON files only.
    Invalid files prevent an incomplete summary.
    """
    if not valid_name(rid):
        return Err("Invalid diagnostic run ID")
    try:
        paths = sorted((root / rid / "diagnostic").glob("*.json"))
        rows = tuple(DiagRecord.model_validate_json(p.read_bytes()) for p in paths)
    except (OSError, ValidationError):
        return Err("Invalid diagnostic records")
    return validate_records(rows, rid)


def summarize_group(key: Group, rows: tuple[DiagRecord, ...]) -> DiagSummary:
    """Select and summarize records in one group."""
    return summarize(key, tuple(r for r in rows if group(r) == key))


def validate_records(
    rows: tuple[DiagRecord, ...], rid: str
) -> Result[tuple[DiagRecord, ...], str]:
    """Reject empty results and records from another run."""
    if not rows or not all(r.run_id == rid for r in rows):
        return Err("No matching diagnostic records")
    return Ok(rows)
