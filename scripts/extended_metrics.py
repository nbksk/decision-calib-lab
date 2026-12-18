"""Export reproducible Extended A, B and C tables from completed receipts."""

import argparse
import csv
from pathlib import Path

from decision_calib_lab.config import DECISION, GENERATE, METRICS_DIR, RAW_LOGS_DIR
from decision_calib_lab.cost import measured_cost
from decision_calib_lab.domain import RunManifest
from decision_calib_lab.metrics.extended import (
    Cells,
    Point,
    Points,
    average,
    drift_table,
    summary,
    thresholds,
)
from decision_calib_lab.metrics.summary import Observation, Spread, by_input
from decision_calib_lab.result import Err
from decision_calib_lab.runners.extended import (
    STAGES,
    Job,
    Receipt,
    Study,
    jobs,
    load_study,
    passage,
    read_receipt,
)
from decision_calib_lab.runners.run import status
from decision_calib_lab.runners.storage import digest, valid_name

HEADER = (
    "model",
    "target",
    "question",
    "group",
    "n",
    "valid",
    "excluded",
    "mean",
    "mean_positive",
    "mean_negative",
    "ece",
    "brier",
    "auroc",
)
CUTS = (
    "model",
    "target",
    "question",
    "threshold",
    "valid",
    "false_positive",
    "false_negative",
)
BHEADER = (
    "model",
    "mode",
    "id",
    "valid_pairs",
    "missing_pairs",
    "consistency",
    "stddev",
    "iqr",
    "range",
)
Pair = tuple[Job, Receipt]


def binary(pair: Pair, labels: dict[str, tuple[int, str]]) -> Points:
    """Retain q01 and q01b separately for calibration.

    Link labels by ID only after inference. Include invalid answers
    with a missing probability so that exclusions remain countable.
    """
    j, r = pair
    y, d = labels[j.row.id]
    group = d if j.exp == "A" else j.position
    values = usable_probs(r)
    return tuple(
        Point(j.model, q, j.row.id, j.target, group, y, values.get(q))
        for q in ("q01", "q01b")
    )


def usable_probs(r: Receipt) -> dict[str, float | None]:
    """Use only successful unblocked predictions.

    Keep the question identifier so missing values stay local.
    Do not impute failures.
    """
    return {
        a.question_id: a.prob
        for a in r.outcome.answers
        if a.parse_ok and not r.outcome.block_reason
    }


def b_observation(pair: Pair) -> Observation:
    """Attach the singleton question ID to each independent answer.

    The same downstream pairing and inversion rules apply to all modes.
    Blocked responses remain visible to the denominator checks.
    """
    j, r = pair
    a = r.outcome.answers[0]
    return Observation(
        request_id=r.outcome.request_id,
        input_id=j.row.id,
        model=j.model,
        exp="exp_b",
        question_id=a.question_id,
        prob=a.prob,
        parse_ok=a.parse_ok,
        blocked=bool(r.outcome.block_reason),
    )


def spread_cells(model: str, mode: str, s: Spread) -> Cells:
    """Preserve the per-input metrics and pair counts.

    Invalid pairs contribute to missing counts only.
    Statistics are undefined for completely absent predictions.
    """
    stats = s.stats
    return (
        model,
        mode,
        s.input_id,
        s.agreement.complete_pairs,
        s.agreement.missing_pairs,
        s.agreement.consistency,
        stats.standard_deviation if stats else None,
        stats.iqr if stats else None,
        stats.range if stats else None,
    )


def macro(model: str, mode: str, items: tuple[Spread, ...]) -> Cells:
    """Average across inputs so each gray-zone text has equal weight.

    Include the number of eligible and incomplete pairs.
    For a valid batch the denominator is eighteen input texts.
    """
    return (model, mode, "all", *coverage(items), *dispersion(items))


def coverage(items: tuple[Spread, ...]) -> Cells:
    """Summarize pair coverage before averaging valid agreement.

    Do not count missing pairs as successes.
    Retain both complete and missing counts.
    """
    return (
        sum(s.agreement.complete_pairs for s in items),
        sum(s.agreement.missing_pairs for s in items),
        average(
            s.agreement.consistency
            for s in items
            if s.agreement.consistency is not None
        ),
    )


def dispersion(items: tuple[Spread, ...]) -> Cells:
    """Average per-text dispersion estimates with equal weight.

    Only inputs with an observed statistic contribute.
    Retain the three measures in the documented order.
    """
    stats = tuple(filter(None, (s.stats for s in items)))
    return (
        average(s.standard_deviation for s in stats),
        average(s.iqr for s in stats),
        average(s.range for s in stats),
    )


def b_table(s: Study, old: Path, rows: tuple[Pair, ...]) -> tuple[Cells, ...]:
    """Replay existing batched answers without sending the questions again.

    Compare Decision against the separate Flash-Lite requests.
    Keep the original Flash-Lite batch as a within-model control.
    """
    conditions = ((DECISION, "batch"), (GENERATE, "individual"), (GENERATE, "batch"))
    return tuple(row for m, mode in conditions for row in b_mode(s, old, rows, m, mode))


def b_mode(
    s: Study, old: Path, rows: tuple[Pair, ...], model: str, mode: str
) -> tuple[Cells, ...]:
    """Apply the same orientation and grouping rules to both request types.

    Load only the selected model's prior experiment B records.
    Report macro and per-input results in the same table.
    """
    path = old / f"exp_b_{model}.jsonl"
    answers = (
        tuple(map(b_observation, rows))
        if mode == "individual"
        else tuple(map(Observation.model_validate_json, path.read_text().splitlines()))
    )
    items = by_input(answers, s.questions["B"])
    return (macro(model, mode, items),) + tuple(
        spread_cells(model, mode, item) for item in items
    )


def write(path: Path, header: tuple[str, ...], rows: tuple[Cells, ...]) -> None:
    """Write a BOM-prefixed spreadsheet-compatible CSV.

    Empty cells correspond to undefined metrics.
    Preserve full numeric precision for downstream verification.
    """
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def audit(pair: Pair) -> Cells:
    """Emit one row per request, not per question.

    Preserve both attempt count and model-reported usage.
    The confirmed amount excludes outstanding failed reservations.
    """
    j, r = pair
    o = r.outcome
    a, b = o.input_tokens, o.output_tokens
    paid = (
        measured_cost(j.model, a, b) / 1e6 if a is not None and b is not None else None
    )
    return (
        j.exp,
        j.row.id,
        j.model,
        j.target,
        j.position,
        j.qs.questions[0].id,
        r.attempt,
        status(o),
        a,
        b,
        o.latency_ms,
        paid,
    )


def checked(s: Study, folder: Path, pair: Pair) -> bool:
    """Verify the regenerated payload and identity against the receipt.

    The model-independent C text is reproduced from the measured baseline.
    Refuse changed input or incompatible selection keys.
    """
    j, r = pair
    return j.key == r.key and digest(passage(s, j, folder)) == r.text_hash


def export(s: Study, folder: Path, old: Path, out: Path, exp: str) -> bool:
    """Require a complete experiment before writing its aggregate tables.

    Every scheduled request is bound to a receipt and exact input.
    No synthetic or missing rows are substituted.
    """
    pairs = read_all(s, folder, exp)
    return publish(s, folder, old, out, exp, pairs)


def read_all(s: Study, folder: Path, exp: str) -> tuple[Pair, ...]:
    """Load the complete request schedule for a single experiment.

    Fail if any expected file is unavailable.
    Unrelated files never influence the result.
    """
    return tuple(
        (job, read_receipt(folder, job))
        for k in STAGES
        if k.startswith(exp)
        for job in jobs(s, k)
    )


def publish(
    s: Study, folder: Path, old: Path, out: Path, exp: str, pairs: tuple[Pair, ...]
) -> bool:
    """Publish usage and metrics after validating replay.

    Select the correct table format per experiment.
    The usage table always counts each logical request once.
    """
    if not all(checked(s, folder, p) for p in pairs):
        return False
    write(
        out / f"{exp}_requests.csv",
        (
            "exp",
            "id",
            "model",
            "target",
            "position",
            "first_question",
            "attempts",
            "status",
            "input",
            "output",
            "latency_ms",
            "jpy",
        ),
        tuple(map(audit, pairs)),
    )
    if exp == "B":
        write(out / "B.csv", BHEADER, b_table(s, old, pairs))
    else:
        export_binary(s, out, exp, pairs)
    return True


def export_binary(s: Study, out: Path, exp: str, pairs: tuple[Pair, ...]) -> None:
    """Export pooled, stratified and threshold tables for both concepts.

    Include the individual probabilities to permit ID-matched drift checks.
    Label strata at zero mirror the placement cohort at every other length.
    """
    labels = {x.id: (x.label, x.difficulty) for x in s.labels}
    points = tuple(x for p in pairs for x in binary(p, labels))
    if exp == "C":
        sensitivity(out, pairs, points)
    write(out / f"{exp}.csv", HEADER, summary(points))
    write(out / f"{exp}_thresholds.csv", CUTS, thresholds(points))
    export_scores(out, exp, points)


def export_scores(out: Path, exp: str, points: Points) -> None:
    """Publish individual scores with reference labels.

    Include missing scores for complete coverage.
    Keep the score and reference label in different columns.
    """
    write(
        out / f"{exp}_probabilities.csv",
        ("id", "model", "target", "group", "question", "label", "prob"),
        tuple(
            (p.name, p.model, p.target, p.group, p.question, p.label, p.prob)
            for p in points
        ),
    )


def outside(pair: Pair) -> bool:
    """Apply the tolerance to Decision token counts only.

    Both models leave the matched sensitivity set together.
    Unmeasured input lengths cannot pass the tolerance check.
    """
    j, r = pair
    if j.model != DECISION or not j.target:
        return False
    count = r.outcome.input_tokens
    return count is None or abs(count - j.target) > 0.05 * j.target


def sensitivity(out: Path, pairs: tuple[Pair, ...], points: Points) -> None:
    """Report strict target compliance without changing the primary sample.

    The full table remains intact and the additional table excludes
    only the affected input and length for both models.
    """
    failures = tuple(filter(outside, pairs))
    excluded = frozenset((j.row.id, j.target) for j, _ in failures)
    clean = tuple(p for p in points if (p.name, p.target) not in excluded)
    write(out / "C_in_range.csv", HEADER, summary(clean))
    outlier_table(out, failures)
    drift_export(out, points)


def outlier_table(out: Path, failures: tuple[Pair, ...]) -> None:
    """Retain the observed length for every off-target request.

    Include the ID and cohort for any follow-up analyses.
    Extract counts only from the reference model.
    """
    write(
        out / "C_outliers.csv",
        ("id", "position", "target", "measured"),
        tuple(
            (j.row.id, j.position, j.target, r.outcome.input_tokens)
            for j, r in failures
        ),
    )


def drift_export(out: Path, points: Points) -> None:
    """Export paired changes between baseline and longer conditions.

    The baseline must belong to the same input, question and model.
    Keep all requested lengths in the primary drift analysis.
    """
    write(
        out / "C_drift.csv",
        (
            "model",
            "target",
            "question",
            "group",
            "pairs",
            "signed",
            "absolute",
            "flips",
        ),
        drift_table(points),
    )


def main() -> int:
    """Use an explicit run ID and the reviewed batch comparison.

    Require a matching source fingerprint before interpreting responses.
    Select completed experiments while later stages are still collecting.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--experiments", nargs="+", choices=("A", "B", "C"), default=("A", "B", "C")
    )
    args = parser.parse_args()
    return analyze(args.run_id, tuple(args.experiments))


def analyze(rid: str, experiments: tuple[str, ...]) -> int:
    """Validate the extended manifest and write only local files.

    The comparison run retains the original 50-question prompts.
    Never create a client during analysis.
    """
    s = load_study()
    if isinstance(s, Err) or not valid_name(rid):
        return 1
    root = RAW_LOGS_DIR / rid
    old = RAW_LOGS_DIR / "batch-reference"
    out = METRICS_DIR / rid
    if (
        RunManifest.model_validate_json(
            (root / "manifest.json").read_text()
        ).question_hash
        != s.value.fingerprint
    ):
        return 1
    out.mkdir(exist_ok=True, parents=True)
    return int(not all(export(s.value, root, old, out, e) for e in experiments))


if __name__ == "__main__":
    import sys

    sys.exit(main())
