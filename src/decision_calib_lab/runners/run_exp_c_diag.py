"""Prepare or collect the one-shot C position diagnostic."""

import argparse
import fcntl
import os
import sys
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Callable
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError

from decision_calib_lab.clients.common import Client, RequestOutcome
from decision_calib_lab.clients.sdk import client, payload
from decision_calib_lab.config import (
    DECISION,
    GENERATE,
    LOCATION,
    MAX_SPEND_JPY,
    METRICS_DIR,
    PROJECT,
    PROJECT_ROOT,
    RAW_LOGS_DIR,
    RESULTS_DIR,
    SPEND_LEDGER,
    USD_JPY,
)
from decision_calib_lab.cost import MICRO, measured_cost, reservation
from decision_calib_lab.diagnostic import (
    DiagJob,
    DiagRecord,
    DiagRow,
    answer_fields,
    checked_answers,
    diagnostic_jobs,
    diagnostic_text,
    parse_definition,
    parse_rows,
    row_questions,
)
from decision_calib_lab.domain import QuestionSet, RunManifest
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.diag_budget import (
    DIAG_LEDGER,
    DIAG_LIMIT,
    reserve_diagnostic,
)
from decision_calib_lab.runners.diag_summary import DiagSummary, read_summaries
from decision_calib_lab.runners.spend import balance, settle
from decision_calib_lab.runners.storage import (
    digest,
    initialize,
    new_id,
    revision,
    valid_name,
)

CLAIMS = RESULTS_DIR / "c-diagnostic-claims"
MODELS = (DECISION, GENERATE)


@dataclass(frozen=True)
class DiagPlan:
    """Bind the reviewed inputs and questions to a reproducible manifest."""

    rows: tuple[DiagRow, ...]
    questions: QuestionSet
    pool: str
    manifest: RunManifest


def prepare(rid: str) -> Result[DiagPlan, str]:
    """Read and validate diagnostic inputs without creating an SDK client.

    The source files remain unchanged. The manifest fingerprints the
    selection, questions, noise pool and experiment settings.
    """
    data = PROJECT_ROOT / "data"
    try:
        rows_raw = (data / "datasets/exp_c_diag_selection.jsonl").read_text(
            encoding="utf-8"
        )
        questions_raw = (data / "questions/exp_c_diag_questions.yaml").read_text(
            encoding="utf-8"
        )
        pool = (data / "datasets/exp_c_noise_pool.txt").read_text(encoding="utf-8")
    except OSError:
        return Err("Diagnostic inputs unavailable")
    rows = parse_rows(rows_raw)
    questions = parse_definition(questions_raw)
    if isinstance(rows, Err):
        return rows
    if isinstance(questions, Err):
        return questions
    if not pool:
        return Err("Empty diagnostic noise pool")
    manifest = diagnostic_manifest(rid, rows_raw, questions_raw, pool)
    return Ok(DiagPlan(rows.value, questions.value, pool, manifest))


def diagnostic_manifest(rid: str, rows: str, questions: str, pool: str) -> RunManifest:
    """Fingerprint every input and setting that affects diagnostic replay.

    Include input, question and configuration hashes.
    The revision and model order are recorded too.
    """
    settings = (
        ("diagnostic_version", "position-v1"),
        ("project", PROJECT or "offline"),
        ("location", LOCATION),
        ("models", repr(MODELS)),
        ("conditions", "0:zero,10000/100000:start,middle,end"),
        ("retry", "0"),
        ("global_limit_jpy", str(MAX_SPEND_JPY)),
        ("diagnostic_limit_jpy", str(DIAG_LIMIT // MICRO)),
        ("usd_jpy", str(USD_JPY)),
    )
    ih, qh, ch = (
        digest(digest(rows) + digest(pool)),
        digest(questions),
        digest(repr(settings)),
    )
    rev = revision()
    return RunManifest(
        run_id=rid or new_id(rev, ih + qh + ch),
        git_revision=rev,
        input_hash=ih,
        question_hash=qh,
        config_hash=ch,
        models=MODELS,
        settings=settings,
    )


def baseline(job: DiagJob, records: tuple[DiagRecord, ...]) -> Result[int, str]:
    """Find the Decision zero-target usage for this input.

    Both models use the same baseline for sizing subsequent windows.
    Missing or failed baselines stop the diagnostic.
    """
    counts = tuple(r.input_tokens for r in records if is_baseline(r, job))
    return known_baseline(counts)


def known_baseline(counts: tuple[int | None, ...]) -> Result[int, str]:
    """Require a positive observed token count."""
    count = next((n for n in counts if n), None)
    return (
        Ok(count) if count is not None else Err("Measured Decision baseline required")
    )


def is_baseline(record: DiagRecord, job: DiagJob) -> bool:
    """Identify the successful Decision baseline for one input."""
    identity = (record.input_id, record.model, record.target, record.status)
    return identity == (job.row.id, DECISION, 0, "ok")


def job_text(
    plan: DiagPlan, job: DiagJob, records: tuple[DiagRecord, ...]
) -> Result[str, str]:
    """Build identical text for both models and each position's noise.

    Nonzero conditions require a measured baseline.
    Both models reuse the resulting text.
    """
    if job.target == 0:
        return Ok(diagnostic_text(job.row, plan.pool, 0, "zero", 0))
    count = baseline(job, records)
    if isinstance(count, Err):
        return count
    return Ok(
        diagnostic_text(job.row, plan.pool, job.target, job.position, count.value)
    )


def claim_path(plan: DiagPlan, job: DiagJob, claims: Path) -> Path:
    """Identify a request independently of the run ID to prevent resends.

    Include the input, question and noise fingerprints.
    The run ID is deliberately excluded.
    """
    fingerprint = repr(
        (
            digest(job.row.text),
            digest(repr(job.row.choices)),
            digest(plan.pool),
            plan.manifest.question_hash,
            job.identity,
            "position-v1",
        )
    )
    return claims / (digest(fingerprint) + ".claim")


def claim(path: Path, run_id: str, identity: str) -> Result[bool, str]:
    """Durably claim a request before sending it.

    An existing claim can represent a sent request after a crash.
    Never send a claimed request again.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(f"{run_id} {identity}\n")
            stream.flush()
            os.fsync(stream.fileno())
        return Ok(True)
    except FileExistsError:
        return Err("Diagnostic request already claimed; review previous run")
    except OSError:
        return Err("Diagnostic claim unavailable")


def record_path(folder: Path, job: DiagJob) -> Path:
    """Use a safe, deterministic filename for each logical request."""
    return folder / (digest(job.identity) + ".json")


def read_record(path: Path) -> Result[DiagRecord | None, str]:
    """Read a committed diagnostic record without sending a request.

    A missing file represents an uncommitted request.
    Malformed files require manual review.
    """
    if not path.exists():
        return Ok(None)
    try:
        return Ok(DiagRecord.model_validate_json(path.read_bytes()))
    except (OSError, ValidationError):
        return Err("Invalid diagnostic record")


def write_record(path: Path, record: DiagRecord) -> Result[DiagRecord, str]:
    """Atomically publish a complete diagnostic response.

    Flush the temporary file before publishing.
    An interrupted write cannot replace a committed record.
    """
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(record.model_dump_json())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return Ok(record)
    except OSError:
        return Err("Could not save diagnostic response; do not resend")


def cost_of(model: str, outcome: RequestOutcome) -> int | None:
    """Calculate measured cost only when complete usage is available.

    Unknown or invalid usage retains the reservation.
    Measured output includes reasoning tokens.
    """
    if (
        outcome.input_tokens is None
        or outcome.output_tokens is None
        or outcome.decode_error
    ):
        return None
    if min(outcome.input_tokens, outcome.output_tokens) < 0:
        return None
    return measured_cost(model, outcome.input_tokens, outcome.output_tokens)


def make_record(
    plan: DiagPlan, job: DiagJob, text: str, request_id: str, outcome: RequestOutcome
) -> DiagRecord:
    """Attach local annotations and usage to a normalized response.

    Preserve the raw response for offline inspection.
    Local labels are stored separately from model questions.
    """
    valid = checked_answers(outcome.answers, job.row, job.model == DECISION)
    status = outcome_status(outcome, valid)
    first, second, choice, correct = answer_fields(outcome.answers, job.row)
    return DiagRecord(
        run_id=plan.manifest.run_id,
        request_id=request_id,
        input_id=job.row.id,
        model=job.model,
        target=job.target,
        position=job.position,
        input_chars=len(text),
        text=text,
        text_hash=digest(text),
        raw=outcome.raw,
        answers=outcome.answers,
        q01_prob=first,
        q01b_prob=second,
        qread_choice=choice,
        label=job.row.label,
        correct=job.row.correct,
        read_correct=correct,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        cost_microjpy=cost_of(job.model, outcome),
        latency_ms=outcome.latency_ms,
        status=status,
    )


def outcome_status(outcome: RequestOutcome, valid: bool) -> str:
    """Distinguish response decoding, blocking and answer failures.

    Decoding failures take precedence over answer checks.
    A blocked response has its own status.
    """
    if outcome.decode_error:
        return "decode_error"
    if outcome.block_reason:
        return "blocked"
    return "ok" if valid else "parse_error"


def send_job(
    plan: DiagPlan, job: DiagJob, text: str, api: Client, ledger: Path
) -> Result[DiagRecord, str]:
    """Reserve diagnostic funds and send exactly one request.

    The live client also reserves the global ledger. Failed calls retain
    their diagnostic reservation and are never retried.
    """
    questions = row_questions(plan.questions, job.row)
    ticket = reserve_diagnostic(
        ledger, reservation(job.model, payload(job.model, text, questions))
    )
    if isinstance(ticket, Err):
        return ticket
    request_id = uuid4().hex
    result = api.evaluate(text, questions, request_id)
    if isinstance(result, Err):
        failed = RequestOutcome(
            request_id=request_id,
            raw="",
            answers=(),
            latency_ms=0,
            input_tokens=None,
            output_tokens=None,
        )
        record = make_record(plan, job, text, request_id, failed)
        return Ok(
            record.model_copy(
                update={"status": f"failed_{result.error.code}", "latency_ms": None}
            )
        )
    record = make_record(plan, job, text, request_id, result.value)
    if record.cost_microjpy is None:
        return Ok(record)
    settled = settle(ledger, ticket.value, record.cost_microjpy)
    return settled if isinstance(settled, Err) else Ok(record)


def run_job(
    state: Result[tuple[DiagRecord, ...], str],
    job: DiagJob,
    plan: DiagPlan,
    folder: Path,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], Client],
) -> Result[tuple[DiagRecord, ...], str]:
    """Replay a saved job or claim and execute it once.

    Claims survive interruption. A claim without a committed response
    requires manual review and cannot be sent again.
    """
    if isinstance(state, Err):
        return state
    path = record_path(folder, job)
    existing = read_record(path)
    if isinstance(existing, Err):
        return existing
    if existing.value is not None:
        return replay(state.value, existing.value, job, plan)
    return claim_and_send(state.value, job, plan, path, claims, ledger, factory)


def replay(
    history: tuple[DiagRecord, ...], record: DiagRecord, job: DiagJob, plan: DiagPlan
) -> Result[tuple[DiagRecord, ...], str]:
    """Accept only a successful record matching the planned request.

    Check the input and condition against the plan.
    Failed records cannot trigger another request.
    """
    identity = (record.input_id, record.target, record.position, record.model)
    if identity != (job.row.id, job.target, job.position, job.model):
        return Err("Diagnostic record identity mismatch")
    if record.run_id != plan.manifest.run_id or record.status != "ok":
        return Err("Diagnostic record requires review; do not resend")
    return Ok((*history, record))


def claim_and_send(
    history: tuple[DiagRecord, ...],
    job: DiagJob,
    plan: DiagPlan,
    path: Path,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], Client],
) -> Result[tuple[DiagRecord, ...], str]:
    """Claim a validated request, then persist its one-shot result.

    Claim the request before contacting the model.
    Persist its result before advancing the schedule.
    """
    text = job_text(plan, job, history)
    if isinstance(text, Err):
        return text
    claimed = claim(claim_path(plan, job, claims), plan.manifest.run_id, job.identity)
    if isinstance(claimed, Err):
        return claimed
    result = send_job(plan, job, text.value, factory(job.model), ledger)
    if isinstance(result, Err):
        return result
    saved = write_record(path, result.value)
    if isinstance(saved, Err):
        return saved
    return replay(history, saved.value, job, plan)


def collect(
    root: Path,
    plan: DiagPlan,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], Client],
) -> Result[int, str]:
    """Collect under an exclusive run lock and validate the manifest.

    A concurrent process cannot collect the same run. Durable claims also
    prevent a second run ID from sending an already claimed request.
    """
    if not valid_name(plan.manifest.run_id):
        return Err("Invalid diagnostic run ID")
    folder = root / plan.manifest.run_id
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "diagnostic.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return collect_locked(root, plan, claims, ledger, factory)
    except OSError:
        return Err("Diagnostic run locked or unavailable")


def collect_locked(
    root: Path,
    plan: DiagPlan,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], Client],
) -> Result[int, str]:
    """Replay or collect the planned jobs while holding the run lock.

    Initialize or validate the run manifest first.
    Stop the schedule at the first failed result.
    """
    initialized = initialize(root, plan.manifest)
    if isinstance(initialized, Err):
        return initialized
    folder = initialized.value / "diagnostic"
    folder.mkdir(exist_ok=True)
    initial: Result[tuple[DiagRecord, ...], str] = Ok(())
    result = reduce(
        lambda state, job: run_job(state, job, plan, folder, claims, ledger, factory),
        diagnostic_jobs(plan.rows, MODELS),
        initial,
    )
    return result if isinstance(result, Err) else Ok(len(result.value))


def single_client(model: str) -> Client:
    """Construct an SDK client with all application retries disabled."""
    return replace(client(model), max_retries=0)


def preview(plan: DiagPlan) -> str:
    """Report the planned request count and both remaining budgets offline.

    Read ledger balances without creating new entries.
    The live path checks reservations transactionally.
    """
    global_used, diag_used = balance(SPEND_LEDGER), balance(DIAG_LEDGER)
    return (
        f"run_id={plan.manifest.run_id} "
        f"requests={len(diagnostic_jobs(plan.rows, MODELS))} "
        f"global_used_microJPY={global_used} diagnostic_used_microJPY={diag_used} "
        f"diagnostic_limit_JPY={DIAG_LIMIT // MICRO} global_limit_JPY={MAX_SPEND_JPY}"
    )


def main() -> int:
    """Require an explicit mode and confirmation for diagnostic sending.

    Dry runs never create clients or claims. A live run requires an
    explicit run ID and confirmation after external approval.
    """
    args = arguments()
    if args.summary:
        return export_summary(args.run_id)
    if not valid_mode(args):
        return 2
    plan = prepare(args.run_id)
    if isinstance(plan, Err):
        print(plan.error)
        return 1
    print(preview(plan.value))
    if args.dry_run:
        return 0
    return execute_live(plan.value)


def execute_live(plan: DiagPlan) -> int:
    """Collect only after the live environment and confirmation checks.

    Validate the process environment before confirmation.
    Collection uses the shared one-shot client.
    """
    if not live_environment() or not confirmed():
        return 1
    result = collect(RAW_LOGS_DIR, plan, CLAIMS, DIAG_LEDGER, single_client)
    print(result)
    return int(isinstance(result, Err))


def arguments() -> argparse.Namespace:
    """Parse the mutually exclusive diagnostic operating modes.

    Select exactly one operation.
    The live operation also needs a run identifier.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--summary", action="store_true")
    parser.add_argument("--no-retry", action="store_true")
    return parser.parse_args()


def valid_mode(args: argparse.Namespace) -> bool:
    """Require disabled retries and an explicit live run identifier.

    Reject an implicit retry policy.
    Live operations require a named run.
    """
    if not args.no_retry:
        print("--no-retry is required")
        return False
    if args.live and not args.run_id:
        print("A run ID is required")
        return False
    return True


def live_environment() -> bool:
    """Require the approved project and process quota setting for transport.

    Check the configured project and location.
    The quota project must be set in the process.
    """
    approved = bool(PROJECT) and LOCATION == "global"
    if not approved or os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT") != PROJECT:
        print("Diagnostic project or quota configuration is invalid")
        return False
    return True


def export_summary(rid: str) -> int:
    """Write an offline diagnostic summary beside other run metrics.

    Read committed records from the named run.
    Write the grouped output under the metrics directory.
    """
    result = read_summaries(RAW_LOGS_DIR, rid)
    if isinstance(result, Err):
        print(result.error)
        return 1
    folder = METRICS_DIR / rid
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "c-diagnostic.json").write_bytes(
            TypeAdapter(tuple[DiagSummary, ...]).dump_json(result.value, indent=2)
        )
    except OSError:
        return 1
    return 0


def confirmed() -> bool:
    """Require the diagnostic-specific confirmation phrase."""
    try:
        return input("Type RUN C DIAGNOSTIC: ") == "RUN C DIAGNOSTIC"
    except (EOFError, KeyboardInterrupt):
        return False


if __name__ == "__main__":
    sys.exit(main())
