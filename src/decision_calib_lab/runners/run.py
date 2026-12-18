"""Prepare and execute offline estimates or explicitly enabled inference runs."""

import argparse
from dataclasses import dataclass, replace
from functools import reduce
from pathlib import Path
from typing import Callable
from uuid import uuid4

from decision_calib_lab.clients.common import Client, ClientError, RequestOutcome
from decision_calib_lab.clients.sdk import client, payload
from decision_calib_lab.config import (
    CONTEXT_TOKEN_TARGETS,
    DECISION,
    GENERATE,
    LOCATION,
    MAX_SPEND_JPY,
    PROJECT,
    PROJECT_RESULT,
    PROJECT_ROOT,
    RAW_LOGS_DIR,
    SPEND_LEDGER,
    USD_JPY,
    prices,
)
from decision_calib_lab.cost import MICRO, reservation
from decision_calib_lab.domain import (
    AnswerRecord,
    GrayzoneInput,
    LabeledInput,
    QuestionSet,
    RequestRecord,
    RunManifest,
    Status,
    parse_grayzone_rows,
    parse_labeled_rows,
    parse_questions,
)
from decision_calib_lab.noise import context
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.spend import balance
from decision_calib_lab.runners.storage import (
    Commit,
    Key,
    digest,
    initialize,
    key,
    latest,
    new_id,
    revision,
    save,
)


@dataclass(frozen=True)
class Inputs:
    """Keep immutable snapshots of every input shared by a run."""

    labeled: str
    gray: str
    pool: str
    basic: str
    paraphrases: str
    context_questions: str = ""


def inputs(root: Path) -> Inputs:
    """Read all datasets and question files for stable cross-experiment hashes.

    Each experiment shares a run ID when these files and settings match.
    No cloud configuration or credentials are needed to load them.
    """
    data = root / "datasets"
    qs = root / "questions"
    return Inputs(
        (data / "exp_a_labeled.jsonl").read_text(encoding="utf-8"),
        (data / "exp_b_grayzone.jsonl").read_text(encoding="utf-8"),
        (data / "exp_c_noise_pool.txt").read_text(encoding="utf-8"),
        (qs / "exp_a_questions.yaml").read_text(encoding="utf-8"),
        (qs / "exp_b_paraphrase.yaml").read_text(encoding="utf-8"),
        optional_questions(qs / "exp_c_questions.yaml"),
    )


def optional_questions(path: Path) -> str:
    """Read the C questions when present for C-specific validation.

    A and B remain usable with older reference fixtures.
    Experiment C requires a nonempty question definition.
    """
    return path.read_text(encoding="utf-8") if path.exists() else ""


@dataclass(frozen=True)
class Plan:
    """Bind one experiment to a reproducible run and selected models."""

    exp: str
    manifest: RunManifest
    rows: tuple[GrayzoneInput, ...]
    questions: QuestionSet
    pool: str
    models: tuple[str, ...]


def manifest(data: Inputs, rid: str, no_retry: bool = False) -> RunManifest:
    """Fingerprint shared inputs, prices and model settings.

    The same run may be collected one model at a time. Sampling limits
    affect the scheduled subset, never the identity of the input files.
    """
    ih = digest(repr((data.labeled, data.gray, data.pool)))
    qh = digest(repr(question_snapshot(data)))
    settings = (
        ("project", PROJECT or "offline"),
        ("location", LOCATION),
        ("thinking", "minimal"),
        ("max_spend_jpy", str(MAX_SPEND_JPY)),
        ("usd_jpy", str(USD_JPY)),
        ("decision_prices", str(prices(DECISION))),
        ("generate_prices", str(prices(GENERATE))),
        ("retry", "0" if no_retry else "8,2s-60s,jitter"),
        ("targets", str(CONTEXT_TOKEN_TARGETS)),
        ("c_context_version", "marked-v1"),
    )
    models = (DECISION, GENERATE)
    ch = digest(repr((models, settings)))
    rev = revision()
    return RunManifest(
        run_id=rid or new_id(rev, ih + qh + ch),
        git_revision=rev,
        input_hash=ih,
        question_hash=qh,
        config_hash=ch,
        models=models,
        settings=settings,
    )


def question_source(data: Inputs, exp: str) -> str:
    """Select the question definition for each experiment."""
    return {"exp_b": data.paraphrases, "exp_c": data.context_questions}.get(
        exp, data.basic
    )


C_PILOT_IDS = ("a_draft_096", "a_draft_031", "a_draft_196", "a_draft_157")


def easy_pilot_rows(data: Inputs) -> Result[tuple[GrayzoneInput, ...], str]:
    """Select the four reviewed easy inputs in their specified order.

    Verify their labels before permitting a pilot. The source dataset
    remains unchanged and no other input can enter the selection.
    """
    parsed = parse_labeled_rows(tuple(data.labeled.splitlines()))
    if isinstance(parsed, Err):
        return parsed
    return validate_pilot(tuple(r for r in parsed.value if r.id in C_PILOT_IDS))


def validate_pilot(
    rows: tuple[LabeledInput, ...],
) -> Result[tuple[GrayzoneInput, ...], str]:
    """Require the approved IDs, easy difficulty and expected labels.

    Reorder the selected records to match the reviewed list.
    Reject any missing or changed annotation.
    """
    by_id = {r.id: r for r in rows}
    if len(by_id) != len(C_PILOT_IDS):
        return Err("Missing C pilot input")
    selected = tuple(by_id[name] for name in C_PILOT_IDS)
    return pilot_annotations(selected)


def pilot_annotations(
    selected: tuple[LabeledInput, ...],
) -> Result[tuple[GrayzoneInput, ...], str]:
    """Check the reviewed difficulty and label balance.

    All four records must be easy, in the reviewed order.
    Reject changed labels before constructing a client.
    """
    if not all(r.difficulty == "easy" for r in selected):
        return Err("C pilot inputs must be easy")
    if tuple(r.label for r in selected) != (0, 1, 1, 0):
        return Err("C pilot labels changed")
    return Ok(selected)


def pilot_manifest(base: RunManifest) -> RunManifest:
    """Record the explicitly reviewed pilot selection in the manifest.

    Include the IDs in the configuration hash.
    This prevents resuming with a different selection.
    """
    settings = (*base.settings, ("c_pilot_ids", repr(C_PILOT_IDS)))
    return base.model_copy(
        update={
            "settings": settings,
            "config_hash": digest(repr((base.config_hash, settings))),
        }
    )


def experiment_rows(
    data: Inputs, exp: str, c_easy_pilot: bool
) -> Result[tuple[GrayzoneInput, ...], str]:
    """Select validated rows for the requested experiment.

    The reviewed pilot uses only its fixed easy inputs.
    Other experiments preserve the dataset order.
    """
    if c_easy_pilot:
        return easy_pilot_rows(data)
    if exp == "exp_b":
        return parse_grayzone_rows(tuple(data.gray.splitlines()))
    return parse_labeled_rows(tuple(data.labeled.splitlines()))


def run_manifest(
    data: Inputs, rid: str, no_retry: bool, c_easy_pilot: bool
) -> RunManifest:
    """Attach the reviewed pilot selection when requested."""
    base = manifest(data, rid, no_retry)
    return pilot_manifest(base) if c_easy_pilot else base


def pilot_allowed(exp: str, limit: int | None, enabled: bool) -> bool:
    """Restrict the reviewed pilot to experiment C with four inputs."""
    return not enabled or (exp == "exp_c" and limit == 4)


def plan(
    data: Inputs,
    exp: str,
    models: tuple[str, ...],
    rid: str = "",
    limit: int | None = None,
    no_retry: bool = False,
    c_easy_pilot: bool = False,
) -> Result[Plan, str]:
    """Validate the selected experiment before planning any requests.

    Input order is preserved for calibration and the optional limit.
    The reference questions and labels are reused for noise sweeps.
    """
    if not pilot_allowed(exp, limit, c_easy_pilot):
        return Err("C easy pilot requires experiment C and limit 4")
    rows = experiment_rows(data, exp, c_easy_pilot)
    questions = parse_questions(question_source(data, exp))
    if isinstance(rows, Err):
        return rows
    if isinstance(questions, Err):
        return questions
    return Ok(
        Plan(
            exp,
            run_manifest(data, rid, no_retry, c_easy_pilot),
            rows.value[:limit],
            questions.value,
            data.pool,
            models,
        )
    )


def question_snapshot(data: Inputs) -> tuple[str, ...]:
    """Include C questions in new manifests shared by all experiments."""
    return (data.basic, data.paraphrases, data.context_questions)


def targets(exp: str) -> tuple[int | None, ...]:
    """Return the baseline before all context sweeps."""
    return (0, *CONTEXT_TOKEN_TARGETS) if exp == "exp_c" else (None,)


@dataclass(frozen=True)
class Job:
    """Identify one logical batch."""

    row: GrayzoneInput
    target: int | None
    model: str


def jobs(p: Plan) -> tuple[Job, ...]:
    """Issue both models for the same text before advancing to the next row.

    Sweep lengths in ascending order and preserve dataset order
    so pilot measurements precede the large contexts.
    """
    return tuple(
        Job(row, target, m)
        for target in targets(p.exp)
        for row in p.rows
        for m in p.models
    )


def estimate(p: Plan) -> str:
    """Estimate input and cost without creating an SDK client.

    Budget one token per character including question instructions.
    Allow 32 generated tokens per comparison question as a planning proxy.
    """
    counts = tuple(
        max(len(j.row.text), j.target or 0) + len(p.questions.model_dump_json())
        for j in jobs(p)
    )
    cost = sum(
        (n * prices(j.model)[0] + 32 * len(p.questions.questions) * prices(j.model)[1])
        / 1e6
        for n, j in zip(counts, jobs(p), strict=True)
    )
    reserved = sum(map(planned_reservation, jobs(p), (p.questions,) * len(counts)))
    used = balance(SPEND_LEDGER)
    prior = f"{used.value / MICRO:.6f}" if isinstance(used, Ok) else "unavailable"
    return (
        f"run_id={p.manifest.run_id} requests={len(counts)} "
        f"input_tokens~{sum(counts)} USD~{cost:.6f} "
        f"JPY~{cost * USD_JPY:.2f} reservation_JPY~{reserved / MICRO:.6f} "
        f"prior_reserved_JPY={prior} max_spend_JPY={MAX_SPEND_JPY}"
    )


def planned_reservation(job: "Job", questions: QuestionSet) -> int:
    """Estimate the conservative reservation for a planned request.

    Context targets are padded to four UTF-8 bytes per target token.
    Live requests are independently measured before each attempt.
    """
    padding = max(0, 4 * (job.target or 0) - len(job.row.text.encode("utf-8")))
    return reservation(
        job.model, payload(job.model, job.row.text, questions) + "x" * padding
    )


def measurements(
    events: tuple[Commit, ...], model: str, target: int
) -> dict[str, tuple[int, int]]:
    """Index measured token counts and text lengths by input.

    Use a single tokenizer for all calibration points. An unmeasured
    response must never be used as a zero-length observation.
    """
    selected = tuple(
        e
        for e in events
        if key(e.request)[:2] == ("exp_c", model) and e.request.target_tokens == target
    )
    return measured(selected)


def measured(events: tuple[Commit, ...]) -> dict[str, tuple[int, int]]:
    """Exclude unmeasured samples from the token density estimate.

    Both a reference text and a positive input count are necessary
    to compute the incremental cost of injected noise.
    """
    return {
        e.request.input_id: (e.request.input_tokens, len(e.text))
        for e in events
        if e.text and e.request.input_tokens and e.request.status == "ok"
    }


def pilot_pairs(
    base: dict[str, tuple[int, int]], pilots: dict[str, tuple[int, int]]
) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    """Match each measured pilot with its original unmodified text."""
    return tuple((point, base[name]) for name, point in pilots.items() if name in base)


def density(
    base: dict[str, tuple[int, int]], pilots: dict[str, tuple[int, int]]
) -> float:
    """Estimate incremental noise tokens per character from two pilot pairs.

    Subtract the same prompt and baseline costs before averaging. Use
    one token per character until a positive measurement is available.
    """
    pairs = pilot_pairs(base, pilots)
    samples = tuple((n - m) / (x - y) for (n, x), (m, y) in pairs if n > m and x > y)
    return sum(samples[:2]) / len(samples[:2]) if samples else 1.0


def body(p: Plan, j: Job, events: tuple[Commit, ...]) -> str:
    """Reuse saved texts across models, retries and resumed runs.

    A fixed ratio is used for each target. For larger contexts, the
    first two measured 1K texts provide the token density estimate.
    """
    if p.exp != "exp_c":
        return j.row.text
    existing = previous_text(p, j, events)
    if existing:
        return existing
    return noisy_text(p, j, events)


def previous_text(p: Plan, j: Job, events: tuple[Commit, ...]) -> str | None:
    """Look up the original text used by either model.

    Use a joint input and target key to avoid cross-condition reuse.
    A missing context is generated only by the caller.
    """
    same = tuple(
        e.text
        for e in events
        if key(e.request)[2:] == (j.row.id, j.target) and e.request.exp == p.exp
    )
    return next(iter(same), None)


def noise_rates(
    base: dict[str, tuple[int, int]], pilots: dict[str, tuple[int, int]]
) -> tuple[float, ...]:
    """Measure incremental tokens per noise character at one length.

    Subtract the marked baseline for each matching input.
    Exclude missing or nonpositive increments.
    """
    return tuple(
        (n - m) / (x - y)
        for (n, x), (m, y) in pilot_pairs(base, pilots)
        if n > m and x > y
    )


def noisy_text(p: Plan, j: Job, events: tuple[Commit, ...]) -> str:
    """Size noise using the marked baseline and matching-length measurements.

    Historical rates initialize each target. New measurements at that
    target refine the estimate without importing 1K density into long text.
    """
    model = DECISION if DECISION in p.models else GENERATE
    base = measurements(events, model, 0)
    used = base.get(j.row.id, (0, 0))[0]
    rates = (
        noise_rates(base, measurements(events, model, j.target or 0))
        if j.target
        else ()
    )
    return context(j.row.text, p.pool, j.row.id, j.target or 0, used, rates)


def status(out: RequestOutcome) -> Status:
    """Classify blocked requests separately from malformed answers.

    Envelope validation failures take precedence over answer failures.
    A blocked request retains its separate status.
    """
    if out.decode_error:
        return "decode_error"
    if out.block_reason:
        return "blocked"
    return "ok" if all(a.parse_ok for a in out.answers) else "parse_error"


def outside(target: int | None, count: int | None) -> bool:
    """Flag measured nonbaseline inputs outside the five percent window."""
    return bool(target and count is not None and abs(count - target) > target * 0.05)


def answers(req: RequestRecord, out: RequestOutcome) -> tuple[AnswerRecord, ...]:
    """Expand one batch into question rows sharing request metadata.

    Mark individual failures without rejecting successful siblings.
    Keep blocked responses distinct from parser failures.
    """
    common = req.model_dump(exclude={"status"})
    return tuple(
        AnswerRecord.model_validate(
            {
                **common,
                **a.model_dump(),
                "blocked": bool(out.block_reason),
                "block_reason": out.block_reason,
                "status": "ok" if a.parse_ok else req.status,
            }
        )
        for a in out.answers
    )


def persist(
    folder: Path,
    req: RequestRecord,
    text: str,
    result: Result[RequestOutcome, ClientError],
) -> Result[Commit, str]:
    """Save one terminal request including failures eligible for replay.

    Retain the exact context and serialized SDK response. Failed attempts
    have no answer rows and do not mark their key as complete.
    """
    if isinstance(result, Err):
        failed = req.model_copy(
            update={
                "status": "failed",
                "attempts": result.error.attempts,
                "total_elapsed_ms": result.error.total_elapsed_ms,
            }
        )
        event = Commit(
            request=failed, raw="null", text=text, error=str(result.error.code)
        )
        stored = save(folder, event, ())
        return stored if isinstance(stored, Err) else Ok(event)
    out = result.value
    measured = req.model_copy(
        update={
            "status": status(out),
            "latency_ms": out.latency_ms,
            "attempts": out.attempts,
            "total_elapsed_ms": out.total_elapsed_ms,
            "input_tokens": out.input_tokens,
            "output_tokens": out.output_tokens,
        }
    )
    rows = answers(measured, out)
    event = Commit(
        request=measured,
        raw=out.raw,
        text=text,
        error=out.decode_error,
        answer_count=len(rows),
        block_reason=out.block_reason,
        outside_tolerance=outside(req.target_tokens, out.input_tokens),
    )
    stored = save(folder, event, rows)
    return stored if isinstance(stored, Err) else Ok(event)


def baseline_ready(p: Plan, j: Job, events: tuple[Commit, ...]) -> bool:
    """Require a measured marked baseline for every nonzero C target."""
    if p.exp != "exp_c" or not j.target:
        return True
    model = DECISION if DECISION in p.models else GENERATE
    return j.row.id in measurements(events, model, 0)


def execute(
    folder: Path, p: Plan, j: Job, api: Client, events: tuple[Commit, ...]
) -> Result[Commit, str]:
    """Send an unlabeled text and commit the corresponding request.

    Use a fresh request ID on each resume attempt. Preserve the original
    logical key so aggregation can select just the last success.
    """
    if not baseline_ready(p, j, events):
        return Err("Measured marked C baseline required before noise")
    text = body(p, j, events)
    req = RequestRecord(
        run_id=p.manifest.run_id,
        request_id=uuid4().hex,
        model=j.model,
        input_id=j.row.id,
        exp=p.exp,
        target_tokens=j.target,
        status="failed",
    )
    return persist(folder, req, text, api.evaluate(text, p.questions, req.request_id))


def collect(root: Path, p: Plan, factory: Callable[[str], Client]) -> Result[int, str]:
    """Resume a run using the supplied client factory.

    Open clients only after validating the manifest and previous commits.
    A storage error stops collection immediately.
    """
    folder = initialize(root, p.manifest)
    if isinstance(folder, Err):
        return folder
    previous = latest(folder.value)
    if isinstance(previous, Err):
        return previous
    done = completed_keys(previous.value)
    pending = tuple(
        j for j in jobs(p) if (p.exp, j.model, j.row.id, j.target) not in done
    )
    return process(folder.value, p, previous.value, pending, factory)


def completed_keys(events: tuple[Commit, ...]) -> frozenset[Key]:
    """Index logical requests already committed successfully."""
    return frozenset(key(e.request) for e in events)


def process(
    folder: Path,
    p: Plan,
    previous: tuple[Commit, ...],
    pending: tuple[Job, ...],
    factory: Callable[[str], Client],
) -> Result[int, str]:
    """Run sequentially and report failures after preserving progress.

    A private stream of committed batches supplies paired input texts.
    The orchestration shell owns the per-run history.
    """
    clients = {m: factory(m) for m in frozenset(j.model for j in pending)}

    def step(
        state: Result[tuple[Commit, ...], str], job: Job
    ) -> Result[tuple[Commit, ...], str]:
        """Stop at the first persistence failure.

        Carry immutable history across the sweep for exact text reuse.
        Preserve all terminal API results for completion reporting.
        """
        if isinstance(state, Err):
            return state
        result = execute(folder, p, job, clients[job.model], state.value)
        return continue_collection(state.value, result)

    initial: Result[tuple[Commit, ...], str] = Ok(previous)
    final = reduce(step, pending, initial)
    return final if isinstance(final, Err) else completion(final.value, len(pending))


def continue_collection(
    history: tuple[Commit, ...], result: Result[Commit, str]
) -> Result[tuple[Commit, ...], str]:
    """Stop immediately after saving an undecodable response.

    A decode failure may indicate an SDK schema change. Its raw response
    remains available for inspection and its key is eligible for resume.
    """
    if isinstance(result, Err):
        return result
    if result.value.error == "-1":
        return Err("Spending reservation rejected; request not sent")
    if result.value.request.status == "decode_error":
        return Err("Response decode failed; raw response saved")
    return Ok((*history, result.value))


def completion(events: tuple[Commit, ...], count: int) -> Result[int, str]:
    """Report incomplete collection without discarding successful batches."""
    failures = sum(e.request.status == "failed" for e in events)
    return Err(f"{failures} failed requests") if failures else Ok(count)


def main(exp: str) -> int:
    """Parse the common runner arguments with a closed live execution gate.

    Dry runs are always local. The explicit live flag is required for
    collecting actual predictions once the project has been approved.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=("decision", "generate", "both"), default="both"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--c-easy-pilot", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    args = parser.parse_args()
    return start(
        exp,
        args.model,
        args.run_id,
        args.limit,
        args.dry_run,
        args.no_retry,
        args.c_easy_pilot,
    )


def start(
    exp: str,
    model: str,
    rid: str,
    limit: int | None,
    dry: bool,
    no_retry: bool = False,
    c_easy_pilot: bool = False,
) -> int:
    """Display estimates or dispatch an explicitly enabled collection.

    Invalid parameters and file errors produce nonzero process statuses.
    The SDK is never imported on the estimate path.
    """
    models = {
        "decision": (DECISION,),
        "generate": (GENERATE,),
        "both": (DECISION, GENERATE),
    }
    if limit is not None and limit < 1:
        return 2
    try:
        prepared = plan(
            inputs(PROJECT_ROOT / "data"),
            exp,
            models[model],
            rid,
            limit,
            no_retry,
            c_easy_pilot,
        )
        return dispatch(prepared, dry, no_retry)
    except (OSError, ImportError, ValueError, KeyError) as error:
        print(error)
        return 1


def dispatch(prepared: Result[Plan, str], dry: bool, no_retry: bool = False) -> int:
    """Handle invalid inputs before any SDK construction.

    A successful dry run does not create a run directory.
    A failed collection reports a resumable status.
    """
    if isinstance(prepared, Err):
        print(prepared.error)
        return 1
    print(estimate(prepared.value))
    if dry:
        return 0
    return collect_live(prepared.value, no_retry)


def collect_live(prepared: Plan, no_retry: bool) -> int:
    """Block live collection without a configured project.

    Check configuration before creating a manifest on disk.
    Use the retry policy selected by the caller.
    """
    if isinstance(PROJECT_RESULT, Err):
        print(PROJECT_RESULT.error)
        return 2
    result = collect(RAW_LOGS_DIR, prepared, single_client if no_retry else client)
    if isinstance(result, Err):
        print(result.error)
        return 1
    return 0


def single_client(model: str) -> Client:
    """Create a client with retries disabled for one-shot collection."""
    batch = client(model)
    return replace(batch, max_retries=0)
