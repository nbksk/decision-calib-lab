"""Run the extended A, individual B and stratified C protocols offline or live."""

import argparse
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import sleep
from typing import Literal
from uuid import uuid4

from decision_calib_lab.clients.common import Client, ClientError, RequestOutcome
from decision_calib_lab.clients.sdk import client
from decision_calib_lab.config import (
    DECISION,
    GENERATE,
    MAX_SPEND_JPY,
    PROJECT_ROOT,
    RAW_LOGS_DIR,
    SPEND_LEDGER,
)
from decision_calib_lab.cost import MICRO
from decision_calib_lab.domain import (
    GrayzoneInput,
    LabeledInput,
    QuestionSet,
    Record,
    parse_questions,
)
from decision_calib_lab.noise import context, marked
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.run import inputs, manifest
from decision_calib_lab.runners.spend import balance
from decision_calib_lab.runners.storage import digest, initialize, valid_name
from scripts.check_env import adc_path, all_ok, local_checks


class Placement(Record):
    """Assign one input to one fixed position."""

    id: str
    position: Literal["start", "middle", "end"]


@dataclass(frozen=True)
class Study:
    """Freeze the parsed inputs and question sets for this invocation."""

    labels: tuple[LabeledInput, ...]
    gray: tuple[GrayzoneInput, ...]
    positions: dict[str, str]
    pool: str
    questions: dict[str, QuestionSet]
    fingerprint: str


def load_study() -> Result[Study, str]:
    """Read all snapshots before scheduling a single request.

    Keep the original experiment files intact and hash the new questions
    together with source records, position assignments and noise text.
    """
    data = inputs(PROJECT_ROOT / "data")
    qs = PROJECT_ROOT / "data/questions"
    a = (qs / "exp_a_extended.yaml").read_text()
    c = (qs / "exp_c_extended.yaml").read_text()
    positions = (PROJECT_ROOT / "data/datasets/exp_c_positions.jsonl").read_text()
    definitions = {
        "A": parse_questions(a),
        "B": parse_questions(data.paraphrases),
        "C": parse_questions(c),
    }
    questions = {k: v.value for k, v in definitions.items() if isinstance(v, Ok)}
    rows = tuple(map(LabeledInput.model_validate_json, data.labeled.splitlines()))
    gray = tuple(map(GrayzoneInput.model_validate_json, data.gray.splitlines()))
    assignment: dict[str, str] = {
        p.id: p.position
        for p in map(Placement.model_validate_json, positions.splitlines())
    }
    study = Study(
        rows,
        gray,
        assignment,
        data.pool,
        questions,
        digest(repr((data, a, c, positions, "extended-v1"))),
    )
    return Ok(study) if valid(study) else Err("Invalid study dimensions or assignment")


def valid(s: Study) -> bool:
    """Reject inconsistent assignments and incomplete question files.

    Validate the schedule dimensions before any client is constructed.
    Each experiment uses its own complete question snapshot.
    """
    counts = tuple(
        tuple(s.positions.values()).count(p) for p in ("start", "middle", "end")
    )
    sizes = tuple(len(q.questions) for q in s.questions.values())
    return counts == (80, 80, 80) and sizes == (3, 50, 3) and ids_valid(s)


def ids_valid(s: Study) -> bool:
    """Check that every source ID occurs exactly once.

    Match the complete placement index to the labeled data.
    Reject missing or repeated gray-zone inputs.
    """
    ids = {r.id for r in s.labels}
    return (
        len(ids) == len(s.labels) == 240
        and ids == s.positions.keys()
        and len({r.id for r in s.gray}) == len(s.gray) == 18
    )


@dataclass(frozen=True)
class Job:
    """Identify a single independent SDK request."""

    exp: str
    row: GrayzoneInput
    model: str
    target: int
    position: str
    qs: QuestionSet

    @property
    def key(self) -> str:
        """Include question IDs in the key so B answers cannot collide.

        Keep placements, models and length conditions independent.
        The run manifest binds the question content.
        """
        return digest(
            repr(
                (
                    self.exp,
                    self.row.id,
                    self.model,
                    self.target,
                    self.position,
                    tuple(q.id for q in self.qs.questions),
                )
            )
        )


def jobs(s: Study, stage: str) -> tuple[Job, ...]:
    """Separate B into single questions and keep A and C batched.

    The zero condition belongs to C and retains the assigned stratum.
    A and C use both models on the exact same ordered text samples.
    """
    if stage == "B":
        q = s.questions["B"]
        return tuple(
            Job(
                "B",
                r,
                GENERATE,
                0,
                "none",
                QuestionSet(target_concept=q.target_concept, questions=(item,)),
            )
            for r in s.gray
            for item in q.questions
        )
    return paired(s, stage)


def paired(s: Study, stage: str) -> tuple[Job, ...]:
    """Schedule both models for each labeled item.

    Use the assigned position even for the baseline stratum.
    The same IDs occur once per model and stage.
    """
    exp = stage[0]
    target = int(stage[1:] or "0")
    return tuple(
        Job(
            exp,
            r,
            m,
            target,
            s.positions[r.id] if exp == "C" else "none",
            s.questions[exp],
        )
        for r in s.labels
        for m in (DECISION, GENERATE)
    )


def positioned(text: str, position: str) -> str:
    """Reposition the entire marked passage without changing the noise.

    Split at the exact markers, which are absent from the source texts.
    Preserve the original relative order of all noise characters.
    """
    left, begin, rest = text.partition("【判定対象ここから】")
    body, end, right = rest.partition("【判定対象ここまで】")
    focus = begin + body + end
    return {"middle": text, "start": focus + left + right, "end": left + right + focus}[
        position
    ]


class Receipt(Record):
    """Keep the request identity, content hash and complete SDK response."""

    key: str
    text_hash: str
    attempt: int
    outcome: RequestOutcome


def read_receipt(folder: Path, j: Job) -> Receipt:
    """Load the saved success for this logical request."""
    return Receipt.model_validate_json((folder / (j.key + ".json")).read_bytes())


def passage(s: Study, j: Job, folder: Path) -> str:
    """Use the actual new Decision baseline to size both model inputs.

    Rebuild deterministic noise on replay and record its hash.
    The zero target always contains the new markers.
    """
    if j.exp != "C":
        return j.row.text
    if j.target == 0:
        return marked(j.row.text)
    base = read_receipt(
        folder, replace(j, model=DECISION, target=0)
    ).outcome.input_tokens
    if not base:
        return ""
    return positioned(context(j.row.text, s.pool, j.row.id, j.target, base), j.position)


def durable(path: Path, value: str) -> None:
    """Persist a unique claim or result without overwriting earlier evidence.

    A partial file is never treated as permission to resend.
    Flush the complete entry before any subsequent network attempt.
    """
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def replay(folder: Path, j: Job, text: str) -> str:
    """Validate a previously saved receipt before skipping the call.

    Mismatches are terminal because the input cannot safely be replayed.
    Preserve malformed SDK responses for diagnosis.
    """
    receipt = read_receipt(folder, j)
    if receipt.key != j.key or receipt.text_hash != digest(text):
        return "Input mismatch"
    return "Decode failure" if receipt.outcome.decode_error else ""


def attempt(folder: Path, j: Job, text: str, api: Client, index: int) -> str:
    """Claim one transport attempt and persist the exact response or code.

    A receipt is the only evidence of success. Only a typed and recorded
    429 permits another attempt. Never log credential-bearing exceptions.
    """
    path = folder / f"{j.key}.{index}"
    error = Path(str(path) + ".error")
    if error.exists():
        return error.read_text()
    if path.exists():
        return "Ambiguous claim"
    if index:
        sleep(min(120, 30 * 2 ** (index - 1)))
    rid = uuid4().hex
    durable(path, rid + " " + digest(text))
    result = api.evaluate(text, j.qs, rid)
    return commit(folder, j, text, index, result, error)


def run_one(s: Study, folder: Path, j: Job, api: Client) -> str:
    """Resume previously completed requests with bounded explicit retries.

    Stop on a failed decode or missing measured baseline.
    Failed reservations and unresolved attempts stay charged to the ledger.
    """
    text = passage(s, j, folder)
    if not text:
        return "Missing baseline"
    if (folder / (j.key + ".json")).exists():
        return replay(folder, j, text)
    return retry(folder, j, text, api)


def retry(folder: Path, j: Job, text: str, api: Client) -> str:
    """Retry only explicit rate limiting, for at most five total attempts.

    Completed rejections are replayed from disk before the next attempt.
    Other errors immediately terminate the logical request.
    """
    for index in range(5):
        result = attempt(folder, j, text, api, index)
        if result != "429":
            return result
    return "429 limit"


STAGES = ("A", "B", "C0", "C1000", "C10000", "C50000", "C100000")


def commit(
    folder: Path,
    j: Job,
    text: str,
    index: int,
    result: Result[RequestOutcome, ClientError],
    error: Path,
) -> str:
    """Record either the observed status or the original response.

    Exclude free-form exception text and keep attempts distinct.
    Stop the next batch when response decoding failed.
    """
    if isinstance(result, Err):
        durable(error, str(result.error.code))
        return str(result.error.code)
    receipt = Receipt(
        key=j.key, text_hash=digest(text), attempt=index + 1, outcome=result.value
    )
    durable(folder / (j.key + ".json"), receipt.model_dump_json())
    return "Decode failure" if receipt.outcome.decode_error else ""


def execute(s: Study, folder: Path, j: Job) -> str:
    """Construct an isolated SDK client only for pending requests.

    Each worker obtains a separate client and uses the global ledger.
    Disable hidden retries so each reservation has a durable claim.
    """
    if (folder / (j.key + ".json")).exists():
        return replay(folder, j, passage(s, j, folder))
    if j.target == 100_000 and j.model == DECISION:
        sleep(45)
    return run_one(s, folder, j, replace(client(j.model), max_retries=0))


def collect(s: Study, folder: Path, stage: str, width: int) -> bool:
    """Run matched batches with a bounded number of requests in flight.

    Stop dispatching on any unresolved failure, but allow all other
    in-flight requests to finish and write their receipts.
    """
    schedule = jobs(s, stage)
    with ThreadPoolExecutor(max_workers=width) as pool:
        for i in range(0, len(schedule), width):
            batch = schedule[i : i + width]
            results = tuple(pool.map(partial(execute, s, folder), batch))
            if any(results):
                print(stage, i, results, flush=True)
                return False
            if i // width % 10 == 0 or i + width >= len(schedule):
                print(
                    stage,
                    i + len(batch),
                    len(schedule),
                    balance(SPEND_LEDGER),
                    flush=True,
                )
    return True


def start(s: Study, rid: str, stages: tuple[str, ...], workers: int) -> int:
    """Lock the immutable run and share its ledger across every stage.

    Check offline credentials before starting a single worker.
    Resume only a manifest matching this data and question revision.
    """
    if not all_ok(local_checks(adc_path())):
        return 2
    base = manifest(inputs(PROJECT_ROOT / "data"), rid, True)
    info = base.model_copy(
        update={
            "question_hash": s.fingerprint,
            "settings": (
                *base.settings,
                ("protocol", "extended-v1"),
                ("429", "5 attempts"),
            ),
        }
    )
    folder = initialize(RAW_LOGS_DIR, info)
    if isinstance(folder, Err):
        print(folder.error)
        return 2
    root = folder.value
    with (root / "extended.lock").open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return int(not all(collect(s, root, stage, workers) for stage in stages))


def main() -> int:
    """Show the request plan and require an explicit live flag.

    An existing run ID replays the same work, including recorded 429s.
    A dry run creates neither a claim nor a network client.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return dispatch(args.run_id, tuple(args.stages), args.workers, args.live)


def dispatch(rid: str, stages: tuple[str, ...], workers: int, live: bool) -> int:
    """Validate the fixed experiment plan and report available budget.

    Costs are estimates using pilot observations for each complete stage.
    Actual transport calls are capped by transactional reservations.
    """
    s = load_study()
    if isinstance(s, Err) or not valid_name(rid):
        return 2
    costs: dict[str, int] = dict(
        zip(STAGES, (15, 25, 14, 26, 171, 820, 1640), strict=True)
    )
    used = balance(SPEND_LEDGER)
    if isinstance(used, Err):
        return 2
    preview(s.value, rid, stages, costs, used.value)
    return start(s.value, rid, stages, workers) if live else 0


def preview(
    study: Study, rid: str, stages: tuple[str, ...], costs: dict[str, int], spent: int
) -> None:
    """Report stage counts and prior spending.

    Always show the cumulative ceiling alongside the plan.
    The previous balance includes unsettled attempts.
    """
    print(
        rid,
        [(k, len(jobs(study, k))) for k in stages],
        "approx JPY",
        sum(costs[k] for k in stages),
        "prior",
        spent / MICRO,
        "cap",
        MAX_SPEND_JPY,
        flush=True,
    )


if __name__ == "__main__":
    import sys

    sys.exit(main())
