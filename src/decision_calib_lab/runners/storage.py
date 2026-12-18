"""Persist request commits, answer rows and reproducibility metadata."""

import re
import subprocess
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import TypeAlias

from pydantic import Field, ValidationError

from decision_calib_lab.config import PROJECT_ROOT
from decision_calib_lab.domain import AnswerRecord, Record, RequestRecord, RunManifest
from decision_calib_lab.result import Err, Ok, Result

Key: TypeAlias = tuple[str, str, str, int | None]


class Commit(Record):
    """Publish a request only after all its answer rows have been appended."""

    request: RequestRecord
    raw: str = Field(min_length=0)
    text: str | None = None
    error: str | None = None
    outside_tolerance: bool = False
    block_reason: str | None = None
    answer_count: int = 0


def key(r: RequestRecord) -> Key:
    """Identify a logical request independent of retry and resume IDs."""
    return r.exp, r.model, r.input_id, r.target_tokens


def digest(text: str) -> str:
    """Hash the exact UTF-8 serialization."""
    return sha256(text.encode()).hexdigest()


def revision() -> str:
    """Use the checkout revision when available, including unpacked projects.

    Read only the short hash from Git. A missing checkout or executable
    uses the documented fallback rather than blocking offline runs.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "nogit"
    return proc.stdout.strip() or "nogit"


def new_id(rev: str, fingerprint: str) -> str:
    """Prefix the configuration digest with the UTC start time and revision."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{rev}-{digest(fingerprint)[:8]}"


def valid_name(name: str) -> bool:
    """Restrict generated paths to one safe file component."""
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}", name) is not None


def initialize(root: Path, manifest: RunManifest) -> Result[Path, str]:
    """Refuse to append incompatible runs to the same directory.

    A matching manifest may be reopened across experiments. A new run
    uses exclusive creation so an existing manifest cannot be overwritten.
    """
    if not valid_name(manifest.run_id):
        return Err("Invalid run ID")
    folder = root / manifest.run_id
    path = folder / "manifest.json"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        return manifest_file(path, manifest)
    except (OSError, ValueError) as error:
        return Err(str(error))


def manifest_file(path: Path, manifest: RunManifest) -> Result[Path, str]:
    """Compare immutable input hashes and run settings before resuming.

    Existing runs must match exactly. The run directory is returned
    only after the manifest is present and compatible.
    """
    if path.exists():
        old = RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
        return Ok(path.parent) if old == manifest else Err("Run manifest mismatch")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(manifest.model_dump_json(indent=2))
    return Ok(path.parent)


def append_lines(path: Path, records: tuple[Record, ...]) -> None:
    """Append UTF-8 JSONL for a single writer.

    Remove only an interrupted final fragment before appending.
    Complete lines are immutable, even when a previous attempt failed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell():
            stream.seek(-1, 2)
            if stream.read() != b"\n":
                stream.seek(0)
                stream.truncate(stream.read().rfind(b"\n") + 1)
        stream.write(b"".join(r.model_dump_json().encode() + b"\n" for r in records))


def save(
    folder: Path, commit: Commit, rows: tuple[AnswerRecord, ...]
) -> Result[int, str]:
    """Commit raw responses last to prevent partially written batches.

    Orphan answers have no matching commit and are ignored on replay.
    Return the number of committed questions or a storage failure.
    """
    request = commit.request
    if not all(map(valid_name, (request.exp, request.model))):
        return Err("Invalid output component")
    name = f"{request.exp}_{request.model}.jsonl"
    try:
        append_lines(folder / name, rows)
        append_lines(folder / "responses" / name, (commit,))
        return Ok(len(rows))
    except OSError as error:
        return Err(str(error))


def records(path: Path) -> tuple[bytes, ...]:
    """Read complete lines and leave any truncated final fragment uncommitted."""
    with path.open("rb") as stream:
        return tuple(line for line in stream if line.endswith(b"\n"))


def latest(folder: Path) -> Result[tuple[Commit, ...], str]:
    """Return the latest nonfailed request per experiment key.

    File order decides ties within a model and experiment. Failed attempts
    cannot displace an earlier success. Corrupt complete rows stop replay.
    """
    try:
        paths = sorted((folder / "responses").glob("*.jsonl"))
        events = tuple(
            Commit.model_validate_json(line)
            for line in chain.from_iterable(map(records, paths))
        )
        return Ok(
            tuple(
                {
                    key(e.request): e
                    for e in events
                    if e.request.status not in ("failed", "decode_error")
                }.values()
            )
        )
    except (OSError, ValidationError) as error:
        return Err(str(error))
