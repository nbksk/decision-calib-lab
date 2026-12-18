"""Read committed local logs and publish run-specific metric summaries."""

from itertools import chain
from pathlib import Path

from pydantic import TypeAdapter

from decision_calib_lab.config import PROJECT_ROOT, prices
from decision_calib_lab.domain import (
    LabeledInput,
    QuestionSet,
    RunManifest,
    parse_labeled_rows,
    parse_questions,
)
from decision_calib_lab.metrics.summary import (
    Dataset,
    Observation,
    Summary,
    group,
    select,
)
from decision_calib_lab.noise import is_marked
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.run import Inputs, inputs, question_snapshot
from decision_calib_lab.runners.storage import (
    Commit,
    digest,
    latest,
    records,
    valid_name,
)


def observations(root: Path, events: tuple[Commit, ...]) -> tuple[Observation, ...]:
    """Discard orphan rows and superseded attempts before any filtering.

    Each request ID is unique within a run. Keep only rows whose
    request ID matches the latest committed attempt for its logical key.
    """
    ids = frozenset(e.request.request_id for e in events)
    lines = chain.from_iterable(map(records, sorted(root.glob("exp_*.jsonl"))))
    return tuple(
        r for r in map(Observation.model_validate_json, lines) if r.request_id in ids
    )


def label_map(rows: tuple[LabeledInput, ...]) -> dict[str, int]:
    """Index verified labels by input ID."""
    return {r.id: r.label for r in rows}


def expected(events: tuple[Commit, ...]) -> int:
    """Count expected answers from completed batches."""
    return sum(e.answer_count for e in events)


def dataset(
    root: Path, data: Inputs, events: tuple[Commit, ...]
) -> Result[Dataset, str]:
    """Resolve labels and expected question pairs for the selected logs.

    Invalid reference inputs stop analysis. This prevents silently
    comparing a run against an incomplete label set.
    """
    refs = references(data, events)
    if isinstance(refs, Err):
        return refs
    labels, basic, para, context = refs.value
    return Ok(
        Dataset(
            observations(root, events),
            tuple(e.request for e in events),
            label_map(labels),
            basic,
            para,
            context,
            marked_baselines(events),
        )
    )


def references(
    data: Inputs, events: tuple[Commit, ...]
) -> Result[
    tuple[tuple[LabeledInput, ...], QuestionSet, QuestionSet, QuestionSet | None], str
]:
    """Validate all reference inputs before constructing a dataset.

    Return the validated labels and question definitions.
    Any invalid reference stops analysis.
    """
    labels = parse_labeled_rows(tuple(data.labeled.splitlines()))
    basic = parse_questions(data.basic)
    para = parse_questions(data.paraphrases)
    context = context_questions(data, events)
    if isinstance(labels, Err):
        return labels
    if isinstance(basic, Err):
        return basic
    if isinstance(para, Err):
        return para
    if isinstance(context, Err):
        return context
    return Ok((labels.value, basic.value, para.value, context.value))


def context_questions(
    data: Inputs, events: tuple[Commit, ...]
) -> Result[QuestionSet | None, str]:
    """Choose the question definition used by marked or legacy C records.

    Use C questions for marked records.
    Legacy C records retain their original question definition.
    """
    if any(map(marked_c, events)):
        return parse_questions(data.context_questions)
    if any(e.request.exp == "exp_c" for e in events):
        return parse_questions(data.basic)
    return Ok(None)


def marked_c(event: Commit) -> bool:
    """Identify a C record containing the target delimiters."""
    return event.request.exp == "exp_c" and is_marked(event.text)


def marked_baselines(events: tuple[Commit, ...]) -> frozenset[tuple[str, str]]:
    """Identify C baselines that actually contain the target delimiters.

    Keep the model and input ID for each marked baseline.
    Exclude legacy unmarked records from drift.
    """
    return frozenset(
        (e.request.model, e.request.input_id)
        for e in events
        if e.request.exp == "exp_c"
        and e.request.target_tokens == 0
        and is_marked(e.text)
    )


def load(root: Path, data: Inputs) -> Result[Dataset, str]:
    """Check replay metadata before combining answers with labels.

    Missing commits are not interpreted as a successful empty run.
    Check counts to detect truncated answer files.
    """
    events = latest(root)
    if isinstance(events, Err):
        return events
    if not events.value:
        return Err("No committed requests")
    result = dataset(root, data, events.value)
    if isinstance(result, Err):
        return result
    if len(result.value.rows) != expected(events.value):
        return Err("Incomplete answer log")
    return result


def matches(root: Path, data: Inputs) -> bool:
    """Check exact data snapshots for runs with an attached manifest.

    Legacy fixtures may omit the manifest. When present, it must refer
    to this directory and both input and question hashes must match.
    """
    path = root / "manifest.json"
    if not path.exists():
        return True
    m = RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
    questions = (
        question_snapshot(data)
        if ("c_context_version", "marked-v1") in m.settings
        else (data.basic, data.paraphrases)
    )
    return (
        m.run_id == root.name
        and m.input_hash == digest(repr((data.labeled, data.gray, data.pool)))
        and m.question_hash == digest(repr(questions))
    )


def reference_root(root: Path, rid: str) -> Path:
    """Select the dedicated inputs only for the checked-in synthetic demo.

    Compare the resolved log root with the checked-in fixtures directory.
    Restrict synthetic input selection to the demo run in that directory.
    Other log roots always use production inputs and manifest validation.
    The fixture path is selected only for the matching demo run.
    Return the directory containing the selected datasets and questions.
    """
    fixtures = PROJECT_ROOT / "tests" / "fixtures"
    return (
        fixtures / "synthetic" / "data"
        if rid == "demo" and root.resolve() == fixtures.resolve()
        else PROJECT_ROOT / "data"
    )


def compute(root: Path, output: Path, rid: str) -> Result[Path, str]:
    """Process one run offline and save JSON for plotting and reporting.

    The input root may point to the checked-in synthetic fixtures.
    Never import, initialize or contact a live model.
    """
    if not valid_name(rid):
        return Err("Invalid run ID")
    try:
        data = inputs(reference_root(root, rid))
        if not matches(root / rid, data):
            return Err("Reference inputs differ from manifest")
        result = load(root / rid, data)
        if isinstance(result, Err):
            return result
        return write(result.value, output / rid)
    except (OSError, ValueError) as error:
        return Err(str(error))


def write(data: Dataset, folder: Path) -> Result[Path, str]:
    """Write one row per experiment, model and context length.

    Preserve distribution values and thresholds for offline charts.
    Reject nonfinite values through the typed result serialization.
    """
    groups = sorted(frozenset(map(group, data.requests)))
    rows = tuple(select(data, g, prices(g.model)) for g in groups)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "summary.json"
    path.write_bytes(TypeAdapter(tuple[Summary, ...]).dump_json(rows, indent=2))
    return Ok(path)
