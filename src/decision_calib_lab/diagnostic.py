"""Define immutable inputs and deterministic contexts for the C diagnostic."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

from pydantic import Field, ValidationError, field_validator

from decision_calib_lab.clients.common import Answer
from decision_calib_lab.domain import (
    Identifier,
    Labels,
    NonBlank,
    QuestionSet,
    Record,
    parse_questions,
)
from decision_calib_lab.noise import marked, rate, window
from decision_calib_lab.result import Err, Ok, Result

Position: TypeAlias = Literal["zero", "start", "middle", "end"]
POSITIONS: tuple[Position, ...] = ("start", "middle", "end")
DIAG_TARGETS = (10000, 100000)
CHOICE_KEYS = ("0", "1", "2", "3", "4")


class DiagRow(Record):
    """Keep the reviewed diagnostic input and its private annotations."""

    id: Identifier
    text: NonBlank
    label: Labels
    difficulty: NonBlank
    brand: NonBlank
    choices: tuple[tuple[str, NonBlank], ...]
    correct: str

    @field_validator("choices", mode="before")
    @classmethod
    def freeze_choices(
        cls, value: dict[str, str] | tuple[tuple[str, str], ...]
    ) -> tuple[tuple[str, str], ...]:
        """Preserve the choice mapping in its original order."""
        return tuple(value.items()) if isinstance(value, dict) else value


@dataclass(frozen=True)
class DiagJob:
    """Identify one diagnostic request without exposing its label."""

    row: DiagRow
    target: int
    position: Position
    model: str

    @property
    def identity(self) -> str:
        """Return a stable key for replay and duplicate prevention."""
        return f"{self.row.id}:{self.target}:{self.position}:{self.model}"


class DiagRecord(Record):
    """Persist the response, usage and per-question diagnostic outcomes."""

    run_id: str
    request_id: str
    input_id: str
    model: str
    target: int
    position: Position
    input_chars: int
    text: str
    text_hash: str
    raw: str = Field(min_length=0)
    answers: tuple[Answer, ...]
    q01_prob: float | None
    q01b_prob: float | None
    qread_choice: str | None
    label: Labels
    correct: str
    read_correct: bool | None
    input_tokens: int | None
    output_tokens: int | None
    cost_microjpy: int | None
    latency_ms: float | None
    status: str


def valid_row(row: DiagRow) -> bool:
    """Verify five ordered choice keys and the annotated brand."""
    return (
        tuple(key for key, _ in row.choices) == CHOICE_KEYS
        and dict(row.choices).get(row.correct) == row.brand
    )


def parse_rows(lines: str) -> Result[tuple[DiagRow, ...], str]:
    """Parse exactly eight unique, consistently annotated inputs.

    Reject malformed rows before any request is planned.
    Labels and the correct choice remain local evaluation metadata.
    """
    try:
        rows = tuple(DiagRow.model_validate_json(line) for line in lines.splitlines())
    except ValidationError:
        return Err("Invalid diagnostic input")
    if not unique_rows(rows):
        return Err("Diagnostic requires eight unique inputs")
    if not all(map(valid_row, rows)):
        return Err("Invalid diagnostic choice annotation")
    return Ok(rows)


def unique_rows(rows: tuple[DiagRow, ...]) -> bool:
    """Require eight distinct input identifiers."""
    return len(rows) == 8 and len({r.id for r in rows}) == 8


def parse_definition(source: str) -> Result[QuestionSet, str]:
    """Require the three diagnostic questions and their exact types.

    The order is part of the response contract.
    Reject changes before constructing a client.
    """
    result = parse_questions(source)
    if isinstance(result, Err):
        return result
    shape = tuple((q.id, q.type) for q in result.value.questions)
    if shape != (("q01", "noul"), ("q01b", "noul"), ("qread", "choice")):
        return Err("Invalid diagnostic question definition")
    return result


def row_questions(base: QuestionSet, row: DiagRow) -> QuestionSet:
    """Replace only the choice criteria with this row's brand mapping.

    Keep the binary questions unchanged.
    The correct answer remains local metadata.
    """
    questions = tuple(
        q.model_copy(update={"criteria": row.choices}) if q.id == "qread" else q
        for q in base.questions
    )
    return base.model_copy(update={"questions": questions})


def diagnostic_text(
    row: DiagRow, pool: str, target: int, position: Position, baseline: int
) -> str:
    """Move the marked target within the same deterministic noise window.

    The baseline includes the questions and delimiters. The Decision
    baseline is shared by both models and all three positions.
    """
    if not target:
        return marked(row.text)
    initial = rate(target, "", ())
    size = max(0, round((target - baseline) / initial))
    noise = window(pool, row.id, target, size)
    cut = position_cut(position, len(noise))
    return noise[:cut] + marked(row.text) + noise[cut:]


def position_cut(position: Position, length: int) -> int:
    """Return the insertion offset for a diagnostic position."""
    return {"zero": 0, "start": 0, "middle": length // 2, "end": length}[position]


def diagnostic_jobs(
    rows: tuple[DiagRow, ...], models: tuple[str, ...]
) -> tuple[DiagJob, ...]:
    """Schedule baselines before position sweeps in a fixed model order.

    Each target position uses the same input order and both models.
    The baseline has a single position for each input.
    """
    conditions = diagnostic_conditions()
    return tuple(
        DiagJob(row, target, pos, model)
        for target, pos in conditions
        for row in rows
        for model in models
    )


def diagnostic_conditions() -> tuple[tuple[int, Position], ...]:
    """List the baseline and the position sweeps in execution order.

    Run zero once before the nonzero conditions.
    Each nonzero length uses all three positions.
    """
    conditions: tuple[tuple[int, Position], ...] = (
        (0, "zero"),
        *((target, pos) for target in DIAG_TARGETS for pos in POSITIONS),
    )
    return conditions


def checked_answers(answers: tuple[Answer, ...], row: DiagRow, decision: bool) -> bool:
    """Check the binary answers and the choice distribution for this row.

    Decisions must return probabilities keyed by the supplied choice keys.
    Generated answers contain the selected key alone.
    """
    by_id = {a.question_id: a for a in answers}
    return valid_answer_ids(by_id) and valid_choice(by_id["qread"], row, decision)


def valid_answer_ids(by_id: dict[str, Answer]) -> bool:
    """Require all three parsed answers and both binary probabilities.

    Reject incomplete or malformed answer sets.
    Both binary responses must include a probability.
    """
    if set(by_id) != {"q01", "q01b", "qread"}:
        return False
    return all(a.parse_ok for a in by_id.values()) and all(
        by_id[q].prob is not None for q in ("q01", "q01b")
    )


def valid_choice(answer: Answer, row: DiagRow, decision: bool) -> bool:
    """Check the selected key and the decision probability mapping."""
    return answer.choice in dict(row.choices) and valid_distribution(answer, decision)


def valid_distribution(answer: Answer, decision: bool) -> bool:
    """Require Decisions choice probabilities to use the exact criteria keys.

    Generation returns a selected key only.
    Decisions must include all five probability keys.
    """
    if not decision:
        return True
    return frozenset(key for key, _ in answer.probabilities or ()) == frozenset(
        CHOICE_KEYS
    )


def answer_fields(
    answers: tuple[Answer, ...], row: DiagRow
) -> tuple[float | None, float | None, str | None, bool | None]:
    """Extract the two probabilities and the local brand correctness.

    A missing or invalid choice has unknown correctness.
    Correct keys are never included in model questions.
    """
    by_id = {a.question_id: a for a in answers if a.parse_ok}
    first = by_id.get("q01")
    second = by_id.get("q01b")
    read = by_id.get("qread")
    choice = read.choice if read else None
    return (
        answer_probability(first),
        answer_probability(second),
        choice,
        choice_correct(choice, row),
    )


def answer_probability(answer: Answer | None) -> float | None:
    """Read a binary probability when the answer exists."""
    return answer.prob if answer else None


def choice_correct(choice: str | None, row: DiagRow) -> bool | None:
    """Compare a known choice to the local annotation."""
    if choice not in dict(row.choices):
        return None
    return choice == row.correct
