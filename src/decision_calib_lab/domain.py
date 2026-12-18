"""Define immutable experiment records and validate serialized inputs."""

from collections.abc import Callable
from typing import Annotated, Literal, Protocol, TypeAlias, TypeVar, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
)
from yaml import SafeLoader, YAMLError, safe_load

from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.yaml_validation import yaml_node_error

QuestionType: TypeAlias = Literal["noul", "score", "choice"]
NonBlank: TypeAlias = Annotated[str, Field(pattern=r"\S")]
Identifier: TypeAlias = Annotated[str, Field(pattern=r"^\S(?:.*\S)?$")]
Criteria: TypeAlias = tuple[NonBlank, ...] | tuple[tuple[NonBlank, NonBlank], ...]
Labels: TypeAlias = Annotated[StrictInt, Field(ge=0, le=1)]
Probability: TypeAlias = Annotated[float, Field(ge=0, le=1)]
Status: TypeAlias = Literal["ok", "blocked", "parse_error", "decode_error", "failed"]


class Disposable(Protocol):
    """Describe the loader cleanup method missing from the YAML stubs."""

    def dispose(self) -> None:
        """Release parser state."""
        ...


class Record(BaseModel):
    """Apply immutable, closed schemas to all domain records."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_min_length=1)


class GrayzoneInput(Record):
    """Represent an unlabeled input."""

    id: Identifier
    text: NonBlank


class LabeledInput(GrayzoneInput):
    """Represent a labeled input and its annotations."""

    label: Labels
    difficulty: NonBlank
    category: NonBlank


class Question(Record):
    """Describe a question, its polarity, and optional answer criteria."""

    id: Identifier
    pair_id: Identifier | None = None
    type: QuestionType
    text: NonBlank
    inverted: StrictBool
    criteria: Criteria | None = None

    @field_validator("criteria", mode="before")
    @classmethod
    def freeze_choices(cls, value: Criteria | dict[str, str] | None) -> Criteria | None:
        """Convert a choice mapping to immutable key-description pairs."""
        return tuple(value.items()) if isinstance(value, dict) else value


class QuestionSet(Record):
    """Group questions about a target concept."""

    target_concept: NonBlank
    questions: tuple[Question, ...] = Field(min_length=1, max_length=1000)


class AnswerRecord(Record):
    """Store an answer and its request metadata without imputing missing values."""

    run_id: str
    request_id: str
    exp: str
    input_id: str
    question_id: str
    model: str
    prob: Probability | None = None
    confidence: float | None = None
    score: float | None = None
    choice: str | None = None
    probabilities: tuple[tuple[str, Probability], ...] | None = None
    latency_ms: float | None = None
    attempts: int = 1
    total_elapsed_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    parse_ok: bool
    status: Status = "ok"
    blocked: bool = False
    block_reason: str | None = None
    score_levels: int | None = None
    target_tokens: int | None = None


class RequestRecord(Record):
    """Record request-level measurements once for all associated answers."""

    run_id: str
    request_id: str
    exp: str
    input_id: str
    model: str
    target_tokens: int | None = None
    latency_ms: float | None = None
    attempts: int = 1
    total_elapsed_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    status: Status = "ok"


class RunManifest(Record):
    """Identify the inputs and configuration used for a run."""

    run_id: str
    input_hash: str
    question_hash: str
    config_hash: str
    git_revision: str
    models: tuple[str, ...]
    settings: tuple[tuple[str, str], ...] = ()


def parse_labeled_line(source: str) -> Result[LabeledInput, str]:
    """Parse one labeled JSONL row into a typed result."""
    try:
        return Ok(LabeledInput.model_validate_json(source))
    except ValidationError as error:
        return Err(str(error))


def parse_grayzone_line(source: str) -> Result[GrayzoneInput, str]:
    """Parse one unlabeled JSONL row into a typed result."""
    try:
        return Ok(GrayzoneInput.model_validate_json(source))
    except ValidationError as error:
        return Err(str(error))


RowT = TypeVar("RowT", bound=GrayzoneInput)


def parse_rows(
    lines: tuple[str, ...], parse_line: Callable[[str], Result[RowT, str]]
) -> Result[tuple[RowT, ...], str]:
    """Parse a nonempty dataset while preserving order and checking IDs.

    A failed row invalidates the dataset. Duplicate IDs are checked after
    individual validation so callers receive only complete, valid datasets.
    """
    if not lines:
        return Err("Empty dataset")
    return collect_rows(tuple(map(parse_line, lines)))


def collect_rows(
    results: tuple[Result[RowT, str], ...],
) -> Result[tuple[RowT, ...], str]:
    """Collect parsed rows or return the first parsing failure."""
    errors = tuple(result.error for result in results if isinstance(result, Err))
    if errors:
        return Err(errors[0])
    return unique_rows(successful_rows(results))


def successful_rows(results: tuple[Result[RowT, str], ...]) -> tuple[RowT, ...]:
    """Extract successful rows in input order."""
    return tuple(result.value for result in results if isinstance(result, Ok))


def unique_rows(rows: tuple[RowT, ...]) -> Result[tuple[RowT, ...], str]:
    """Reject duplicate identifiers in an otherwise valid dataset."""
    return (
        Ok(rows) if len({row.id for row in rows}) == len(rows) else Err("Duplicate ID")
    )


def parse_labeled_rows(lines: tuple[str, ...]) -> Result[tuple[LabeledInput, ...], str]:
    """Parse a nonempty labeled dataset with unique IDs."""
    return parse_rows(lines, parse_labeled_line)


def parse_grayzone_rows(
    lines: tuple[str, ...],
) -> Result[tuple[GrayzoneInput, ...], str]:
    """Parse a nonempty gray-zone dataset with unique IDs."""
    return parse_rows(lines, parse_grayzone_line)


def load_question_data(source: str) -> Result[QuestionSet, str]:
    """Validate YAML nodes before safely constructing the question set.

    Inspect the composed graph before loading can overwrite mapping entries.
    Safe loading may also reject invalid scalar conversions such as dates.
    All expected YAML and validation failures become error results.
    """
    try:
        loader = SafeLoader(source)
        try:
            node = loader.get_single_node()
        finally:
            cast(Disposable, loader).dispose()
        error = yaml_node_error(node) if node is not None else None
        if error:
            return Err(error)
        loaded = construct_yaml(source)
        if isinstance(loaded, Err):
            return loaded
        data = loaded.value
        return Ok(QuestionSet.model_validate(data))
    except (YAMLError, ValueError, OverflowError, RecursionError) as failure:
        return Err(str(failure))


def construct_yaml(source: str) -> Result[JsonValue, str]:
    """Safely construct YAML values and capture scalar conversion failures.

    Explicit scalar tags can make PyYAML constructors raise built-in
    exceptions for malformed values. Limit these exceptions to safe loading.
    """
    try:
        return Ok(cast(JsonValue, safe_load(source)))
    except (
        YAMLError,
        ValueError,
        OverflowError,
        AttributeError,
        IndexError,
        KeyError,
    ) as error:
        return Err(str(error))


def valid_criteria(question: Question) -> bool:
    """Check criteria shape and size against the question type.

    Binary questions have no criteria. Other question types require a scale
    with the corresponding representation and a supported number of entries.
    """
    criteria = question.criteria
    if question.type == "noul":
        return criteria is None
    if criteria is None:
        return False
    return valid_scale(question.type, criteria)


def valid_scale(kind: QuestionType, criteria: Criteria) -> bool:
    """Validate the size and shape of a nonbinary scale.

    Scores use ordered labels while choices use key-description pairs.
    Both forms must contain between two and 255 entries.
    """
    if not 2 <= len(criteria) <= 255:
        return False
    return (
        all(isinstance(item, str) for item in criteria)
        if kind == "score"
        else valid_choices(criteria)
    )


def valid_choices(criteria: Criteria) -> bool:
    """Require distinct keys in a sequence of choice descriptions."""
    pairs = tuple(item for item in criteria if isinstance(item, tuple))
    return len(pairs) == len(criteria) == len({item[0] for item in pairs})


def parse_questions(source: str) -> Result[QuestionSet, str]:
    """Parse a YAML question document and validate its cross-field constraints.

    YAML is loaded using the safe loader and validated against the closed schema.
    Question identifiers must be unique and criteria must match the type.
    Return validation details as an error value for invalid documents.
    """
    result = load_question_data(source)
    if isinstance(result, Err):
        return result
    questions = result.value
    ids = frozenset(question.id for question in questions.questions)
    if len(ids) != len(questions.questions):
        return Err("Duplicate question ID")
    return (
        Ok(questions)
        if all(map(valid_criteria, questions.questions))
        else Err("Invalid question criteria")
    )
