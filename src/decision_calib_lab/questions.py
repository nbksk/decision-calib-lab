"""Convert validated question sets to model request specifications."""

from json import dumps
from typing import NotRequired, TypedDict

from decision_calib_lab.domain import Question, QuestionSet, QuestionType


class DecisionQuestion(TypedDict):
    """Describe a question in the Decisions API format."""

    type: QuestionType
    instructions: str
    criteria: NotRequired[list[str] | dict[str, str]]


class Schema(TypedDict, total=False):
    """Represent the JSON Schema subset used for structured responses."""

    type: str
    properties: dict[str, "Schema"]
    required: list[str]
    additionalProperties: bool
    minimum: float
    maximum: float
    enum: list[str]


def decision_question(question: Question) -> DecisionQuestion:
    """Translate one question into a fresh API payload.

    The instruction retains the original wording and polarity.
    Optional criteria are converted to the API representation.
    """
    base: DecisionQuestion = {"type": question.type, "instructions": question.text}
    criteria = question.criteria
    if criteria is None:
        return base
    return {**base, "criteria": api_criteria(criteria)}


def api_criteria(
    criteria: tuple[str, ...] | tuple[tuple[str, str], ...],
) -> list[str] | dict[str, str]:
    """Convert immutable scale entries into API-compatible collections."""
    if isinstance(criteria[0], tuple):
        return dict(choice_pairs(criteria))
    return list(score_labels(criteria))


def choice_pairs(
    criteria: tuple[str, ...] | tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """Extract key-description pairs from validated criteria."""
    return tuple(item for item in criteria if isinstance(item, tuple))


def score_labels(
    criteria: tuple[str, ...] | tuple[tuple[str, str], ...],
) -> tuple[str, ...]:
    """Extract ordered labels from validated criteria."""
    return tuple(item for item in criteria if isinstance(item, str))


def decision_questions(questions: QuestionSet) -> dict[str, DecisionQuestion]:
    """Map stable question IDs to Decisions API instructions and criteria."""
    return {
        question.id: decision_question(question) for question in questions.questions
    }


def answer_schema(question: Question) -> Schema:
    """Describe the structured answer for a single validated question.

    Binary answers contain a probability. Scores use zero-based integer
    indices into the ordered labels. Choices use the supplied keys.
    """
    if question.type == "noul":
        return {
            "type": "object",
            "properties": {"prob": {"type": "number", "minimum": 0, "maximum": 1}},
            "required": ["prob"],
            "additionalProperties": False,
        }
    return scale_schema(question)


def scale_schema(question: Question) -> Schema:
    """Build the response schema for an ordered score or a choice.

    Scores use the indices of the labels. Choices use the provided keys.
    The response object disallows additional properties.
    """
    criteria = question.criteria or ()
    field: Schema = (
        {"type": "integer", "minimum": 0, "maximum": len(criteria) - 1}
        if question.type == "score"
        else {
            "type": "string",
            "enum": choice_keys(criteria),
        }
    )
    name = "score" if question.type == "score" else "choice"
    return {
        "type": "object",
        "properties": {name: field},
        "required": [name],
        "additionalProperties": False,
    }


def choice_keys(criteria: tuple[str, ...] | tuple[tuple[str, str], ...]) -> list[str]:
    """Extract the keys of a validated choice scale."""
    return [pair[0] for pair in criteria if isinstance(pair, tuple)]


def response_schema(questions: QuestionSet) -> Schema:
    """Build a closed response schema keyed by every question ID.

    All questions are required. The schema contains only answer formats and
    criteria, without any ground-truth labels or previous answers.
    """
    return {
        "type": "object",
        "properties": {q.id: answer_schema(q) for q in questions.questions},
        "required": [q.id for q in questions.questions],
        "additionalProperties": False,
    }


def generation_prompt(questions: QuestionSet) -> str:
    """Describe independent questions for a structured generation request.

    The input text is supplied separately by the caller. Criteria are included
    in their defined order. Each question is answered independently.
    """
    instructions = tuple(prompt_question(q) for q in questions.questions)
    return "\n".join(
        (
            "Evaluate the supplied text for each question independently.",
            "Return the requested JSON object. For prob, give the probability of yes.",
            "For score, return the zero-based index of the best matching label.",
            "For choice, return one of the provided keys.",
            *instructions,
        )
    )


def prompt_question(question: Question) -> str:
    """Render one question and its criteria without exposing dataset labels."""
    payload = decision_question(question)
    return f"{question.id}: {dumps(payload, ensure_ascii=False)}"
