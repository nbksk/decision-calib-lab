"""Decode Decisions API JSON without forwarding SDK objects to the core."""

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    StrictFloat,
    ValidationError,
)

from decision_calib_lab.clients.common import Answer, RequestOutcome, decode_failure
from decision_calib_lab.domain import Probability, Question, QuestionSet
from decision_calib_lab.questions import choice_keys


class Wire(BaseModel):
    """Read only relevant fields from the SDK response."""

    model_config = ConfigDict(frozen=True, strict=True)


class Feedback(Wire):
    """Read the prompt block reason."""

    block_reason: str | None = None


class Usage(Wire):
    """Read billed input and output counts."""

    total_input_tokens: int | None = None
    total_output_tokens: int | None = None


class Envelope(Wire):
    """Keep individual answers untrusted until validated independently."""

    answers: dict[str, JsonValue] | None = None
    usage: Usage | None = None
    prompt_feedback: Feedback | None = None


class Value(Wire):
    """Read the three supported answer forms."""

    noul: Probability | None = None
    score: StrictFloat | None = None
    choice: str | None = None
    confidence: float | None = None
    probabilities: dict[str, Probability] | None = None


def invalid(q: Question) -> Answer:
    """Keep failed question IDs and never substitute zero."""
    return Answer(question_id=q.id, parse_ok=False)


def convert(q: Question, v: Value) -> Answer:
    """Verify question-specific bounds and preserve probability distributions.

    Ordinal arrays use zero-based indices. Choice maps retain their keys.
    Only binary questions expose a calibration probability.
    """
    if not valid(q, v):
        return invalid(q)
    return Answer(
        question_id=q.id,
        parse_ok=True,
        prob=v.noul,
        choice=v.choice,
        score=v.score,
        confidence=v.confidence,
        probabilities=distribution(v),
        score_levels=len(q.criteria or ()) if q.type == "score" else None,
    )


def distribution(v: Value) -> tuple[tuple[str, float], ...] | None:
    """Convert keyed or positional probabilities into immutable entries.

    Keep choice keys unchanged and use zero-based indices for scores.
    Missing distributions remain absent.
    """
    return tuple(v.probabilities.items()) if v.probabilities is not None else None


def valid(q: Question, v: Value) -> bool:
    """Check the answer against its question's configured scale.

    Numeric scores can be fractional in a Decisions response.
    A choice must identify an existing key.
    """
    criteria = q.criteria or ()
    if q.type == "noul":
        return v.noul is not None
    if q.type == "score":
        return v.score is not None and 0 <= v.score <= len(criteria) - 1
    return v.choice in choice_keys(criteria)


def decode_one(q: Question, data: JsonValue) -> Answer:
    """Isolate validation errors to the affected question."""
    try:
        return convert(q, Value.model_validate(data))
    except ValidationError:
        return invalid(q)


def available(response: Envelope, reason: str | None) -> dict[str, JsonValue]:
    """Ignore any answers attached to a blocked prompt."""
    return {} if reason else response.answers or {}


def block_reason(feedback: Feedback | None) -> str | None:
    """Preserve the reason even when the SDK emits null usage."""
    return feedback.block_reason if feedback else None


def has_fields(response: Envelope) -> bool:
    """Check whether the envelope contains any recognized response fields."""
    return any(
        value is not None
        for value in (response.answers, response.usage, response.prompt_feedback)
    )


def decode(raw: str, questions: QuestionSet, rid: str, ms: float) -> RequestOutcome:
    """Decode a batch and preserve blocked or malformed responses.

    A blocked prompt has no usable probabilities. Missing answers remain
    explicit failed rows even when other questions succeeded.
    """
    try:
        response = Envelope.model_validate_json(raw)
    except ValidationError as error:
        return decode_failure(raw, rid, ms, str(error))
    if not has_fields(response):
        return decode_failure(raw, rid, ms, "Missing decision response fields")
    reason = block_reason(response.prompt_feedback)
    usage = response.usage or Usage()
    answers = available(response, reason)
    return RequestOutcome(
        request_id=rid,
        raw=raw,
        latency_ms=ms,
        block_reason=reason,
        input_tokens=usage.total_input_tokens,
        output_tokens=usage.total_output_tokens,
        answers=tuple(decode_one(q, answers.get(q.id)) for q in questions.questions),
    )
