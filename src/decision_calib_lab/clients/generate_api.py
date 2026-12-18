"""Validate structured generation results one question at a time."""

from pydantic import JsonValue, TypeAdapter, ValidationError

from decision_calib_lab.clients.common import Answer, RequestOutcome, decode_failure
from decision_calib_lab.clients.decision_api import (
    Feedback,
    Value,
    Wire,
    convert,
    invalid,
)
from decision_calib_lab.domain import Question, QuestionSet


class Part(Wire):
    """Represent a candidate text part."""

    text: str | None = None
    thought: bool | None = None


class Content(Wire):
    """Collect generated parts."""

    parts: list[Part] | None = None


class Candidate(Wire):
    """Read the selected response candidate."""

    content: Content | None = None


class Usage(Wire):
    """Read output tokens including separately billed reasoning."""

    prompt_token_count: int | None = None
    candidates_token_count: int | None = None
    thoughts_token_count: int | None = None


class Generation(Wire):
    """Mirror the snake-case fields emitted by model_dump_json."""

    candidates: list[Candidate] | None = None
    prompt_feedback: Feedback | None = None
    usage_metadata: Usage | None = None


def generated_text(reply: Generation) -> str:
    """Join visible text from the first candidate only."""
    content = reply.candidates[0].content if reply.candidates else None
    if content is None:
        return ""
    return visible_text(content.parts or [])


def visible_text(parts: list[Part]) -> str:
    """Join non-thought text while ignoring null part values."""
    return "".join(p.text or "" for p in parts if not p.thought)


def fields(text: str) -> dict[str, JsonValue]:
    """Treat invalid or missing JSON as a batch of failed parses."""
    try:
        return TypeAdapter(dict[str, JsonValue]).validate_json(text)
    except ValidationError:
        return {}


def generated_answer(q: Question, data: JsonValue) -> Answer:
    """Require exactly the field selected by the response schema.

    Ordinal answers are integer indices. Binary probabilities must be
    numeric, finite and inside the unit interval.
    """
    key = "prob" if q.type == "noul" else q.type
    if not isinstance(data, dict) or tuple(data) != (key,):
        return invalid(q)
    return parse_field(q, data[key])


def parse_field(q: Question, value: JsonValue) -> Answer:
    """Reject invalid types before applying scale and choice constraints.

    Boolean values are not valid ordinal indices. No string-to-number
    coercion is permitted for structured output.
    """
    if q.type == "score" and type(value) is not int:
        return invalid(q)
    try:
        return convert(q, Value.model_validate({q.type: value}))
    except ValidationError:
        return invalid(q)


def decode(raw: str, questions: QuestionSet, rid: str, ms: float) -> RequestOutcome:
    """Recover usage even when candidate JSON fails schema validation.

    Blocked responses retain their reason. Individual malformed fields
    produce null probabilities without discarding valid sibling answers.
    """
    try:
        reply = Generation.model_validate_json(raw)
    except ValidationError as error:
        return decode_failure(raw, rid, ms, str(error))
    if (
        reply.candidates is None
        and reply.usage_metadata is None
        and reply.prompt_feedback is None
    ):
        return decode_failure(raw, rid, ms, "Missing generation response fields")
    return outcome(reply, raw, questions, rid, ms)


def outcome(
    reply: Generation, raw: str, questions: QuestionSet, rid: str, ms: float
) -> RequestOutcome:
    """Build the typed outcome for a structured response.

    Sum candidate and thought token counts when candidate usage exists.
    Leave missing usage unknown for downstream cost reporting.
    """
    reason = reply.prompt_feedback.block_reason if reply.prompt_feedback else None
    data = fields(generated_text(reply)) if not reason else {}
    usage = reply.usage_metadata or Usage()
    return build(usage, reason, data, raw, questions, rid, ms)


def build(
    usage: Usage,
    reason: str | None,
    data: dict[str, JsonValue],
    raw: str,
    questions: QuestionSet,
    rid: str,
    ms: float,
) -> RequestOutcome:
    """Attach usage to all answers in the batch.

    Keep missing counters distinct from zero and preserve the SDK JSON
    so usage can be recomputed without sending another request.
    """
    count = usage.candidates_token_count
    return RequestOutcome(
        request_id=rid,
        raw=raw,
        latency_ms=ms,
        block_reason=reason,
        input_tokens=usage.prompt_token_count,
        output_tokens=total_output(count, usage.thoughts_token_count),
        answers=tuple(generated_answer(q, data.get(q.id)) for q in questions.questions),
    )


def total_output(candidates: int | None, thoughts: int | None) -> int | None:
    """Sum candidate output and any separately reported reasoning tokens.

    The SDK may omit the reasoning count for a response with no thoughts.
    Preserve the existing candidate-only interpretation when it is absent.
    """
    return None if candidates is None else candidates + (thoughts or 0)
