"""Provide the typed inference boundary and bounded retry policy."""

from dataclasses import dataclass, replace
from random import random
from time import perf_counter, sleep
from typing import Callable, Protocol

from pydantic import Field

from decision_calib_lab.domain import Probability, QuestionSet, Record
from decision_calib_lab.result import Err, Ok, Result


class Answer(Record):
    """Represent one normalized answer before attaching experiment context."""

    question_id: str
    parse_ok: bool
    prob: Probability | None = None
    score: float | None = None
    choice: str | None = None
    score_levels: int | None = None
    probabilities: tuple[tuple[str, float], ...] | None = None
    confidence: float | None = None


class RequestOutcome(Record):
    """Keep the original response alongside normalized results."""

    request_id: str
    raw: str = Field(min_length=0)
    answers: tuple[Answer, ...]
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    block_reason: str | None = None
    decode_error: str | None = None
    attempts: int = 1
    total_elapsed_ms: float | None = None


@dataclass(frozen=True)
class ClientError:
    """Describe an HTTP failure or transport timeout."""

    code: int
    message: str
    attempts: int = 1
    total_elapsed_ms: float | None = None


@dataclass(frozen=True)
class TimedResponse:
    """Carry the successful attempt's duration and attempt count."""

    raw: str
    latency_ms: float
    attempts: int


class Client(Protocol):
    """Accept a complete batch of questions for one input."""

    def evaluate(
        self, input_text: str, question_set: QuestionSet, request_id: str
    ) -> Result[RequestOutcome, ClientError]:
        """Evaluate one batch without leaking SDK objects."""
        ...


def decode_failure(raw: str, rid: str, ms: float, error: str) -> RequestOutcome:
    """Preserve an invalid response for diagnosis and later replay.

    Retain the exact response, including an empty string.
    The outcome has no answer rows or inferred token counts.
    """
    return RequestOutcome(
        request_id=rid,
        raw=raw,
        latency_ms=ms,
        decode_error=error,
        answers=(),
        input_tokens=None,
        output_tokens=None,
    )


Transport = Callable[[str, QuestionSet], Result[str, ClientError]]
Decoder = Callable[[str, QuestionSet, str, float], RequestOutcome]


def no_reservation(text: str, questions: QuestionSet) -> Result[str, ClientError]:
    """Provide an empty ticket for unguarded offline transports."""
    return Ok("")


def no_settlement(
    ticket: str, raw: str, questions: QuestionSet
) -> Result[str, ClientError]:
    """Return the response unchanged when no settlement is needed."""
    return Ok(raw)


def delay(code: int, attempt: int, jitter: float) -> float | None:
    """Calculate up to eight retry delays with capped exponential jitter."""
    transient = code in (408, 429) or 500 <= code < 600
    return min(60.0, 2 ** (attempt + 1) + jitter) if transient and attempt < 8 else None


@dataclass(frozen=True)
class BatchClient:
    """Inject SDK transport, decoding, and a replaceable wait function."""

    send: Transport
    decode: Decoder
    wait: Callable[[float], None] = sleep
    clock: Callable[[], float] = perf_counter
    max_retries: int = 8
    before: Callable[[str, QuestionSet], Result[str, ClientError]] = no_reservation
    after: Callable[[str, str, QuestionSet], Result[str, ClientError]] = no_settlement

    def evaluate(
        self, input_text: str, question_set: QuestionSet, request_id: str
    ) -> Result[RequestOutcome, ClientError]:
        """Measure successful latency separately from total retry time.

        Args:
            input_text: One unlabeled text.
            question_set: Validated questions for the same text.
            request_id: Stable identifier for the logical request.

        Returns:
            A decoded response or the final transport error.
        """
        start = self.clock()
        result = self.attempt(input_text, question_set, 0)
        total = (self.clock() - start) * 1000
        if isinstance(result, Err):
            return Err(replace(result.error, total_elapsed_ms=total))
        response = result.value
        outcome = self.decode(
            response.raw, question_set, request_id, response.latency_ms
        )
        return Ok(
            outcome.model_copy(
                update={"attempts": response.attempts, "total_elapsed_ms": total}
            )
        )

    def attempt(
        self, text: str, questions: QuestionSet, index: int
    ) -> Result[TimedResponse, ClientError]:
        """Retry only transient failures, preserving the original batch.

        The index starts at zero and the delay policy terminates recursion.
        Permanent errors return immediately without sleeping.
        """
        result = self.once(text, questions, index + 1)
        if isinstance(result, Ok):
            return result
        if index >= self.max_retries:
            return Err(replace(result.error, attempts=index + 1))
        pause = delay(result.error.code, index, random())
        if pause is None:
            return Err(replace(result.error, attempts=index + 1))
        self.wait(pause)
        return self.attempt(text, questions, index + 1)

    def once(
        self, text: str, questions: QuestionSet, attempts: int = 1
    ) -> Result[TimedResponse, ClientError]:
        """Time only the transport, excluding reservation and settlement.

        A rejected reservation prevents sending. Failed transport calls
        retain the reservation and do not trigger settlement.
        """
        ticket = self.before(text, questions)
        if isinstance(ticket, Err):
            return ticket
        start = self.clock()
        response = self.send(text, questions)
        elapsed = (self.clock() - start) * 1000
        if isinstance(response, Err):
            return response
        settled = self.after(ticket.value, response.value, questions)
        if isinstance(settled, Err):
            return settled
        return Ok(TimedResponse(settled.value, elapsed, attempts))
