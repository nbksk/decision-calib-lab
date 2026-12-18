"""Construct optional SDK transports only after an explicit live request."""

from dataclasses import replace
from importlib import import_module
from json import dumps
from typing import Callable, Protocol, TypedDict, cast

from decision_calib_lab.clients import decision_api, generate_api
from decision_calib_lab.clients.common import BatchClient, ClientError
from decision_calib_lab.config import (
    DECISION,
    GENERATE,
    LOCATION,
    MAX_OUTPUT_TOKENS,
    PROJECT_RESULT,
    SPEND_LEDGER,
    USER_QUOTA_HEADER,
)
from decision_calib_lab.cost import measured_cost, reservation
from decision_calib_lab.domain import QuestionSet
from decision_calib_lab.questions import (
    DecisionQuestion,
    Schema,
    decision_questions,
    generation_prompt,
    response_schema,
)
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.spend import reserve, settle


class Response(Protocol):
    """Expose only lossless SDK serialization."""

    def model_dump_json(self) -> str:
        """Serialize without routing through a dictionary."""
        ...


class Decisions(Protocol):
    """Describe the preview endpoint."""

    def create(
        self, *, model: str, input: str, questions: dict[str, DecisionQuestion]
    ) -> Response:
        """Submit one decision batch."""
        ...


class HttpOptions(TypedDict):
    """Disable SDK retries so each attempt is separately reserved."""

    headers: dict[str, str]
    retry_options: dict[str, int]


class Models(Protocol):
    """Describe the comparison endpoint."""

    def generate_content(
        self,
        *,
        model: str,
        contents: list[str],
        config: dict[str, str | int | dict[str, str] | Schema],
    ) -> Response:
        """Generate one structured candidate."""
        ...


class SDK(Protocol):
    """Expose the two SDK endpoints."""

    decisions: Decisions
    models: Models


class Factory(Protocol):
    """Construct an enterprise client."""

    def __call__(
        self,
        *,
        enterprise: bool,
        project: str,
        location: str,
        http_options: HttpOptions,
    ) -> SDK:
        """Apply project and optional quota headers."""
        ...


def rate_limit_error(failure: Exception) -> ClientError:
    """Keep only an explicit HTTP 429 eligible for rate-limit recovery."""
    code = 429 if getattr(failure, "status_code", None) == 429 else 0
    return ClientError(code, "Rate limit")


def invoke(call: Callable[[], Response]) -> Result[str, ClientError]:
    """Convert transport failures at the SDK boundary.

    Import optional exception classes only on the live path. Timeouts
    share HTTP 408 retry handling. Preserve API codes for diagnostics.
    """
    api_error = cast(type[Exception], import_module("google.genai.errors").APIError)
    timeout = cast(type[Exception], import_module("httpx2").TimeoutException)
    rate_limit = cast(
        type[Exception],
        import_module("google.genai._interactions_errors").RateLimitError,
    )
    try:
        return Ok(call().model_dump_json())
    except rate_limit as failure:
        return Err(rate_limit_error(failure))
    except (timeout, TimeoutError) as failure:
        return Err(ClientError(408, str(failure)))
    except api_error as failure:
        return Err(ClientError(int(getattr(failure, "code", 0) or 0), str(failure)))


def client(model: str, user_header: bool = USER_QUOTA_HEADER) -> BatchClient:
    """Create a client for a preselected model.

    The dry-run path never calls this function. A quota header is
    optional for user credentials and never changes the local ADC.
    """
    if isinstance(PROJECT_RESULT, Err):
        return unavailable(model, PROJECT_RESULT.error)
    project = PROJECT_RESULT.value
    factory = cast(Factory, import_module("google.genai").Client)
    headers = {"X-Goog-User-Project": project} if user_header else {}
    sdk = factory(
        enterprise=True,
        project=project,
        location=LOCATION,
        http_options={"headers": headers, "retry_options": {"attempts": 1}},
    )
    return guarded(adapter(sdk, model), model)


def unavailable(model: str, reason: str) -> BatchClient:
    """Reject requests before the SDK can infer a different project.

    Keep the same transport interface for callers of the client factory.
    This client never reserves funds or attempts a network connection.
    """
    failure = Err(ClientError(-1, reason))
    decode = decision_api.decode if model == DECISION else generate_api.decode
    return BatchClient(lambda _text, _questions: failure, decode, max_retries=0)


def adapter(sdk: SDK, model: str) -> BatchClient:
    """Bind a typed SDK instance to the appropriate request and decoder.

    The generation request keeps source text separate from instructions.
    A single schema covers the entire batch.
    """

    def decide(text: str, qs: QuestionSet) -> Result[str, ClientError]:
        """Send all questions in one decision request.

        Use the original text and convert each validated question
        to an instruction keyed by its stable ID.
        """
        return invoke(
            lambda: sdk.decisions.create(
                model=DECISION, input=text, questions=decision_questions(qs)
            )
        )

    def generate(text: str, qs: QuestionSet) -> Result[str, ClientError]:
        """Request a single structured response with minimal thinking.

        Keep data separate from the question instructions.
        Include all question IDs in the required response schema.
        """
        return invoke(
            lambda: sdk.models.generate_content(
                model=GENERATE,
                contents=[generation_prompt(qs), text],
                config={
                    "response_mime_type": "application/json",
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                    "response_json_schema": response_schema(qs),
                    "thinking_config": {"thinking_level": "minimal"},
                },
            )
        )

    if model == DECISION:
        return BatchClient(decide, decision_api.decode)
    return BatchClient(generate, generate_api.decode)


def payload(model: str, text: str, questions: QuestionSet) -> str:
    """Include the text and question configuration in the cost estimate.

    Serialize the same question instructions sent to the model.
    The resulting payload supplies the input byte estimate.
    """
    instructions = (
        dumps(decision_questions(questions), ensure_ascii=False)
        if model == DECISION
        else generation_prompt(questions)
        + dumps(response_schema(questions), ensure_ascii=False)
    )
    return text + instructions


def reserve_call(
    model: str, text: str, questions: QuestionSet
) -> Result[str, ClientError]:
    """Reserve one attempt for a supported model before transport.

    Require the configured model pair to have known prices.
    Return a nonretryable error when the ledger rejects the request.
    """
    if (DECISION, GENERATE) != ("gemini-decision-2", "gemini-3.5-flash-lite"):
        return Err(ClientError(-1, "Unpriced model configuration"))
    if model not in (DECISION, GENERATE):
        return Err(ClientError(-1, "Unpriced model"))
    amount = reservation(model, payload(model, text, questions))
    ticket = reserve(SPEND_LEDGER, amount)
    return Err(ClientError(-1, ticket.error)) if isinstance(ticket, Err) else ticket


def settle_call(
    model: str, ticket: str, raw: str, questions: QuestionSet
) -> Result[str, ClientError]:
    """Settle complete usage, retaining the reservation for unknown usage.

    Decode outside the measured transport interval. Invalid or missing
    usage never reduces the reserved amount.
    """
    decoder = decision_api.decode if model == DECISION else generate_api.decode
    usage = decoder(raw, questions, "usage", 0)
    if usage.decode_error:
        return Ok(raw)
    return settle_usage(model, ticket, raw, usage.input_tokens, usage.output_tokens)


def settle_usage(
    model: str,
    ticket: str,
    raw: str,
    inputs: int | None,
    outputs: int | None,
) -> Result[str, ClientError]:
    """Keep the full reservation when token usage cannot be trusted.

    Settle complete nonnegative usage against the original ticket.
    A ledger error prevents subsequent requests from proceeding.
    """
    if inputs is None or outputs is None:
        return Ok(raw)
    if min(inputs, outputs) < 0:
        return Ok(raw)
    paid = measured_cost(model, inputs, outputs)
    result = settle(SPEND_LEDGER, ticket, paid)
    return Err(ClientError(-1, result.error)) if isinstance(result, Err) else Ok(raw)


def guarded(batch: BatchClient, model: str) -> BatchClient:
    """Attach durable cost hooks to every transport attempt.

    Retries each receive a new reservation. Hooks run outside the
    successful transport latency measurement.
    """

    def before(text: str, questions: QuestionSet) -> Result[str, ClientError]:
        """Reserve the request outside the transport timer."""
        return reserve_call(model, text, questions)

    def after(
        ticket: str, raw: str, questions: QuestionSet
    ) -> Result[str, ClientError]:
        """Settle usage outside the transport timer."""
        return settle_call(model, ticket, raw, questions)

    return replace(batch, before=before, after=after)
