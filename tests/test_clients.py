"""Exercise client behavior using only fixture transports."""

from pathlib import Path
from unittest.mock import Mock

import httpx2
from google.genai._interactions_errors import RateLimitError

from decision_calib_lab.clients import decision_api, generate_api
from decision_calib_lab.clients.common import BatchClient, ClientError, delay
from decision_calib_lab.clients.sdk import invoke, rate_limit_error
from decision_calib_lab.config import QUESTIONS_DIR
from decision_calib_lab.domain import QuestionSet, parse_questions
from decision_calib_lab.result import Err, Ok

FIX = Path(__file__).parent / "fixtures"


def test_decisions_rate_limit() -> None:
    """Map the SDK's rate-limit exception without leaking response details.

    Construct a local HTTP response and simulate one rejected transport.
    An error without a status must never authorize a second attempt.
    """
    request = httpx2.Request("POST", "https://example.invalid")
    response = httpx2.Response(429, request=request)
    failure = RateLimitError("private detail", response=response, body=None)
    transport = Mock(side_effect=failure)
    assert invoke(transport) == Err(ClientError(429, "Rate limit"))
    transport.assert_called_once_with()
    assert rate_limit_error(Exception("429")).code == 0


def questions() -> QuestionSet:
    """Read the real question definitions without loading credentials."""
    result = parse_questions((QUESTIONS_DIR / "exp_a_questions.yaml").read_text())
    assert isinstance(result, Ok)
    return result.value


def test_decisions() -> None:
    """Use a fake transport for one complete decision batch.

    Check fractional scores alongside probabilities. Verify that
    the raw payload survives decoding without reserialization.
    """
    raw = (FIX / "decision.json").read_text()
    client = BatchClient(lambda text, qs: Ok(raw), decision_api.decode)
    result = client.evaluate("sample", questions(), "r")
    assert isinstance(result, Ok)
    assert result.value.raw == raw
    assert result.value.answers[1].score == 2.5
    assert result.value.answers[0].prob == 0.8


def test_generate() -> None:
    """Verify visible text, null parts and thought token accounting.

    Both answers survive null text and thought fields.
    Generated and reasoning tokens contribute to billing.
    """
    out = generate_api.decode((FIX / "generate.json").read_text(), questions(), "r", 10)
    assert out.output_tokens == 24
    assert out.input_tokens == 25
    assert out.answers[0].prob == 0.8
    assert out.answers[1].score == 3


def test_partial_generation_failure() -> None:
    """Keep a valid score when a neighboring probability is invalid.

    Individual parse failures leave the rest of the batch usable.
    The response envelope itself remains valid.
    """
    raw = (FIX / "generate.json").read_text().replace("0.8", "1.5")
    out = generate_api.decode(raw, questions(), "r", 10)
    assert out.decode_error is None
    assert out.answers[0].prob is None
    assert out.answers[1].score == 3


def test_partial_decision_failure() -> None:
    """Keep valid decisions when a sibling probability is invalid.

    A malformed answer is isolated to its question.
    The envelope remains usable.
    """
    raw = (FIX / "decision.json").read_text().replace('"noul":0.8', '"noul":1.5')
    out = decision_api.decode(raw, questions(), "r", 10)
    assert out.decode_error is None
    assert out.answers[0].prob is None
    assert out.answers[1].score == 2.5


def test_block() -> None:
    """Preserve blocked prompts without creating predictions.

    Blocked batches have no usable answers. Preserve the reason
    and keep missing probabilities distinct from genuine zeros.
    """
    out = decision_api.decode(
        '{"prompt_feedback":{"block_reason":"SAFETY"},"usage":null}',
        questions(),
        "r",
        1,
    )
    assert out.block_reason == "SAFETY"
    assert out.answers[0].prob is None


def test_retry() -> None:
    """Simulate a transient failure with a no-op wait function.

    Permanent failures and exhausted retry budgets must stop immediately.
    The initial delay includes jitter.
    """
    attempts = iter((Err(ClientError(429, "busy")), Ok("{}")))
    client = BatchClient(
        lambda text, qs: next(attempts), decision_api.decode, lambda s: None
    )
    assert isinstance(client.evaluate("sample", questions(), "r"), Ok)
    assert delay(403, 0, 0) is None
    assert delay(500, 8, 0) is None
    assert delay(408, 0, 0.5) == 2.5
