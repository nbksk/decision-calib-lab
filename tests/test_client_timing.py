"""Check retry timing and SDK fixture fidelity without network access."""

from pathlib import Path

from google.genai import types
from google.genai.decisions import CreateDecisionResponse

from decision_calib_lab.clients import decision_api, generate_api
from decision_calib_lab.clients.common import BatchClient, ClientError
from decision_calib_lab.config import QUESTIONS_DIR
from decision_calib_lab.domain import (
    AnswerRecord,
    QuestionSet,
    RequestRecord,
    parse_questions,
)
from decision_calib_lab.result import Err, Ok
from decision_calib_lab.runners.run import persist
from decision_calib_lab.runners.storage import Commit, latest

FIX = Path(__file__).parent / "fixtures"


def questions() -> QuestionSet:
    """Read the question fixture for offline client tests."""
    result = parse_questions((QUESTIONS_DIR / "exp_a_questions.yaml").read_text())
    assert isinstance(result, Ok)
    return result.value


def test_sdk_fixtures() -> None:
    """Validate both fixtures with the pinned SDK response types.

    The decision and generation responses use their respective SDK models.
    No client is constructed.
    """
    decision = CreateDecisionResponse.model_validate_json(
        (FIX / "decision.json").read_text()
    )
    generation = types.GenerateContentResponse.model_validate_json(
        (FIX / "generate.json").read_text()
    )
    assert decision.answers is not None
    assert generation.candidates is not None


def test_successful_retry_timing() -> None:
    """Exclude failed attempts and backoff from successful latency.

    The synthetic clock includes a three-second first attempt and wait.
    The successful attempt takes 250 milliseconds.
    """
    times = iter((0.0, 1.0, 3.0, 4.0, 4.25, 5.0))
    responses = iter(
        (Err(ClientError(429, "busy")), Ok((FIX / "decision.json").read_text()))
    )
    client = BatchClient(
        lambda t, q: next(responses),
        decision_api.decode,
        lambda s: None,
        lambda: next(times),
    )
    result = client.evaluate("sample", questions(), "r")
    assert isinstance(result, Ok)
    assert (result.value.latency_ms, result.value.attempts) == (250, 2)
    assert result.value.total_elapsed_ms == 5000


def test_failed_retry_timing() -> None:
    """Retain attempts and elapsed time when retries end in failure.

    A transient error precedes a permanent error.
    The total includes the simulated backoff.
    """
    times = iter((0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    responses = iter((Err(ClientError(503, "busy")), Err(ClientError(403, "denied"))))
    client = BatchClient(
        lambda t, q: next(responses),
        decision_api.decode,
        lambda s: None,
        lambda: next(times),
    )
    result = client.evaluate("sample", questions(), "r")
    assert isinstance(result, Err)
    assert (result.error.code, result.error.attempts) == (403, 2)
    assert result.error.total_elapsed_ms == 5000


def test_generation_decode_error() -> None:
    """Preserve invalid generation envelopes independently of answer errors.

    An invalid candidates field prevents envelope decoding.
    The original response remains available.
    """
    raw = '{"candidates":42}'
    out = generate_api.decode(raw, questions(), "r", 25)
    assert out.decode_error is not None
    assert out.raw == raw
    assert out.answers == ()


def test_missing_response_fields() -> None:
    """Reject empty and unrecognized envelopes for both clients.

    Preserve the exact raw response even when it is an empty string.
    A null JSON document is also invalid.
    """
    for raw in ("", "{}", '{"unexpected":1}', "null"):
        for decoder in (decision_api.decode, generate_api.decode):
            out = decoder(raw, questions(), "r", 1)
            assert out.decode_error is not None
            assert out.raw == raw


def test_retry_metadata_is_persisted(tmp_path: Path) -> None:
    """Persist successful retry timings on requests and answers.

    The successful attempt lasts 250 milliseconds. Total time includes
    the failed attempt and the simulated wait.
    """
    times = iter((0.0, 1.0, 3.0, 4.0, 4.25, 5.0))
    responses = iter(
        (Err(ClientError(429, "busy")), Ok((FIX / "decision.json").read_text()))
    )
    client = BatchClient(
        lambda t, q: next(responses),
        decision_api.decode,
        lambda s: None,
        lambda: next(times),
    )
    result = client.evaluate("sample", questions(), "r")
    req = RequestRecord(
        run_id="run", request_id="r", exp="exp_a", input_id="a", model="fake"
    )
    saved = persist(tmp_path, req, "sample", result)
    assert isinstance(saved, Ok)
    verify_saved_timing(tmp_path)


def verify_saved_timing(root: Path) -> None:
    """Verify retry metadata in the persisted request and answer rows.

    Both records share the successful attempt latency.
    Their total includes the failed attempt and wait.
    """
    event = Commit.model_validate_json(
        (root / "responses/exp_a_fake.jsonl").read_text()
    )
    row = AnswerRecord.model_validate_json(
        (root / "exp_a_fake.jsonl").read_bytes().splitlines()[0]
    )
    assert (event.request.latency_ms, event.request.attempts) == (250, 2)
    assert event.request.total_elapsed_ms == 5000
    assert (row.latency_ms, row.attempts, row.total_elapsed_ms) == (250, 2, 5000)


def test_failed_retry_metadata_is_persisted(tmp_path: Path) -> None:
    """Persist failed request timing without creating answer rows.

    A permanent error ends the second attempt.
    The failed request remains eligible for resume.
    """
    times = iter((0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    responses = iter((Err(ClientError(503, "busy")), Err(ClientError(403, "denied"))))
    client = BatchClient(
        lambda t, q: next(responses),
        decision_api.decode,
        lambda s: None,
        lambda: next(times),
    )
    req = RequestRecord(
        run_id="run", request_id="r", exp="exp_a", input_id="a", model="fake"
    )
    saved = persist(
        tmp_path, req, "sample", client.evaluate("sample", questions(), "r")
    )
    assert isinstance(saved, Ok)
    assert (saved.value.request.attempts, saved.value.request.total_elapsed_ms) == (
        2,
        5000,
    )
    assert saved.value.request.latency_ms is None
    assert latest(tmp_path) == Ok(())


def test_guard_time_excluded_from_latency() -> None:
    """Exclude ledger hooks from successful transport latency.

    Seven seconds precede the send and settlement ends at ten seconds.
    Only the 250 millisecond transport is reported as latency.
    """
    times = iter((0.0, 7.0, 7.25, 10.0))
    raw = (FIX / "decision.json").read_text()

    def before(text: str, qs: QuestionSet) -> Ok[str]:
        """Simulate a reservation outside the transport interval."""
        return Ok("ticket")

    def after(ticket: str, response: str, qs: QuestionSet) -> Ok[str]:
        """Simulate settlement after the transport interval."""
        return Ok(response)

    client = BatchClient(
        lambda text, qs: Ok(raw),
        decision_api.decode,
        clock=lambda: next(times),
        before=before,
        after=after,
    )
    result = client.evaluate("sample", questions(), "r")
    assert isinstance(result, Ok)
    assert result.value.latency_ms == 250
    assert result.value.total_elapsed_ms == 10000
