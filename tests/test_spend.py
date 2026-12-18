"""Verify spending reservations without contacting any external service."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from decision_calib_lab.clients import sdk
from decision_calib_lab.clients.common import BatchClient, ClientError, RequestOutcome
from decision_calib_lab.clients.decision_api import decode
from decision_calib_lab.config import DECISION, PROJECT_ROOT
from decision_calib_lab.cost import MICRO, measured_cost, reservation
from decision_calib_lab.domain import QuestionSet, parse_questions
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.spend import balance, reserve, settle


def test_reservations_survive_restart(tmp_path: Path) -> None:
    """Enforce cumulative limits and retain unsettled reservations.

    Settlements replace their reservation once. Damaged records prevent
    further calls, including after a restart.
    """
    ledger = tmp_path / "ledger"
    assert balance(ledger) == Ok(0)
    assert not ledger.exists()
    first = reserve(ledger, 3000 * MICRO)
    assert isinstance(first, Ok)
    assert isinstance(reserve(ledger, 2001 * MICRO), Err)
    check_settlement(ledger, first.value)
    check_exhausted(ledger)


def check_settlement(ledger: Path, ticket: str) -> None:
    """Check that settlement replaces a reservation only once."""
    assert isinstance(settle(ledger, ticket, 1000 * MICRO), Ok)
    assert isinstance(settle(ledger, ticket, 1), Err)
    assert balance(ledger) == Ok(1000 * MICRO)


def check_exhausted(ledger: Path) -> None:
    """Reject excess reservations and incomplete ledger writes."""
    assert isinstance(reserve(ledger, 4000 * MICRO), Ok)
    assert isinstance(reserve(ledger, 1), Err)
    ledger.write_bytes(b"invalid database")
    assert isinstance(reserve(ledger, 1), Err)


def test_concurrent_reservations(tmp_path: Path) -> None:
    """Serialize concurrent writers under the same file lock.

    Only ten reservations fit. Every accepted reservation is durable.
    The remaining writers receive an error.
    """
    ledger = tmp_path / "ledger"

    def book(index: int) -> Result[str, str]:
        """Reserve an equal amount for each simulated writer."""
        return reserve(ledger, 500 * MICRO)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(book, range(20)))
    assert sum(isinstance(r, Ok) for r in results) == 10
    assert balance(ledger) == Ok(5000 * MICRO)


def test_guarded_retries_and_rejection(tmp_path: Path) -> None:
    """Reserve each attempt, including failed retries, before sending.

    Exhaust the ledger after the first attempt. The second attempt must
    return without invoking the transport.
    """
    qs = parse_questions(
        (PROJECT_ROOT / "data/questions/exp_a_questions.yaml").read_text()
    )
    assert isinstance(qs, Ok)
    ledger = tmp_path / "ledger"

    def send(text: str, questions: QuestionSet) -> Result[str, ClientError]:
        """Simulate one transient failure and fill the remaining budget."""
        used = balance(ledger)
        assert isinstance(used, Ok)
        assert isinstance(reserve(ledger, 5000 * MICRO - used.value), Ok)
        return Err(ClientError(429, "temporary"))

    with patch.object(sdk, "SPEND_LEDGER", ledger):
        batch = sdk.guarded(BatchClient(send, decode, lambda _: None), DECISION)
        result = batch.evaluate("test", qs.value, "id")
    check_rejected_retry(result, ledger)


def check_rejected_retry(
    result: Result[RequestOutcome, ClientError], ledger: Path
) -> None:
    """Verify the rejected retry and cumulative reservation."""
    assert isinstance(result, Err)
    assert result.error.code == -1
    assert result.error.attempts == 2
    assert balance(ledger) == Ok(5000 * MICRO)


def test_success_settles_and_unknown_usage_retains(tmp_path: Path) -> None:
    """Settle known usage and retain reservations for missing usage.

    Direct sends use the same guard as the smoke test.
    An invalid response retains its original reservation.
    """
    qs = parse_questions(
        (PROJECT_ROOT / "data/questions/exp_a_questions.yaml").read_text()
    )
    assert isinstance(qs, Ok)
    raw = (Path(__file__).parent / "fixtures/decision.json").read_text()
    responses = iter((Ok(raw), Ok("{}")))
    ledger = tmp_path / "ledger"
    with patch.object(sdk, "SPEND_LEDGER", ledger):
        batch = sdk.guarded(
            BatchClient(lambda text, questions: next(responses), decode), DECISION
        )
        assert isinstance(batch.once("test", qs.value), Ok)
        paid = check_known_usage(raw, qs.value, ledger)
        assert isinstance(batch.once("test", qs.value), Ok)
    expected = reservation(DECISION, sdk.payload(DECISION, "test", qs.value))
    assert balance(ledger) == Ok(paid + expected)


def check_known_usage(raw: str, questions: QuestionSet, ledger: Path) -> int:
    """Verify the settled usage matches the response.

    Decode the fixture to calculate the expected charge.
    Compare the result with the persisted ledger balance.
    """
    usage = decode(raw, questions, "id", 0)
    assert usage.input_tokens is not None and usage.output_tokens is not None
    paid = measured_cost(DECISION, usage.input_tokens, usage.output_tokens)
    assert balance(ledger) == Ok(paid)
    return paid


def test_cost_includes_reasoning_and_bytes() -> None:
    """Use published rates and reserve for capped output and UTF-8 input.

    Reasoning tokens increase measured generation cost.
    Multibyte input increases the conservative reservation.
    """
    assert measured_cost("gemini-3.5-flash-lite", 1000, 100) > measured_cost(
        "gemini-3.5-flash-lite", 1000, 50
    )
    assert reservation("gemini-3.5-flash-lite", "a") > reservation(DECISION, "a")
    assert reservation(DECISION, "あ" * 100_000) > reservation(DECISION, "a")
