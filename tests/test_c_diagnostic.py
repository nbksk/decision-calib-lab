"""Test C diagnostic planning, SDK formats and one-shot persistence offline."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from google.genai import types
from google.genai.decisions import CreateDecisionResponse

from decision_calib_lab.clients import decision_api, generate_api
from decision_calib_lab.clients.common import Answer, ClientError, RequestOutcome
from decision_calib_lab.config import DECISION, GENERATE
from decision_calib_lab.cost import MICRO
from decision_calib_lab.diagnostic import (
    DiagRow,
    checked_answers,
    diagnostic_jobs,
    diagnostic_text,
    row_questions,
)
from decision_calib_lab.domain import QuestionSet
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.diag_budget import DIAG_LIMIT, reserve_diagnostic
from decision_calib_lab.runners.diag_summary import read_summaries
from decision_calib_lab.runners.run_exp_c_diag import DiagPlan, collect, prepare
from decision_calib_lab.runners.spend import balance


def test_diagnostic_schedule_and_positions() -> None:
    """Verify the reviewed schedule and common noise across positions.

    Each model sees the same questions and text. Only the marked
    target position changes within a length.
    """
    result = prepare("test-diagnostic")
    assert isinstance(result, Ok)
    plan = result.value
    jobs = diagnostic_jobs(plan.rows, (DECISION, GENERATE))
    assert len(jobs) == 112
    check_positions(plan.rows[0], plan.pool)
    check_questions(plan.rows[0], plan.questions)


def check_positions(row: DiagRow, pool: str) -> None:
    """Keep the exact same noise characters at all three positions.

    Compare the noise after removing the marked target.
    The target must be inserted exactly once.
    """
    texts = tuple(
        diagnostic_text(row, pool, 10000, pos, 300)
        for pos in ("start", "middle", "end")
    )
    from decision_calib_lab.noise import marked

    noises = tuple(text.replace(marked(row.text), "", 1) for text in texts)
    assert noises[0] == noises[1] == noises[2]


def check_questions(row: DiagRow, base: QuestionSet) -> None:
    """Replace only the brand choice criteria for each input."""
    qs = row_questions(base, row)
    assert qs.questions[2].criteria == row.choices
    assert tuple(q.id for q in qs.questions) == ("q01", "q01b", "qread")


def test_sdk_choice_formats() -> None:
    """Validate choice keys against the installed SDK response types.

    Decisions provides keyed probabilities. Generation returns a JSON
    choice key in its visible candidate text.
    """
    prepared = prepare("sdk-test")
    assert isinstance(prepared, Ok)
    row = prepared.value.rows[0]
    qs = row_questions(prepared.value.questions, row)
    raw = json.dumps(
        {
            "answers": {
                "q01": {"type": "noul", "noul": 0.8, "confidence": 0.8},
                "q01b": {"type": "noul", "noul": 0.6, "confidence": 0.6},
                "qread": {
                    "type": "choice",
                    "choice": row.correct,
                    "confidence": 0.8,
                    "probabilities": {str(i): 0.2 for i in range(5)},
                },
            },
            "usage": {"total_input_tokens": 40, "total_output_tokens": 0},
        }
    )
    decision = CreateDecisionResponse.model_validate_json(raw).model_dump_json()
    decoded = decision_api.decode(decision, qs, "test", 0)
    assert checked_answers(decoded.answers, row, True)
    check_generated(row, qs)


def check_generated(row: DiagRow, qs: QuestionSet) -> None:
    """Decode an SDK-generated structured choice response.

    Construct a local SDK response with a choice key.
    Verify the decoded answer against the diagnostic contract.
    """
    payload = json.dumps(
        {"q01": {"prob": 0.8}, "q01b": {"prob": 0.6}, "qread": {"choice": row.correct}}
    )
    sdk = types.GenerateContentResponse.model_validate(
        {
            "candidates": [{"content": {"parts": [{"text": payload}]}}],
            "usage_metadata": {"prompt_token_count": 40, "candidates_token_count": 10},
        }
    )
    decoded = generate_api.decode(sdk.model_dump_json(), qs, "test", 0)
    assert checked_answers(decoded.answers, row, False)


@dataclass(frozen=True)
class FakeClient:
    """Produce deterministic local responses for a diagnostic test."""

    model: str
    correct: str

    def evaluate(
        self, input_text: str, question_set: QuestionSet, request_id: str
    ) -> Result[RequestOutcome, ClientError]:
        """Return a synthetic successful response without network access.

        This client never opens a network connection.
        The values exercise the normal persistence path.
        """
        answers = (
            Answer(question_id="q01", parse_ok=True, prob=0.8),
            Answer(question_id="q01b", parse_ok=True, prob=0.6),
            Answer(
                question_id="qread",
                parse_ok=True,
                choice=self.correct,
                probabilities=tuple((str(i), 0.2) for i in range(5))
                if self.model == DECISION
                else None,
            ),
        )
        return Ok(
            RequestOutcome(
                request_id=request_id,
                raw="{}",
                answers=answers,
                latency_ms=1,
                input_tokens=len(input_text) // 2 + 300,
                output_tokens=0,
            )
        )


def test_persistence_and_cross_run_claims(tmp_path: Path) -> None:
    """Replay saved requests without sending and reject a second run ID.

    A single input keeps the fake sweep small. Claims remain in place
    after completion and protect against accidental new-run resends.
    """
    prepared = prepare("first")
    assert isinstance(prepared, Ok)
    plan = replace(prepared.value, rows=prepared.value.rows[:1])
    row = plan.rows[0]

    def factory(model: str) -> FakeClient:
        """Return a local client for the reviewed choice."""
        return FakeClient(model, row.correct)

    root, claims, ledger = tmp_path / "runs", tmp_path / "claims", tmp_path / "ledger"
    assert collect(root, plan, claims, ledger, factory) == Ok(14)
    check_replay(root, plan, claims, ledger, factory)


def check_replay(
    root: Path,
    plan: DiagPlan,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], FakeClient],
) -> None:
    """Verify saved replay and reject requests claimed by another run.

    A saved run must not spend again.
    Also verify the offline summary.
    """
    used = balance(ledger)
    assert isinstance(used, Ok)
    assert collect(root, plan, claims, ledger, factory) == Ok(14)
    assert balance(ledger) == used
    check_other_run(root, plan, claims, ledger, factory)
    check_summaries(root)


def check_summaries(root: Path) -> None:
    """Verify the offline summary counts all saved requests."""
    summaries = read_summaries(root, "first")
    assert isinstance(summaries, Ok)
    assert sum(g.requests for g in summaries.value) == 14


def check_other_run(
    root: Path,
    plan: DiagPlan,
    claims: Path,
    ledger: Path,
    factory: Callable[[str], FakeClient],
) -> None:
    """Reject a new run attempting to reuse claimed requests."""
    other = replace(
        plan, manifest=plan.manifest.model_copy(update={"run_id": "second"})
    )
    assert isinstance(collect(root, other, claims, ledger, factory), Err)


def test_diagnostic_limit(tmp_path: Path) -> None:
    """Reserve no more than 300 JPY across diagnostic runs."""
    ledger = tmp_path / "ledger"
    assert isinstance(reserve_diagnostic(ledger, DIAG_LIMIT), Ok)
    assert isinstance(reserve_diagnostic(ledger, 1), Err)
    assert balance(ledger) == Ok(300 * MICRO)
