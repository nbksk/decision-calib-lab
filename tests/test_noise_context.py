"""Verify marked C contexts and calibrated noise without network access."""

from dataclasses import replace
from pathlib import Path

from decision_calib_lab.config import DECISION, GENERATE, PROJECT_ROOT
from decision_calib_lab.domain import RequestRecord, RunManifest
from decision_calib_lab.noise import context, is_marked, local_rate, marked, rate
from decision_calib_lab.result import Ok
from decision_calib_lab.runners.analysis import marked_baselines, matches
from decision_calib_lab.runners.run import (
    Inputs,
    Job,
    Plan,
    body,
    inputs,
    manifest,
    noise_rates,
    plan,
    question_snapshot,
)
from decision_calib_lab.runners.storage import Commit, digest


def test_marked_context_and_rates() -> None:
    """Keep the same target boundaries at zero and nonzero lengths.

    Noise density is applied only after subtracting the marked baseline.
    Long targets retain their own historical density.
    """
    text = "target text"
    assert context(text, "noise", "id", 0, 200) == marked(text)
    result = context(text, "noise", "id", 1000, 200)
    assert marked(text) in result and is_marked(result)
    assert result == context(text, "noise", "id", 1000, 200)
    check_rates()


def check_rates() -> None:
    """Keep local short-window estimates separate from long-window rates."""
    assert 0.6 < local_rate("あ" * 100) < 0.65
    assert rate(10000, "noise", (0.9,)) > rate(10000, "noise", ())
    assert rate(10000, "noise", ()) == rate(10000, "different", ())


def test_incremental_noise_density() -> None:
    """Subtract each matching baseline, including its question overhead."""
    base = {"a": (250, 40), "b": (300, 50)}
    pilot = {"a": (880, 1040), "b": (928, 1050)}
    assert noise_rates(base, pilot) == (0.63, 0.628)


def test_c_plan_and_manifest(tmp_path: Path) -> None:
    """Use the C questions and same four inputs across all targets.

    Validate both plans before checking their content.
    No model client is constructed.
    """
    data = inputs(PROJECT_ROOT / "data")
    c = plan(data, "exp_c", (DECISION, GENERATE), "shared", 4, True, True)
    a = plan(data, "exp_a", (DECISION, GENERATE), "shared", 4)
    assert isinstance(c, Ok)
    assert isinstance(a, Ok)
    check_c_plans(c.value, a.value)
    check_manifest(tmp_path, data, c.value.manifest)


def check_c_plans(c: Plan, a: Plan) -> None:
    """Verify the selected rows and experiment-specific bodies.

    Compare selected IDs and question sets.
    A retains its original body while C adds delimiters.
    """
    assert tuple(r.id for r in c.rows) == (
        "a_draft_096",
        "a_draft_031",
        "a_draft_196",
        "a_draft_157",
    )
    assert c.questions != a.questions
    assert c.manifest.question_hash == a.manifest.question_hash
    assert "c_pilot_ids" in dict(c.manifest.settings)
    check_bodies(c, a)


def check_bodies(c: Plan, a: Plan) -> None:
    """Verify the C marker and unchanged A body."""
    row = c.rows[0]
    assert body(a, Job(row, None, DECISION), ()) == row.text
    assert body(c, Job(row, 0, DECISION), ()) == marked(row.text)


def check_manifest(tmp_path: Path, data: Inputs, current: RunManifest) -> None:
    """Reject changed C questions while allowing legacy manifest reads.

    Verify the current question hash before checking legacy data.
    Changing the C definition invalidates the current manifest.
    """
    root = tmp_path / "shared"
    root.mkdir()
    (root / "manifest.json").write_text(current.model_dump_json())
    assert matches(root, data)
    assert not matches(
        root, replace(data, context_questions=data.context_questions + "\n")
    )
    check_legacy_manifest(root, data, current)


def check_legacy_manifest(root: Path, data: Inputs, current: RunManifest) -> None:
    """Read older manifests without accepting them for new writes.

    Legacy hashes omit the C question definition.
    The current manifest retains its own version and hash.
    """
    legacy = current.model_copy(
        update={
            "question_hash": digest(repr((data.basic, data.paraphrases))),
            "settings": tuple(
                s for s in current.settings if s[0] != "c_context_version"
            ),
        }
    )
    (root / "manifest.json").write_text(legacy.model_dump_json())
    assert matches(root, data)
    assert manifest(data, "shared").question_hash == digest(
        repr(question_snapshot(data))
    )


def test_only_marked_zero_is_a_baseline() -> None:
    """Exclude old unmarked C records from drift baselines.

    Build old and marked records for the same input.
    Only the marked record can establish drift.
    """
    req = RequestRecord(
        run_id="r",
        request_id="q",
        model=DECISION,
        input_id="id",
        exp="exp_c",
        target_tokens=0,
    )
    old = Commit(request=req, raw="{}", text="original")
    new = old.model_copy(update={"text": marked("original")})
    assert marked_baselines((old,)) == frozenset()
    assert marked_baselines((new,)) == frozenset({(DECISION, "id")})
