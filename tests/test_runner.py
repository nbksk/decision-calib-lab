"""Exercise complete execution and replay without importing the real SDK."""

from pathlib import Path

from decision_calib_lab.clients.common import BatchClient, ClientError
from decision_calib_lab.clients.decision_api import decode
from decision_calib_lab.config import DECISION, GENERATE, PROJECT_ROOT
from decision_calib_lab.result import Err, Ok
from decision_calib_lab.runners.analysis import compute
from decision_calib_lab.runners.run import collect, density, estimate, inputs, plan
from decision_calib_lab.runners.storage import latest
from decision_calib_lab.visualize.report import publish


def test_context_sweep(tmp_path: Path) -> None:
    """Replay a paired five-stage sweep with a deterministic fake client.

    Verify the number of requests and exact text reuse. A second pass
    over the same manifest should skip every logical request.
    """
    data = inputs(PROJECT_ROOT / "data")
    p = plan(data, "exp_c", (DECISION, GENERATE), "sample", 2)
    assert isinstance(p, Ok)
    raw = (Path(__file__).parent / "fixtures/decision.json").read_text()
    fake = BatchClient(lambda t, q: Ok(raw), decode)
    assert "requests=20" in estimate(p.value)
    assert collect(tmp_path, p.value, lambda model: fake) == Ok(20)
    assert collect(tmp_path, p.value, lambda model: fake) == Ok(0)
    check_contexts(tmp_path)


def check_contexts(tmp_path: Path) -> None:
    """Check that the twenty requests use ten distinct source texts."""
    result = latest(tmp_path / "sample")
    assert isinstance(result, Ok)
    assert len({e.text for e in result.value}) == 10


def test_failed_only(tmp_path: Path) -> None:
    """Retry a failed request without replaying its successful neighbor.

    Generate fresh synthetic logs in the actual storage format, then
    replay them through both analysis stages without any SDK access.
    """
    p = plan(inputs(PROJECT_ROOT / "data"), "exp_a", (DECISION,), "replay", 2)
    assert isinstance(p, Ok)
    raw = (Path(__file__).parent / "fixtures/decision.json").read_text()
    attempts = iter((Err(ClientError(403, "denied")), Ok(raw), Ok(raw)))
    fake = BatchClient(lambda t, q: next(attempts), decode)
    first = collect(tmp_path / "raw_logs", p.value, lambda m: fake)
    assert isinstance(first, Err)
    assert collect(tmp_path / "raw_logs", p.value, lambda m: fake) == Ok(1)
    verify_replay(tmp_path)


def verify_replay(tmp_path: Path) -> None:
    """Run both offline stages against the fake client's saved logs.

    The first failed request must not be counted among the observations.
    The two successful requests contribute exactly two binary answers.
    """
    path = compute(tmp_path / "raw_logs", tmp_path / "metrics", "replay")
    assert isinstance(path, Ok)
    assert '"total": 2' in path.value.read_text()
    assert isinstance(publish(tmp_path, "replay", True), Ok)


def test_pilot_density() -> None:
    """Subtract baseline overhead and ignore the third pilot pair."""
    base = {"a": (100, 20), "b": (150, 30), "c": (120, 10)}
    pilots = {"a": (600, 1020), "b": (1150, 1030), "c": (3120, 1010)}
    assert density(base, pilots) == 0.75


def test_decode_error_stops_and_resumes(tmp_path: Path) -> None:
    """Save a malformed envelope and stop before the next request.

    The failed key remains pending on resume. Both valid requests are then
    collected without treating the malformed response as a completed batch.
    """
    prepared = plan(inputs(PROJECT_ROOT / "data"), "exp_a", (DECISION,), "bad", 2)
    assert isinstance(prepared, Ok)
    raw = (Path(__file__).parent / "fixtures/decision.json").read_text()
    responses = iter((Ok(""), Ok(raw), Ok(raw)))
    fake = BatchClient(lambda t, q: next(responses), decode)
    first = collect(tmp_path, prepared.value, lambda m: fake)
    assert isinstance(first, Err)
    verify_decode_commit(tmp_path)
    assert collect(tmp_path, prepared.value, lambda m: fake) == Ok(2)


def verify_decode_commit(root: Path) -> None:
    """Check the failed response is preserved but not considered complete.

    The empty raw response must survive serialization.
    The replay index excludes the failed request.
    """
    from decision_calib_lab.runners.storage import Commit

    path = next((root / "bad" / "responses").glob("*.jsonl"))
    commit = Commit.model_validate_json(path.read_bytes().splitlines()[0])
    assert commit.request.status == "decode_error"
    assert commit.raw == ""
    assert commit.error is not None
    assert latest(root / "bad") == Ok(())
