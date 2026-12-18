"""Check request replay with synthetic commits."""

from pathlib import Path

from decision_calib_lab.domain import RequestRecord
from decision_calib_lab.result import Ok
from decision_calib_lab.runners.storage import Commit, latest, save, valid_name


def test_resume(tmp_path: Path) -> None:
    """Verify that the last complete success wins across interrupted writes.

    Failed requests do not mask successes. A partial trailing record must
    not prevent future appends to the same JSONL file.
    """
    req = RequestRecord(
        run_id="run", request_id="1", input_id="a", model="fake", exp="exp_a"
    )
    first = Commit(request=req, raw="{}")
    last = Commit(request=req.model_copy(update={"request_id": "2"}), raw="{}")
    save(tmp_path, first, ())
    with (tmp_path / "responses/exp_a_fake.jsonl").open("ab") as stream:
        stream.write(b'{"request":')
    save(tmp_path, last, ())
    save(
        tmp_path,
        Commit(request=req.model_copy(update={"status": "failed"}), raw="{}"),
        (),
    )
    assert latest(tmp_path) == Ok((last,))
    assert not valid_name("../another")
