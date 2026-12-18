"""Verify environment diagnostics with synthetic credentials and responses."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from decision_calib_lab.clients import decision_api, generate_api, sdk
from decision_calib_lab.clients.common import ClientError
from decision_calib_lab.config import project_id
from decision_calib_lab.domain import QuestionSet, parse_questions
from decision_calib_lab.result import Err, Ok
from scripts import check_env


@pytest.fixture(autouse=True)
def fake_project() -> Iterator[None]:
    """Keep synthetic quota checks independent of the local project."""
    with patch.object(check_env, "EXPECTED_PROJECT", "test-project"):
        yield


def test_required_project() -> None:
    """Reject missing configuration and unedited examples."""
    assert isinstance(project_id(None), Err)
    assert isinstance(project_id(""), Err)
    assert isinstance(project_id("YOUR_PROJECT_ID"), Err)
    assert project_id("test-project") == Ok("test-project")


def test_local_adc_identity(tmp_path: Path) -> None:
    """Check impersonated identity and quota without refreshing credentials.

    The fixture contains only synthetic identity metadata.
    No authentication library is asked to refresh it.
    """
    path = tmp_path / "adc.json"
    account = "test-runner@example.invalid"
    path.write_text(
        '{"type":"impersonated_service_account","quota_project_id":"'
        + check_env.EXPECTED_PROJECT
        + '","service_account_impersonation_url":"https://iamcredentials.googleapis.com/'
        + f'v1/projects/-/serviceAccounts/{account}:generateAccessToken"}}'
    )
    info = check_env.read_adc(path)
    assert isinstance(info, Ok)
    assert all(item.ok for item in check_env.identity_checks(info.value, account))


def test_invalid_adc_is_sanitized(tmp_path: Path) -> None:
    """Hide invalid credential contents in diagnostics."""
    path = tmp_path / "adc.json"
    path.write_text("secret-token")
    result = check_env.read_adc(path)
    assert result == Err("Local ADC file missing or invalid")


def test_quota_override() -> None:
    """Reject a quota override for another project.

    The reviewed project remains acceptable.
    The environment value is isolated for each check.
    """
    with patch.dict("os.environ", {"GOOGLE_CLOUD_QUOTA_PROJECT": "wrong-project"}):
        with patch.object(check_env, "dotenv_values", return_value={}):
            assert not check_env.quota_override_check().ok
    with patch.dict(
        "os.environ", {"GOOGLE_CLOUD_QUOTA_PROJECT": check_env.EXPECTED_PROJECT}
    ):
        assert check_env.quota_override_check().ok


def smoke_set() -> QuestionSet:
    """Parse the fictional single-question batch."""
    result = parse_questions(check_env.smoke_questions())
    assert isinstance(result, Ok)
    return result.value


def test_decision_smoke_response() -> None:
    """Verify probability and zero output usage for Decisions.

    A nonzero output count fails the Decisions check.
    The response is a synthetic local fixture.
    """
    raw = (
        '{"answers":{"q01":{"noul":0.8}},'
        '"usage":{"total_input_tokens":10,"total_output_tokens":0}}'
    )
    out = decision_api.decode(raw, smoke_set(), "smoke", 0)
    assert check_env.smoke_result(Ok(out), True).ok
    assert not check_env.smoke_result(
        Ok(out.model_copy(update={"output_tokens": 1})), True
    ).ok


def test_generation_smoke_response() -> None:
    """Verify generated probability and usage from a fake response.

    Missing input usage must invalidate the smoke result.
    The test never constructs a live client.
    """
    raw = (
        '{"candidates":[{"content":{"parts":[{"text":"{\\"q01\\":{\\"prob\\":0.7}}"}]}}],'
        '"usage_metadata":{"prompt_token_count":12,"candidates_token_count":5}}'
    )
    out = generate_api.decode(raw, smoke_set(), "smoke", 0)
    assert check_env.smoke_result(Ok(out), False).ok
    assert not check_env.smoke_result(
        Ok(out.model_copy(update={"input_tokens": None})), False
    ).ok


def test_smoke_failure_diagnostics() -> None:
    """Classify HTTP errors without exposing transport messages."""
    result = check_env.smoke_result(Err(ClientError(403, "secret-token")), True)
    assert not result.ok
    assert "secret-token" not in result.detail
    assert "403" in result.detail


def test_probe_sanitizes_exception() -> None:
    """Keep unexpected SDK errors out of the diagnostic output.

    The simulated exception contains a sensitive marker.
    Only the generic failure diagnostic is returned.
    """
    with patch.object(
        check_env, "perform_probe", side_effect=RuntimeError("secret-token")
    ):
        result = check_env.probe("fake", smoke_set())
    assert not result.ok
    assert "secret-token" not in result.detail


def test_confirmation_required() -> None:
    """Never call the live path when confirmation is declined.

    Local checks are simulated for this test.
    The live function must remain uncalled.
    """
    with (
        patch("sys.argv", ["check_env.py", "--live"]),
        patch.object(
            check_env,
            "local_checks",
            return_value=(check_env.Check("local", True, "ok"),),
        ),
        patch("builtins.input", return_value="no"),
        patch.object(check_env, "live_check") as live,
    ):
        assert check_env.main() == 1
        live.assert_not_called()


def test_impersonated_quota_requires_process_environment(tmp_path: Path) -> None:
    """Require a process quota for impersonated ADC without a quota field.

    A dotenv value alone cannot establish the effective SDK quota.
    A different project is rejected before credentials are loaded.
    """
    account = "test-runner@example.invalid"
    info = check_env.CredentialInfo(
        type="impersonated_service_account",
        service_account_impersonation_url=f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{account}:generateAccessToken",
    )
    with patch.dict("os.environ", {"GOOGLE_CLOUD_QUOTA_PROJECT": ""}):
        missing = check_env.impersonated_quota_check(tmp_path / "adc", info, account)
    assert missing is not None and not missing.ok
    with patch.dict("os.environ", {"GOOGLE_CLOUD_QUOTA_PROJECT": "wrong-project"}):
        wrong = check_env.impersonated_quota_check(tmp_path / "adc", info, account)
    assert wrong is not None and not wrong.ok


def test_impersonated_quota_verifies_loaded_identity(tmp_path: Path) -> None:
    """Check the loaded effective quota only for the expected runner.

    A mismatched declared identity cannot use the environment fallback.
    The credential loader is replaced with an offline test double.
    """
    account = "test-runner@example.invalid"
    info = check_env.CredentialInfo(
        type="impersonated_service_account",
        service_account_impersonation_url=f"https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/{account}:generateAccessToken",
    )
    accepted = check_env.Check("quota_project", True, "matched")
    with patch.dict(
        "os.environ", {"GOOGLE_CLOUD_QUOTA_PROJECT": check_env.EXPECTED_PROJECT}
    ):
        with patch.object(check_env, "loaded_quota_check", return_value=accepted):
            assert (
                check_env.impersonated_quota_check(tmp_path / "adc", info, account)
                == accepted
            )
            rejected = check_env.impersonated_quota_check(
                tmp_path / "adc", info, "other"
            )
    assert rejected is not None and not rejected.ok


def test_missing_project_blocks_sdk() -> None:
    """Fail without creating an SDK client or using implicit credentials.

    The stub records any attempted import before an HTTP call is possible.
    No project or authentication configuration is required for this test.
    """
    with patch.object(sdk, "PROJECT_RESULT", Err("missing")):
        with patch.object(sdk, "import_module") as loader:
            result = sdk.client("gemini-decision-2").once("sample", smoke_set())
            loader.assert_not_called()
    assert result == Err(ClientError(-1, "missing"))
