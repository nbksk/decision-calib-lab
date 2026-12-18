"""Inspect local configuration and optionally run one approved smoke test."""

import argparse
import re
import sys
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from os import getenv
from pathlib import Path
from typing import Callable, Protocol, cast
from urllib.parse import unquote
from warnings import catch_warnings, simplefilter

from dotenv import dotenv_values
from google.auth.exceptions import DefaultCredentialsError
from google.auth.impersonated_credentials import Credentials as ImpersonatedCredentials
from pydantic import BaseModel, ConfigDict, ValidationError

from decision_calib_lab.clients.common import ClientError, RequestOutcome
from decision_calib_lab.clients.sdk import SDK
from decision_calib_lab.config import (
    DECISION,
    GENERATE,
    LOCATION,
    PROJECT,
    PROJECT_ROOT,
)
from decision_calib_lab.domain import QuestionSet, parse_questions
from decision_calib_lab.result import Err, Ok, Result

EXPECTED_PROJECT = PROJECT
SDK_VERSION = "3.11.1"
CONFIRMATION = "RUN ONE SMOKE TEST"


class CredentialInfo(BaseModel):
    """Read only nonsecret fields needed for local identity checks."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    type: str | None = None
    client_email: str | None = None
    quota_project_id: str | None = None
    service_account_impersonation_url: str | None = None


@dataclass(frozen=True)
class Check:
    """Represent one local check without exposing credential contents."""

    name: str
    ok: bool
    detail: str


def runner_account() -> str:
    """Read the expected runner identity from environment or dotenv.

    The process environment takes precedence over the local file.
    Missing identities fail the live preflight.
    """
    values = dotenv_values(PROJECT_ROOT / ".env")
    return (
        getenv("RUNNER_SERVICE_ACCOUNT") or values.get("RUNNER_SERVICE_ACCOUNT") or ""
    )


def adc_path() -> Path:
    """Locate the configured or standard local ADC file."""
    custom = getenv("GOOGLE_APPLICATION_CREDENTIALS")
    root = Path(getenv("CLOUDSDK_CONFIG") or Path.home() / ".config" / "gcloud")
    return Path(custom) if custom else root / "application_default_credentials.json"


def read_adc(path: Path) -> Result[CredentialInfo, str]:
    """Read local ADC metadata without refreshing or exposing credentials.

    Only the selected identity and quota fields are retained. Invalid files
    produce a generic diagnostic to avoid printing credential contents.
    """
    try:
        return Ok(CredentialInfo.model_validate_json(path.read_bytes()))
    except (OSError, ValidationError):
        return Err("Local ADC file missing or invalid")


def principal(info: CredentialInfo) -> str | None:
    """Extract a service account identity from local ADC metadata."""
    url = unquote(info.service_account_impersonation_url or "")
    match = re.search(r"/serviceAccounts/([^/:]+):generateAccessToken", url)
    return match.group(1) if match else info.client_email


def sdk_check() -> Check:
    """Inspect the installed SDK version and decisions attribute offline.

    Inspect the class without creating a client.
    Missing or incompatible SDK installations fail the check.
    """
    try:
        installed = version("google-genai")
        module = import_module("google.genai")
        client_type = cast(type[SDK], module.Client)
        available = hasattr(client_type, "decisions")
        return Check(
            "sdk",
            installed == SDK_VERSION and available,
            f"{installed}, decisions={available}",
        )
    except (PackageNotFoundError, ImportError, AttributeError):
        return Check("sdk", False, "SDK unavailable")


def identity_checks(
    info: CredentialInfo, expected: str, quota: Check | None = None
) -> tuple[Check, ...]:
    """Compare locally declared identity and quota project to expectations.

    The identity comes from the local credential metadata.
    The quota project must match the reviewed project ID.
    """
    identity = principal(info)
    return (
        Check("principal", identity == expected, identity or "unknown"),
        quota
        or Check(
            "quota_project",
            info.quota_project_id == EXPECTED_PROJECT,
            info.quota_project_id or "unset",
        ),
    )


def impersonated_quota_check(
    path: Path, info: CredentialInfo, expected: str
) -> Check | None:
    """Verify an environment-supplied quota for impersonated ADC.

    Require the process environment and the declared runner identity.
    The loaded credential must confirm both values without refreshing.
    """
    if info.type != "impersonated_service_account" or info.quota_project_id:
        return None
    if getenv("GOOGLE_CLOUD_QUOTA_PROJECT") != EXPECTED_PROJECT:
        return Check("quota_project", False, "Process quota project required")
    if principal(info) != expected:
        return Check("quota_project", False, "Runner identity mismatch")
    return loaded_quota_check(path, expected)


class CredentialView(Protocol):
    """Expose only credential identity and quota metadata."""

    @property
    def service_account_email(self) -> str:
        """Return the impersonated service account."""
        ...

    @property
    def quota_project_id(self) -> str | None:
        """Return the effective quota project."""
        ...


def loaded_quota_check(path: Path, expected: str) -> Check:
    """Inspect the loaded impersonated credential without refreshing it.

    Only the identity and quota comparison are returned.
    Loading errors are sanitized to keep credential data private.
    """
    try:
        with catch_warnings():
            simplefilter("ignore", DeprecationWarning)
            loader = cast(
                Callable[[str], tuple[CredentialView, str | None]],
                import_module("google.auth").load_credentials_from_file,
            )
            credentials, _ = loader(str(path))
    except (DefaultCredentialsError, OSError, ValueError):
        return Check("quota_project", False, "Credential load failed")
    if not isinstance(credentials, ImpersonatedCredentials):
        return Check("quota_project", False, "Impersonated credentials required")
    valid = credential_matches(credentials, expected)
    return Check(
        "quota_project",
        valid,
        "Effective quota and runner match"
        if valid
        else "Effective credential mismatch",
    )


def credential_matches(credentials: CredentialView, expected: str) -> bool:
    """Compare the effective credential identity and quota project."""
    return (
        credentials.service_account_email == expected
        and credentials.quota_project_id == EXPECTED_PROJECT
    )


def quota_override_check() -> Check:
    """Reject a quota project override that differs from the target project.

    The Google authentication library can use this environment override.
    An unset override leaves the ADC quota project in effect.
    """
    values = dotenv_values(PROJECT_ROOT / ".env")
    override = getenv("GOOGLE_CLOUD_QUOTA_PROJECT") or values.get(
        "GOOGLE_CLOUD_QUOTA_PROJECT"
    )
    return Check(
        "quota_override", override in (None, EXPECTED_PROJECT), override or "unset"
    )


def valid_runner(account: str, project: str) -> bool:
    """Match an explicit service identity belonging to the chosen project."""
    domain = re.escape(project)
    pattern = rf"[a-z][a-z0-9-]{{4,28}}[a-z0-9]@{domain}\.iam\.gserviceaccount\.com"
    return bool(project and re.fullmatch(pattern, account))


def local_checks(path: Path) -> tuple[Check, ...]:
    """Inspect configuration and local ADC metadata without cloud requests.

    A missing or unidentifiable principal blocks the optional smoke test.
    Local metadata cannot establish effective IAM permissions.
    """
    base = (
        sdk_check(),
        quota_override_check(),
        Check("project", bool(PROJECT), PROJECT or "GOOGLE_CLOUD_PROJECT required"),
        Check("location", LOCATION == "global", LOCATION),
        Check(
            "models",
            bool(DECISION and GENERATE and DECISION != GENERATE),
            f"{DECISION}, {GENERATE}",
        ),
        Check(
            "runner",
            valid_runner(runner_account(), PROJECT),
            runner_account(),
        ),
    )
    info = read_adc(path)
    if isinstance(info, Err):
        return (*base, Check("adc", False, info.error))
    return (
        *base,
        Check("adc", True, "Local ADC metadata found"),
        *identity_checks(
            info.value,
            runner_account(),
            impersonated_quota_check(path, info.value, runner_account()),
        ),
    )


def http_hint(code: int) -> str:
    """Explain the distinct smoke-test HTTP failure categories.

    Return a fixed hint without including the response message.
    Unknown status codes receive a generic hint.
    """
    return {
        400: "Request format or project compliance requirements",
        401: "Authentication failed",
        403: "Check IAM, quota project, service status and perimeter",
        404: "Check project, location, endpoint and model availability",
        429: "Capacity or quota exhausted",
    }.get(code, "Request failed")


def smoke_questions() -> str:
    """Return a fictional single-question batch for the smoke test."""
    return (
        "target_concept: is_advertisement\nquestions:\n"
        "  - {id: q01, type: noul, text: 'この文章は広告ですか？', inverted: false}\n"
    )


def smoke_result(result: Result[RequestOutcome, ClientError], decision: bool) -> Check:
    """Check the binary answer and usage without printing raw content.

    Decisions must report zero output tokens. Both models must report
    input and output usage and a valid binary probability.
    """
    if isinstance(result, Err):
        return Check(
            "smoke", False, f"HTTP {result.error.code}: {http_hint(result.error.code)}"
        )
    out = result.value
    if out.decode_error or out.block_reason:
        return Check("smoke", False, "Response decode failed or prompt blocked")
    return Check(
        "smoke",
        valid_smoke_answer(out) and valid_usage(out, decision),
        "Answer and usage validation",
    )


def valid_smoke_answer(out: RequestOutcome) -> bool:
    """Require one successfully parsed binary probability.

    The smoke test contains one binary question.
    A missing probability makes the response unusable.
    """
    return (
        len(out.answers) == 1
        and out.answers[0].parse_ok
        and out.answers[0].prob is not None
    )


def valid_usage(out: RequestOutcome, decision: bool) -> bool:
    """Require input usage and the expected output counter."""
    if out.input_tokens is None or out.input_tokens <= 0:
        return False
    return out.output_tokens == 0 if decision else out.output_tokens is not None


def live_check() -> tuple[Check, ...]:
    """Send one request per model after explicit confirmation.

    Invoke the transport directly to avoid automatic retries. The text and
    question are fictional and contain no user dataset.
    """
    questions = parse_questions(smoke_questions())
    if isinstance(questions, Err):
        return (Check("questions", False, "Invalid smoke question"),)
    first = probe(DECISION, questions.value)
    return (first, probe(GENERATE, questions.value)) if first.ok else (first,)


def probe(model: str, questions: QuestionSet) -> Check:
    """Run a single transport call and sanitize failures at the boundary.

    SDK initialization and transport errors may contain sensitive details.
    Return a generic diagnostic for unexpected exceptions.
    """
    try:
        return perform_probe(model, questions)
    except Exception:
        return Check(model, False, "SDK initialization or transport failed")


def perform_probe(model: str, questions: QuestionSet) -> Check:
    """Send one fictional request without retrying.

    The caller must obtain confirmation before invoking this function.
    The returned diagnostic omits raw responses and error messages.
    """
    from decision_calib_lab.clients import decision_api, generate_api
    from decision_calib_lab.clients.sdk import client

    batch = client(model)
    response = batch.once("架空の店舗で新しい紅茶を販売しています。", questions)
    if isinstance(response, Err):
        if response.error.code == -1:
            return Check(model, False, "Spending reservation or settlement rejected")
        return Check(
            model,
            False,
            f"HTTP {response.error.code}: {http_hint(response.error.code)}",
        )
    decode = decision_api.decode if model == DECISION else generate_api.decode
    result = smoke_result(
        Ok(decode(response.value.raw, questions, "smoke", response.value.latency_ms)),
        model == DECISION,
    )
    return Check(model, result.ok, result.detail)


def main() -> int:
    """Report local checks and require an explicit live confirmation.

    Local checks always run before the optional live path.
    Any failed check prevents sending a request.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    checks = local_checks(adc_path())
    print_checks(checks)
    if not all_ok(checks):
        return 1
    if not args.live:
        return 0
    if not confirmed():
        return 1
    results = live_check()
    print_checks(results)
    return int(not all_ok(results))


def all_ok(checks: tuple[Check, ...]) -> bool:
    """Require every diagnostic to pass."""
    return all(check.ok for check in checks)


def confirmed() -> bool:
    """Require explicit confirmation before sending any request.

    The full confirmation phrase must match.
    Closed input and keyboard interruption decline the request.
    """
    try:
        return (
            input(f"One request per model may incur charges. Type {CONFIRMATION}: ")
            == CONFIRMATION
        )
    except (EOFError, KeyboardInterrupt):
        return False


def print_checks(checks: tuple[Check, ...]) -> None:
    """Print only sanitized check details."""
    for check in checks:
        print(f"{check.name}: {'OK' if check.ok else 'FAIL'} {check.detail}")


if __name__ == "__main__":
    sys.exit(main())
