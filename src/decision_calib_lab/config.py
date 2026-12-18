"""Define immutable locations and experiment settings for a local checkout."""

import re
from os import getenv
from pathlib import Path
from typing import Final

from dotenv import dotenv_values

from decision_calib_lab.result import Err, Ok, Result

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
DATASETS_DIR: Final = PROJECT_ROOT / "data" / "datasets"
QUESTIONS_DIR: Final = PROJECT_ROOT / "data" / "questions"
RESULTS_DIR: Final = PROJECT_ROOT / "results"
RAW_LOGS_DIR: Final = RESULTS_DIR / "raw_logs"
METRICS_DIR: Final = RESULTS_DIR / "metrics"
FIGURES_DIR: Final = RESULTS_DIR / "figures"

PARAPHRASE_COUNT: Final = 50
CONTEXT_TOKEN_TARGETS: Final = (1_000, 10_000, 50_000, 100_000)

_ENV_FILE: Final = dotenv_values(PROJECT_ROOT / ".env")


def setting(name: str, default: str) -> str:
    """Prefer the process environment over the local dotenv file."""
    return getenv(name) or _ENV_FILE.get(name) or default


def project_id(value: str | None) -> Result[str, str]:
    """Validate the required project ID before constructing live clients."""
    if not value or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", value):
        return Err("Set GOOGLE_CLOUD_PROJECT to a valid project ID")
    return Ok(value)


PROJECT_RESULT: Final = project_id(setting("GOOGLE_CLOUD_PROJECT", ""))
PROJECT: Final = PROJECT_RESULT.value if isinstance(PROJECT_RESULT, Ok) else ""
LOCATION: Final = setting("GOOGLE_CLOUD_LOCATION", "global")
DECISION: Final = setting("DECISION_MODEL", "gemini-decision-2")
GENERATE: Final = setting("COMPARISON_MODEL", "gemini-3.5-flash-lite")
USER_QUOTA_HEADER: Final = False


def prices(model: str) -> tuple[float, float]:
    """Return input and output USD per million tokens for a configured model.

    Prices cover global Standard PayGo requests.
    An unrecognized model has no available price entry.
    """
    rates = {
        "gemini-decision-2": (0.10, 0.0),
        "gemini-3.5-flash-lite": (0.30, 2.50),
    }
    return rates[model]


MAX_SPEND_JPY: Final = 5000
USD_JPY: Final = 163
USD_JPY_CHECKED: Final = "2026-12-18"
USD_JPY_SOURCE: Final = (
    "https://www.boj.or.jp/statistics/market/forex/fxdaily/fxlist/fx261217.pdf"
)
PRICE_CHECKED: Final = "2026-12-18"
PRICE_SOURCE: Final = "https://cloud.google.com/model-garden/pricing"
MAX_OUTPUT_TOKENS: Final = 8192
SPEND_LEDGER: Final = (
    Path(setting("SPEND_LEDGER_PATH", str(RESULTS_DIR / "spend-reservations.sqlite3")))
    .expanduser()
    .resolve()
)
