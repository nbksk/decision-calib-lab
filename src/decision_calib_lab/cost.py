"""Calculate conservative and measured costs in integer microyen."""

from decimal import ROUND_CEILING, Decimal
from typing import Final

from decision_calib_lab.config import MAX_OUTPUT_TOKENS, USD_JPY, prices

MICRO: Final = 1_000_000
INPUT_OVERHEAD: Final = 4096


def measured_cost(model: str, input_tokens: int, output_tokens: int) -> int:
    """Convert published per-million-token prices into whole microyen.

    Output includes reasoning tokens. Round upward at microyen precision.
    Negative usage is invalid and cannot release a reservation.
    """
    input_rate, output_rate = map(lambda rate: Decimal(str(rate)), prices(model))
    amount = (input_tokens * input_rate + output_tokens * output_rate) * USD_JPY
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def reservation(model: str, payload: str) -> int:
    """Reserve for UTF-8 input bytes, protocol overhead and capped output.

    The byte count is a conservative token proxy for the text payload.
    Each attempt reserves independently before transport.
    """
    output = 0 if model == "gemini-decision-2" else MAX_OUTPUT_TOKENS
    return measured_cost(model, len(payload.encode("utf-8")) + INPUT_OVERHEAD, output)
