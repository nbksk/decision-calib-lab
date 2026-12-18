"""Compute request-level operational metrics and paired probability drift."""

from dataclasses import dataclass

from decision_calib_lab.domain import RequestRecord
from decision_calib_lab.metrics.stability import percentile


@dataclass(frozen=True)
class Rates:
    """Report parse failures and blocked requests with separate denominators."""

    parse_failure_rate: float | None
    block_rate: float | None


def latency_percentiles(values: tuple[float, ...]) -> tuple[float | None, float | None]:
    """Return p50 and p95 latency in the input unit."""
    return percentile(values, 0.5), percentile(values, 0.95)


def unique_requests(requests: tuple[RequestRecord, ...]) -> tuple[RequestRecord, ...]:
    """Keep the first record for each request ID to avoid duplicate billing.

    Request IDs identify API calls across all associated answers. The caller
    should provide consistent usage values for repeated IDs. First appearance
    determines the retained record and output order.
    """
    return tuple(
        request
        for index, request in enumerate(requests)
        if first_request(requests[:index], request.request_id)
    )


def first_request(previous: tuple[RequestRecord, ...], request_id: str) -> bool:
    """Check whether an ID has appeared in preceding request records."""
    return all(record.request_id != request_id for record in previous)


def request_cost(
    requests: tuple[RequestRecord, ...], input_price: float, output_price: float
) -> float | None:
    """Estimate cost once per request using prices per million tokens.

    Missing token counts make the total unknown. Repeated request IDs are
    counted once. The returned amount uses the currency of the supplied prices.
    """
    counts = tuple((r.input_tokens, r.output_tokens) for r in unique_requests(requests))
    if any(None in pair for pair in counts):
        return None
    return token_cost(counts, input_price, output_price)


def token_cost(
    counts: tuple[tuple[int | None, int | None], ...],
    input_price: float,
    output_price: float,
) -> float:
    """Compute a price from known token counts."""
    return (
        sum((i or 0) * input_price + (o or 0) * output_price for i, o in counts)
        / 1_000_000
    )


def failure_rates(parse_results: tuple[bool, ...], blocked: tuple[bool, ...]) -> Rates:
    """Compute failure rates from parse outcomes and request block flags.

    Supply parse results only for answers eligible for parsing. Supply one
    block flag per request. Empty populations have undefined rates.
    """
    parse_rate = (
        sum(not ok for ok in parse_results) / len(parse_results)
        if parse_results
        else None
    )
    block_rate = sum(blocked) / len(blocked) if blocked else None
    return Rates(parse_rate, block_rate)


def mean_absolute_drift(pairs: tuple[tuple[float, float], ...]) -> float | None:
    """Average absolute changes from baseline to a target context length.

    Each pair must refer to the same model, input, and question. The first
    probability is the baseline and the second is the target measurement.
    Empty paired data has no defined drift.
    """
    return (
        sum(abs(target - baseline) for baseline, target in pairs) / len(pairs)
        if pairs
        else None
    )
