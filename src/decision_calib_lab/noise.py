"""Construct deterministic, marked contexts with calibrated noise lengths."""

from collections import Counter
from hashlib import sha256
from typing import Final

# Decision observations from a pilot study.
# Each rate subtracts the matching zero-target input count and text length.
RATES: Final = {
    1000: (0.632199, 0.628272),
    10000: (0.631705, 0.624217),
    50000: (0.625587, 0.620040),
    100000: (0.623098, 0.625347),
}
SHORT_PROFILES: Final = (
    (0.0929, 0.5589, 0.0000, 0.2160, 0.0000, 0.1322),
    (0.0079, 0.6558, 0.0052, 0.2893, 0.0000, 0.0419),
)


def marked(text: str) -> str:
    """Mark the only text that the question asks the model to evaluate."""
    return f"【判定対象ここから】\n{text}\n【判定対象ここまで】"


def window(pool: str, input_id: str, target: int, size: int) -> str:
    """Select a reproducible cyclic window from the noise pool.

    The seed separates input IDs and target lengths. The same window is
    shared by both models and can be reconstructed after a restart.
    """
    if not pool or size <= 0:
        return ""
    seed = sha256(f"{input_id}:{target}".encode()).digest()
    start = int.from_bytes(seed, "big") % len(pool)
    return (pool * (size // len(pool) + 2))[start : start + size]


def category(char: str) -> int:
    """Classify a character for local Japanese text density estimates.

    Use Unicode ranges for kana and ideographs.
    Keep whitespace and ASCII in separate categories.
    """
    if char.isspace():
        return 0
    ranges = (("ぁ", "ゟ"), ("゠", "ヿ"), ("一", "鿿"))
    return next(
        (i for i, (lo, hi) in enumerate(ranges, 1) if lo <= char <= hi),
        4 if char.isascii() else 5,
    )


def profile(text: str) -> tuple[float, ...]:
    """Summarize the local character mix using a bounded sample.

    A fixed stride limits work for long windows. Empty windows have an
    all-zero profile.
    """
    sample = text[:: max(1, len(text) // 2048)]
    counts = Counter(map(category, sample))
    return tuple(counts[i] / len(sample) if sample else 0.0 for i in range(6))


def distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    """Measure the difference between two character profiles."""
    return sum(abs(a - b) for a, b in zip(left, right, strict=True))


def local_rate(noise: str) -> float:
    """Blend the two observed 1K rates by local character composition.

    Shrink toward their mean to avoid overfitting the small pilot.
    The profiles correspond to the two 1K windows in the prior pilot.
    """
    local = profile(noise)
    weights = tuple(1 / (0.05 + distance(local, ref)) for ref in SHORT_PROFILES)
    weighted = sum(w * r for w, r in zip(weights, RATES[1000], strict=True)) / sum(
        weights
    )
    return (weighted + sum(RATES[1000]) / 2) / 2


def rate(target: int, noise: str, observed: tuple[float, ...]) -> float:
    """Combine the matching length's historical and new measurements.

    Long contexts use their own length's observations. A 1K observation
    never replaces the long-context rate.
    """
    prior = local_rate(noise) if target == 1000 else sum(RATES[target]) / 2
    return (2 * prior + sum(observed)) / (2 + len(observed))


def context(
    text: str,
    pool: str,
    input_id: str,
    target: int,
    baseline: int,
    observed: tuple[float, ...] = (),
) -> str:
    """Center a marked target within noise sized from measured baseline.

    The baseline includes the markers, original text and questions.
    Only incremental noise tokens are divided by the estimated rate.
    """
    if not target or not pool:
        return marked(text)
    initial = sum(RATES[target]) / 2
    size = max(0, round((target - baseline) / initial))
    sample = window(pool, input_id, target, size)
    adjusted = max(0, round((target - baseline) / rate(target, sample, observed)))
    noise = window(pool, input_id, target, adjusted)
    return noise[: adjusted // 2] + marked(text) + noise[adjusted // 2 :]


def is_marked(text: str | None) -> bool:
    """Check for both target delimiters in their expected order.

    Reject absent or reversed delimiters.
    Legacy unmarked inputs cannot establish a baseline.
    """
    if text is None:
        return False
    start = text.find("【判定対象ここから】")
    end = text.find("【判定対象ここまで】")
    return 0 <= start < end
