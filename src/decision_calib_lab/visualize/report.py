"""Populate the analysis template from saved run summaries."""

from pathlib import Path

from pydantic import TypeAdapter

from decision_calib_lab.config import (
    DECISION,
    GENERATE,
    LOCATION,
    PROJECT,
)
from decision_calib_lab.metrics.summary import Spread, Summary
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.storage import valid_name
from decision_calib_lab.visualize.plots import Rows, experiment, render


def fmt(value: float | None) -> str:
    """Keep undefined values distinct from measured zeros."""
    return "—" if value is None else f"{value:.6g}"


def line(*values: str) -> str:
    """Escape Markdown table separators in identifiers.

    Replace embedded newlines so a logged identifier cannot create
    an additional Markdown table row.
    """
    return (
        "| "
        + " | ".join(v.replace("|", "\\|").replace("\n", " ") for v in values)
        + " |"
    )


def condition(r: Summary) -> str:
    """Include the baseline and target length in comparison labels."""
    return r.exp if r.target is None else f"{r.exp} / {r.target}"


def comparison(r: Summary) -> str:
    """Format operational metrics with the binary sample counts.

    Keep parse and block rates separate. Counts describe eligibility
    for the binary metrics and exclude ordinal questions entirely.
    """
    return line(
        condition(r),
        r.model,
        f"{r.valid}/{r.total}",
        fmt(r.ece),
        fmt(r.brier),
        fmt(r.p50),
        fmt(r.p95),
        fmt(r.cost),
        fmt(r.parse_failure_rate),
    )


def difference(row: Summary, rows: Rows) -> str:
    """Compare models only when both share an experiment condition.

    Skip unpaired rows and use the target minus comparison convention.
    Missing measurements have no numerical difference.
    """
    if row.model != DECISION:
        return ""
    ref = next(
        (s for s in rows if (condition(s), s.model) == (condition(row), GENERATE)),
        None,
    )
    if ref is None:
        return ""
    return delta(row, ref)


def delta(a: Summary, b: Summary) -> str:
    """Subtract matched scalar values without imputing missing results.

    Counts remain on their original rows. The comparison covers both
    statistical quality and request costs for the selected samples.
    """
    left = (a.ece, a.brier, a.p50, a.p95, a.cost, a.parse_failure_rate)
    right = (b.ece, b.brier, b.p50, b.p95, b.cost, b.parse_failure_rate)
    return line(
        condition(a),
        "差分（対象 − 比較）",
        "—",
        *(subtract(x, y) for x, y in zip(left, right, strict=True)),
    )


def subtract(x: float | None, y: float | None) -> str:
    """Report a difference only when both measurements exist."""
    return "—" if x is None or y is None else fmt(x - y)


def exclusions(r: Summary) -> str:
    """Report exclusions and their two probability-related subsets.

    All exclusions are counted once. Parse failures and blocked answers
    may also contribute to the null count.
    """
    return line(
        condition(r),
        r.model,
        str(r.excluded),
        str(r.null_count),
        str(r.outside_count),
        fmt(r.block_rate),
    )


def spread_row(r: Summary, s: Spread) -> str:
    """Present paired agreement and distribution summaries side by side.

    Preserve the number of incomplete pairs for blocked inputs.
    Do not use numeric zeros to denote unknown statistics.
    """
    stats = s.stats
    a = s.agreement
    values = (
        (fmt(stats.standard_deviation), fmt(stats.iqr), fmt(stats.range))
        if stats
        else ("—",) * 3
    )
    return line(
        s.input_id,
        r.model,
        f"{a.complete_pairs}（欠損{a.missing_pairs}）",
        *values,
        fmt(a.consistency),
    )


def bins(rows: Rows) -> tuple[str, ...]:
    """Show occupied deciles including their actual sample counts.

    The last interval includes probability one. The signed difference
    is positive when predictions exceed the empirical positive rate.
    """
    return tuple(
        line(
            r.model,
            f"[{b.lower}, {b.upper}" + ("]" if b.upper == 1 else ")"),
            str(b.count),
            fmt(b.mean_probability),
            fmt(b.positive_rate),
            fmt(b.mean_probability - b.positive_rate),
        )
        for r in experiment(rows, "exp_a")
        for b in r.bins
    )


def context_row(r: Summary) -> str:
    """Include measured token counts separately from the target budget.

    A zero budget refers to the unmodified input.
    The token column reports the mean across observed requests.
    """
    return line(
        r.model,
        str(r.target or "ノイズなし"),
        fmt(r.tokens),
        fmt(r.drift),
        fmt(r.ece),
        fmt(r.p50),
        fmt(r.p95),
    )


def table(template: str, values: tuple[str, ...]) -> str:
    """Replace only placeholder rows, retaining the template column headers."""
    start = template.index("| ")
    header = template[start:].splitlines()[:2]
    return template[:start] + "\n".join((*header, *values))


def compare(rows: Rows) -> tuple[str, ...]:
    """Append target-minus-comparison rows after measured values."""
    return tuple(map(comparison, rows)) + tuple(
        filter(None, (difference(r, rows) for r in rows))
    )


def scores(rows: Rows) -> str:
    """Report normalized scores separately from calibration statistics.

    Include sample counts and means only where a score was returned.
    Scores never participate in threshold selection.
    """
    header = "| 条件 | モデル | 採点件数 | 正規化平均 |\n| --- | --- | ---: | ---: |"
    return "\n".join(
        (
            header,
            *(
                line(condition(r), r.model, str(len(v)), fmt(sum(v) / len(v)))
                for r in rows
                if (v := r.normalized_scores)
            ),
        )
    )


def document(template: str, rows: Rows, rid: str, synthetic: bool) -> str:
    """Populate the report while preserving the human decision sections.

    Keep the conclusion, interpretations and application recommendations
    editable. Link each plot relative to the generated Markdown file.
    """
    title, conclusion, settings, models, a, b, c, end = template.split("\n## ")
    heading = title.splitlines()[0] + f"（{rid}）"
    notice = (
        "**合成データによる動作確認。実測結果ではありません。**"
        if synthetic
        else "保存済みログの再集計"
    )
    run = table(
        settings,
        (
            line("実行 ID", rid),
            line("対象", f"{PROJECT} / {LOCATION}"),
            line("モデル", ", ".join(sorted({r.model for r in rows}))),
            line("集計条件", "10区間・しきい値0.05刻み。欠損と範囲外の確率を除外。"),
        ),
    )
    extra = (
        "\n\n| 条件 | モデル | 除外合計 | null | 範囲外 | ブロック率 |\n"
        "| --- | --- | ---: | ---: | ---: | ---: |\n"
    )
    comparison_text = (
        table(models, compare(rows)) + extra + "\n".join(map(exclusions, rows))
    )
    charts = sections(a, b, c, rows, rid)
    return "\n\n## ".join(
        (
            heading + "\n\n" + notice,
            conclusion.strip(),
            run,
            comparison_text,
            *charts,
            end,
        )
    )


def sections(a: str, b: str, c: str, rows: Rows, rid: str) -> tuple[str, ...]:
    """Fill experiment tables and reference all four figures.

    Use only the summary file for measurements. Keep interpretation
    prompts from the original report template below the corresponding plot.
    """
    base = f"figures/{rid}"
    a_text = (
        table(a, bins(rows)) + f"\n\n![信頼性]({base}/reliability.png)\n\n"
        f"![適合率と再現率]({base}/thresholds.png)\n\n" + scores(rows)
    )
    b_text = (
        table(b, tuple(spread_row(r, s) for r in rows for s in r.spreads))
        + f"\n\n![言い回し]({base}/paraphrase.png)"
    )
    c_text = (
        table(c, tuple(map(context_row, experiment(rows, "exp_c"))))
        + f"\n\n![入力長]({base}/context.png)"
    )
    return tuple(
        body + "\n\n" + original.strip().splitlines()[-1]
        for body, original in zip((a_text, b_text, c_text), (a, b, c), strict=True)
    )


def report_template() -> str:
    """Build a standalone template for local summary reports.

    Supply one header for each table consumed by the renderer.
    Keep the interpretation and decision sections editable.
    """
    return """# Evaluation
## 採用判断
Review the validation set before deployment.
## Settings
| Setting | Value |
|---|---|
## Models
| Condition | Model | Valid | ECE | Brier | p50 | p95 | USD | Failure |
|---|---|---|---|---|---|---|---|---|
## Calibration
| Model | Bin | Count | Mean | Observed | Gap |
|---|---|---|---|---|---|
Check sparse bins.
## Stability
| ID | Model | Pairs | SD | IQR | Range | Consistency |
|---|---|---|---|---|---|---|
Compare matched pairs.
## Context
| Model | Target | Tokens | Drift | ECE | p50 | p95 |
|---|---|---|---|---|---|---|
Compare against the marked baseline.
## Next steps
Validate on representative examples."""


def publish(root: Path, rid: str, synthetic: bool = False) -> Result[Path, str]:
    """Create a local report from metrics without accessing inference clients.

    Keep figures grouped by run. Reject unsafe directory components
    and surface malformed summaries as explicit errors.
    """
    if not valid_name(rid):
        return Err("Invalid run ID")
    try:
        data = (root / "metrics" / rid / "summary.json").read_bytes()
        rows = TypeAdapter(tuple[Summary, ...]).validate_json(data)
        template = report_template()
        render(rows, root / "figures" / rid)
        path = root / "report.md"
        path.write_text(
            document(template, rows, rid, synthetic or rid == "demo"), encoding="utf-8"
        )
        return Ok(path)
    except (OSError, ValueError) as error:
        return Err(str(error))
