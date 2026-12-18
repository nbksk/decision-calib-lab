"""Rebuild a standalone summary from public CSV files without credentials."""

import csv
import sys
from collections.abc import Mapping
from math import sqrt
from pathlib import Path

from PIL import Image, ImageDraw

from decision_calib_lab.config import DECISION, GENERATE
from decision_calib_lab.metrics.calibration import (
    CalibrationBin,
    Sample,
    brier_score,
    calibration_bins,
    expected_calibration_error,
)
from decision_calib_lab.metrics.extended import auroc
from decision_calib_lab.visualize.plots import Draw, Panel, canvas, color, label

Row = Mapping[str, str]
Rows = tuple[Row, ...]
MODELS = (DECISION, GENERATE)
QUESTIONS = ("q01", "q01b")
TICKS = ("0", ".2", ".4", ".6", ".8", "1")
PANELS = (Panel(90, 480), Panel(705, 480))


def read(root: Path, name: str) -> Rows:
    """Load a published UTF-8 table, accepting an optional byte order mark."""
    with (root / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return tuple(csv.DictReader(stream))


def samples(rows: Rows, model: str, question: str, field: str) -> tuple[Sample, ...]:
    """Select held-out predictions and keep the original binary reference.

    Filter by model and question before selecting the requested score.
    Keep each held-out observation paired with its original label.
    """
    return tuple(
        (float(r[field]), int(r["label"]))
        for r in rows
        if r["model"] == model and r["question"] == question
    )


def score(rows: Rows, model: str, question: str, field: str) -> str:
    """Compute calibration and discrimination on out-of-fold predictions.

    Use the same decile convention as the original analysis.
    Report scores for each calibration method separately.
    """
    pairs = samples(rows, model, question, field)
    ece = expected_calibration_error(pairs)
    brier = brier_score(pairs)
    area = auroc(pairs)
    return f"|{model}|{question}|{field}|{len(pairs)}|{ece:.4f}|{brier:.4f}|{area:.4f}|"


def reliability_points(
    d: Draw, p: Panel, bins: tuple[CalibrationBin, ...], model: str
) -> None:
    """Draw lines only between adjacent bins with sufficient support.

    Scale marker area with sample count and label occupied intervals.
    Suppress the line across sparse or unobserved regions.
    """
    for a, b in zip(bins, bins[1:], strict=False):
        if a.upper == b.lower and min(a.count, b.count) >= 5:
            d.line(
                (
                    p.point(a.mean_probability, a.positive_rate),
                    p.point(b.mean_probability, b.positive_rate),
                ),
                color(model),
                2,
            )
    for item in bins:
        draw_bin(d, p, item, model)


def draw_bin(d: Draw, p: Panel, item: CalibrationBin, model: str) -> None:
    """Label an empirical positive rate with its sample size.

    Draw small samples in a lighter shade.
    Place the label above the plotted point.
    """
    x, y = p.point(item.mean_probability, item.positive_rate)
    radius = 2 * sqrt(item.count)
    shade = color(model) if item.count >= 5 else "#acb7c4"
    d.ellipse((x - radius, y - radius, x + radius, y + radius), shade)
    label(d, x - 7, y - radius - 18, str(item.count), 15, shade)


def reliability(rows: Rows, field: str) -> Image.Image:
    """Render the calibration panels for one probability field.

    Columns separate the two models. The diagonal is perfect calibration.
    Only the primary question is included.
    """
    image = canvas(f"A   Reliability / q01 / {field}")
    d = ImageDraw.Draw(image)
    for p, m, key in zip(PANELS, MODELS, ("decision", "flash"), strict=True):
        p.axes(d, m, TICKS)
        d.line((p.point(0, 0), p.point(1, 1)), "#8594ab", 2)
        reliability_points(d, p, calibration_bins(samples(rows, key, "q01", field)), m)
    label(
        d,
        80,
        578,
        "Mean vs observed rate. Gray bins (n < 5) have high variance.",
        16,
    )
    return image


def points(rows: Rows, m: str, q: str, field: str) -> tuple[tuple[float, float], ...]:
    """Map an ordered set of measurements to evenly spaced categories."""
    values = tuple(
        float(r[field]) for r in rows if r["model"] == m and r["question"] == q
    )
    return tuple((i / (len(values) - 1), v) for i, v in enumerate(values))


def chart(
    rows: Rows, field: str, ticks: tuple[str, ...], maximum: float = 1
) -> Image.Image:
    """Compare models for each question on a shared scale.

    The caller supplies rows ordered by target, threshold or position.
    Each series contains the same categories for both models.
    """
    image = canvas(field.replace("_", " ").title())
    d = ImageDraw.Draw(image)
    for panel, q in zip(PANELS, QUESTIONS, strict=True):
        p = Panel(panel.left, panel.width, maximum)
        p.axes(d, q, ticks)
        for m in MODELS:
            p.series(d, points(rows, m, q, field), m)
    return image


def box(d: Draw, p: Panel, r: Row) -> None:
    """Place the five-number summary next to its two controls.

    Use observed endpoints as whiskers without outlier trimming.
    The thick horizontal segment denotes the median.
    """
    index = int(r["id"][-2:]) - 1
    offset, shade = {
        (DECISION, "batch"): (-16, color(DECISION)),
        (GENERATE, "individual"): (0, color(GENERATE)),
        (GENERATE, "batch"): (16, "#6747ab"),
    }[r["model"], r["mode"]]
    x = p.point(index / 17, 0)[0] + offset
    lo, q1, mid, q3, hi = tuple(
        p.point(0, float(r[k]))[1] for k in ("min", "q1", "median", "q3", "max")
    )
    d.line((x, lo, x, hi), shade, 2)
    d.rectangle((x - 6, q3, x + 6, q1), "white", shade, 2)
    d.line((x - 7, mid, x + 7, mid), shade, 4)


def boxes(rows: Rows) -> Image.Image:
    """Plot aligned paraphrase distributions for each synthetic text.

    Inverted questions have already been corrected before aggregation.
    The three modes are kept separate at each input.
    """
    image = canvas("B   Paraphrase stability / aligned probabilities")
    d = ImageDraw.Draw(image)
    label(d, 620, 70, "Flash-Lite batch", 20, "#6747ab")
    p = Panel(110, 1070)
    p.axes(
        d,
        "Decision batch / Flash-Lite individual / Flash-Lite batch",
        tuple(str(i + 1) for i in range(18)),
    )
    for row in rows:
        box(d, p, row)
    return image


def filter_long(rows: Rows) -> Rows:
    """Keep only the largest token target."""
    return tuple(r for r in rows if r["target"] == "100000")


def long_positions(rows: Rows) -> Rows:
    """Select the longest context in reading order.

    Filter the length before grouping by position.
    Omit the pooled entries to avoid double counting.
    """
    longest = filter_long(rows)
    return tuple(
        r for g in ("start", "middle", "end") for r in longest if r["group"] == g
    )


def graphs(root: Path, cv: Rows) -> tuple[tuple[str, Image.Image], ...]:
    """Render the public measurements in a portable layout.

    The panels use Pillow's bundled font and require no system fonts.
    Split the threshold errors and calibration methods for legibility.
    """
    c = read(root, "C")
    pooled = tuple(
        sorted((r for r in c if r["group"] == "all"), key=lambda r: int(r["target"]))
    )
    positions = long_positions(c)
    cuts = tuple(
        sorted(read(root, "A_thresholds"), key=lambda r: float(r["threshold"]))
    )
    lengths = ("0", "1K", "10K", "50K", "100K")
    return (
        ("A_raw", reliability(cv, "prob")),
        ("A_isotonic", reliability(cv, "isotonic")),
        ("A_fp", chart(cuts, "false_positive", TICKS, 125)),
        ("A_fn", chart(cuts, "false_negative", TICKS, 125)),
        ("B", boxes(read(root, "B_box"))),
        ("C_auc", chart(pooled, "auroc", lengths)),
        ("C_positive", chart(pooled, "mean_positive", lengths)),
        ("C_position", chart(positions, "mean_positive", ("start", "middle", "end"))),
    )


def scores(rows: Rows) -> str:
    """Combine pooled verification results without refitting on test labels.

    Use the published folds for each probability transformation.
    Report the same metrics for both models and both question variants.
    """
    return "\n".join(
        score(rows, m, q, k)
        for m in ("decision", "flash")
        for q in QUESTIONS
        for k in ("prob", "platt", "isotonic")
    )


def select_fields(row: Row, fields: tuple[str, ...]) -> tuple[str, ...]:
    """Project a table row onto the requested columns."""
    return tuple(row[k] for k in fields)


def summary(root: Path, name: str, key: str, fields: tuple[str, ...]) -> str:
    """Display only the pooled rows from a published metric table.

    The selection key differs between the input and placement tables.
    Use explicit columns to preserve the meaning of each measurement.
    """
    pooled = tuple(r for r in read(root, name) if r[key] == "all")
    body = tuple(select_fields(r, fields) for r in pooled)
    table = (fields, ("---",) * len(fields), *body)
    return "\n".join("|" + "|".join(row) + "|" for row in table)


def publish(root: Path, out: Path) -> None:
    """Write an independent Markdown report and image set.

    Read only published metrics. The original manuscript remains unchanged.
    Use relative links so the output can be moved as one directory.
    """
    cv = read(root, "A_cv")
    figures = graphs(root, cv)
    out.mkdir(parents=True, exist_ok=True)
    for name, image in figures:
        image.save(out / f"{name}.png")
    links = "\n\n".join(f"![{name}]({name}.png)" for name, _ in figures)
    header = (
        "# Offline results\n\n## A\n\n|Model|Question|Method|N|ECE|Brier|AUROC|\n"
        "|---|---|---|---|---|---|---|"
    )
    b = summary(root, "B", "id", ("model", "mode", "valid_pairs", "consistency"))
    c = summary(
        root, "C", "group", ("model", "target", "question", "mean_positive", "auroc")
    )
    (out / "report.md").write_text(
        f"{header}\n{scores(cv)}\n\n## B\n\n{b}\n\n## C\n\n{c}\n\n{links}\n",
        encoding="utf-8",
    )


def main() -> int:
    """Regenerate summaries from the fixed public release.

    Leave the checked-in report and raw data untouched.
    Return a failing status for missing or invalid CSV inputs.
    """
    try:
        publish(Path("results/metrics/extended-20261218"), Path("results/rebuilt"))
        return 0
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
