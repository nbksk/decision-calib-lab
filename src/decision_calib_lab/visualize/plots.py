"""Draw PNG panels from precomputed metric summaries using local fonts."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from decision_calib_lab.config import CONTEXT_TOKEN_TARGETS, DECISION, GENERATE
from decision_calib_lab.metrics.stability import percentile
from decision_calib_lab.metrics.summary import Summary

Rows = tuple[Summary, ...]
Draw = ImageDraw.ImageDraw
INK = "#19304a"
GRID = "#d8e2ea"


def color(model: str) -> str:
    """Use the same model colors across all panels."""
    return "#00786d" if model == DECISION else "#b04817"


def label(
    draw: Draw, x: float, y: float, text: str, size: int = 18, fill: str = INK
) -> None:
    """Place a label with a scalable bundled font."""
    draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=fill)


@dataclass(frozen=True)
class Panel:
    """Map normalized horizontal positions and measured vertical values."""

    left: int
    width: int
    maximum: float = 1.0

    def point(self, x: float, y: float) -> tuple[float, float]:
        """Convert a data point into canvas coordinates."""
        return self.left + x * self.width, 530 - 350 * y / self.maximum

    def axes(self, d: Draw, title: str, ticks: tuple[str, ...]) -> None:
        """Label evenly spaced positions and five vertical intervals.

        Context stages are categorical to keep the short stages legible.
        Other panels use linear scales on both axes.
        """
        label(d, self.left, 118, title, 22)
        for i in range(6):
            y = 530 - 70 * i
            d.line((self.left, y, self.left + self.width, y), GRID, 2)
            label(d, self.left - 64, y - 10, f"{self.maximum * i / 5:.3g}", 15)
        for j, name in enumerate(ticks):
            label(d, self.left + self.width * j / (len(ticks) - 1) - 10, 544, name, 15)

    def series(
        self, d: Draw, points: tuple[tuple[float, float | None], ...], model: str
    ) -> None:
        """Plot only observed values, breaking lines at undefined ratios.

        Retain isolated points and avoid connecting across missing metrics.
        Use a marker for each measured value.
        """
        for (x, y), (u, v) in zip(points, points[1:], strict=False):
            if y is not None and v is not None:
                d.line((self.point(x, y), self.point(u, v)), color(model), 4)
        for x, y in points:
            marker(d, self, x, y, model)


def marker(d: Draw, p: Panel, x: float, y: float | None, model: str) -> None:
    """Render valid observations without filling in undefined values."""
    if y is not None:
        u, v = p.point(x, y)
        d.ellipse((u - 5, v - 5, u + 5, v + 5), color(model))


def canvas(title: str, width: int = 1280) -> Image.Image:
    """Prepare the shared title and legend.

    Keep the model order stable even for partial experiment runs.
    The plotting area begins below the second header line.
    """
    image = Image.new("RGB", (width, 610), "white")
    d = ImageDraw.Draw(image)
    label(d, 42, 20, title, 31)
    label(d, 42, 70, DECISION, 20, color(DECISION))
    label(d, 310, 70, GENERATE, 20, color(GENERATE))
    return image


def calibration(rows: Rows) -> Image.Image:
    """Overlay occupied probability bins with the ideal diagonal.

    Mean predicted probability is the horizontal coordinate.
    Empirical positive frequency is the vertical coordinate.
    """
    image = canvas("A    Reliability")
    d = ImageDraw.Draw(image)
    panel = Panel(90, 1110)
    panel.axes(
        d,
        "Observed positive rate  /  Mean predicted probability",
        tuple(str(i / 10) for i in range(11)),
    )
    d.line((panel.point(0, 0), panel.point(1, 1)), "#98a8bb", 2)
    for r in rows:
        panel.series(
            d, tuple((b.mean_probability, b.positive_rate) for b in r.bins), r.model
        )
    return image


def curves(rows: Rows) -> Image.Image:
    """Display precision and recall separately at every tested threshold.

    Gaps denote undefined metrics rather than zero values.
    Each model uses identical thresholds and axis bounds.
    """
    image = canvas("A    Threshold sweep")
    d = ImageDraw.Draw(image)
    for panel, metric in ((Panel(90, 490), "Precision"), (Panel(715, 490), "Recall")):
        panel.axes(d, metric + "  /  Threshold", ("0", ".2", ".4", ".6", ".8", "1"))
        for r in rows:
            panel.series(
                d,
                tuple(
                    (t.threshold, t.precision if metric == "Precision" else t.recall)
                    for t in r.thresholds
                ),
                r.model,
            )
    return image


def box(d: Draw, p: Panel, x: float, values: tuple[float, ...], model: str) -> None:
    """Draw a min-to-max whisker and the interquartile box.

    Quartile interpolation matches the stability calculations.
    A horizontal stripe denotes the sample median.
    """
    if not values:
        return
    cx, low = p.point(x, min(values))
    _, high = p.point(x, max(values))
    q1, median, q3 = tuple(
        p.point(x, percentile(values, v) or 0)[1] for v in (0.25, 0.5, 0.75)
    )
    d.line((cx, low, cx, high), color(model), 3)
    d.rectangle((cx - 15, q3, cx + 15, q1), fill=color(model))
    d.line((cx - 16, median, cx + 16, median), INK, 3)


def input_names(rows: Rows) -> list[str]:
    """Align input identifiers independently of model and response order."""
    return sorted({s.input_id for r in rows for s in r.spreads})


def paraphrase(rows: Rows) -> Image.Image:
    """Align paired box plots by input ID and label every input.

    Grow the canvas when the experiment includes more gray-zone texts.
    Keep a common probability scale after polarity normalization.
    """
    names = input_names(rows)
    width = max(1100, 130 * len(names))
    image = canvas("B    Paraphrase stability", width + 180)
    d = ImageDraw.Draw(image)
    p = Panel(90, width)
    p.axes(d, "Normalized probability  /  Input", ("", ""))
    for r in rows:
        for s in r.spreads:
            x = (names.index(s.input_id) + 0.5) / len(names)
            label(d, p.left + width * x - 24, 546, s.input_id)
            box(
                d,
                p,
                x + (-21 if r.model == DECISION else 21) / width,
                s.values,
                r.model,
            )
    return image


def context(rows: Rows) -> Image.Image:
    """Compare request latency and drift across ordered token budgets.

    The x coordinates are discrete stages rather than a linear token scale.
    Both models share the maximum observed latency.
    """
    image = canvas("C    Context length")
    d = ImageDraw.Draw(image)
    maximum = max((r.p95 or 0 for r in rows), default=0)
    latency = Panel(90, 490, max(1, maximum * 1.1))
    change = Panel(
        715, 490, max(0.01, max((r.drift or 0 for r in rows), default=0) * 1.1)
    )
    context_lines(d, latency, change, rows)
    return image


def context_lines(d: Draw, latency: Panel, change: Panel, rows: Rows) -> None:
    """Keep a fixed position for each planned token target.

    Plot request p95 on the left and mean absolute change on the right.
    Missing measurements leave their stage empty.
    """
    ticks = ("Base", "1K", "10K", "50K", "100K")
    latency.axes(d, "p95 latency (ms)", ticks)
    change.axes(d, "Mean absolute probability drift", ticks)
    for model in (DECISION, GENERATE):
        subset = for_model(rows, model)
        latency.series(d, stages({r.target: r.p95 for r in subset}), model)
        change.series(d, stages({r.target: r.drift for r in subset}), model)


def stages(
    values: dict[int | None, float | None],
) -> tuple[tuple[float, float | None], ...]:
    """Place each context measurement at its planned stage."""
    return tuple(
        (i / 4, values.get(t)) for i, t in enumerate((0, *CONTEXT_TOKEN_TARGETS))
    )


def for_model(rows: Rows, model: str) -> Rows:
    """Select the named model for a plot series."""
    return tuple(r for r in rows if r.model == model)


def experiment(rows: Rows, exp: str) -> Rows:
    """Restrict chart data to the corresponding experiment."""
    return tuple(r for r in rows if r.exp == exp)


def render(rows: Rows, folder: Path) -> None:
    """Write four run-scoped figures from an immutable summary.

    Experiments share a canvas style but draw only their own observations.
    All pixel output is isolated in this adapter.
    """
    folder.mkdir(parents=True, exist_ok=True)
    a = experiment(rows, "exp_a")
    calibration(a).save(folder / "reliability.png")
    curves(a).save(folder / "thresholds.png")
    paraphrase(experiment(rows, "exp_b")).save(folder / "paraphrase.png")
    context(experiment(rows, "exp_c")).save(folder / "context.png")
