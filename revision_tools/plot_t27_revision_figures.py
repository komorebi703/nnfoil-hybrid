#!/usr/bin/env python3
"""Build the three missing T27 revision figures from frozen local evidence.

The renderer intentionally uses ReportLab rather than Matplotlib so the
figures can be generated in the bundled offline workspace runtime.  PDF is
the primary vector artifact; pypdfium2 renders the 300 dpi PNG used for
visual QA.  No CFD, training, model inference, interpolation, or parameter
selection is performed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Iterable, Sequence

import pypdfium2 as pdfium
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


PT = 72.0
WIDTH = 7.15 * PT
HEIGHT_COMPACT = 3.55 * PT
HEIGHT_STOPPING = 4.35 * PT
REPORTLAB_FONT_DIR = Path(reportlab.__file__).resolve().parent / "fonts"
FONT_REGULAR = "Vera"
FONT_BOLD = "Vera-Bold"
pdfmetrics.registerFont(TTFont(FONT_REGULAR, REPORTLAB_FONT_DIR / "Vera.ttf"))
pdfmetrics.registerFont(TTFont(FONT_BOLD, REPORTLAB_FONT_DIR / "VeraBd.ttf"))

COLORS = {
    "ink": "#222831",
    "muted": "#5B6573",
    "grid": "#D9DEE7",
    "blue": "#1769AA",
    "blue_light": "#8DB9D8",
    "orange": "#D97706",
    "orange_light": "#F4B76B",
    "teal": "#2A7F62",
    "paper": "#FFFFFF",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def hex_color(c: canvas.Canvas, value: str, *, stroke: bool = False):
    value = value.lstrip("#")
    rgb = tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))
    if stroke:
        c.setStrokeColorRGB(*rgb)
    else:
        c.setFillColorRGB(*rgb)


def text(
    c: canvas.Canvas,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7.5,
    color: str = "ink",
    anchor: str = "left",
    font: str = FONT_REGULAR,
):
    size = max(size, 7.5)
    hex_color(c, COLORS[color])
    c.setFont(font, size)
    if anchor == "center":
        c.drawCentredString(x, y, value)
    elif anchor == "right":
        c.drawRightString(x, y, value)
    else:
        c.drawString(x, y, value)


def line(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "ink",
    width: float = 1.0,
    dash: Sequence[float] | None = None,
):
    hex_color(c, COLORS[color], stroke=True)
    c.setLineWidth(width)
    c.setDash(dash or [])
    c.line(x0, y0, x1, y1)
    c.setDash([])


def marker(
    c: canvas.Canvas,
    x: float,
    y: float,
    *,
    color: str,
    shape: str = "circle",
    radius: float = 2.6,
    open_fill: bool = False,
    width: float = 1.1,
):
    hex_color(c, COLORS[color], stroke=True)
    if open_fill:
        hex_color(c, COLORS["paper"])
    else:
        hex_color(c, COLORS[color])
    c.setLineWidth(width)
    if shape == "square":
        c.rect(x - radius, y - radius, 2 * radius, 2 * radius, stroke=1, fill=1)
    elif shape == "triangle":
        p = c.beginPath()
        p.moveTo(x, y + radius * 1.25)
        p.lineTo(x - radius * 1.1, y - radius)
        p.lineTo(x + radius * 1.1, y - radius)
        p.close()
        c.drawPath(p, stroke=1, fill=1)
    else:
        c.circle(x, y, radius, stroke=1, fill=1)


def panel_title(c: canvas.Canvas, x: float, y: float, label: str):
    text(c, x, y, label, size=9.0, font=FONT_BOLD)


def log_map(value: float, low: float, high: float, p0: float, p1: float) -> float:
    return p0 + (math.log10(value) - math.log10(low)) / (
        math.log10(high) - math.log10(low)
    ) * (p1 - p0)


def linear_map(value: float, low: float, high: float, p0: float, p1: float) -> float:
    return p0 + (value - low) / (high - low) * (p1 - p0)


def draw_log_y_axis(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    low: float,
    high: float,
    ticks: Iterable[float],
    label: str,
):
    line(c, x0, y0, x0, y1, color="ink", width=0.75)
    line(c, x0, y0, x1, y0, color="ink", width=0.75)
    for tick in ticks:
        if not (low <= tick <= high):
            continue
        y = log_map(tick, low, high, y0, y1)
        line(c, x0, y, x1, y, color="grid", width=0.55)
        text(c, x0 - 4, y - 2.5, f"{tick:.0e}", size=7.2, anchor="right")
    c.saveState()
    c.translate(x0 - 38, (y0 + y1) / 2)
    c.rotate(90)
    text(c, 0, 0, label, size=8.5, anchor="center")
    c.restoreState()


def draw_linear_y_axis(
    c: canvas.Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    low: float,
    high: float,
    ticks: Iterable[float],
    label: str,
):
    line(c, x0, y0, x0, y1, color="ink", width=0.75)
    line(c, x0, y0, x1, y0, color="ink", width=0.75)
    for tick in ticks:
        y = linear_map(tick, low, high, y0, y1)
        line(c, x0, y, x1, y, color="grid", width=0.55)
        text(c, x0 - 4, y - 2.5, f"{tick:.0f}", size=7.2, anchor="right")
    c.saveState()
    c.translate(x0 - 36, (y0 + y1) / 2)
    c.rotate(90)
    text(c, 0, 0, label, size=8.5, anchor="center")
    c.restoreState()


def finish_pdf(c: canvas.Canvas, pdf_path: Path) -> Path:
    c.showPage()
    c.save()
    png_path = pdf_path.with_suffix(".png")
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[0]
    bitmap = page.render(scale=300 / 72)
    bitmap.to_pil().save(png_path, dpi=(300, 300))
    page.close()
    doc.close()
    return png_path


def paired_control_figure(
    t07_paths: Sequence[Path], t08_path: Path, output_dir: Path
) -> list[Path]:
    matched_pairs = []
    for seed, path in zip((42, 123, 2024), t07_paths):
        for row in load_json(path)["results"]:
            k10000 = next(x for x in row["nn_init"] if x["K"] == 10000)
            matched_pairs.append(
                {
                    "seed": seed,
                    "case": row["case_id"],
                    "before": row["nn_only_rmse"],
                    "after": k10000["rmse_total"],
                }
            )

    su2 = load_json(t08_path)["cases"]
    su2_pairs = []
    for case_id, row in su2.items():
        su2_pairs.append(
            {
                "case": case_id,
                "before": row["K0"]["area_weighted_cell_rmse"],
                "after": row["best_area_weighted_cell_rmse"][
                    "area_weighted_cell_rmse"
                ],
                "K": row["best_area_weighted_cell_rmse"]["K"],
            }
        )

    pdf_path = output_dir / "fig12_matched_solver_controls_t27.pdf"
    c = canvas.Canvas(
        str(pdf_path), pagesize=(WIDTH, HEIGHT_COMPACT), initialFontName=FONT_REGULAR
    )
    c.setTitle("Matched-solver controls")
    hex_color(c, COLORS["paper"])
    c.rect(0, 0, WIDTH, HEIGHT_COMPACT, stroke=0, fill=1)
    text(
        c,
        WIDTH / 2,
        HEIGHT_COMPACT - 18,
        "Matched-solver controls on the four Wassing cases",
        size=11,
        anchor="center",
        font=FONT_BOLD,
    )
    text(
        c,
        WIDTH / 2,
        HEIGHT_COMPACT - 31,
        "Paired observations; lower RMSE is better",
        size=7.5,
        color="muted",
        anchor="center",
    )

    panels = [
        (30, WIDTH / 2 - 10, "(a) In-house relabel, retrain, and refine", matched_pairs),
        (WIDTH / 2 + 10, WIDTH - 16, "(b) SU2 restart from the neural field", su2_pairs),
    ]
    for idx, (left, right, title_value, rows) in enumerate(panels):
        panel_title(c, left, HEIGHT_COMPACT - 50, title_value)
        x0, x1 = left + 42, right - 12
        y0, y1 = 42, HEIGHT_COMPACT - 72
        draw_log_y_axis(
            c,
            x0,
            y0,
            x1,
            y1,
            low=7e-5,
            high=7e-3,
            ticks=(1e-4, 1e-3),
            label="RMSE",
        )
        xa = x0 + 0.22 * (x1 - x0)
        xb = x0 + 0.78 * (x1 - x0)
        for j, row in enumerate(rows):
            ya = log_map(row["before"], 7e-5, 7e-3, y0, y1)
            yb = log_map(row["after"], 7e-5, 7e-3, y0, y1)
            line(c, xa, ya, xb, yb, color="muted", width=0.55)
            marker(c, xa, ya, color="blue", shape="circle", radius=2.2)
            marker(
                c,
                xb,
                yb,
                color="orange",
                shape="square",
                radius=2.1,
                open_fill=True,
            )
            if idx == 1:
                label = row["case"].replace("wassing_", "").upper()
                text(c, xb + 5, yb - 2.3, label, size=7.0, color="muted")
        text(c, xa, y0 - 13, "NN-only / K=0", size=7.3, anchor="center")
        text(
            c,
            xb,
            y0 - 13,
            "same-solver refined",
            size=7.3,
            anchor="center",
        )
        if idx == 0:
            reduction = 100 * (
                1
                - statistics.mean(r["after"] for r in rows)
                / statistics.mean(r["before"] for r in rows)
            )
            note = f"12/12 improve; pooled reduction {reduction:.2f}%"
        else:
            reduction = 100 * (
                1
                - statistics.mean(r["after"] for r in rows)
                / statistics.mean(r["before"] for r in rows)
            )
            note = f"4/4 improve; pooled reduction {reduction:.2f}%"
        text(c, (x0 + x1) / 2, y1 + 4, note, size=7.3, color="muted", anchor="center")

    png_path = finish_pdf(c, pdf_path)
    return [pdf_path, png_path]


def training_size_figure(nn_summary_path: Path, pareto_path: Path, output_dir: Path):
    nn = load_json(nn_summary_path)
    pareto = load_json(pareto_path)
    Ns = [25, 50, 100]
    seeds = [42, 123, 2024]

    nn_by = {(int(x["N"]), int(x["seed"])): x for x in nn["runs"]}
    inbox = {}
    ood = {}
    for N in Ns:
        w = pareto["Wassing"]["by_training_size"][str(N)]
        o = pareto["OOD"]["posthoc_best_by_training_size"][str(N)]
        before_seed = [nn_by[(N, s)]["val_wassing"] for s in seeds]
        after_seed = [
            nn_by[(N, s)]["val_wassing"]
            * (1 - w["seed_reduction_percent"][str(s)] / 100)
            for s in seeds
        ]
        inbox[N] = {
            "before_seed": before_seed,
            "after_seed": after_seed,
            "before_mean": statistics.mean(before_seed),
            "after_mean": statistics.mean(after_seed),
            "before_sd": statistics.stdev(before_seed),
            "after_sd": statistics.stdev(after_seed),
            "reduction_seed": [w["seed_reduction_percent"][str(s)] for s in seeds],
        }
        ood[N] = {
            "reduction_seed": [o["seed_reduction_percent"][str(s)] for s in seeds]
        }

    pdf_path = output_dir / "fig13_training_size_ablation_t27.pdf"
    c = canvas.Canvas(
        str(pdf_path), pagesize=(WIDTH, HEIGHT_COMPACT), initialFontName=FONT_REGULAR
    )
    c.setTitle("Training-size ablation")
    hex_color(c, COLORS["paper"])
    c.rect(0, 0, WIDTH, HEIGHT_COMPACT, stroke=0, fill=1)
    text(
        c,
        WIDTH / 2,
        HEIGHT_COMPACT - 18,
        "Matched-solver training-size ablation",
        size=11,
        anchor="center",
        font=FONT_BOLD,
    )
    text(
        c,
        WIDTH / 2,
        HEIGHT_COMPACT - 31,
        "Nested training sets; means and sample SD across seeds 42, 123, and 2024",
        size=7.5,
        color="muted",
        anchor="center",
    )

    # Panel A: error level.
    left, right = 30, WIDTH / 2 - 10
    panel_title(c, left, HEIGHT_COMPACT - 50, "(a) Wassing error before and after refinement")
    x0, x1, y0, y1 = left + 44, right - 12, 42, HEIGHT_COMPACT - 74
    draw_log_y_axis(
        c,
        x0,
        y0,
        x1,
        y1,
        low=2e-4,
        high=5e-3,
        ticks=(5e-4, 1e-3, 2e-3),
        label="Mean RMSE",
    )
    xpos = [linear_map(i, 0, 2, x0 + 14, x1 - 14) for i in range(3)]
    for key, color, shape, dash in [
        ("before", "blue", "circle", None),
        ("after", "orange", "square", (4, 2)),
    ]:
        pts = []
        for x, N in zip(xpos, Ns):
            mean = in_box_value = in_box_sd = None
            if key == "before":
                mean = inbox[N]["before_mean"]
                in_box_sd = inbox[N]["before_sd"]
            else:
                mean = inbox[N]["after_mean"]
                in_box_sd = inbox[N]["after_sd"]
            y = log_map(mean, 2e-4, 5e-3, y0, y1)
            yl = log_map(max(mean - in_box_sd, 2e-4), 2e-4, 5e-3, y0, y1)
            yh = log_map(mean + in_box_sd, 2e-4, 5e-3, y0, y1)
            line(c, x, yl, x, yh, color=color, width=0.9)
            line(c, x - 3, yl, x + 3, yl, color=color, width=0.9)
            line(c, x - 3, yh, x + 3, yh, color=color, width=0.9)
            marker(c, x, y, color=color, shape=shape, open_fill=key == "after")
            pts.append((x, y))
        for a, b in zip(pts, pts[1:]):
            line(c, *a, *b, color=color, width=1.45, dash=dash)
    for x, N in zip(xpos, Ns):
        text(c, x, y0 - 13, f"N={N}", size=7.3, anchor="center")
    line(c, x0 + 6, y1 + 8, x0 + 20, y1 + 8, color="blue", width=1.45)
    marker(c, x0 + 13, y1 + 8, color="blue", shape="circle", radius=2.1)
    text(c, x0 + 24, y1 + 5.5, "NN-only", size=7.2)
    line(c, x0 + 85, y1 + 8, x0 + 99, y1 + 8, color="orange", width=1.45, dash=(4, 2))
    marker(c, x0 + 92, y1 + 8, color="orange", shape="square", radius=2.0, open_fill=True)
    text(c, x0 + 104, y1 + 5.5, "K=10,000", size=7.2)

    # Panel B: percentage reduction and individual seeds.
    left, right = WIDTH / 2 + 10, WIDTH - 16
    panel_title(c, left, HEIGHT_COMPACT - 50, "(b) Refinement reduction by training size")
    x0, x1, y0, y1 = left + 42, right - 12, 42, HEIGHT_COMPACT - 74
    draw_linear_y_axis(
        c,
        x0,
        y0,
        x1,
        y1,
        low=50,
        high=90,
        ticks=(50, 60, 70, 80, 90),
        label="Reduction (%)",
    )
    xpos = [linear_map(i, 0, 2, x0 + 14, x1 - 14) for i in range(3)]
    for values, color, shape, dash, label_value in [
        (inbox, "blue", "circle", None, "Wassing, K=10,000"),
        (ood, "orange", "square", (4, 2), "OOD, post-hoc best"),
    ]:
        pts = []
        for x, N in zip(xpos, Ns):
            seed_vals = values[N]["reduction_seed"]
            mean = statistics.mean(seed_vals)
            sd = statistics.stdev(seed_vals)
            y = linear_map(mean, 50, 90, y0, y1)
            yl = linear_map(mean - sd, 50, 90, y0, y1)
            yh = linear_map(mean + sd, 50, 90, y0, y1)
            line(c, x, yl, x, yh, color=color, width=0.9)
            for j, value in enumerate(seed_vals):
                jitter = (-3.2, 0, 3.2)[j]
                marker(
                    c,
                    x + jitter,
                    linear_map(value, 50, 90, y0, y1),
                    color=color,
                    shape=shape,
                    radius=1.55,
                    open_fill=True,
                    width=0.8,
                )
            marker(c, x, y, color=color, shape=shape, radius=2.55, open_fill=color == "orange")
            pts.append((x, y))
        for a, b in zip(pts, pts[1:]):
            line(c, *a, *b, color=color, width=1.45, dash=dash)
        ly = y1 + (8 if color == "blue" else -3)
        line(c, x0 + 8, ly, x0 + 22, ly, color=color, width=1.45, dash=dash)
        marker(c, x0 + 15, ly, color=color, shape=shape, radius=2.0, open_fill=color == "orange")
        text(c, x0 + 27, ly - 2.5, label_value, size=7.0)
    for x, N in zip(xpos, Ns):
        text(c, x, y0 - 13, f"N={N}", size=7.3, anchor="center")

    png_path = finish_pdf(c, pdf_path)
    return [pdf_path, png_path]


def stopping_proxy_figure(audit_path: Path, output_dir: Path):
    audit = load_json(audit_path)
    rows = audit["rows"]
    short = {
        "wassing_a": "Wa",
        "wassing_b": "Wb",
        "wassing_c": "Wc",
        "wassing_d": "Wd",
        "ood_highA_1": "HA1",
        "ood_lowM_1": "LM1",
        "ood_highM_2": "HM2",
        "ood_highM_4": "HM4",
        "ood_highM_3": "HM3",
        "ood_highA_3": "HA3",
    }

    pdf_path = output_dir / "fig14_reference_free_stopping_t27.pdf"
    c = canvas.Canvas(
        str(pdf_path), pagesize=(WIDTH, HEIGHT_STOPPING), initialFontName=FONT_REGULAR
    )
    c.setTitle("Reference-free stopping audit")
    hex_color(c, COLORS["paper"])
    c.rect(0, 0, WIDTH, HEIGHT_STOPPING, stroke=0, fill=1)
    text(
        c,
        WIDTH / 2,
        HEIGHT_STOPPING - 18,
        "Post-hoc K* versus reference-free stopping diagnostics",
        size=11,
        anchor="center",
        font=FONT_BOLD,
    )
    text(
        c,
        WIDTH / 2,
        HEIGHT_STOPPING - 31,
        "All CL-stall, residual-stall, and joint-convergence proxies are not reached (NR) in 10/10 cases",
        size=7.5,
        color="muted",
        anchor="center",
    )

    # Panel A: K* and audit budget.
    left, right = 38, WIDTH / 2 - 8
    panel_title(c, left, HEIGHT_STOPPING - 52, "(a) Post-hoc K* within the audited budget")
    x0, x1, y0, y1 = left + 55, right - 12, 43, HEIGHT_STOPPING - 76
    line(c, x0, y0, x1, y0, color="ink", width=0.75)
    low, high = 40, 12000
    for tick in (50, 100, 500, 1000, 10000):
        x = log_map(tick, low, high, x0, x1)
        line(c, x, y0, x, y1, color="grid", width=0.55)
        text(c, x, y0 - 13, f"{tick:,}", size=6.8, anchor="center")
    n = len(rows)
    ys = [linear_map(n - 1 - i, 0, n - 1, y0 + 8, y1 - 4) for i in range(n)]
    for row, y in zip(rows, ys):
        xa = log_map(row["K_star"], low, high, x0, x1)
        xb = log_map(row["budget_k"], low, high, x0, x1)
        line(c, xa, y, xb, y, color="grid", width=0.8)
        marker(c, xa, y, color="blue", shape="circle", radius=2.25)
        marker(c, xb, y, color="orange", shape="square", radius=2.0, open_fill=True)
        text(c, x0 - 6, y - 2.5, short[row["case_id"]], size=6.9, anchor="right")
    text(c, (x0 + x1) / 2, y0 - 26, "Solver iterations, K (log scale)", size=8.5, anchor="center")
    marker(c, x0 + 7, y1 + 8, color="blue", shape="circle", radius=2.1)
    text(c, x0 + 13, y1 + 5.5, "post-hoc K*", size=7.0)
    marker(c, x0 + 78, y1 + 8, color="orange", shape="square", radius=2.0, open_fill=True)
    text(c, x0 + 85, y1 + 5.5, "audit budget", size=7.0)

    # Panel B: residuals versus the absolute gate.
    left, right = WIDTH / 2 + 8, WIDTH - 16
    panel_title(c, left, HEIGHT_STOPPING - 52, "(b) Residuals versus the frozen gate")
    x0, x1, y0, y1 = left + 46, right - 12, 43, HEIGHT_STOPPING - 76
    draw_log_y_axis(
        c,
        x0,
        y0,
        x1,
        y1,
        low=7e-4,
        high=1.2e-1,
        ticks=(1e-3, 1e-2, 1e-1),
        label="Residual",
    )
    xpos = [linear_map(i, 0, len(rows) - 1, x0 + 6, x1 - 6) for i in range(len(rows))]
    gate_y = log_map(1e-3, 7e-4, 1.2e-1, y0, y1)
    line(c, x0, gate_y, x1, gate_y, color="muted", width=1.15, dash=(3, 2))
    text(c, x1 - 2, gate_y + 4, "gate = 1e-3", size=6.8, color="muted", anchor="right")
    min_pts, final_pts = [], []
    for x, row in zip(xpos, rows):
        ym = log_map(row["min_residual"], 7e-4, 1.2e-1, y0, y1)
        yf = log_map(row["final_residual"], 7e-4, 1.2e-1, y0, y1)
        line(c, x, ym, x, yf, color="grid", width=0.8)
        marker(c, x, ym, color="blue", shape="circle", radius=2.15)
        marker(c, x, yf, color="orange", shape="square", radius=1.95, open_fill=True)
        min_pts.append((x, ym))
        final_pts.append((x, yf))
        text(c, x, y0 - 13, short[row["case_id"]], size=6.3, anchor="center")
    marker(c, x0 + 7, y1 + 8, color="blue", shape="circle", radius=2.1)
    text(c, x0 + 14, y1 + 5.5, "minimum", size=7.0)
    marker(c, x0 + 72, y1 + 8, color="orange", shape="square", radius=2.0, open_fill=True)
    text(c, x0 + 79, y1 + 5.5, "final", size=7.0)

    png_path = finish_pdf(c, pdf_path)
    return [pdf_path, png_path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.workspace_root.resolve()
    evidence = root / "修订证据"
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    t07_paths = [
        evidence / "T07" / "T07_pareto" / f"seed_{seed}" / "wassing" / "pareto_v2.json"
        for seed in (42, 123, 2024)
    ]
    t08 = evidence / "T08" / "T08_four_case_summary.json"
    t10_nn = evidence / "T10" / "T10_nn_only_training_size_3seed_summary.json"
    t10_pareto = evidence / "T10" / "T10_training_size_pareto_3N_summary.json"
    t15 = evidence / "T15" / "T15_reference_free_stopping_audit.json"
    script_path = Path(__file__).resolve()
    reused = [
        evidence / "T13" / "T13_protocol_control" / "T13_equal_wall_time_pareto.pdf",
        evidence / "T13" / "T13_protocol_control" / "T13_equal_wall_time_pareto.png",
        evidence
        / "T16"
        / "T16_sampled_strategy_map"
        / "figure_postprocess_v3"
        / "T16_sampled_strategy_map.pdf",
        evidence
        / "T16"
        / "T16_sampled_strategy_map"
        / "figure_postprocess_v3"
        / "T16_sampled_strategy_map.png",
    ]
    sources = [script_path, *t07_paths, t08, t10_nn, t10_pareto, t15, *reused]
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing frozen inputs: " + ", ".join(missing))

    outputs = []
    outputs += paired_control_figure(t07_paths, t08, output)
    outputs += training_size_figure(t10_nn, t10_pareto, output)
    outputs += stopping_proxy_figure(t15, output)

    manifest = {
        "schema_version": 1,
        "task": "T27",
        "status": "complete",
        "purpose": "Revision-only publication figures from frozen T07/T08/T10/T15 evidence",
        "renderer": {
            "pdf": "ReportLab vector canvas",
            "png_qa": "pypdfium2 render at 300 dpi",
        },
        "drawing_contract": {
            "minimum_font_pt": 7.5,
            "main_tick_and_legend_font_pt": 7.5,
            "axis_label_pt": 8.5,
            "panel_title_pt": 9.0,
            "primary_line_width_pt": 1.45,
            "palette": COLORS,
            "redundant_encoding": "color plus marker and line style",
            "page_width_in": 7.15,
        },
        "new_figures": [
            {
                "id": "matched_solver_controls",
                "question": "Do both matched-solver controls improve paired Wassing errors?",
                "takeaway": "12/12 in-house relabel/retrain pairs and 4/4 SU2-restart cases improve.",
                "family": "uncertainty and benchmark",
                "variant": "paired slope chart",
            },
            {
                "id": "training_size_ablation",
                "question": "Does reduced training size systematically increase refinement benefit?",
                "takeaway": "The N=25 in-box effect is stronger, while OOD ordering is non-monotone.",
                "family": "comparison",
                "variant": "line and interval chart",
            },
            {
                "id": "reference_free_stopping",
                "question": "Do reference-free diagnostics align with post-hoc K*?",
                "takeaway": "No tested proxy triggers in 10/10 audits; residuals remain above the frozen gate.",
                "family": "uncertainty and benchmark",
                "variant": "faceted dot and interval chart",
            },
        ],
        "reused_frozen_figures": [
            "T13 equal-wall-time Pareto",
            "T16 sampled strategy map without interpolation",
        ],
        "sources": [
            {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sources
        ],
        "outputs": [
            {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in outputs
        ],
    }
    manifest_path = output / "T27_figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "outputs": len(outputs),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
