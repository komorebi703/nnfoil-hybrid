#!/usr/bin/env python3
"""Create the frozen T26 publication-figure set.

This is a CPU-only post-processing task.  It reads archived result JSON files
and already generated field-comparison rasters; it never runs a flow solver or
changes any result.  Every source and output is SHA-256 registered in the
manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import PIL
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from t26_plot_style import (
    COLORS,
    DOUBLE_COLUMN,
    LANDSCAPE_PAGE,
    SINGLE_COLUMN,
    apply_publication_style,
    save_figure,
    style_axes,
)


CASE_LABELS = {
    "wassing_a": "Wassing (a)",
    "wassing_b": "Wassing (b)",
    "wassing_c": "Wassing (c)",
    "wassing_d": "Wassing (d)",
    "ood_highM_1": "high-M 1",
    "ood_highM_2": "high-M 2",
    "ood_highM_3": "high-M 3",
    "ood_highM_4": "high-M 4",
    "ood_highA_1": r"high-$\alpha$ 1",
    "ood_highA_2": r"high-$\alpha$ 2",
    "ood_highA_3": r"high-$\alpha$ 3",
    "ood_highA_4": r"high-$\alpha$ 4",
    "ood_lowM_1": "low-M 1",
    "ood_lowM_2": "low-M 2",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.is_file():
            return path
    return paths[0]


def draw_box(ax, xy, wh, text, *, fc="#F4F7FA", ec=None, fontsize=8.5, lw=1.1):
    x, y = xy
    w, h = wh
    ec = ec or COLORS["blue"]
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return p


def arrow(ax, a, b, *, color=None, style="-|>", lw=1.2):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            mutation_scale=10,
            linewidth=lw,
            color=color or COLORS["muted"],
            shrinkA=2,
            shrinkB=2,
        )
    )


def figure_architecture(out_dir: Path):
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.96,
        "Parametric flow network",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )

    draw_box(ax, (0.03, 0.62), (0.12, 0.17), r"Coordinates" + "\n" + r"$(x,y)$", fc="#EAF3FA")
    draw_box(
        ax,
        (0.03, 0.25),
        (0.12, 0.17),
        "Operating point\n" + r"$(M_\infty,\alpha)$",
        fc="#FDF1E5",
        ec=COLORS["orange"],
    )
    draw_box(
        ax,
        (0.21, 0.60),
        (0.16, 0.21),
        "Fourier features\n" + r"$\gamma(x,y)\in\mathbb{R}^{256}$",
        fc="#EAF3FA",
    )
    draw_box(
        ax,
        (0.21, 0.23),
        (0.16, 0.21),
        "Training-set\nstandardization",
        fc="#FDF1E5",
        ec=COLORS["orange"],
    )
    draw_box(
        ax,
        (0.43, 0.40),
        (0.12, 0.20),
        "Concatenate\n258 features",
        fc="#F2F4F7",
        ec=COLORS["muted"],
    )
    draw_box(
        ax,
        (0.61, 0.36),
        (0.16, 0.28),
        "Five hidden layers\nwidth 128\nadaptive tanh +\nweight normalization",
        fc="#EDF5EA",
        ec=COLORS["teal"],
    )
    draw_box(
        ax,
        (0.82, 0.57),
        (0.14, 0.18),
        "Zero-initialized\nlinear head\n" + r"$\Delta\hat W_\theta$",
        fc="#F5ECF2",
        ec=COLORS["magenta"],
    )
    draw_box(
        ax,
        (0.61, 0.08),
        (0.16, 0.16),
        "Analytical\nfreestream state\n" + r"$\hat W_\infty$",
        fc="#FDF1E5",
        ec=COLORS["orange"],
    )
    ax.text(0.83, 0.31, "+", fontsize=19, ha="center", va="center", fontweight="bold")
    draw_box(
        ax,
        (0.86, 0.20),
        (0.12, 0.22),
        "Predicted state\n" + r"$\hat W_\infty+\Delta\hat W_\theta$" + "\n" + r"$(\rho,u,v,p)$",
        fc="#EAF3FA",
    )

    arrow(ax, (0.15, 0.705), (0.21, 0.705), color=COLORS["blue"])
    arrow(ax, (0.15, 0.335), (0.21, 0.335), color=COLORS["orange"])
    arrow(ax, (0.37, 0.705), (0.43, 0.53))
    arrow(ax, (0.37, 0.335), (0.43, 0.47))
    arrow(ax, (0.55, 0.50), (0.61, 0.50))
    arrow(ax, (0.77, 0.50), (0.82, 0.66))
    arrow(ax, (0.77, 0.16), (0.82, 0.30), color=COLORS["orange"])
    arrow(ax, (0.89, 0.57), (0.84, 0.35), color=COLORS["magenta"])
    arrow(ax, (0.85, 0.31), (0.86, 0.31), color=COLORS["blue"])
    ax.text(
        0.46,
        0.025,
        "At initialization:  " + r"$\Delta\hat W_\theta=0\Rightarrow\hat W_{\rm pred}=\hat W_\infty$",
        ha="center",
        va="center",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    return save_figure(fig, out_dir, "fig01_architecture_t26")


def figure_pipeline(out_dir: Path):
    fig, ax = plt.subplots(figsize=(10.0, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.5,
        0.96,
        "Neural-initialized finite-volume refinement",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    ax.text(0.03, 0.77, "Initialization", fontsize=9, fontweight="bold", color=COLORS["muted"])
    draw_box(
        ax,
        (0.03, 0.50),
        (0.17, 0.19),
        "Frozen surrogate\n" + r"$(M_\infty,\alpha)\mapsto$" + "\nnode state",
        fc="#EAF3FA",
    )
    draw_box(
        ax,
        (0.03, 0.23),
        (0.17, 0.16),
        "Freestream baseline\nuniform node state",
        fc="#FDF1E5",
        ec=COLORS["orange"],
    )
    draw_box(ax, (0.26, 0.42), (0.14, 0.19), "Four-neighbor\naverage\nnode → cell", fc="#F2F4F7", ec=COLORS["muted"])
    draw_box(
        ax,
        (0.45, 0.42),
        (0.15, 0.19),
        "Analytical unit\ntransform\n" + r"$(P_\infty,\rho_\infty)$",
        fc="#F2F4F7",
        ec=COLORS["muted"],
    )
    draw_box(
        ax,
        (0.65, 0.42),
        (0.12, 0.19),
        "Positivity and\nfinite-value\nsafety checks",
        fc="#F5ECF2",
        ec=COLORS["magenta"],
    )
    draw_box(
        ax,
        (0.80, 0.37),
        (0.17, 0.29),
        "Finite-volume\nrefinement\nHLLC + MUSCL\nexplicit RK4\nfrozen budget $K$",
        fc="#EDF5EA",
        ec=COLORS["teal"],
        fontsize=7.3,
    )
    arrow(ax, (0.20, 0.595), (0.26, 0.53), color=COLORS["blue"])
    arrow(ax, (0.20, 0.26), (0.26, 0.48), color=COLORS["orange"])
    arrow(ax, (0.40, 0.515), (0.45, 0.515))
    arrow(ax, (0.60, 0.515), (0.65, 0.515))
    arrow(ax, (0.77, 0.515), (0.82, 0.515), color=COLORS["teal"])
    ax.text(
        0.50,
        0.16,
        "Coupling is through the initial state only; no gradient crosses the solver interface.",
        ha="center",
        va="center",
        fontsize=9,
        color=COLORS["muted"],
    )
    ax.plot([0.03, 0.97], [0.095, 0.095], color=COLORS["grid"], lw=1)
    ax.text(
        0.50,
        0.035,
        "Registered outputs: node/cell field error, wall pressure, forces, residual and positivity diagnostics",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    return save_figure(fig, out_dir, "fig02_hybrid_pipeline_t26")


def figure_wassing_composite(run01: Path, out_dir: Path, sources: list[Path]):
    case_ids = ["wassing_a", "wassing_b", "wassing_c", "wassing_d"]
    imgs = [Image.open(run01 / f"eval_wassing_{c}.png").convert("RGB") for c in case_ids]
    sources.extend(run01 / f"eval_wassing_{c}.png" for c in case_ids)
    # Each archived case image is a 2 x 3 panel.  Retain the three Mach
    # diagnostics and the wall-Cp comparison, which are the panels used in
    # the text, and remove the two redundant full-field Cp panels.
    crop_specs = [
        (0.00, 0.055, 0.335, 0.50),
        (0.325, 0.055, 0.670, 0.50),
        (0.655, 0.055, 1.000, 0.50),
        (0.655, 0.500, 1.000, 0.995),
    ]
    row_labels = ["NN-only Mach", "SU2 Mach", "Mach error", "Surface $C_p$"]
    fig, axes = plt.subplots(4, 4, figsize=LANDSCAPE_PAGE)
    for j, (case_id, img) in enumerate(zip(case_ids, imgs)):
        w, h = img.size
        for i, spec in enumerate(crop_specs):
            x0, y0, x1, y1 = spec
            crop = img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
            axes[i, j].imshow(crop)
            axes[i, j].axis("off")
        axes[0, j].set_title(
            f"{CASE_LABELS[case_id]}\n"
            + rf"$M_\infty={ [0.70,0.72,0.75,0.78][j]:.2f},\ \alpha={ [4,3,2,3][j]:.0f}^\circ$",
            fontsize=9,
            pad=2,
        )
    for i, label in enumerate(row_labels):
        axes[i, 0].text(
            -0.08,
            0.5,
            label,
            transform=axes[i, 0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8.5,
            fontweight="bold",
        )
    fig.subplots_adjust(left=0.055, right=0.995, top=0.93, bottom=0.015, wspace=0.015, hspace=0.025)
    return save_figure(fig, out_dir, "fig04_wassing_predictions_t26")


def figure_solver_verification(wassing_path: Path, out_dir: Path, sources: list[Path]):
    sources.append(wassing_path)
    data = load_json(wassing_path)
    r = next(x for x in data["results"] if x["case_id"] == "wassing_a")
    fig, ax = plt.subplots(figsize=SINGLE_COLUMN)
    nn = r["nn_init"]
    fs = r["freestream_init"]
    ax.semilogy(
        [x["K"] for x in nn],
        [x["rmse_total"] for x in nn],
        color=COLORS["blue"],
        marker="o",
        markerfacecolor="white",
        label="NN-init refinement",
        zorder=3,
    )
    ax.semilogy(
        [x["K"] for x in fs],
        [x["rmse_total"] for x in fs],
        color=COLORS["orange"],
        linestyle="--",
        marker="s",
        markerfacecolor="white",
        label="Freestream-init",
        zorder=3,
    )
    ax.axhline(r["nn_only_rmse"], color=COLORS["muted"], linestyle=":", lw=1.2, label="NN-only")
    ax.set_xlabel("Refinement iterations, $K$")
    ax.set_ylabel("Four-channel RMSE vs SU2")
    ax.set_title(r"Wassing (a): $M_\infty=0.70,\ \alpha=4^\circ$")
    style_axes(ax)
    ax.legend(loc="best")
    ax.annotate(
        "terminal selected-grid\n"
        + rf"discrepancy: ${fs[-1]['rmse_total']:.2e}$",
        xy=(fs[-1]["K"], fs[-1]["rmse_total"]),
        xytext=(3900, 0.018),
        arrowprops={"arrowstyle": "->", "color": COLORS["orange"], "lw": 0.9},
        color=COLORS["orange"],
        fontsize=7.5,
    )
    return save_figure(fig, out_dir, "fig05_solver_verification_t26")


def figure_wassing_pareto(wassing_path: Path, out_dir: Path, sources: list[Path]):
    if wassing_path not in sources:
        sources.append(wassing_path)
    data = load_json(wassing_path)
    fig, axes = plt.subplots(2, 2, figsize=DOUBLE_COLUMN, sharex=True)
    for ax, r in zip(axes.flat, data["results"]):
        nn = r["nn_init"]
        fs = r["freestream_init"]
        ax.semilogy(
            [x["K"] for x in nn],
            [x["rmse_total"] for x in nn],
            color=COLORS["blue"],
            marker="o",
            markerfacecolor="white",
            label="NN-init",
            zorder=3,
        )
        ax.semilogy(
            [x["K"] for x in fs],
            [x["rmse_total"] for x in fs],
            color=COLORS["orange"],
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            label="Freestream-init",
            zorder=3,
        )
        ax.axhline(r["nn_only_rmse"], color=COLORS["muted"], linestyle=":", lw=1.1, label="NN-only")
        ax.set_title(
            f"{CASE_LABELS[r['case_id']]}: "
            + rf"$M_\infty={r['M_inf']:.2f},\ \alpha={r['alpha_deg']:.0f}^\circ$"
        )
        style_axes(ax)
    for ax in axes[-1, :]:
        ax.set_xlabel("Refinement iterations, $K$")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE vs SU2")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.015))
    fig.subplots_adjust(top=0.87, bottom=0.12, left=0.09, right=0.99, wspace=0.18, hspace=0.27)
    return save_figure(fig, out_dir, "fig06_wassing_pareto_t26")


def figure_ood_multiseed(t09_root: Path, out_dir: Path, sources: list[Path]):
    seeds = [42, 123, 2024]
    runs = {}
    for seed in seeds:
        p = t09_root / f"seed_{seed}" / "pareto_v2.json"
        sources.append(p)
        runs[seed] = {r["case_id"]: r for r in load_json(p)["results"]}
    case_ids = [
        "ood_highM_1",
        "ood_highM_2",
        "ood_highM_3",
        "ood_highM_4",
        "ood_highA_1",
        "ood_highA_2",
        "ood_highA_3",
        "ood_highA_4",
        "ood_lowM_1",
        "ood_lowM_2",
    ]
    fig, axes = plt.subplots(3, 4, figsize=LANDSCAPE_PAGE, sharex=True)
    positions = list(axes.flat[:10])
    for ax, case_id in zip(positions, case_ids):
        rs = [runs[s][case_id] for s in seeds]
        K = np.asarray([x["K"] for x in rs[0]["nn_init"]], dtype=float)
        xpos = np.arange(len(K), dtype=float)
        vals = np.asarray([[x["rmse_total"] for x in r["nn_init"]] for r in rs])
        mean = vals.mean(axis=0)
        sd = vals.std(axis=0, ddof=1)
        for seed, y in zip(seeds, vals):
            ax.plot(xpos, y, color=COLORS["blue_light"], lw=0.75, alpha=0.75, zorder=1)
        ax.fill_between(
            xpos,
            np.maximum(mean - sd, np.finfo(float).tiny),
            mean + sd,
            color=COLORS["blue_light"],
            alpha=0.32,
            linewidth=0,
            zorder=1,
        )
        ax.plot(xpos, mean, color=COLORS["blue"], marker="o", markerfacecolor="white", zorder=3)
        baseline = np.asarray([r["nn_only_rmse"] for r in rs])
        bmean = baseline.mean()
        bsd = baseline.std(ddof=1)
        ax.axhspan(max(bmean - bsd, np.finfo(float).tiny), bmean + bsd, color=COLORS["muted"], alpha=0.12)
        ax.axhline(bmean, color=COLORS["muted"], linestyle=":", lw=1.0)
        ax.set_yscale("log")
        ax.set_title(
            f"{CASE_LABELS[case_id]}\n"
            + rf"$M_\infty={rs[0]['M_inf']:.3f},\ \alpha={rs[0]['alpha_deg']:.2f}^\circ$"
        )
        style_axes(ax)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["0", "50", "100", "200", "500", "1k", "2k"])
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE vs SU2")
    for ax in axes[-1, :2]:
        ax.set_xlabel("Refinement iterations, $K$")
    axes[2, 2].axis("off")
    axes[2, 3].axis("off")
    axes[2, 2].text(
        0.02,
        0.90,
        "Three-seed display",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    axes[2, 2].text(
        0.02,
        0.72,
        "dark line: seed mean\n"
        "blue band: ± sample SD\n"
        "thin lines: individual seeds\n"
        "grey band: NN-only mean ± SD",
        fontsize=8.5,
        va="top",
        linespacing=1.45,
    )
    axes[2, 3].text(
        0.02,
        0.90,
        "Frozen checkpoints",
        fontsize=10,
        fontweight="bold",
        va="top",
    )
    axes[2, 3].text(
        0.02,
        0.72,
        r"$K=\{0,50,100,200,500,1000,2000\}$"
        "\nCFL = 0.30\nsecond-order MUSCL",
        fontsize=8.5,
        va="top",
        linespacing=1.45,
    )
    fig.subplots_adjust(top=0.94, bottom=0.07, left=0.065, right=0.99, wspace=0.20, hspace=0.34)
    return save_figure(fig, out_dir, "fig07_ood_multiseed_t26")


def figure_field_comparison(source: Path, out_dir: Path, sources: list[Path]):
    sources.append(source)
    image = Image.open(source).convert("RGB")
    fig = plt.figure(figsize=LANDSCAPE_PAGE)
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.imshow(image)
    ax.axis("off")
    return save_figure(fig, out_dir, "fig08_compare_ood_highM_2_t26")


def figure_discretization(path: Path, out_dir: Path, sources: list[Path]):
    sources.append(path)
    data = load_json(path)
    fig, ax = plt.subplots(figsize=SINGLE_COLUMN)
    styles = [
        (COLORS["blue"], "o", "-", "van Albada + MUSCL"),
        (COLORS["orange"], "s", "--", "minmod + MUSCL"),
        (COLORS["teal"], "^", "-.", "first order"),
    ]
    for (name, cfg), (color, marker, ls, label) in zip(data["configs"].items(), styles):
        hist = cfg["history"]
        ax.semilogy(
            [x["K"] for x in hist],
            [x["rmse_total"] for x in hist],
            color=color,
            marker=marker,
            linestyle=ls,
            markerfacecolor="white",
            label=label,
            zorder=3,
        )
    ax.axhline(data["nn_only_rmse"], color=COLORS["muted"], linestyle=":", lw=1.2, label="NN-only")
    ax.set_xlabel("Solver iterations, $K$")
    ax.set_ylabel("RMSE vs SU2")
    ax.set_title(r"Discretization sensitivity: Wassing (a)")
    style_axes(ax)
    ax.legend(loc="best")
    return save_figure(fig, out_dir, "fig09_disc_sensitivity_t26")


def build_manifest(
    output_dir: Path,
    sources: list[Path],
    outputs: list[Path],
    args,
) -> Path:
    unique_sources = sorted(set(p.resolve() for p in sources))
    manifest = {
        "schema_version": 1,
        "task": "T26",
        "status": "complete",
        "purpose": "Frozen publication-figure redraw for reviewer readability comments R1-14 and R2-3",
        "drawing_contract": {
            "minimum_printed_font_pt": 7.5,
            "axes_label_pt": 8.5,
            "panel_title_pt": 9.0,
            "minimum_primary_line_width_pt": 1.45,
            "marker_size_pt": 4.5,
            "single_column_inches": SINGLE_COLUMN,
            "double_column_inches": DOUBLE_COLUMN,
            "landscape_page_inches": LANDSCAPE_PAGE,
            "background": COLORS["paper"],
            "palette": COLORS,
            "redundant_encoding": "color plus marker and/or line style",
        },
        "scope": {
            "redrawn": [
                "fig01",
                "fig02",
                "fig04",
                "fig05",
                "fig06",
                "fig07",
                "fig08",
                "fig09",
            ],
            "placement_only": ["training_curves", "fig_t13_equal_wall_time_pareto", "fig10_sampled_strategy_map"],
            "fig04_layout": "landscape 4 cases x 4 retained diagnostics",
            "fig07_layout": "landscape three-seed mean, sample-SD band, and individual-seed traces",
            "fig08_layout": "landscape full-page wrapper around archived high-resolution comparison",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "sources": [
            {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in unique_sources
        ],
        "outputs": [
            {"path": str(p.resolve()), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(outputs)
        ],
    }
    path = output_dir / "T26_figure_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--revision-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    apply_publication_style()
    repo = args.repo_root.resolve()
    revision = args.revision_root.resolve()
    out = args.output_dir.resolve()
    run01 = repo / "data_generation" / "run01"
    wassing = first_existing(
        repo / "paper_data" / "wassing_pareto.json",
        repo / "data_generation" / "hybrid_day4_wassing_full" / "pareto_v2.json",
    )
    disc = first_existing(
        repo
        / "paper_data"
        / "original_outputs"
        / "discretization_sensitivity"
        / "sensitivity_results.json",
        repo / "data_generation" / "discretization_sensitivity" / "sensitivity_results.json",
    )
    t09 = revision / "02_review_items" / "R1_08_multiseed" / "T09_refinement"
    fig08 = repo / "data_generation" / "hybrid_day4_compare" / "compare_ood_highM_2.png"
    required = [wassing, disc, fig08]
    required += [run01 / f"eval_wassing_wassing_{c}.png" for c in "abcd"]
    required += [t09 / f"seed_{s}" / "pareto_v2.json" for s in (42, 123, 2024)]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing T26 inputs:\n" + "\n".join(missing))

    sources: list[Path] = []
    outputs: list[Path] = []
    outputs += figure_architecture(out)
    outputs += figure_pipeline(out)
    outputs += figure_wassing_composite(run01, out, sources)
    outputs += figure_solver_verification(wassing, out, sources)
    outputs += figure_wassing_pareto(wassing, out, sources)
    outputs += figure_ood_multiseed(t09, out, sources)
    outputs += figure_field_comparison(fig08, out, sources)
    outputs += figure_discretization(disc, out, sources)
    manifest = build_manifest(out, sources, outputs, args)
    print(json.dumps({"status": "complete", "manifest": str(manifest), "outputs": len(outputs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
