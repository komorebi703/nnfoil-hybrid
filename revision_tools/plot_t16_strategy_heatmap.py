#!/usr/bin/env python3
"""Render the frozen two-panel T16 strategy heatmap from audited results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402


EXPECTED_MACH = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
EXPECTED_ALPHA = [0.0, 1.75, 3.5, 5.25, 7.0]
STRATEGIES = ["nn_only", "nn_refine", "fs_cfd"]
STRATEGY_CODE = {name: index for index, name in enumerate(STRATEGIES)}
STRATEGY_LABEL = {
    "nn_only": "NN-only",
    "nn_refine": "NN-init refinement",
    "fs_cfd": "FS-init CFD",
}
STRATEGY_CELL = {
    "nn_only": "NN",
    "nn_refine": "NN-ref",
    "fs_cfd": "FS-CFD",
}
STRATEGY_COLORS = ["#0072B2", "#E69F00", "#7A8B26"]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edges(values: list[float]) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    half = 0.5 * np.diff(values_array)
    return np.concatenate(
        (
            [values_array[0] - half[0]],
            values_array[:-1] + half,
            [values_array[-1] + half[-1]],
        )
    )


def load_grid(summary_path: Path) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"summary status={payload.get('status')!r}")
    cases = payload.get("cases", [])
    if len(cases) != 30:
        raise RuntimeError(f"expected 30 cases, found {len(cases)}")
    strategy_grid = np.full(
        (len(EXPECTED_ALPHA), len(EXPECTED_MACH)), np.nan, dtype=float
    )
    margin_grid = np.full_like(strategy_grid, np.nan)
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    for case in cases:
        mach = float(case["M_inf"])
        alpha = float(case["alpha_deg"])
        try:
            i = EXPECTED_ALPHA.index(alpha)
            j = EXPECTED_MACH.index(mach)
        except ValueError as exc:
            raise RuntimeError(f"unexpected grid point M={mach}, alpha={alpha}") from exc
        key = (i, j)
        if key in lookup:
            raise RuntimeError(f"duplicate grid point M={mach}, alpha={alpha}")
        strategy = str(case["best_strategy"])
        if strategy not in STRATEGY_CODE:
            raise RuntimeError(f"unknown strategy {strategy}")
        margin = float(case["decision_margin_second_over_best"])
        if not np.isfinite(margin) or margin < 1.0:
            raise RuntimeError(f"invalid decision margin {margin} at {case['case_id']}")
        strategy_grid[i, j] = STRATEGY_CODE[strategy]
        margin_grid[i, j] = margin
        lookup[key] = case
    if len(lookup) != 30:
        raise RuntimeError("incomplete regular grid")
    ordered = [lookup[(i, j)] for i in range(5) for j in range(6)]
    return strategy_grid, margin_grid, ordered


def add_training_box(axis: Any) -> None:
    rectangle = Rectangle(
        (0.65, 0.0),
        0.15,
        5.0,
        fill=False,
        edgecolor="#333333",
        linewidth=2.0,
        linestyle="-",
        zorder=5,
    )
    axis.add_patch(rectangle)


def render(
    summary_path: Path,
    output_png: Path,
    output_pdf: Path,
    output_csv: Path,
) -> dict[str, Any]:
    strategy_grid, margin_grid, cases = load_grid(summary_path)
    x_edges = edges(EXPECTED_MACH)
    y_edges = edges(EXPECTED_ALPHA)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), constrained_layout=True)

    categorical = ListedColormap(STRATEGY_COLORS)
    categorical.set_bad("#D9D9D9")
    categorical_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], categorical.N)
    axes[0].pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(strategy_grid),
        cmap=categorical,
        norm=categorical_norm,
        shading="flat",
        edgecolors="white",
        linewidth=1.2,
    )
    axes[0].set_title("(a) Best strategy by Mach number and incidence")

    finite_margins = margin_grid[np.isfinite(margin_grid)]
    margin_max = max(1.25, float(np.ceil(finite_margins.max() * 4.0) / 4.0))
    margin_cmap = LinearSegmentedColormap.from_list(
        "decision_margin", ["#F7FBFF", "#6BAED6", "#08306B"]
    )
    margin_cmap.set_bad("#D9D9D9")
    margin_mesh = axes[1].pcolormesh(
        x_edges,
        y_edges,
        np.ma.masked_invalid(margin_grid),
        cmap=margin_cmap,
        vmin=1.0,
        vmax=margin_max,
        shading="flat",
        edgecolors="white",
        linewidth=1.2,
    )
    axes[1].set_title("(b) Strategy decision margin (second-best / best)")
    colorbar = figure.colorbar(margin_mesh, ax=axes[1], pad=0.02)
    colorbar.set_label("RMSE ratio")

    for i, alpha in enumerate(EXPECTED_ALPHA):
        for j, mach in enumerate(EXPECTED_MACH):
            case = cases[i * len(EXPECTED_MACH) + j]
            strategy = str(case["best_strategy"])
            k_value = int(case["best_K"])
            left_text = (
                f"{STRATEGY_CELL[strategy]}\nK={k_value}"
                if strategy != "nn_only"
                else "NN\nK=0"
            )
            axes[0].text(
                mach,
                alpha,
                left_text,
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
                linespacing=1.05,
            )
            margin = float(case["decision_margin_second_over_best"])
            relative = (margin - 1.0) / max(margin_max - 1.0, 1.0e-12)
            axes[1].text(
                mach,
                alpha,
                f"{margin:.2f}",
                ha="center",
                va="center",
                color="white" if relative > 0.52 else "#111111",
                fontsize=8.5,
                fontweight="bold",
            )

    for axis in axes:
        axis.set_xlabel(r"Freestream Mach number, $M_\infty$")
        axis.set_ylabel(r"Angle of attack, $\alpha$ (deg)")
        axis.set_xticks(EXPECTED_MACH)
        axis.set_yticks(EXPECTED_ALPHA)
        axis.set_xlim(x_edges[0], x_edges[-1])
        axis.set_ylim(y_edges[0], y_edges[-1])
        add_training_box(axis)

    legend_handles = [
        Patch(facecolor=color, edgecolor="none", label=STRATEGY_LABEL[strategy])
        for strategy, color in zip(STRATEGIES, STRATEGY_COLORS, strict=True)
    ]
    legend_handles.extend(
        [
            Patch(
                facecolor="none",
                edgecolor="#333333",
                linewidth=2.0,
                label="Training-input box",
            ),
            Patch(
                facecolor="#D9D9D9",
                edgecolor="#777777",
                hatch="///",
                label="Missing (not interpolated)",
            ),
        ]
    )
    figure.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)

    fields = [
        "case_id",
        "M_inf",
        "alpha_deg",
        "domain",
        "best_strategy",
        "best_K",
        "best_primary_area_weighted_cell_rmse",
        "second_best_strategy",
        "decision_margin_second_over_best",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({field: case[field] for field in fields})

    return {
        "summary_path": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "png_path": str(output_png),
        "png_sha256": sha256_file(output_png),
        "pdf_path": str(output_pdf),
        "pdf_sha256": sha256_file(output_pdf),
        "csv_path": str(output_csv),
        "csv_sha256": sha256_file(output_csv),
        "case_count": len(cases),
        "missing_cells": int(np.count_nonzero(~np.isfinite(strategy_grid))),
        "margin_min": float(np.min(finite_margins)),
        "margin_max": float(np.max(finite_margins)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    for field in ("summary", "output_png", "output_pdf", "output_csv", "manifest"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    record = render(args.summary, args.output_png, args.output_pdf, args.output_csv)
    args.manifest.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
