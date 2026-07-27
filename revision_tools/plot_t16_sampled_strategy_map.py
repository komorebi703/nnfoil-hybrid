#!/usr/bin/env python3
"""Plot the T16 sampled strategy map without interpolation.

The script renders only the 30 evaluated operating points.  It does not use
Voronoi cells, gridding, interpolation, contours, or inferred decision
boundaries.  Every marker is traceable to a row in the companion CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


SCHEMA_VERSION = "T16-sampled-strategy-map-figure-v1"
STRATEGY_ORDER = ("nn_only", "nn_refine", "fs_cfd")
STRATEGY_LABELS = {
    "nn_only": "NN only",
    "nn_refine": "NN-init refinement",
    "fs_cfd": "Freestream-init CFD",
}
STRATEGY_COLORS = {
    "nn_only": "#0072B2",
    "nn_refine": "#E69F00",
    "fs_cfd": "#7A8B26",
}
DOMAIN_MARKERS = {
    "inside": "o",
    "near_box": "D",
    "far_extrapolation": "^",
}
DOMAIN_LABELS = {
    "inside": "Inside training box",
    "near_box": "Near box (0 < d ≤ 0.20)",
    "far_extrapolation": "Far extrapolation (d > 0.20)",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def candidate_map(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["strategy"]): item for item in case["candidates"]}


def write_table(path: Path, cases: list[dict[str, Any]]) -> None:
    fields = [
        "sample_label",
        "case_id",
        "split",
        "M_inf",
        "alpha_deg",
        "domain",
        "normalized_box_distance",
        "best_strategy",
        "best_K",
        "best_primary_area_weighted_cell_rmse",
        "second_best_strategy",
        "decision_margin_second_over_best",
        "nn_only_K",
        "nn_only_primary_area_weighted_cell_rmse",
        "nn_refine_best_K",
        "nn_refine_best_primary_area_weighted_cell_rmse",
        "fs_cfd_best_K",
        "fs_cfd_best_primary_area_weighted_cell_rmse",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            candidates = candidate_map(case)
            writer.writerow(
                {
                    "sample_label": case["sample_label"],
                    "case_id": case["case_id"],
                    "split": case["split"],
                    "M_inf": case["M_inf"],
                    "alpha_deg": case["alpha_deg"],
                    "domain": case["domain"],
                    "normalized_box_distance": case["normalized_box_distance"],
                    "best_strategy": case["best_strategy"],
                    "best_K": case["best_K"],
                    "best_primary_area_weighted_cell_rmse": case[
                        "best_primary_area_weighted_cell_rmse"
                    ],
                    "second_best_strategy": case["second_best_strategy"],
                    "decision_margin_second_over_best": case[
                        "decision_margin_second_over_best"
                    ],
                    "nn_only_K": candidates["nn_only"]["K"],
                    "nn_only_primary_area_weighted_cell_rmse": candidates["nn_only"][
                        "primary_area_weighted_cell_rmse"
                    ],
                    "nn_refine_best_K": candidates["nn_refine"]["K"],
                    "nn_refine_best_primary_area_weighted_cell_rmse": candidates[
                        "nn_refine"
                    ]["primary_area_weighted_cell_rmse"],
                    "fs_cfd_best_K": candidates["fs_cfd"]["K"],
                    "fs_cfd_best_primary_area_weighted_cell_rmse": candidates[
                        "fs_cfd"
                    ]["primary_area_weighted_cell_rmse"],
                }
            )


def annotate_samples(axis: mpl.axes.Axes, cases: list[dict[str, Any]]) -> None:
    # Frozen offsets were visually audited for this exact 30-point design.
    offsets = {
        "S01": (-20, 5), "S02": (5, -12), "S03": (-2, -14),
        "S04": (5, 5), "S05": (-23, -12), "S06": (5, -12),
        "S07": (-22, 5), "S08": (-22, -12), "S09": (5, 5),
        "S10": (5, -12), "S11": (-22, 5), "S12": (-22, -12),
        "S13": (5, 5), "S14": (5, -12), "S15": (-22, 5),
        "S16": (5, 5), "S17": (5, -12), "S18": (5, -12),
        "S19": (5, 5), "S20": (-22, -12), "S21": (5, 5),
        "S22": (5, -12), "S23": (-22, 5), "S24": (5, -12),
        "S25": (5, 5), "S26": (-24, -13), "S27": (-22, 5),
        "S28": (5, -13), "S29": (5, 5), "S30": (5, -12),
    }
    for case in cases:
        axis.annotate(
            case["sample_label"],
            (case["M_inf"], case["alpha_deg"]),
            xytext=offsets[case["sample_label"]],
            textcoords="offset points",
            fontsize=6.5,
            color="#2F2F2F",
            bbox={
                "boxstyle": "round,pad=0.08",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.62,
            },
            zorder=5,
        )


def add_common_axis_elements(axis: mpl.axes.Axes) -> None:
    axis.add_patch(
        Rectangle(
            (0.65, 0.0),
            0.15,
            5.0,
            fill=False,
            edgecolor="#3D3D3D",
            linewidth=1.4,
            linestyle="--",
            zorder=1,
        )
    )
    axis.text(
        0.652,
        4.86,
        "Training box",
        ha="left",
        va="top",
        fontsize=8,
        color="#3D3D3D",
    )
    axis.set_xlim(0.565, 0.842)
    axis.set_ylim(-0.15, 7.05)
    axis.set_xlabel(r"Freestream Mach number, $M_\infty$")
    axis.set_ylabel(r"Angle of attack, $\alpha$ (deg)")
    axis.grid(True, color="#D9D9D9", linewidth=0.55, alpha=0.75, zorder=0)
    axis.set_axisbelow(True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="T16_sampled_strategy_map")
    args = parser.parse_args()
    summary_path = args.summary.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    if summary.get("status") != "complete" or int(summary.get("case_count", -1)) != 30:
        raise RuntimeError("summary must be complete with exactly 30 cases")
    contract = summary.get("interpretation_contract", {})
    if not contract.get("describes_evaluated_points_only") or contract.get(
        "interpolation", True
    ):
        raise RuntimeError("summary does not carry the no-interpolation contract")
    cases = list(summary["cases"])
    if len({case["sample_label"] for case in cases}) != 30:
        raise RuntimeError("sample labels are not unique")

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 5.05), constrained_layout=True)

    for domain, marker in DOMAIN_MARKERS.items():
        for strategy in STRATEGY_ORDER:
            rows = [
                case
                for case in cases
                if case["domain"] == domain and case["best_strategy"] == strategy
            ]
            if not rows:
                continue
            axes[0].scatter(
                [row["M_inf"] for row in rows],
                [row["alpha_deg"] for row in rows],
                s=68,
                marker=marker,
                facecolor=STRATEGY_COLORS[strategy],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
    axes[0].set_title("(a) Lowest-error strategy at evaluated points")
    annotate_samples(axes[0], cases)
    add_common_axis_elements(axes[0])

    margins = [float(case["decision_margin_second_over_best"]) for case in cases]
    margin_min = min(margins)
    margin_max = max(margins)
    if margin_min < 1.0:
        raise RuntimeError(f"decision margin below one: {margin_min}")
    if margin_max <= margin_min:
        margin_max = margin_min + 1.0e-9
    norm = mpl.colors.LogNorm(vmin=margin_min, vmax=margin_max)
    cmap = mpl.colormaps["Blues"]
    for domain, marker in DOMAIN_MARKERS.items():
        rows = [case for case in cases if case["domain"] == domain]
        if not rows:
            continue
        axes[1].scatter(
            [row["M_inf"] for row in rows],
            [row["alpha_deg"] for row in rows],
            c=[row["decision_margin_second_over_best"] for row in rows],
            cmap=cmap,
            norm=norm,
            s=68,
            marker=marker,
            edgecolor="#333333",
            linewidth=0.55,
            zorder=3,
        )
    axes[1].set_title("(b) Decision margin (second-best / best RMSE)")
    annotate_samples(axes[1], cases)
    add_common_axis_elements(axes[1])
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = figure.colorbar(scalar, ax=axes[1], pad=0.02, fraction=0.047)
    colorbar.set_label("RMSE ratio (log color scale)")

    strategy_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=STRATEGY_COLORS[strategy],
            markeredgecolor="white",
            markersize=7,
            label=STRATEGY_LABELS[strategy],
        )
        for strategy in STRATEGY_ORDER
    ]
    domain_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="none",
            markerfacecolor="#BDBDBD",
            markeredgecolor="#333333",
            markersize=7,
            label=DOMAIN_LABELS[domain],
        )
        for domain, marker in DOMAIN_MARKERS.items()
    ]
    legend_strategy = axes[0].legend(
        handles=strategy_handles,
        title="Best strategy",
        loc="upper left",
        frameon=True,
        framealpha=0.95,
    )
    axes[0].add_artist(legend_strategy)
    axes[1].legend(
        handles=domain_handles,
        title="Input-domain group",
        loc="upper right",
        frameon=True,
        framealpha=0.95,
    )

    figure.suptitle(
        "T16 sampled strategy map across 30 independently converged reference cases",
        fontsize=11,
    )
    png_path = output_dir / f"{args.stem}.png"
    pdf_path = output_dir / f"{args.stem}.pdf"
    csv_path = output_dir / f"{args.stem}_data.csv"
    manifest_path = output_dir / f"{args.stem}_figure_manifest.json"
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    write_table(csv_path, cases)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "title": (
            "T16 sampled strategy map across 30 independently converged "
            "reference cases"
        ),
        "source_summary": {
            "path": str(summary_path),
            "sha256": sha256_file(summary_path),
        },
        "case_count": 30,
        "visual_contract": {
            "sampled_points_only": True,
            "interpolation": False,
            "voronoi": False,
            "contours": False,
            "inferred_decision_boundary": False,
            "marker_shape_encodes_domain_group": True,
            "left_color_encodes_best_strategy": True,
            "right_color_encodes_decision_margin": True,
        },
        "artifacts": [
            {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in (png_path, pdf_path, csv_path)
        ],
        "code": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
