#!/usr/bin/env python3
"""Consolidate and plot the four-case T08 matched-SU2 restart sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASES = ("wassing_a", "wassing_b", "wassing_c", "wassing_d")
DISPLAY = {
    "wassing_a": "Wassing (a)",
    "wassing_b": "Wassing (b)",
    "wassing_c": "Wassing (c)",
    "wassing_d": "Wassing (d)",
}
CHECKPOINTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)


def load_case(evidence_root: Path, case_id: str) -> dict[int, dict]:
    paths = [evidence_root / f"T08_{case_id}_unified_metrics.json"]
    if case_id == "wassing_a":
        paths.append(
            evidence_root / "T08_wassing_a_unified_metrics_K500.json"
        )
    checkpoints: dict[int, dict] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for checkpoint, value in payload["checkpoints"].items():
            checkpoints[int(checkpoint)] = value
    missing = sorted(set(CHECKPOINTS) - set(checkpoints))
    if missing:
        raise KeyError(f"{case_id}: missing checkpoints {missing}")
    return checkpoints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = {}
    for case_id in CASES:
        checkpoints = load_case(args.evidence_root, case_id)
        cases[case_id] = checkpoints
        for checkpoint in CHECKPOINTS:
            value = checkpoints[checkpoint]
            field = value["field_metrics"]
            engineering = value["engineering_metrics"]
            rows.append(
                {
                    "case_id": case_id,
                    "K": checkpoint,
                    "uniform_node_rmse": field["uniform_node"]["rmse"],
                    "uniform_cell_rmse": field["uniform_cell"]["rmse"],
                    "area_weighted_cell_rmse": field["area_weighted_cell"][
                        "rmse"
                    ],
                    "cp_full_rmse": engineering["cp_full_rmse"],
                    "abs_CL_error": engineering["abs_CL_error"],
                    "abs_CD_error": engineering["abs_CD_error"],
                    "abs_shock_location_error": engineering[
                        "abs_shock_location_error"
                    ],
                }
            )

    csv_path = args.output_root / "T08_four_case_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "status": "passed",
        "checkpoint_definition": (
            "Each K>0 is an independent SU2 run initialized from the same "
            "neural restart; early stopping is disabled."
        ),
        "cases": {},
    }
    for case_id in CASES:
        case_rows = [row for row in rows if row["case_id"] == case_id]
        baseline = next(row for row in case_rows if row["K"] == 0)
        best_area = min(case_rows, key=lambda row: row["area_weighted_cell_rmse"])
        best_node = min(case_rows, key=lambda row: row["uniform_node_rmse"])
        best_cp = min(case_rows, key=lambda row: row["cp_full_rmse"])
        best_cl = min(case_rows, key=lambda row: row["abs_CL_error"])
        k500 = next(row for row in case_rows if row["K"] == 500)
        summary["cases"][case_id] = {
            "K0": baseline,
            "best_area_weighted_cell_rmse": {
                **best_area,
                "reduction_from_K0_percent": 100.0
                * (
                    1.0
                    - best_area["area_weighted_cell_rmse"]
                    / baseline["area_weighted_cell_rmse"]
                ),
            },
            "best_uniform_node_rmse": {
                **best_node,
                "reduction_from_K0_percent": 100.0
                * (
                    1.0
                    - best_node["uniform_node_rmse"]
                    / baseline["uniform_node_rmse"]
                ),
            },
            "best_cp_full_rmse": best_cp,
            "best_abs_CL_error": best_cl,
            "K500": k500,
        }

    summary_path = args.output_root / "T08_four_case_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    blue = "#2F6B9A"
    orange = "#D97732"
    ink = "#252B33"
    grid = "#D9DEE5"
    positions = np.arange(len(CHECKPOINTS))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.7), sharex=True)
    for axis, case_id in zip(axes.flat, CASES):
        case_rows = [row for row in rows if row["case_id"] == case_id]
        area = np.asarray(
            [row["area_weighted_cell_rmse"] for row in case_rows]
        )
        node = np.asarray([row["uniform_node_rmse"] for row in case_rows])
        axis.plot(
            positions,
            area,
            color=blue,
            linewidth=2.2,
            marker="o",
            markersize=5.2,
            label="Area-weighted cell RMSE",
        )
        axis.plot(
            positions,
            node,
            color=orange,
            linewidth=2.0,
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            markeredgewidth=1.4,
            markersize=5.0,
            label="Uniform-node RMSE",
        )
        area_best = int(np.argmin(area))
        node_best = int(np.argmin(node))
        axis.scatter(
            positions[area_best],
            area[area_best],
            s=78,
            facecolors="none",
            edgecolors=blue,
            linewidths=1.8,
            zorder=4,
        )
        axis.scatter(
            positions[node_best],
            node[node_best],
            s=78,
            facecolors="none",
            edgecolors=orange,
            linewidths=1.8,
            zorder=4,
        )
        axis.set_title(DISPLAY[case_id], loc="left", color=ink, fontsize=12)
        axis.set_yscale("log")
        axis.grid(axis="y", color=grid, linewidth=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#8A949F")
        axis.spines["bottom"].set_color("#8A949F")
        axis.tick_params(colors="#4E5965", labelsize=9)

    for axis in axes[:, 0]:
        axis.set_ylabel("RMSE", color=ink, fontsize=10)
    for axis in axes[-1, :]:
        axis.set_xlabel("Independent SU2 refinement iterations, K", color=ink)
        axis.set_xticks(positions)
        axis.set_xticklabels(CHECKPOINTS)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.918),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        "NN-initialized SU2 refinement across four Wassing cases",
        x=0.08,
        y=0.985,
        ha="left",
        fontsize=16,
        fontweight="semibold",
        color=ink,
    )
    fig.text(
        0.08,
        0.946,
        (
            "Log-scale RMSE; each K restarts independently from the same "
            "neural field. Rings mark the minimum of each metric."
        ),
        ha="left",
        va="top",
        fontsize=9.5,
        color="#59636E",
    )
    fig.tight_layout(rect=(0.04, 0.055, 0.99, 0.88), h_pad=2.0, w_pad=1.5)
    fig.text(
        0.08,
        0.012,
        "Source: unified T04 evaluation pipeline; Wassing validation cases.",
        ha="left",
        fontsize=8.5,
        color="#69737E",
    )

    for suffix in ("png", "pdf", "svg"):
        path = args.output_root / f"T08_four_case_matched_SU2.{suffix}"
        fig.savefig(path, dpi=300 if suffix == "png" else None)
    plt.close(fig)
    print(summary_path)
    print(csv_path)


if __name__ == "__main__":
    main()
