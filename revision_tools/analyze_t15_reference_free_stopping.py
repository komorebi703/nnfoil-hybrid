#!/usr/bin/env python3
"""T15: compare post-hoc SU2-error K* with reference-free stopping proxies.

The script is intentionally analysis-only.  It reads the archived T13
NN-direct route results plus, when supplied, the two T15 history-completion
routes; it does not run the finite-volume solver.

Chart contract
--------------
Question:
    Do residual or lift-history criteria locate the SU2-relative error
    optimum K* closely enough to be an operational stopping rule?
Takeaway tested:
    K* is a post-hoc diagnostic.  A proxy is useful only if it tracks K*
    consistently across the audited cases, including all four U-shaped
    high-Mach/high-angle cases called out in the revision plan.
Form:
    Horizontal multi-marker comparison by case, logarithmic iteration axis.
Palette:
    Blue for K*, orange for CL stagnation, olive for residual stagnation,
    neutral grey for the frozen joint convergence gate.  Marker shape and
    fill duplicate color distinctions.
Outputs:
    Audit JSON, case CSV, sensitivity CSV, 300-dpi PNG, and vector PDF.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


T13_CASES = (
    "wassing_a",
    "wassing_b",
    "wassing_c",
    "wassing_d",
    "ood_highA_1",
    "ood_lowM_1",
)
T15_PRIMARY_CASES = (
    "ood_highM_2",
    "ood_highM_4",
)
T15_REMAINING_CASES = (
    "ood_highM_3",
    "ood_highA_3",
)
CASES = T13_CASES + T15_PRIMARY_CASES + T15_REMAINING_CASES
FOCUS_U_SHAPE_CASES = (
    "ood_highM_2",
    "ood_highM_3",
    "ood_highM_4",
    "ood_highA_3",
)
ROUTE = "nn_direct_cfl030"

# Frozen T06 acceptance quantities, reused without case-wise tuning.
WINDOW = 1000
RESIDUAL_GATE = 1.0e-3
CL_REL_RANGE_GATE = 2.0e-3
CL_REL_CHANGE_GATE = 1.0e-3
CL_ABS_RANGE_GATE = 2.0e-5
CL_ABS_CHANGE_GATE = 1.0e-5

# Residual-stagnation sensitivity grid.  The middle pair is the displayed
# proxy; the other two pairs test whether the conclusion depends on it.
RESIDUAL_STALL_SENSITIVITY = (
    (0.02, 0.01),
    (0.05, 0.02),
    (0.10, 0.05),
)
DISPLAYED_RESIDUAL_STALL = (0.05, 0.02)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def concatenate_history(route_dir: Path, route_result: dict[str, Any]) -> dict[str, np.ndarray]:
    fields = ("R_norm", "CL", "CD", "rho_floor_activations", "p_floor_activations", "nonfinite_values")
    combined: dict[str, list[float]] = {field: [] for field in fields}
    global_k: list[int] = []
    history_files: list[dict[str, Any]] = []

    expected_start = 0
    for segment in route_result["segments"]:
        start = int(segment["start_k"])
        end = int(segment["end_k"])
        if start != expected_start:
            raise ValueError(f"non-contiguous segment: expected {expected_start}, found {start}")
        history_path = route_dir / Path(segment["history_path"]).name
        if not history_path.exists():
            raise FileNotFoundError(history_path)
        if sha256(history_path) != segment["history_sha256"]:
            raise ValueError(f"history SHA mismatch: {history_path}")
        history = read_json_gz(history_path)
        count = end - start
        if len(history["R_norm"]) != count:
            raise ValueError(f"history length mismatch: {history_path}")
        global_k.extend(range(start + 1, end + 1))
        for field in fields:
            combined[field].extend(history[field])
        history_files.append(
            {
                "path": str(history_path),
                "sha256": segment["history_sha256"],
                "iterations": count,
            }
        )
        expected_start = end

    result = {key: np.asarray(value, dtype=float) for key, value in combined.items()}
    result["K"] = np.asarray(global_k, dtype=int)
    result["history_files"] = history_files  # type: ignore[assignment]
    return result


def first_true(mask: np.ndarray, k: np.ndarray) -> int | None:
    indices = np.flatnonzero(mask)
    return int(k[indices[0]]) if indices.size else None


def rolling_proxy_points(history: dict[str, np.ndarray]) -> dict[str, Any]:
    k = history["K"]
    residual = history["R_norm"]
    cl = history["CL"]
    n = len(k)
    cl_ok = np.zeros(n, dtype=bool)
    residual_gate_ok = residual < RESIDUAL_GATE
    residual_stall_masks: dict[str, np.ndarray] = {}

    for end_idx in range(WINDOW - 1, n):
        sl = slice(end_idx - WINDOW + 1, end_idx + 1)
        cl_window = cl[sl]
        cl_mean = float(np.mean(cl_window))
        cl_range = float(np.max(cl_window) - np.min(cl_window))
        cl_change = float(abs(cl_window[-1] - cl_window[0]))
        cl_scale = max(abs(cl_mean), 1.0e-12)
        cl_ok[end_idx] = (
            (cl_range / cl_scale < CL_REL_RANGE_GATE or cl_range < CL_ABS_RANGE_GATE)
            and (cl_change / cl_scale < CL_REL_CHANGE_GATE or cl_change < CL_ABS_CHANGE_GATE)
        )

    for range_gate, change_gate in RESIDUAL_STALL_SENSITIVITY:
        mask = np.zeros(n, dtype=bool)
        for end_idx in range(WINDOW - 1, n):
            sl = slice(end_idx - WINDOW + 1, end_idx + 1)
            values = residual[sl]
            scale = max(abs(float(np.mean(values))), 1.0e-12)
            rel_range = float(np.max(values) - np.min(values)) / scale
            rel_change = abs(float(values[-1] - values[0])) / scale
            mask[end_idx] = rel_range < range_gate and rel_change < change_gate
        residual_stall_masks[f"range_{range_gate:g}_change_{change_gate:g}"] = mask

    display_key = (
        f"range_{DISPLAYED_RESIDUAL_STALL[0]:g}_"
        f"change_{DISPLAYED_RESIDUAL_STALL[1]:g}"
    )
    residual_stall_k = first_true(residual_stall_masks[display_key], k)
    cl_k = first_true(cl_ok, k)
    residual_gate_k = first_true(residual_gate_ok, k)
    joint_k = first_true(cl_ok & residual_gate_ok, k)
    sensitivity = {
        key: first_true(mask, k) for key, mask in residual_stall_masks.items()
    }
    return {
        "cl_stagnation_k": cl_k,
        "residual_gate_k": residual_gate_k,
        "joint_convergence_k": joint_k,
        "residual_stagnation_k": residual_stall_k,
        "residual_stagnation_sensitivity": sensitivity,
        "final_residual": float(residual[-1]),
        "min_residual": float(np.min(residual)),
        "final_cl": float(cl[-1]),
    }


def ratio_or_none(proxy: int | None, optimum: int) -> float | None:
    if proxy is None:
        return None
    return float((proxy + 1) / (optimum + 1))


def within_factor(proxy: int | None, optimum: int, factor: float) -> bool:
    ratio = ratio_or_none(proxy, optimum)
    return bool(ratio is not None and 1.0 / factor <= ratio <= factor)


def plot_alignment(rows: list[dict[str, Any]], output_png: Path, output_pdf: Path) -> None:
    import matplotlib.pyplot as plt

    labels = [row["case_id"].replace("wassing_", "Wassing ").replace("ood_", "OOD ") for row in rows]
    y = np.arange(len(rows))
    colors = {
        "K_star": "#2457A6",
        "cl_stagnation_k": "#D97706",
        "residual_stagnation_k": "#708238",
        "joint_convergence_k": "#6B7280",
    }
    markers = {
        "K_star": "*",
        "cl_stagnation_k": "o",
        "residual_stagnation_k": "s",
        "joint_convergence_k": "D",
    }
    labels_legend = {
        "K_star": r"Post-hoc $K^\star$ (uses SU2)",
        "cl_stagnation_k": "CL stagnation (reference-free)",
        "residual_stagnation_k": "Residual stagnation (reference-free)",
        "joint_convergence_k": "Frozen residual+CL convergence gate",
    }

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for index, row in enumerate(rows):
        budget = int(row["budget_k"])
        ax.hlines(index, 1, budget + 1, color="#E5E7EB", linewidth=1.0, zorder=0)

    for key in ("K_star", "cl_stagnation_k", "residual_stagnation_k", "joint_convergence_k"):
        xs: list[float] = []
        ys: list[float] = []
        for index, row in enumerate(rows):
            value = row[key]
            if value is not None:
                xs.append(float(value + 1))
                ys.append(float(index))
        if xs:
            ax.scatter(
                xs,
                ys,
                s=95 if key == "K_star" else 48,
                marker=markers[key],
                facecolors=colors[key] if key != "joint_convergence_k" else "none",
                edgecolors=colors[key],
                linewidths=1.2,
                label=labels_legend[key],
                zorder=3,
            )

    # Mark proxy criteria not reached within the frozen budget.
    for index, row in enumerate(rows):
        missing = sum(
            row[key] is None
            for key in ("cl_stagnation_k", "residual_stagnation_k", "joint_convergence_k")
        )
        if missing:
            ax.text(
                row["budget_k"] + 1,
                index + 0.28,
                f"{missing} NR",
                fontsize=7.5,
                color="#6B7280",
                ha="right",
                va="bottom",
            )

    ax.set_xscale("log")
    ax.set_xlim(1, max(row["budget_k"] for row in rows) * 1.25 + 1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Solver iteration K (K+1 shown on log scale)")
    ax.set_title("Post-hoc error optimum versus reference-free stopping proxies", loc="left", pad=24)
    ax.text(
        0.0,
        1.03,
        "Ten audited NN-direct routes; NR = criterion not reached within frozen budget",
        transform=ax.transAxes,
        fontsize=9,
        color="#4B5563",
        ha="left",
    )
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.18, right=0.98, top=0.84, bottom=0.24)
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--t13-root", type=Path, required=True)
    parser.add_argument(
        "--t15-primary-root",
        type=Path,
        help="T15 root containing ood_highM_2 and ood_highM_4 full histories",
    )
    parser.add_argument(
        "--t15-remaining-root",
        type=Path,
        help="T15 root containing ood_highM_3 and ood_highA_3 full histories",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    history_artifacts: list[dict[str, Any]] = []

    for case_id in CASES:
        if case_id in T15_PRIMARY_CASES:
            if args.t15_primary_root is None:
                raise ValueError(
                    f"--t15-primary-root is required for the completed case {case_id}"
                )
            source_root = args.t15_primary_root
        elif case_id in T15_REMAINING_CASES:
            if args.t15_remaining_root is None:
                raise ValueError(
                    f"--t15-remaining-root is required for the completed case {case_id}"
                )
            source_root = args.t15_remaining_root
        else:
            source_root = args.t13_root
        route_dir = source_root / case_id / ROUTE
        route_path = route_dir / "route_result.json"
        route_result = read_json(route_path)
        if route_result["status"] != "passed":
            raise ValueError(f"{case_id} route is not passed")
        history = concatenate_history(route_dir, route_result)
        points = route_result["points"]
        optimum = min(points, key=lambda point: float(point["rmse_total"]))
        proxy = rolling_proxy_points(history)
        row = {
            "case_id": case_id,
            "profile": "wassing" if case_id.startswith("wassing") else "ood",
            "K_star": int(optimum["K"]),
            "rmse_star": float(optimum["rmse_total"]),
            "budget_k": int(points[-1]["K"]),
            **proxy,
        }
        for key in ("cl_stagnation_k", "residual_stagnation_k", "joint_convergence_k"):
            row[f"{key}_ratio_to_K_star"] = ratio_or_none(row[key], row["K_star"])
            row[f"{key}_within_factor_2"] = within_factor(row[key], row["K_star"], 2.0)
        rows.append(row)
        history_artifacts.extend(history["history_files"])  # type: ignore[arg-type]

    sensitivity_rows: list[dict[str, Any]] = []
    for row in rows:
        for criterion, value in row["residual_stagnation_sensitivity"].items():
            sensitivity_rows.append(
                {
                    "case_id": row["case_id"],
                    "criterion": criterion,
                    "K_star": row["K_star"],
                    "proxy_k": value,
                    "within_factor_2": within_factor(value, row["K_star"], 2.0),
                }
            )

    proxy_keys = ("cl_stagnation_k", "residual_stagnation_k", "joint_convergence_k")
    aggregate = {}
    for key in proxy_keys:
        reached = [row for row in rows if row[key] is not None]
        aggregate[key] = {
            "reached_count": len(reached),
            "case_count": len(rows),
            "within_factor_2_count": sum(row[f"{key}_within_factor_2"] for row in rows),
            "before_K_star_count": sum(
                row[key] is not None and row[key] < row["K_star"] for row in rows
            ),
            "after_K_star_count": sum(
                row[key] is not None and row[key] > row["K_star"] for row in rows
            ),
            "equal_K_star_count": sum(row[key] == row["K_star"] for row in rows),
        }

    sensitivity_aggregate: dict[str, Any] = {}
    for criterion in sorted({row["criterion"] for row in sensitivity_rows}):
        subset = [row for row in sensitivity_rows if row["criterion"] == criterion]
        sensitivity_aggregate[criterion] = {
            "reached_count": sum(row["proxy_k"] is not None for row in subset),
            "within_factor_2_count": sum(row["within_factor_2"] for row in subset),
        }

    csv_path = args.output_dir / "T15_reference_free_stopping_cases.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "profile",
                "K_star",
                "rmse_star",
                "budget_k",
                "cl_stagnation_k",
                "residual_stagnation_k",
                "residual_gate_k",
                "joint_convergence_k",
                "final_residual",
                "min_residual",
                "final_cl",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    sensitivity_path = args.output_dir / "T15_residual_stagnation_sensitivity.csv"
    with sensitivity_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sensitivity_rows[0]))
        writer.writeheader()
        writer.writerows(sensitivity_rows)

    png_path = args.output_dir / "T15_Kstar_proxy_alignment.png"
    pdf_path = args.output_dir / "T15_Kstar_proxy_alignment.pdf"
    if not args.skip_plot:
        plot_alignment(rows, png_path, pdf_path)

    audit = {
        "schema_version": "T15-reference-free-stopping-v1",
        "status": "passed",
        "purpose": "R1-9 post-hoc K-star versus reference-free proxy audit",
        "source": {
            "t13_root": str(args.t13_root),
            "t15_primary_root": str(args.t15_primary_root),
            "t15_remaining_root": str(args.t15_remaining_root),
            "route": ROUTE,
            "cases": list(CASES),
            "focus_u_shape_cases": list(FOCUS_U_SHAPE_CASES),
            "history_files_checked": len(history_artifacts),
            "history_total_iterations": sum(item["iterations"] for item in history_artifacts),
        },
        "criteria": {
            "window_iterations": WINDOW,
            "residual_absolute_gate": RESIDUAL_GATE,
            "CL_relative_range_gate": CL_REL_RANGE_GATE,
            "CL_relative_change_gate": CL_REL_CHANGE_GATE,
            "CL_absolute_range_gate": CL_ABS_RANGE_GATE,
            "CL_absolute_change_gate": CL_ABS_CHANGE_GATE,
            "displayed_residual_stagnation": {
                "relative_range_gate": DISPLAYED_RESIDUAL_STALL[0],
                "relative_endpoint_change_gate": DISPLAYED_RESIDUAL_STALL[1],
            },
            "residual_stagnation_sensitivity": [
                {"relative_range_gate": pair[0], "relative_endpoint_change_gate": pair[1]}
                for pair in RESIDUAL_STALL_SENSITIVITY
            ],
        },
        "rows": rows,
        "aggregate": aggregate,
        "sensitivity_aggregate": sensitivity_aggregate,
        "interpretation_rule": (
            "A reference-free proxy is not treated as operationally tracking K* "
            "unless it is reached and lies within a factor of two of K* on most cases."
        ),
        "artifacts": {},
    }
    artifact_paths = [csv_path, sensitivity_path]
    if not args.skip_plot:
        artifact_paths.extend([png_path, pdf_path])
    for path in artifact_paths:
        audit["artifacts"][path.name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    audit_path = args.output_dir / "T15_reference_free_stopping_audit.json"
    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)

    print(json.dumps({"status": "passed", "aggregate": aggregate}, indent=2))
    print(f"audit={audit_path}")


if __name__ == "__main__":
    main()
