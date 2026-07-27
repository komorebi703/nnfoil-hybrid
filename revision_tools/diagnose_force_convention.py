#!/usr/bin/env python3
"""Audit wall ordering and pressure-force conventions against SU2 histories.

This is a read-only diagnostic used during reviewer-revision task T04.  It
loads the four processed Wassing reference cases, reconstructs pressure-only
force coefficients from the nodal wall Cp values, and compares them with the
last row of each corresponding SU2 history CSV.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from revision_metrics import (
    cell_areas_from_coordinates,
    detect_shock_position,
    pressure_force_coefficients,
)


CASES = ("wassing_a", "wassing_b", "wassing_c", "wassing_d")


def final_su2_coefficients(history_path: Path) -> dict[str, float]:
    with history_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    if not rows:
        raise ValueError(f"empty SU2 history: {history_path}")
    last = {key.strip().strip('"'): value for key, value in rows[-1].items()}
    return {
        "CL": float(last["CL"]),
        "CD": float(last["CD"]),
        "CFx": float(last["CFx"]),
        "CFy": float(last["CFy"]),
        "Outer_Iter": int(last["Outer_Iter"]),
    }


def main() -> None:
    script_path = Path(__file__).resolve()
    candidates = [
        Path(os.environ["NNFOIL_PROJECT_ROOT"]).resolve()
        if os.environ.get("NNFOIL_PROJECT_ROOT")
        else None,
        script_path.parents[1],
        script_path.parents[2],
    ]
    root = next(
        (
            path
            for path in candidates
            if path is not None and (path / "data" / "processed").is_dir()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError(
            "could not locate project root containing data/processed; set "
            "NNFOIL_PROJECT_ROOT"
        )
    report: dict[str, object] = {"cases": {}}
    grid_info = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    coords = grid_info["x_coords"]
    cell_area = cell_areas_from_coordinates(coords)
    solver_code_dir = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    sys.path.insert(0, str(solver_code_dir))
    from solver_core import compute_cell_geometry_torch

    coords_np = coords.detach().cpu().numpy()
    xx = np.r_[coords_np[:, :, 0], coords_np[:1, :, 0]]
    yy = np.r_[coords_np[:, :, 1], coords_np[:1, :, 1]]
    solver_geom = compute_cell_geometry_torch(xx, yy, device="cpu")
    solver_area = solver_geom["area"].detach().cpu().numpy()
    area_delta = cell_area - solver_area
    area_percentiles = np.percentile(cell_area, [0, 0.1, 1, 50, 99, 99.9, 100])
    report["mesh"] = {
        "node_shape": list(coords.shape),
        "cell_shape": list(cell_area.shape),
        "area_min": float(cell_area.min()),
        "area_max": float(cell_area.max()),
        "area_dynamic_range": float(cell_area.max() / cell_area.min()),
        "area_sum": float(cell_area.sum()),
        "area_percentiles_0_0p1_1_50_99_99p9_100": [
            float(value) for value in area_percentiles
        ],
        "max_abs_delta_vs_solver_geometry": float(np.max(np.abs(area_delta))),
        "max_rel_delta_vs_solver_geometry": float(
            np.max(np.abs(area_delta) / solver_area)
        ),
    }
    for case_id in CASES:
        pt_path = root / "data" / "processed" / "val_wassing" / f"{case_id}.pt"
        history_path = (
            root / "data" / "val_wassing" / case_id / f"history_{case_id}.csv"
        )
        sample = torch.load(pt_path, map_location="cpu", weights_only=False)
        cp = sample["cp"]
        alpha_deg = float(sample["alpha_deg"])
        reconstructed = pressure_force_coefficients(
            cp[:, 0], coords[:, 0, 0], coords[:, 0, 1], alpha_deg
        )
        shock = detect_shock_position(
            cp[:, 0], coords[:, 0, 0], coords[:, 0, 1], alpha_deg
        )
        su2 = final_su2_coefficients(history_path)
        delta = {
            key: reconstructed[key] - su2[key]
            for key in ("CL", "CD", "CFx", "CFy")
        }
        case_report = {
            "M_inf": float(torch.as_tensor(sample["M_inf"]).item()),
            "alpha_deg": alpha_deg,
            "wall_points": int(coords.shape[0]),
            "x_range": [
                float(coords[:, 0, 0].min()),
                float(coords[:, 0, 0].max()),
            ],
            "y_range": [
                float(coords[:, 0, 1].min()),
                float(coords[:, 0, 1].max()),
            ],
            "reconstructed": reconstructed,
            "shock_detector": shock,
            "su2_history_final": su2,
            "reconstructed_minus_su2": delta,
        }
        report["cases"][case_id] = case_report

    cl_abs = [
        abs(case["reconstructed_minus_su2"]["CL"])
        for case in report["cases"].values()
    ]
    cd_abs = [
        abs(case["reconstructed_minus_su2"]["CD"])
        for case in report["cases"].values()
    ]
    report["summary"] = {
        "max_abs_delta_CL": max(cl_abs),
        "max_abs_delta_CD": max(cd_abs),
        "note": (
            "Differences include SU2 force-definition and discrete "
            "surface-export conventions; this audit determines whether the "
            "same pressure integration is sufficiently close for comparative "
            "NN/hybrid/SU2 post-processing."
        ),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
