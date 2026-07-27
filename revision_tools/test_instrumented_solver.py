#!/usr/bin/env python3
"""Smoke-test the reviewer-revision solver diagnostics on the baseline mesh."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def find_project_root() -> Path:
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
        raise FileNotFoundError("set NNFOIL_PROJECT_ROOT to the project root")
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver-module", default="solver_runner")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--history-prefix")
    args = parser.parse_args()

    root = find_project_root()
    solver_code_dir = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    sys.path.insert(0, str(solver_code_dir))
    solver_core = importlib.import_module("solver_core")
    solver_runner = importlib.import_module(args.solver_module)

    grid_info = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    coords = grid_info["x_coords"].detach().cpu().numpy()
    xx = np.r_[coords[:, :, 0], coords[:1, :, 0]]
    yy = np.r_[coords[:, :, 1], coords[:1, :, 1]]
    geom = solver_core.compute_cell_geometry_torch(xx, yy, device=args.device)
    initial = solver_runner.make_freestream_init(
        geom, Ma=0.70, alpha_deg=4.0, gamma=1.4
    )
    _, history = solver_runner.run_solver(
        initial,
        geom,
        Ma=0.70,
        alpha_deg=4.0,
        gamma=1.4,
        CFL=0.3,
        max_iter=args.iterations,
        tol=0.0,
        use_muscl=False,
        log_every=1,
        check_physical=True,
        positivity_floor=1.0e-6,
        apply_floors=True,
        verbose=False,
    )
    required_series = (
        "R_norm",
        "CL",
        "CD",
        "rho_min_rk_pre_floor",
        "p_min_rk_pre_floor",
        "rho_floor_activations",
        "p_floor_activations",
        "nonfinite_values",
    )
    for key in required_series:
        if len(history[key]) != args.iterations:
            raise AssertionError(f"{key} has {len(history[key])} records")
    if history["total_rho_floor_activations"] != 0:
        raise AssertionError("unexpected density-floor activation on freestream")
    if history["total_p_floor_activations"] != 0:
        raise AssertionError("unexpected pressure-floor activation on freestream")
    exported_history = None
    if args.history_prefix:
        exported_history = solver_runner.save_solver_history(
            history, args.history_prefix
        )
        for path in exported_history.values():
            if not Path(path).is_file():
                raise AssertionError(f"history export missing: {path}")

    synthetic = torch.ones((2, 2, 4), device=args.device)
    synthetic[0, 0, 0] = -0.25
    synthetic[1, 1, 3] = 0.0
    clamped, diagnostics = solver_runner.apply_positivity_floors(
        synthetic, floor=1.0e-6
    )
    if diagnostics["rho_floor_activations"] != 1:
        raise AssertionError("synthetic density activation was not counted")
    if diagnostics["p_floor_activations"] != 1:
        raise AssertionError("synthetic pressure activation was not counted")
    if not np.isclose(float(clamped[..., 0].min()), 1.0e-6, rtol=1.0e-6):
        raise AssertionError("density floor was not applied")
    if not np.isclose(float(clamped[..., 3].min()), 1.0e-6, rtol=1.0e-6):
        raise AssertionError("pressure floor was not applied")

    summary = {
        "status": "passed",
        "solver_module": args.solver_module,
        "device": args.device,
        "iterations": args.iterations,
        "history_keys_checked": list(required_series),
        "freestream": {
            "total_rho_floor_activations": history[
                "total_rho_floor_activations"
            ],
            "total_p_floor_activations": history["total_p_floor_activations"],
            "min_rho_pre_floor": history["min_rho_pre_floor"],
            "min_p_pre_floor": history["min_p_pre_floor"],
            "final_CL": history["final_CL"],
            "final_CD": history["final_CD"],
            "final_R_norm": history["final_R_norm"],
        },
        "synthetic_activation_test": diagnostics,
        "exported_history": exported_history,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
