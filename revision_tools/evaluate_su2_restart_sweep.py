#!/usr/bin/env python3
"""Evaluate SU2 NN-restart checkpoints with the unified T04 metrics."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from revision_metrics import dual_grid_metrics, engineering_metrics


P_INF = 101325.0
T_INF = 288.15
R_GAS = 287.058
RHO_INF = P_INF / (R_GAS * T_INF)
V_SCALE = float(np.sqrt(P_INF / RHO_INF))
GAMMA = 1.4


def read_restart(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        rows = list(reader)
    point_ids = np.asarray([int(row["PointID"]) for row in rows])
    density = np.asarray([float(row["Density"]) for row in rows])
    momentum_x = np.asarray([float(row["Momentum_x"]) for row in rows])
    momentum_y = np.asarray([float(row["Momentum_y"]) for row in rows])
    energy = np.asarray([float(row["Energy"]) for row in rows])
    if not np.array_equal(point_ids, np.arange(point_ids.size)):
        raise ValueError(f"non-sequential PointID in {path}")
    u = momentum_x / density
    v = momentum_y / density
    pressure = (GAMMA - 1.0) * (
        energy - 0.5 * (momentum_x**2 + momentum_y**2) / density
    )
    primitives = np.stack(
        [
            density / RHO_INF,
            u / V_SCALE,
            v / V_SCALE,
            pressure / P_INF,
        ],
        axis=-1,
    )
    if not np.all(np.isfinite(primitives)):
        raise ValueError(f"non-finite primitives reconstructed from {path}")
    return point_ids, primitives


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
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--split", default="val_wassing")
    parser.add_argument("--initial-restart", type=Path, required=True)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = find_project_root()
    sys.path.insert(
        0,
        str(
            root / "data_generation"
            if (root / "data_generation" / "solver_core.py").is_file()
            else root
        ),
    )
    from solver_core import compute_cell_geometry_torch

    reference = torch.load(
        root / "data" / "processed" / args.split / f"{args.case_id}.pt",
        map_location="cpu",
        weights_only=False,
    )
    grid = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    idx_map = grid["idx_map"].detach().cpu().numpy()
    coords = grid["x_coords"].detach().cpu().numpy()
    xx = np.r_[coords[:, :, 0], coords[:1, :, 0]]
    yy = np.r_[coords[:, :, 1], coords[:1, :, 1]]
    cell_area = compute_cell_geometry_torch(xx, yy, device="cpu")["area"]
    ref_primitives = reference["primitives"].detach().cpu().numpy()
    ma = float(reference["M_inf"])
    alpha = float(reference["alpha_deg"])

    checkpoints = [(0, args.initial_restart)]
    checkpoints.extend(
        (
            int(path.parent.name.split("_", 1)[1]),
            path,
        )
        for path in sorted(args.sweep_root.glob("K_*/restart_refined.csv"))
    )
    results = {}
    for checkpoint, restart_path in checkpoints:
        _, primitives_by_id = read_restart(restart_path)
        predicted = primitives_by_id[idx_map]
        field = dual_grid_metrics(predicted, ref_primitives, cell_area)
        pred_cp_wall = (predicted[:, 0, 3] - 1.0) / (0.5 * GAMMA * ma**2)
        engineering = engineering_metrics(
            pred_cp_wall,
            reference["cp"][:, 0].detach().cpu().numpy(),
            coords[:, 0, 0],
            coords[:, 0, 1],
            alpha,
        )
        results[str(checkpoint)] = {
            "restart_path": str(restart_path),
            "field_metrics": field,
            "engineering_metrics": engineering,
            "primitive_min": {
                name: float(predicted[..., index].min())
                for index, name in enumerate(("rho", "u", "v", "p"))
            },
        }

    result = {
        "status": "passed",
        "case_id": args.case_id,
        "split": args.split,
        "M_inf": ma,
        "alpha_deg": alpha,
        "checkpoint_definition": (
            "Each K>0 is an independent SU2 run from the same K=0 NN restart; "
            "early stopping disabled."
        ),
        "checkpoints": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
