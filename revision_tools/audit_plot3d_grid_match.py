#!/usr/bin/env python3
"""Audit whether PLOT3D coordinate files match the processed NN grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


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


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, skiprows=1)
    if values.ndim != 2 or values.shape[0] % 2:
        raise ValueError(f"unexpected PLOT3D coordinate matrix: {values.shape}")
    half = values.shape[0] // 2
    return values[:half].T, values[half:].T


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh_x", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1.0e-12)
    args = parser.parse_args()

    root = find_project_root()
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    sys.path.append(str(code_root))
    from solver_core import compute_cell_geometry_torch

    grid_path = root / "data" / "processed" / "grid_info.pt"
    grid = torch.load(grid_path, map_location="cpu", weights_only=False)
    coords = grid["x_coords"].detach().cpu().numpy().astype(np.float64)
    if coords.ndim != 3 or coords.shape[-1] != 2:
        raise ValueError(f"unexpected processed-grid shape: {coords.shape}")

    records = []
    for mesh_path in args.mesh_x:
        xx_nodes, yy_nodes = load_plot3d(mesh_path)
        nodes = np.stack((xx_nodes, yy_nodes), axis=-1)
        shape_match = nodes.shape == coords.shape
        if shape_match:
            difference = nodes - coords
            max_abs = float(np.max(np.abs(difference)))
            rmse = float(np.sqrt(np.mean(difference**2)))
        else:
            max_abs = None
            rmse = None

        xx_closed = np.r_[xx_nodes, xx_nodes[:1]]
        yy_closed = np.r_[yy_nodes, yy_nodes[:1]]
        geometry = compute_cell_geometry_torch(
            xx_closed, yy_closed, device="cpu"
        )
        area = geometry["area"].detach().cpu().numpy()
        radius = np.sqrt(xx_nodes**2 + yy_nodes**2)
        records.append(
            {
                "path": str(mesh_path.resolve()),
                "sha256": sha256(mesh_path),
                "node_shape": list(nodes.shape),
                "processed_grid_shape": list(coords.shape),
                "shape_match": shape_match,
                "coordinate_max_abs_error": max_abs,
                "coordinate_rmse": rmse,
                "matches_within_tolerance": bool(
                    shape_match and max_abs is not None
                    and max_abs <= args.tolerance
                ),
                "cell_shape": list(area.shape),
                "cell_area_sum": float(area.sum()),
                "cell_area_min": float(area.min()),
                "cell_area_max": float(area.max()),
                "node_radius_min": float(radius.min()),
                "node_radius_max": float(radius.max()),
                "x_min": float(xx_nodes.min()),
                "x_max": float(xx_nodes.max()),
                "y_min": float(yy_nodes.min()),
                "y_max": float(yy_nodes.max()),
            }
        )

    result = {
        "status": (
            "passed"
            if any(record["matches_within_tolerance"] for record in records)
            else "failed"
        ),
        "project_root": str(root),
        "processed_grid": {
            "path": str(grid_path),
            "sha256": sha256(grid_path),
            "shape": list(coords.shape),
            "x_min": float(coords[..., 0].min()),
            "x_max": float(coords[..., 0].max()),
            "y_min": float(coords[..., 1].min()),
            "y_max": float(coords[..., 1].max()),
        },
        "tolerance": args.tolerance,
        "candidates": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
