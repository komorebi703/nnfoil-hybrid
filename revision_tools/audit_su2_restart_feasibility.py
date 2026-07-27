#!/usr/bin/env python3
"""Audit whether processed NNFoil fields can be mapped to an SU2 restart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def parse_su2_points(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    coordinates: list[tuple[float, float]] = []
    point_ids: list[int] = []
    with mesh_path.open("r", encoding="utf-8") as stream:
        iterator = iter(stream)
        for line in iterator:
            if line.strip().startswith("NPOIN"):
                count = int(line.split("=", 1)[1].split()[0])
                for _ in range(count):
                    fields = next(iterator).split()
                    coordinates.append((float(fields[0]), float(fields[1])))
                    point_ids.append(int(fields[2]) if len(fields) > 2 else len(point_ids))
                break
        else:
            raise ValueError(f"NPOIN not found in {mesh_path}")
    return np.asarray(coordinates), np.asarray(point_ids)


def tensor_summary(value: object) -> object:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu()
        result: dict[str, object] = {
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        if array.numel() and torch.is_floating_point(array):
            result.update(
                {
                    "min": float(array.min()),
                    "max": float(array.max()),
                    "finite": bool(torch.isfinite(array).all()),
                }
            )
        return result
    return type(value).__name__


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--grid-info", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    args = parser.parse_args()

    sample = torch.load(args.sample, map_location="cpu", weights_only=False)
    grid = torch.load(args.grid_info, map_location="cpu", weights_only=False)
    mesh_xy, point_ids = parse_su2_points(args.mesh)

    coords = grid.get("x_coords", grid.get("coords", sample.get("coords")))
    if coords is None:
        raise KeyError("neither grid_info nor sample contains coords")
    coords_np = coords.detach().cpu().numpy()
    if coords_np.ndim != 3 or coords_np.shape[-1] != 2:
        raise ValueError(f"unexpected coords shape {coords_np.shape}")

    candidate_orders = {
        "C_order_i_j": coords_np.reshape(-1, 2),
        "radial_major_j_i": np.transpose(coords_np, (1, 0, 2)).reshape(-1, 2),
        "C_order_reversed_i": coords_np[::-1].reshape(-1, 2),
        "radial_major_reversed_i": np.transpose(
            coords_np[::-1], (1, 0, 2)
        ).reshape(-1, 2),
    }
    order_errors = {}
    for name, candidate in candidate_orders.items():
        if candidate.shape != mesh_xy.shape:
            order_errors[name] = {"shape": list(candidate.shape), "compatible": False}
            continue
        difference = np.abs(candidate - mesh_xy)
        order_errors[name] = {
            "compatible": True,
            "max_abs_coordinate_error": float(difference.max()),
            "mean_abs_coordinate_error": float(difference.mean()),
        }

    idx_map = grid.get("idx_map")
    idx_map_audit: dict[str, object] = {"available": False}
    if isinstance(idx_map, torch.Tensor):
        idx_np = idx_map.detach().cpu().numpy()
        if idx_np.shape == coords_np.shape[:-1]:
            coords_by_su2_index = np.empty_like(mesh_xy)
            coords_by_su2_index[idx_np.reshape(-1)] = coords_np.reshape(-1, 2)
            difference = np.abs(coords_by_su2_index - mesh_xy)
            idx_map_audit = {
                "available": True,
                "shape": list(idx_np.shape),
                "unique_indices": int(np.unique(idx_np).size),
                "covers_all_mesh_points": bool(
                    np.array_equal(np.sort(idx_np.reshape(-1)), point_ids)
                ),
                "max_abs_coordinate_error": float(difference.max()),
                "mean_abs_coordinate_error": float(difference.mean()),
                "equals_radial_major_formula": bool(
                    np.array_equal(
                        idx_np,
                        np.arange(idx_np.size).reshape(
                            idx_np.shape[1], idx_np.shape[0]
                        ).T,
                    )
                ),
            }

    primitives = sample.get("primitives")
    result = {
        "sample_path": str(args.sample),
        "grid_info_path": str(args.grid_info),
        "mesh_path": str(args.mesh),
        "sample_keys": {key: tensor_summary(value) for key, value in sample.items()},
        "grid_keys": {key: tensor_summary(value) for key, value in grid.items()},
        "mesh": {
            "point_count": int(mesh_xy.shape[0]),
            "point_ids_sequential_zero_based": bool(
                np.array_equal(point_ids, np.arange(point_ids.size))
            ),
            "first_points": mesh_xy[:4].tolist(),
            "last_points": mesh_xy[-4:].tolist(),
        },
        "coordinate_order_candidates": order_errors,
        "idx_map_to_su2_point_id": idx_map_audit,
        "primitive_field_ready": bool(
            isinstance(primitives, torch.Tensor)
            and tuple(primitives.shape[:-1]) == tuple(coords.shape[:-1])
            and primitives.shape[-1] == 4
            and torch.isfinite(primitives).all()
        ),
        "candidate_conservative_mapping": {
            "input_order": ["rho", "u", "v", "p"],
            "output_order": ["rho", "rho_u", "rho_v", "rho_E"],
            "rho_u": "rho*u",
            "rho_v": "rho*v",
            "rho_E": "p/(gamma-1)+0.5*rho*(u^2+v^2)",
            "gamma": 1.4,
            "status": (
                "field mapping mathematically closed; SU2 restart header, "
                "dimensionalization and exact node ordering still require probe"
            ),
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
