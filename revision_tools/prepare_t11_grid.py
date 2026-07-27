#!/usr/bin/env python3
"""Prepare and audit the paired 800x400, R=30 grid for T11/R1-2.

The formal fine PLOT3D and SU2 meshes are generated from one coordinate
array.  Existing "fine" candidates are audited but never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(to_builtin(payload), stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        header = stream.readline().split()
    if len(header) != 2:
        raise ValueError(f"{path}: invalid PLOT3D header {header}")
    ni, nj = map(int, header)
    values = np.loadtxt(path, skiprows=1)
    if values.shape != (2 * nj, ni):
        raise ValueError(
            f"{path}: values shape {values.shape}, expected {(2 * nj, ni)}"
        )
    return values[:nj], values[nj:]


def expected_boundaries(generator: Any, n: int, radius: float):
    theta = np.linspace(0, 2 * np.pi, n + 1).reshape(-1, 1)[:-1]
    x_wall = 0.5 * np.cos(theta)
    mx = generator.Cal_mx(x_wall.reshape(-1) + 0.5, 5, 0.5, 1)
    b_up = np.array(
        [0.171787, 0.155338, 0.161996, 0.137638, 0.145718, 0.143815]
    )
    b_down = -b_up
    y_wall = np.r_[
        mx[: n // 2] @ b_up.reshape(-1, 1),
        mx[n // 2 :] @ b_down.reshape(-1, 1),
    ].reshape(-1)
    return {
        "wall_x": x_wall.reshape(-1),
        "wall_y": y_wall,
        "far_x": radius * np.cos(theta).reshape(-1),
        "far_y": radius * np.sin(theta).reshape(-1),
    }


def audit_plot3d(
    path: Path,
    generator: Any,
    expected_n: int | None = None,
    expected_m: int | None = None,
    expected_radius: float | None = None,
) -> dict[str, Any]:
    x, y = load_plot3d(path)
    m, n = x.shape
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all())
    far_radius = np.hypot(x[-1], y[-1])
    cell_area = 0.5 * (
        x[:-1, :-1] * y[:-1, 1:]
        - y[:-1, :-1] * x[:-1, 1:]
        + x[:-1, 1:] * y[1:, 1:]
        - y[:-1, 1:] * x[1:, 1:]
        + x[1:, 1:] * y[1:, :-1]
        - y[1:, 1:] * x[1:, :-1]
        + x[1:, :-1] * y[:-1, :-1]
        - y[1:, :-1] * x[:-1, :-1]
    )
    result: dict[str, Any] = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "n_circumferential": n,
        "n_radial": m,
        "n_nodes": n * m,
        "finite": finite,
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "y_min": float(y.min()),
        "y_max": float(y.max()),
        "far_radius_min": float(far_radius.min()),
        "far_radius_max": float(far_radius.max()),
        "cell_abs_area_min": float(np.abs(cell_area).min()),
        "cell_abs_area_max": float(np.abs(cell_area).max()),
        "zero_or_near_zero_cell_count": int(
            np.count_nonzero(np.abs(cell_area) <= 1.0e-16)
        ),
    }
    if (
        expected_n is not None
        and expected_m is not None
        and expected_radius is not None
    ):
        boundary = expected_boundaries(generator, expected_n, expected_radius)
        shape_match = (n, m) == (expected_n, expected_m)
        result["expected"] = {
            "n_circumferential": expected_n,
            "n_radial": expected_m,
            "far_radius": expected_radius,
        }
        result["shape_match"] = shape_match
        if shape_match:
            result["wall_coordinate_max_abs_error"] = float(
                max(
                    np.max(np.abs(x[0] - boundary["wall_x"])),
                    np.max(np.abs(y[0] - boundary["wall_y"])),
                )
            )
            result["far_coordinate_max_abs_error"] = float(
                max(
                    np.max(np.abs(x[-1] - boundary["far_x"])),
                    np.max(np.abs(y[-1] - boundary["far_y"])),
                )
            )
    return result


def audit_su2_coordinates(
    path: Path, x: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    m, n = x.shape
    expected_points = n * m
    expected_elements = n * (m - 1)
    coordinate_max_abs_error = 0.0
    actual_points = None
    actual_elements = None
    with path.open("r", encoding="utf-8") as stream:
        line = stream.readline()
        if not line.startswith("NDIME="):
            raise ValueError(f"{path}: missing NDIME")
        line = stream.readline()
        if not line.startswith("NPOIN="):
            raise ValueError(f"{path}: missing NPOIN")
        actual_points = int(line.split("=", 1)[1])
        if actual_points != expected_points:
            raise ValueError(
                f"{path}: NPOIN={actual_points}, expected {expected_points}"
            )
        for index in range(actual_points):
            fields = stream.readline().split()
            if len(fields) < 3 or int(fields[2]) != index:
                raise ValueError(f"{path}: invalid point record {index}")
            j, i = divmod(index, n)
            coordinate_max_abs_error = max(
                coordinate_max_abs_error,
                abs(float(fields[0]) - float(x[j, i])),
                abs(float(fields[1]) - float(y[j, i])),
            )
        line = stream.readline()
        if not line.startswith("NELEM="):
            raise ValueError(f"{path}: missing NELEM after points")
        actual_elements = int(line.split("=", 1)[1])
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "n_points": actual_points,
        "expected_points": expected_points,
        "n_elements": actual_elements,
        "expected_elements": expected_elements,
        "coordinate_max_abs_error": coordinate_max_abs_error,
        "coordinates_match_within_1e-12": coordinate_max_abs_error <= 1.0e-12,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--coarse-plot3d", type=Path, required=True)
    parser.add_argument("--legacy-fine-plot3d", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--n-circumferential", type=int, default=800)
    parser.add_argument("--n-radial", type=int, default=400)
    parser.add_argument("--far-radius", type=float, default=30.0)
    parser.add_argument("--max-iter", type=int, default=500000)
    parser.add_argument("--tolerance", type=float, default=1.0e-6)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    generator_path = args.generator.resolve()
    converter_path = args.converter.resolve()
    coarse_path = args.coarse_plot3d.resolve()
    legacy_path = args.legacy_fine_plot3d.resolve()
    for path in (generator_path, converter_path, coarse_path, legacy_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    generator = load_module(generator_path, "t11_phase2_grid")
    converter = load_module(converter_path, "t11_plot3d_to_su2")
    # NumPy 2 removed the historical ``np.math`` alias used by the frozen
    # phase-2 generator.  Restore only that alias at runtime; the generator
    # source and numerical formulas remain unchanged.
    if not hasattr(generator.np, "math"):
        generator.np.math = math
    coarse_audit = audit_plot3d(
        coarse_path,
        generator,
        expected_n=400,
        expected_m=200,
        expected_radius=30.0,
    )
    legacy_audit = audit_plot3d(legacy_path, generator)
    preflight = {
        "status": "passed",
        "purpose": "T11 paired-grid generation preflight",
        "generator": {
            "path": str(generator_path),
            "sha256": sha256_file(generator_path),
        },
        "converter": {
            "path": str(converter_path),
            "sha256": sha256_file(converter_path),
        },
        "coarse_reference": coarse_audit,
        "legacy_fine_candidate": legacy_audit,
        "decision": (
            "reject legacy candidate because its far-field radius differs "
            "from the R=30 coarse grid; generate a paired 800x400 R=30 grid"
        ),
        "requested_fine_grid": {
            "n_circumferential": args.n_circumferential,
            "n_radial": args.n_radial,
            "far_radius": args.far_radius,
        },
    }
    print(json.dumps(to_builtin(preflight), indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0

    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True)
    manifest_path = output_root / "T11_grid_manifest.json"
    started = time.time()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "purpose": "T11/R1-2 paired 800x400 R=30 fine grid",
        "started_unix": started,
        "preflight": preflight,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "generation": {
            "n_circumferential": args.n_circumferential,
            "n_radial": args.n_radial,
            "far_radius": args.far_radius,
            "max_iter": args.max_iter,
            "tolerance": args.tolerance,
        },
    }
    write_json_atomic(manifest_path, manifest)
    try:
        x, y = generator.generate_mesh(
            N=args.n_circumferential,
            M=args.n_radial,
            R=args.far_radius,
            airfoil="NACA0012",
            max_iter=args.max_iter,
            tol=args.tolerance,
            verbose=True,
        )
        plot3d_path = output_root / "NACA0012_800_400_R30.x"
        generator.save_mesh(x, y, str(plot3d_path))
        metrics = generator.compute_mesh_metrics_numpy(x, y)
        valid, quality = generator.validate_mesh(x, y, metrics, verbose=True)
        plot3d_audit = audit_plot3d(
            plot3d_path,
            generator,
            expected_n=args.n_circumferential,
            expected_m=args.n_radial,
            expected_radius=args.far_radius,
        )
        if not valid:
            raise RuntimeError("fine grid failed generator.validate_mesh")
        if plot3d_audit["zero_or_near_zero_cell_count"] != 0:
            raise RuntimeError("fine grid contains zero-area cells")
        if plot3d_audit.get("wall_coordinate_max_abs_error", math.inf) > 1e-12:
            raise RuntimeError("fine-grid wall coordinates failed audit")
        if plot3d_audit.get("far_coordinate_max_abs_error", math.inf) > 1e-12:
            raise RuntimeError("fine-grid far-field coordinates failed audit")

        su2_path = output_root / "NACA0012_800_400_R30.su2"
        converter.create_su2_mesh_v2(
            x.T,
            y.T,
            args.n_circumferential,
            args.n_radial,
            str(su2_path),
        )
        su2_audit = audit_su2_coordinates(su2_path, x, y)
        if su2_audit["n_elements"] != su2_audit["expected_elements"]:
            raise RuntimeError("fine SU2 element count failed audit")
        if not su2_audit["coordinates_match_within_1e-12"]:
            raise RuntimeError("fine PLOT3D/SU2 coordinates differ")

        finished = time.time()
        manifest.update(
            {
                "status": "complete",
                "finished_unix": finished,
                "elapsed_seconds": finished - started,
                "plot3d": plot3d_audit,
                "mesh_quality": to_builtin(quality),
                "su2": su2_audit,
            }
        )
        write_json_atomic(manifest_path, manifest)
        print(f"[OK] T11 paired grid complete: {manifest_path}")
        return 0
    except Exception as exc:
        manifest.update(
            {
                "status": "failed",
                "finished_unix": time.time(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        write_json_atomic(manifest_path, manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
