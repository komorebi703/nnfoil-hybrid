#!/usr/bin/env python3
"""Resume and finalize the T11 800x400 R=30 grid without overwriting failure evidence.

The failed T11 run reached a residual of 1.27e-6 after 500,000 iterations
and produced a valid positive-Jacobian grid.  This tool:

1. loads that serialized PLOT3D grid;
2. continues the *same* frozen elliptic smoothing update until the requested
   tolerance is actually met;
3. writes a new high-precision PLOT3D file;
4. writes an SU2 mesh from the reloaded PLOT3D coordinates using the same
   topology as the frozen converter but round-trip-safe coordinate precision;
5. performs complete shape, boundary, quality, topology, and coordinate audits.

The source failure directory is read-only and is never modified.
"""

from __future__ import annotations

import argparse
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


def continue_frozen_smoothing(
    generator: Any,
    x: np.ndarray,
    y: np.ndarray,
    tolerance: float,
    max_additional_iterations: int,
    report_interval: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the exact update equations from frozen ``generate_mesh``."""

    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    x_wall, y_wall = x[0].copy(), y[0].copy()
    x_far, y_far = x[-1].copy(), y[-1].copy()
    previous_x = x.copy()
    nodes = [-1, 0, 1]
    checkpoints: list[dict[str, Any]] = []
    final_residual = math.inf

    for iteration in range(max_additional_iterations):
        alpha = (
            generator.diff2d_numpy(x, nodes, 0) ** 2
            + generator.diff2d_numpy(y, nodes, 0) ** 2
        )
        beta = (
            generator.diff2d_numpy(x, nodes, 1, 1, 2)
            * generator.diff2d_numpy(x, nodes, 0)
            + generator.diff2d_numpy(y, nodes, 1, 1, 2)
            * generator.diff2d_numpy(y, nodes, 0)
        )
        gamma = (
            generator.diff2d_numpy(x, nodes, 1, 1, 2) ** 2
            + generator.diff2d_numpy(y, nodes, 1, 1, 2) ** 2
        )
        dx_dxi = generator.diff2d_numpy(x, nodes, 1, 1, 2)
        dy_dxi = generator.diff2d_numpy(y, nodes, 1, 1, 2)

        x_new = 0.5 * (
            alpha * generator.diff2d_numpy(x, nodes, 1, 2, 2)
            - 0.5 * beta * generator.diff2d_numpy(dx_dxi, nodes, 0)
            + gamma * generator.diff2d_numpy(x, nodes, 0, 2)
            + (alpha + gamma) * 2 * x
        ) / (alpha + gamma)
        y_new = 0.5 * (
            alpha * generator.diff2d_numpy(y, nodes, 1, 2, 2)
            - 0.5 * beta * generator.diff2d_numpy(dy_dxi, nodes, 0)
            + gamma * generator.diff2d_numpy(y, nodes, 0, 2)
            + (alpha + gamma) * 2 * y
        ) / (alpha + gamma)

        x, y = x_new, y_new
        x[0], y[0] = x_wall, y_wall
        x[-1], y[-1] = x_far, y_far
        final_residual = float(np.max(np.abs(previous_x - x)))
        completed = iteration + 1

        if (
            iteration == 0
            or completed % report_interval == 0
            or final_residual < tolerance
            or completed == max_additional_iterations
        ):
            checkpoint = {
                "additional_iteration": completed,
                "residual": final_residual,
            }
            checkpoints.append(checkpoint)
            print(
                "[T11-resume] "
                f"additional_iteration={completed} residual={final_residual:.8e}",
                flush=True,
            )
        if final_residual < tolerance:
            return x, y, {
                "converged": True,
                "additional_iterations": completed,
                "final_residual": final_residual,
                "tolerance": tolerance,
                "checkpoints": checkpoints,
            }
        previous_x = x.copy()

    return x, y, {
        "converged": False,
        "additional_iterations": max_additional_iterations,
        "final_residual": final_residual,
        "tolerance": tolerance,
        "checkpoints": checkpoints,
    }


def save_plot3d_roundtrip(x: np.ndarray, y: np.ndarray, path: Path) -> None:
    m, n = x.shape
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{n}\t{m}\n")
        np.savetxt(stream, np.r_[x, y], fmt="%.17e")


def write_su2_roundtrip(x: np.ndarray, y: np.ndarray, path: Path) -> None:
    """Write frozen-converter topology with round-trip-safe coordinates."""

    m, n = x.shape
    node_index = np.arange(n * m, dtype=np.int64).reshape(m, n)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("NDIME= 2\n")
        stream.write(f"NPOIN= {n * m}\n")
        for j in range(m):
            for i in range(n):
                index = int(node_index[j, i])
                stream.write(f"{x[j, i]:.17e} {y[j, i]:.17e} {index}\n")

        stream.write(f"NELEM= {n * (m - 1)}\n")
        element_index = 0
        for j in range(m - 1):
            for i in range(n):
                i_next = (i + 1) % n
                n0 = int(node_index[j, i])
                n1 = int(node_index[j, i_next])
                n2 = int(node_index[j + 1, i_next])
                n3 = int(node_index[j + 1, i])
                cross = (
                    (x[j, i_next] - x[j, i]) * (y[j + 1, i] - y[j, i])
                    - (x[j + 1, i] - x[j, i])
                    * (y[j, i_next] - y[j, i])
                )
                if cross > 0:
                    stream.write(
                        f"9 {n0} {n1} {n2} {n3} {element_index}\n"
                    )
                else:
                    stream.write(
                        f"9 {n0} {n3} {n2} {n1} {element_index}\n"
                    )
                element_index += 1

        stream.write("NMARK= 2\n")
        stream.write("MARKER_TAG= airfoil\n")
        stream.write(f"MARKER_ELEMS= {n}\n")
        for i in range(n):
            stream.write(
                f"3 {int(node_index[0, i])} "
                f"{int(node_index[0, (i + 1) % n])}\n"
            )
        stream.write("MARKER_TAG= farfield\n")
        stream.write(f"MARKER_ELEMS= {n}\n")
        for i in range(n):
            stream.write(
                f"3 {int(node_index[-1, i])} "
                f"{int(node_index[-1, (i + 1) % n])}\n"
            )


def audit_su2_structure(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    m, n = x.shape
    expected_points = n * m
    expected_elements = n * (m - 1)
    coordinate_max_abs_error = 0.0
    invalid_element_records = 0
    marker_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as stream:
        if not stream.readline().startswith("NDIME="):
            raise ValueError("missing NDIME")
        npoin_line = stream.readline()
        if not npoin_line.startswith("NPOIN="):
            raise ValueError("missing NPOIN")
        actual_points = int(npoin_line.split("=", 1)[1])
        if actual_points != expected_points:
            raise ValueError(
                f"NPOIN={actual_points}, expected {expected_points}"
            )
        for index in range(actual_points):
            fields = stream.readline().split()
            if len(fields) < 3 or int(fields[2]) != index:
                raise ValueError(f"invalid point record {index}")
            j, i = divmod(index, n)
            coordinate_max_abs_error = max(
                coordinate_max_abs_error,
                abs(float(fields[0]) - float(x[j, i])),
                abs(float(fields[1]) - float(y[j, i])),
            )

        nelem_line = stream.readline()
        if not nelem_line.startswith("NELEM="):
            raise ValueError("missing NELEM")
        actual_elements = int(nelem_line.split("=", 1)[1])
        for element_index in range(actual_elements):
            fields = stream.readline().split()
            if (
                len(fields) != 6
                or fields[0] != "9"
                or int(fields[-1]) != element_index
                or any(
                    int(node) < 0 or int(node) >= actual_points
                    for node in fields[1:5]
                )
            ):
                invalid_element_records += 1

        nmark_line = stream.readline()
        if not nmark_line.startswith("NMARK="):
            raise ValueError("missing NMARK")
        actual_markers = int(nmark_line.split("=", 1)[1])
        for _ in range(actual_markers):
            tag_line = stream.readline()
            count_line = stream.readline()
            if not tag_line.startswith("MARKER_TAG="):
                raise ValueError("missing MARKER_TAG")
            if not count_line.startswith("MARKER_ELEMS="):
                raise ValueError("missing MARKER_ELEMS")
            tag = tag_line.split("=", 1)[1].strip()
            count = int(count_line.split("=", 1)[1])
            marker_counts[tag] = count
            for _ in range(count):
                fields = stream.readline().split()
                if len(fields) != 3 or fields[0] != "3":
                    raise ValueError(f"invalid marker record for {tag}")

    return {
        "path": str(path.resolve()),
        "n_points": actual_points,
        "expected_points": expected_points,
        "n_elements": actual_elements,
        "expected_elements": expected_elements,
        "invalid_element_records": invalid_element_records,
        "n_markers": actual_markers,
        "marker_counts": marker_counts,
        "coordinate_max_abs_error": coordinate_max_abs_error,
        "coordinates_match_within_1e-15": coordinate_max_abs_error <= 1e-15,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--previous-driver", type=Path, required=True)
    parser.add_argument("--source-plot3d", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-log", type=Path, required=True)
    parser.add_argument("--coordinate-audit", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--max-additional-iterations", type=int, default=100000)
    parser.add_argument("--report-interval", type=int, default=5000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = {
        "generator": args.generator.resolve(),
        "converter": args.converter.resolve(),
        "previous_driver": args.previous_driver.resolve(),
        "source_plot3d": args.source_plot3d.resolve(),
        "source_manifest": args.source_manifest.resolve(),
        "source_log": args.source_log.resolve(),
        "coordinate_audit": args.coordinate_audit.resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    previous = load_module(paths["previous_driver"], "t11_previous_driver")
    generator = load_module(paths["generator"], "t11_frozen_generator")
    if not hasattr(generator.np, "math"):
        generator.np.math = math

    source_manifest = json.loads(
        paths["source_manifest"].read_text(encoding="utf-8")
    )
    coordinate_audit = json.loads(
        paths["coordinate_audit"].read_text(encoding="utf-8")
    )
    if source_manifest.get("status") != "failed":
        raise RuntimeError("source manifest is not the preserved failed run")
    if not coordinate_audit.get("writer_precision_test", {}).get(
        "coordinates_within_independent_serialization_bounds"
    ):
        raise RuntimeError("coordinate diagnosis did not isolate text precision")

    source_plot3d_audit = previous.audit_plot3d(
        paths["source_plot3d"],
        generator,
        expected_n=800,
        expected_m=400,
        expected_radius=30.0,
    )
    preflight = {
        "status": "passed",
        "decision": (
            "resume the preserved 500000-iteration grid until residual < 1e-6; "
            "write a fresh round-trip-safe PLOT3D/SU2 pair without modifying "
            "the failed source directory"
        ),
        "files": {
            name: {
                "path": str(path),
                "sha256": previous.sha256_file(path),
            }
            for name, path in paths.items()
        },
        "source_manifest_status": source_manifest["status"],
        "source_manifest_error": source_manifest.get("error"),
        "coordinate_diagnosis": coordinate_audit.get("diagnosis"),
        "source_plot3d": source_plot3d_audit,
    }
    print(json.dumps(to_builtin(preflight), indent=2, ensure_ascii=False), flush=True)
    if args.dry_run:
        return 0

    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True)
    manifest_path = output_root / "T11_grid_resume_manifest.json"
    started = time.time()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "purpose": "T11 paired fine-grid convergence continuation and precision repair",
        "started_unix": started,
        "preflight": preflight,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "continuation_request": {
            "tolerance": args.tolerance,
            "max_additional_iterations": args.max_additional_iterations,
            "report_interval": args.report_interval,
        },
    }
    write_json_atomic(manifest_path, manifest)

    try:
        x, y = previous.load_plot3d(paths["source_plot3d"])
        x, y, continuation = continue_frozen_smoothing(
            generator,
            x,
            y,
            tolerance=args.tolerance,
            max_additional_iterations=args.max_additional_iterations,
            report_interval=args.report_interval,
        )
        if not continuation["converged"]:
            raise RuntimeError("continued fine grid did not reach tolerance")

        plot3d_path = output_root / "NACA0012_800_400_R30_converged.x"
        save_plot3d_roundtrip(x, y, plot3d_path)
        plot3d_audit = previous.audit_plot3d(
            plot3d_path,
            generator,
            expected_n=800,
            expected_m=400,
            expected_radius=30.0,
        )
        x_serialized, y_serialized = previous.load_plot3d(plot3d_path)
        metrics = generator.compute_mesh_metrics_numpy(x_serialized, y_serialized)
        valid, quality = generator.validate_mesh(
            x_serialized, y_serialized, metrics, verbose=True
        )
        if not valid:
            raise RuntimeError("continued fine grid failed generator.validate_mesh")
        if plot3d_audit["zero_or_near_zero_cell_count"] != 0:
            raise RuntimeError("continued fine grid contains zero-area cells")
        if plot3d_audit.get("wall_coordinate_max_abs_error", math.inf) > 1e-12:
            raise RuntimeError("continued fine-grid wall boundary failed audit")
        if plot3d_audit.get("far_coordinate_max_abs_error", math.inf) > 1e-12:
            raise RuntimeError("continued fine-grid far boundary failed audit")

        su2_path = output_root / "NACA0012_800_400_R30_converged.su2"
        write_su2_roundtrip(x_serialized, y_serialized, su2_path)
        su2_audit = audit_su2_structure(
            su2_path, x_serialized, y_serialized
        )
        su2_audit["sha256"] = previous.sha256_file(su2_path)
        if su2_audit["n_elements"] != su2_audit["expected_elements"]:
            raise RuntimeError("continued fine SU2 element count failed audit")
        if su2_audit["invalid_element_records"] != 0:
            raise RuntimeError("continued fine SU2 contains invalid elements")
        if su2_audit["marker_counts"] != {"airfoil": 800, "farfield": 800}:
            raise RuntimeError("continued fine SU2 marker count failed audit")
        if not su2_audit["coordinates_match_within_1e-15"]:
            raise RuntimeError("continued PLOT3D/SU2 coordinates differ")

        finished = time.time()
        manifest.update(
            {
                "status": "complete",
                "finished_unix": finished,
                "elapsed_seconds": finished - started,
                "continuation": continuation,
                "plot3d": plot3d_audit,
                "mesh_quality": to_builtin(quality),
                "su2": su2_audit,
            }
        )
        write_json_atomic(manifest_path, manifest)
        print(f"[OK] T11 resumed paired grid complete: {manifest_path}", flush=True)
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
