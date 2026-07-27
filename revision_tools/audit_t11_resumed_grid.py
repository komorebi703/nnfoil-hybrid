#!/usr/bin/env python3
"""Independent local audit of the completed T11 resumed grid package."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def coeff_numpy(nodes: list[int], order: int = 1) -> np.ndarray:
    node = np.asarray(nodes)
    count = node.size
    factor = np.ones(count)
    powers = np.ones((count, count))
    target = np.zeros((count, 1))
    target[order] = 1
    for index in range(1, count):
        factor[index] = index * factor[index - 1]
        powers[:, index] = node * powers[:, index - 1]
    matrix = (powers / factor).T
    return np.linalg.solve(matrix, target)


def diff2d_numpy(
    values: np.ndarray,
    nodes: list[int],
    dim: int,
    order: int = 1,
    boundary: int = 1,
) -> np.ndarray:
    values = np.asarray(values)
    node = np.asarray(nodes)
    if dim == 1:
        values = values.T
    row_count, _ = values.shape
    coefficients = coeff_numpy(nodes, order)
    left, right = int(node[0]), int(node[-1])
    derivative = values * 0.0
    for index in range(len(node)):
        derivative[-left : row_count - right] += (
            coefficients[index]
            * values[
                -left + node[index] : row_count - right + node[index]
            ]
        )
    if boundary == 1:
        left_nodes = node - left
        left_coefficients = coeff_numpy(left_nodes.tolist(), order)
        for index in range(len(node)):
            derivative[:-left] += (
                left_coefficients[index]
                * values[left_nodes[index] : -left + left_nodes[index]]
            )
        right_nodes = node - right
        right_coefficients = coeff_numpy(right_nodes.tolist(), order)
        for index in range(len(node)):
            derivative[row_count - right :] += (
                right_coefficients[index]
                * values[
                    row_count
                    - right
                    + right_nodes[index] : row_count
                    + right_nodes[index]
                ]
            )
    elif boundary == 2:
        extended = np.vstack(
            (values[-1 + left + 1 :], values, values[:right])
        )
        extended_derivative = extended * 0.0
        extended_count = extended.shape[0]
        for index in range(len(node)):
            extended_derivative[-left : extended_count - right] += (
                coefficients[index]
                * extended[
                    -left
                    + node[index] : extended_count
                    - right
                    + node[index]
                ]
            )
        derivative = extended_derivative[-left : extended_count - right]
    if dim == 1:
        derivative = derivative.T
    return derivative


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    with path.open("r", encoding="utf-8") as stream:
        header = stream.readline().split()
    ni, nj = map(int, header)
    values = np.loadtxt(path, skiprows=1)
    if values.shape != (2 * nj, ni):
        raise ValueError(
            f"PLOT3D shape {values.shape}, expected {(2 * nj, ni)}"
        )
    return values[:nj], values[nj:], ni, nj


def audit_su2(
    path: Path, expected_x: np.ndarray, expected_y: np.ndarray
) -> dict[str, Any]:
    nj, ni = expected_x.shape
    expected_points = ni * nj
    expected_elements = ni * (nj - 1)
    points = np.empty((expected_points, 2), dtype=np.float64)
    invalid_elements = 0
    nonpositive_elements = 0
    minimum_element_area = float("inf")
    marker_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as stream:
        if not stream.readline().startswith("NDIME="):
            raise ValueError("missing NDIME")
        line = stream.readline()
        if not line.startswith("NPOIN="):
            raise ValueError("missing NPOIN")
        point_count = int(line.split("=", 1)[1])
        for index in range(point_count):
            fields = stream.readline().split()
            if len(fields) < 3 or int(fields[2]) != index:
                raise ValueError(f"invalid point record {index}")
            points[index] = float(fields[0]), float(fields[1])

        line = stream.readline()
        if not line.startswith("NELEM="):
            raise ValueError("missing NELEM")
        element_count = int(line.split("=", 1)[1])
        for element_index in range(element_count):
            fields = stream.readline().split()
            valid = (
                len(fields) == 6
                and fields[0] == "9"
                and int(fields[-1]) == element_index
            )
            if not valid:
                invalid_elements += 1
                continue
            nodes = [int(value) for value in fields[1:5]]
            if (
                any(node < 0 or node >= point_count for node in nodes)
                or len(set(nodes)) != 4
            ):
                invalid_elements += 1
                continue
            polygon = points[nodes]
            area = 0.5 * float(
                np.sum(
                    polygon[:, 0] * np.roll(polygon[:, 1], -1)
                    - polygon[:, 1] * np.roll(polygon[:, 0], -1)
                )
            )
            minimum_element_area = min(minimum_element_area, area)
            if area <= 0:
                nonpositive_elements += 1

        line = stream.readline()
        if not line.startswith("NMARK="):
            raise ValueError("missing NMARK")
        marker_count = int(line.split("=", 1)[1])
        for _ in range(marker_count):
            tag_line = stream.readline()
            count_line = stream.readline()
            tag = tag_line.split("=", 1)[1].strip()
            count = int(count_line.split("=", 1)[1])
            marker_counts[tag] = count
            for _ in range(count):
                fields = stream.readline().split()
                if len(fields) != 3 or fields[0] != "3":
                    raise ValueError(f"invalid marker record for {tag}")

    expected_points_array = np.column_stack(
        (expected_x.reshape(-1), expected_y.reshape(-1))
    )
    coordinate_error = np.abs(points - expected_points_array)
    return {
        "n_points": point_count,
        "expected_points": expected_points,
        "n_elements": element_count,
        "expected_elements": expected_elements,
        "invalid_element_records": invalid_elements,
        "nonpositive_or_zero_element_count": nonpositive_elements,
        "minimum_signed_element_area": minimum_element_area,
        "n_markers": marker_count,
        "marker_counts": marker_counts,
        "coordinate_max_abs_error": float(coordinate_error.max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--plot3d", type=Path, required=True)
    parser.add_argument("--su2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    plot3d_path = args.plot3d.resolve()
    su2_path = args.su2.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    x, y, ni, nj = load_plot3d(plot3d_path)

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
    nodes = [-3, -2, -1, 0, 1, 2, 3]
    x_xi = diff2d_numpy(x, nodes, dim=0, boundary=1)
    x_eta = diff2d_numpy(x, nodes, dim=1, boundary=2)
    y_xi = diff2d_numpy(y, nodes, dim=0, boundary=1)
    y_eta = diff2d_numpy(y, nodes, dim=1, boundary=2)
    jacobian = x_xi * y_eta - x_eta * y_xi
    su2_audit = audit_su2(su2_path, x, y)

    plot3d_sha = sha256_file(plot3d_path)
    su2_sha = sha256_file(su2_path)
    gates = {
        "manifest_complete": manifest.get("status") == "complete",
        "converged_below_tolerance": (
            manifest.get("continuation", {}).get("converged") is True
            and manifest.get("continuation", {}).get(
                "final_residual", float("inf")
            )
            < manifest.get("continuation", {}).get("tolerance", 0.0)
        ),
        "plot3d_sha_matches_manifest": (
            plot3d_sha == manifest.get("plot3d", {}).get("sha256")
        ),
        "su2_sha_matches_manifest": (
            su2_sha == manifest.get("su2", {}).get("sha256")
        ),
        "shape_800_by_400": (ni, nj) == (800, 400),
        "node_count_320000": ni * nj == 320000,
        "finite_coordinates": bool(
            np.isfinite(x).all() and np.isfinite(y).all()
        ),
        "far_radius_30": bool(
            np.max(np.abs(far_radius - 30.0)) <= 1e-12
        ),
        "zero_area_cell_count_zero": bool(
            np.count_nonzero(np.abs(cell_area) <= 1e-16) == 0
        ),
        "all_jacobians_positive": bool(np.all(jacobian > 0)),
        "su2_point_count": su2_audit["n_points"] == 320000,
        "su2_element_count": su2_audit["n_elements"] == 319200,
        "su2_no_invalid_elements": (
            su2_audit["invalid_element_records"] == 0
        ),
        "su2_all_elements_positive": (
            su2_audit["nonpositive_or_zero_element_count"] == 0
        ),
        "su2_marker_counts": su2_audit["marker_counts"]
        == {"airfoil": 800, "farfield": 800},
        "plot3d_su2_coordinate_match": (
            su2_audit["coordinate_max_abs_error"] <= 1e-15
        ),
    }
    result = {
        "schema_version": 1,
        "purpose": "Independent local audit of completed T11 resumed grid",
        "files": {
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "plot3d": {"path": str(plot3d_path), "sha256": plot3d_sha},
            "su2": {"path": str(su2_path), "sha256": su2_sha},
        },
        "continuation": manifest.get("continuation"),
        "plot3d": {
            "n_circumferential": ni,
            "n_radial": nj,
            "n_nodes": ni * nj,
            "far_radius_min": float(far_radius.min()),
            "far_radius_max": float(far_radius.max()),
            "cell_abs_area_min": float(np.abs(cell_area).min()),
            "cell_abs_area_max": float(np.abs(cell_area).max()),
            "zero_or_near_zero_cell_count": int(
                np.count_nonzero(np.abs(cell_area) <= 1e-16)
            ),
            "jacobian_min": float(jacobian.min()),
            "jacobian_max": float(jacobian.max()),
            "jacobian_mean": float(jacobian.mean()),
            "nonpositive_jacobian_count": int(
                np.count_nonzero(jacobian <= 0)
            ),
        },
        "su2": su2_audit,
        "gates": gates,
        "status": "passed" if all(gates.values()) else "failed",
    }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    print(rendered)
    args.output.resolve().write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
