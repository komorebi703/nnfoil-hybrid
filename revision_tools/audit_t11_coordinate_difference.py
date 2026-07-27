#!/usr/bin/env python3
"""Quantify PLOT3D-to-SU2 coordinate differences for the T11 grid.

This is a read-only diagnostic.  It checks the direct node mapping used by
``convert_mesh_to_su2.py`` and independently tests whether every SU2
coordinate is exactly the value obtained by formatting the corresponding
PLOT3D coordinate with ``.12e`` and reading it back as a float.
"""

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


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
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
    return values[:nj], values[nj:], ni, nj


def load_su2_points(path: Path, expected_points: int) -> np.ndarray:
    points = np.empty((expected_points, 2), dtype=np.float64)
    with path.open("r", encoding="utf-8") as stream:
        ndime = stream.readline()
        npoin = stream.readline()
        if not ndime.startswith("NDIME="):
            raise ValueError(f"{path}: missing NDIME")
        if not npoin.startswith("NPOIN="):
            raise ValueError(f"{path}: missing NPOIN")
        actual_points = int(npoin.split("=", 1)[1])
        if actual_points != expected_points:
            raise ValueError(
                f"{path}: NPOIN={actual_points}, expected {expected_points}"
            )
        for index in range(actual_points):
            fields = stream.readline().split()
            if len(fields) < 3 or int(fields[2]) != index:
                raise ValueError(f"{path}: invalid point record {index}")
            points[index, 0] = float(fields[0])
            points[index, 1] = float(fields[1])
    return points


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot3d", type=Path, required=True)
    parser.add_argument("--su2", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    plot3d_path = args.plot3d.resolve()
    su2_path = args.su2.resolve()
    x, y, ni, nj = load_plot3d(plot3d_path)
    expected = np.column_stack((x.reshape(-1), y.reshape(-1)))
    actual = load_su2_points(su2_path, ni * nj)

    signed_error = actual - expected
    absolute_error = np.abs(signed_error)
    flattened_argmax = int(np.argmax(absolute_error))
    point_index, component_index = np.unravel_index(
        flattened_argmax, absolute_error.shape
    )
    radial_index, circumferential_index = divmod(point_index, ni)
    component = ("x", "y")[component_index]

    formatted = np.empty_like(expected)
    for component_index_iter in range(2):
        formatted[:, component_index_iter] = np.fromiter(
            (
                float(format(value, ".12e"))
                for value in expected[:, component_index_iter]
            ),
            dtype=np.float64,
            count=ni * nj,
        )
    format_reproduction_error = np.abs(actual - formatted)
    nonzero = np.abs(expected) > 0
    su2_decimal_quantum = np.zeros_like(expected)
    su2_decimal_quantum[nonzero] = np.power(
        10.0, np.floor(np.log10(np.abs(expected[nonzero]))) - 12.0
    )
    # PLOT3D is serialized with ``%.16f`` while SU2 is serialized with
    # ``.12e`` from the in-memory array.  Their independently rounded values
    # may therefore differ by the sum of both half-quantization bounds.
    combined_serialization_bound = 0.5 * su2_decimal_quantum + 0.5e-16
    serialization_excess = absolute_error - combined_serialization_bound
    within_serialization_bounds = serialization_excess <= 2e-15

    thresholds = (1e-12, 2e-12, 5e-12, 1e-11, 1e-10)
    result = {
        "schema_version": 1,
        "purpose": "T11 failed PLOT3D-SU2 coordinate audit diagnosis",
        "plot3d": {
            "path": str(plot3d_path),
            "sha256": sha256_file(plot3d_path),
            "n_circumferential": ni,
            "n_radial": nj,
            "n_points": ni * nj,
        },
        "su2": {
            "path": str(su2_path),
            "sha256": sha256_file(su2_path),
            "n_points": int(actual.shape[0]),
        },
        "direct_mapping": {
            "mapping": "point_index = radial_index * NI + circumferential_index",
            "coordinate_max_abs_error": float(absolute_error.max()),
            "coordinate_mean_abs_error": float(absolute_error.mean()),
            "coordinate_quantiles": {
                "p50": float(np.quantile(absolute_error, 0.50)),
                "p95": float(np.quantile(absolute_error, 0.95)),
                "p99": float(np.quantile(absolute_error, 0.99)),
                "p999": float(np.quantile(absolute_error, 0.999)),
            },
            "counts_strictly_above_threshold": {
                f"{threshold:.0e}": int(np.count_nonzero(absolute_error > threshold))
                for threshold in thresholds
            },
            "argmax": {
                "point_index": point_index,
                "radial_index": radial_index,
                "circumferential_index": circumferential_index,
                "component": component,
                "plot3d_value": float(expected[point_index, component_index]),
                "su2_value": float(actual[point_index, component_index]),
                "signed_error": float(signed_error[point_index, component_index]),
                "absolute_error": float(absolute_error[point_index, component_index]),
            },
            "wall_max_abs_error": float(absolute_error[:ni].max()),
            "farfield_max_abs_error": float(absolute_error[-ni:].max()),
            "interior_max_abs_error": float(absolute_error[ni:-ni].max()),
        },
        "writer_precision_test": {
            "plot3d_format": "%.16f",
            "format": ".12e",
            "max_abs_error_between_su2_and_reformatted_plot3d": float(
                format_reproduction_error.max()
            ),
            "nonzero_difference_count": int(
                np.count_nonzero(format_reproduction_error)
            ),
            "exact_reproduction": bool(
                np.count_nonzero(format_reproduction_error) == 0
            ),
            "max_combined_half_quantization_bound": float(
                combined_serialization_bound.max()
            ),
            "max_error_minus_combined_bound": float(serialization_excess.max()),
            "coordinates_within_independent_serialization_bounds": bool(
                np.all(within_serialization_bounds)
            ),
            "outside_independent_serialization_bound_count": int(
                np.count_nonzero(~within_serialization_bounds)
            ),
        },
    }
    if result["writer_precision_test"][
        "coordinates_within_independent_serialization_bounds"
    ]:
        result["diagnosis"] = (
            "The direct node mapping is correct and every difference lies "
            "within the combined independent rounding bounds of PLOT3D "
            "%.16f and SU2 .12e serialization.  The failed 1e-12 threshold "
            "is a text-output precision issue, not a node-order mismatch."
        )
    else:
        result["diagnosis"] = (
            "SU2 coordinates are not explained solely by .12e formatting; "
            "further node-order or conversion analysis is required."
        )

    rendered = json.dumps(to_builtin(result), indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
