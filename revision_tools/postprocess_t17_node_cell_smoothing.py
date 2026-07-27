#!/usr/bin/env python3
"""Local, Torch-free postprocessor for the T17 node/cell smoothing audit.

The two reference ``.pt`` files are read directly from their PyTorch ZIP
serialization with NumPy; no model or solver is executed.  Frozen NN-vs-SU2
node/cell metrics are imported from the audited T04 and T16 JSON evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pickle
import platform
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from revision_metrics import nodes_to_cells, suction_side


SCHEMA_VERSION = "T17-node-cell-smoothing-local-v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class _FloatStorage:
    dtype = np.dtype("<f4")


class _StorageView:
    def __init__(self, array: np.ndarray):
        self.array = array


class _TorchZipUnpickler(pickle.Unpickler):
    def __init__(self, payload: bytes, archive: zipfile.ZipFile, prefix: str):
        super().__init__(io.BytesIO(payload))
        self.archive = archive
        self.prefix = prefix

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return self._rebuild_tensor_v2
        if module == "torch" and name == "FloatStorage":
            return _FloatStorage
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> _StorageView:
        kind, storage_type, key, _location, size = pid
        if kind != "storage" or storage_type is not _FloatStorage:
            raise ValueError(f"unsupported persistent object: {pid}")
        raw = self.archive.read(f"{self.prefix}/data/{key}")
        array = np.frombuffer(raw, dtype=storage_type.dtype, count=int(size))
        return _StorageView(array)

    @staticmethod
    def _rebuild_tensor_v2(
        storage: _StorageView,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        _requires_grad: bool,
        _backward_hooks: Any,
    ) -> np.ndarray:
        base = storage.array[int(storage_offset) :]
        byte_strides = tuple(int(value) * base.dtype.itemsize for value in stride)
        return np.lib.stride_tricks.as_strided(
            base,
            shape=tuple(int(value) for value in size),
            strides=byte_strides,
        ).copy()


def load_torch_zip_numpy(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        pkl_name = next(name for name in archive.namelist() if name.endswith("data.pkl"))
        prefix = pkl_name.rsplit("/", 1)[0]
        byteorder_name = f"{prefix}/byteorder"
        if byteorder_name in archive.namelist():
            byteorder = archive.read(byteorder_name).decode("ascii").strip()
            if byteorder != "little":
                raise ValueError(f"unsupported tensor byte order: {byteorder}")
        return _TorchZipUnpickler(
            archive.read(pkl_name), archive, prefix
        ).load()


def load_plot3d_coordinates(path: Path) -> np.ndarray:
    values = np.fromstring(path.read_text(encoding="ascii"), sep=" ")
    if values.size < 2:
        raise ValueError("invalid PLOT3D file")
    ni, nj = int(values[0]), int(values[1])
    count = ni * nj
    if values.size != 2 + 2 * count:
        raise ValueError(
            f"expected {2 + 2 * count} values, found {values.size}"
        )
    x = values[2 : 2 + count].reshape((nj, ni)).T
    y = values[2 + count :].reshape((nj, ni)).T
    return np.stack([x, y], axis=-1)


def _unique_sorted_profile(
    x: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x_sorted = np.asarray(x, dtype=np.float64)[order]
    values_sorted = np.asarray(values, dtype=np.float64)[order]
    unique_x, inverse = np.unique(x_sorted, return_inverse=True)
    if unique_x.size == x_sorted.size:
        return unique_x, values_sorted
    sums = np.zeros_like(unique_x)
    counts = np.zeros_like(unique_x)
    np.add.at(sums, inverse, values_sorted)
    np.add.at(counts, inverse, 1.0)
    return unique_x, sums / counts


def shock_profile_diagnostics(
    cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
    *,
    search_window: tuple[float, float] = (0.15, 0.95),
    half_width: float = 0.05,
) -> dict[str, float | int]:
    branch = suction_side(cp_wall, x_wall, y_wall, alpha_deg)
    x, cp = _unique_sorted_profile(branch.x_over_c, branch.cp)
    gradient = np.gradient(cp, x, edge_order=2)
    search_indices = np.flatnonzero(
        (x >= search_window[0]) & (x <= search_window[1])
    )
    if search_indices.size < 5:
        raise ValueError("shock search contains fewer than five points")
    shock_index = int(search_indices[np.argmax(np.abs(gradient[search_indices]))])
    shock_x = float(x[shock_index])
    local_indices = np.flatnonzero(np.abs(x - shock_x) <= half_width)
    if local_indices.size < 7:
        raise ValueError("shock diagnostic window contains fewer than seven points")
    local_x = x[local_indices]
    local_cp = cp[local_indices]
    local_gradient = gradient[local_indices]
    edge_count = min(3, max(1, local_indices.size // 4))
    upstream_cp = float(np.median(local_cp[:edge_count]))
    downstream_cp = float(np.median(local_cp[-edge_count:]))
    plateau_jump = abs(downstream_cp - upstream_cp)
    max_gradient = float(np.max(np.abs(local_gradient)))
    return {
        "x_shock_over_c": shock_x,
        "window_start": float(local_x[0]),
        "window_end": float(local_x[-1]),
        "window_points": int(local_indices.size),
        "plateau_jump_abs_cp": plateau_jump,
        "max_adjacent_jump_abs_cp": float(np.max(np.abs(np.diff(local_cp)))),
        "max_abs_dcp_dx": max_gradient,
        "equivalent_width_over_c": float(
            plateau_jump / max(max_gradient, 1.0e-30)
        ),
    }


def percent_change(after: float, before: float) -> float:
    return 100.0 * (float(after) / float(before) - 1.0)


def extract_field_metrics(
    case_id: str,
    t04: dict[str, Any],
    t16: dict[str, Any],
) -> dict[str, Any]:
    if case_id == "wassing_a":
        field = t04["cases"][case_id]["field_metrics"]
        source = "T04_seed42_unified_metrics.json"
    elif case_id == "ood_highM_2":
        field = t16["results"][case_id]["nn_only"]["field_metrics"]
        source = "T16_sampled_strategy_results.json"
    else:
        raise KeyError(case_id)
    node = field["uniform_node"]
    cell = field["uniform_cell"]
    return {
        "source": source,
        "uniform_node": node,
        "uniform_cell": cell,
        "projection_effect_percent": {
            "rmse": percent_change(cell["rmse"], node["rmse"]),
            "rmae_channel_mean": percent_change(
                cell["rmae_channel_mean"], node["rmae_channel_mean"]
            ),
            "rmse_by_channel": {
                channel: percent_change(
                    cell["rmse_by_channel"][channel],
                    node["rmse_by_channel"][channel],
                )
                for channel in ("rho", "u", "v", "p")
            },
        },
    }


def analyse_reference(
    path: Path,
    coords: np.ndarray,
    field_metrics: dict[str, Any],
) -> dict[str, Any]:
    payload = load_torch_zip_numpy(path)
    cp_nodes = np.asarray(payload["cp"], dtype=np.float64)
    if cp_nodes.shape != coords.shape[:-1]:
        raise ValueError(
            f"{path.name}: Cp/coordinate shape mismatch "
            f"{cp_nodes.shape} vs {coords.shape[:-1]}"
        )
    cp_cells = nodes_to_cells(cp_nodes[..., None])[..., 0]
    coord_cells = nodes_to_cells(coords)
    shock_windows: dict[str, Any] = {}
    for half_width in (0.03, 0.05, 0.08):
        node_shock = shock_profile_diagnostics(
            cp_nodes[:, 0],
            coords[:, 0, 0],
            coords[:, 0, 1],
            float(payload["alpha_deg"]),
            half_width=half_width,
        )
        cell_shock = shock_profile_diagnostics(
            cp_cells[:, 0],
            coord_cells[:, 0, 0],
            coord_cells[:, 0, 1],
            float(payload["alpha_deg"]),
            half_width=half_width,
        )
        shock_effect = {
            key: percent_change(cell_shock[key], node_shock[key])
            for key in (
                "plateau_jump_abs_cp",
                "max_adjacent_jump_abs_cp",
                "max_abs_dcp_dx",
                "equivalent_width_over_c",
            )
        }
        shock_effect["shock_location_delta_over_c"] = (
            float(cell_shock["x_shock_over_c"])
            - float(node_shock["x_shock_over_c"])
        )
        shock_windows[f"{half_width:.2f}"] = {
            "half_width_over_c": half_width,
            "node": node_shock,
            "cell": cell_shock,
            "projection_effect_percent": shock_effect,
        }
    primary_shock = shock_windows["0.05"]
    return {
        "case_id": payload["case_id"],
        "split": payload["split"],
        "M_inf": float(payload["M_inf"]),
        "alpha_deg": float(payload["alpha_deg"]),
        "reference_path": str(path),
        "reference_sha256": sha256_file(path),
        "grid": {
            "node_shape": list(cp_nodes.shape),
            "cell_shape": list(cp_cells.shape),
        },
        "nn_vs_su2_field_metrics": field_metrics,
        "su2_reference_shock": {
            "primary_half_width_over_c": 0.05,
            "node": primary_shock["node"],
            "cell": primary_shock["cell"],
            "projection_effect_percent": primary_shock[
                "projection_effect_percent"
            ],
            "window_sensitivity": shock_windows,
        },
    }


def summary_row(case: dict[str, Any]) -> dict[str, Any]:
    field = case["nn_vs_su2_field_metrics"]
    shock = case["su2_reference_shock"]
    return {
        "case_id": case["case_id"],
        "M_inf": case["M_inf"],
        "alpha_deg": case["alpha_deg"],
        "node_rmse": field["uniform_node"]["rmse"],
        "cell_rmse": field["uniform_cell"]["rmse"],
        "cell_vs_node_rmse_percent": field["projection_effect_percent"]["rmse"],
        "reference_node_max_cp_jump": shock["node"][
            "max_adjacent_jump_abs_cp"
        ],
        "reference_cell_max_cp_jump": shock["cell"][
            "max_adjacent_jump_abs_cp"
        ],
        "reference_cp_jump_change_percent": shock[
            "projection_effect_percent"
        ]["max_adjacent_jump_abs_cp"],
        "reference_node_max_dcp_dx": shock["node"]["max_abs_dcp_dx"],
        "reference_cell_max_dcp_dx": shock["cell"]["max_abs_dcp_dx"],
        "reference_gradient_change_percent": shock[
            "projection_effect_percent"
        ]["max_abs_dcp_dx"],
        "reference_node_equivalent_width": shock["node"][
            "equivalent_width_over_c"
        ],
        "reference_cell_equivalent_width": shock["cell"][
            "equivalent_width_over_c"
        ],
        "reference_width_change_percent": shock[
            "projection_effect_percent"
        ]["equivalent_width_over_c"],
        "reference_shock_location_delta_over_c": shock[
            "projection_effect_percent"
        ]["shock_location_delta_over_c"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wassing-a", type=Path, required=True)
    parser.add_argument("--ood-highm-2", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--t04-json", type=Path, required=True)
    parser.add_argument("--t16-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    inputs = {
        "wassing_a": args.wassing_a.resolve(),
        "ood_highM_2": args.ood_highm_2.resolve(),
        "mesh_x": args.mesh_x.resolve(),
        "t04_json": args.t04_json.resolve(),
        "t16_json": args.t16_json.resolve(),
        "script": Path(__file__).resolve(),
        "revision_metrics": Path(__file__).with_name("revision_metrics.py").resolve(),
    }
    missing = [str(path) for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing T17 inputs: {missing}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    coords = load_plot3d_coordinates(inputs["mesh_x"])
    t04 = json.loads(inputs["t04_json"].read_text(encoding="utf-8"))
    t16 = json.loads(inputs["t16_json"].read_text(encoding="utf-8"))
    cases = [
        analyse_reference(
            inputs["wassing_a"],
            coords,
            extract_field_metrics("wassing_a", t04, t16),
        ),
        analyse_reference(
            inputs["ood_highM_2"],
            coords,
            extract_field_metrics("ood_highM_2", t04, t16),
        ),
    ]
    if [case["case_id"] for case in cases] != ["wassing_a", "ood_highM_2"]:
        raise AssertionError("reference case IDs do not match frozen T17 scope")

    results_path = output_dir / "T17_node_cell_smoothing_results.json"
    csv_path = output_dir / "T17_node_cell_smoothing_summary.csv"
    protocol_path = output_dir / "T17_node_cell_smoothing_protocol.json"
    write_json_atomic(
        results_path,
        {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "definitions": {
                "field_effect_percent": "100*(cell_metric/node_metric - 1)",
                "shock_effect_percent": (
                    "100*(cell_diagnostic/node_diagnostic - 1)"
                ),
                "negative_percent": (
                    "quantity is reduced by four-neighbour node-to-cell averaging"
                ),
                "equivalent_shock_width": (
                    "absolute local Cp plateau jump / maximum local |dCp/dx|"
                ),
                "additional_profile_smoothing": "none",
                "shock_half_width_sensitivity_over_c": [0.03, 0.05, 0.08],
            },
            "cases": {case["case_id"]: case for case in cases},
        },
    )
    rows = [summary_row(case) for case in cases]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "scope": {
            "cases": ["wassing_a", "ood_highM_2"],
            "seed": 42,
            "model_inference": False,
            "solver_iterations": 0,
            "retuning": False,
            "interpolation": False,
            "field_metric_sources": [
                "T04_seed42_unified_metrics.json",
                "T16_sampled_strategy_results.json",
            ],
        },
        "inputs": {
            name: {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in inputs.items()
        },
        "artifacts": {
            "results": {
                "path": str(results_path),
                "size_bytes": results_path.stat().st_size,
                "sha256": sha256_file(results_path),
            },
            "summary_csv": {
                "path": str(csv_path),
                "size_bytes": csv_path.stat().st_size,
                "sha256": sha256_file(csv_path),
            },
        },
    }
    write_json_atomic(protocol_path, protocol)
    print(json.dumps(protocol, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
