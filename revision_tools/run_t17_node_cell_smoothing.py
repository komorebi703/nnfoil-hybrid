#!/usr/bin/env python3
"""T17 audit of the shared four-neighbour node-to-cell averaging.

The reviewer asked whether applying the same node-to-cell average to the
neural prediction and the SU2 reference makes the two fields artificially
similar near a shock.  This script freezes two representative cases:

* ``wassing_a`` (in-distribution reference case);
* ``ood_highM_2`` (strong-shock OOD case).

For the seed-42 network it reports uniform-node and uniform-cell field
errors, wall and shock-foot Cp errors before/after projection, and the
effect of the four-neighbour average on the SU2 reference shock itself.
The shock-strength diagnostics use the suction-side Cp profile with no
additional moving-average smoothing:

* maximum adjacent Cp jump in a +/-0.05c shock window;
* maximum |dCp/d(x/c)| in the same window;
* equivalent shock width = local plateau jump / maximum gradient.

No solver iterations, retuning, interpolation, or case selection occur.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from revision_metrics import (
    dual_grid_metrics,
    nodes_to_cells,
    suction_side,
    wall_cp_errors,
)


SCHEMA_VERSION = "T17-node-cell-smoothing-v1"
CASES = (
    ("val_wassing", "wassing_a"),
    ("test_ood", "ood_highM_2"),
)
GAMMA = 1.4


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


def percent_change(after: float, before: float) -> float:
    return 100.0 * (float(after) / float(before) - 1.0)


def _unique_sorted_profile(x: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    search_mask = (x >= search_window[0]) & (x <= search_window[1])
    if np.count_nonzero(search_mask) < 5:
        raise ValueError("shock search contains fewer than five points")
    search_indices = np.flatnonzero(search_mask)
    shock_index = int(search_indices[np.argmax(np.abs(gradient[search_indices]))])
    shock_x = float(x[shock_index])
    local_mask = np.abs(x - shock_x) <= half_width
    local_indices = np.flatnonzero(local_mask)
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
    max_adjacent_jump = float(np.max(np.abs(np.diff(local_cp))))
    equivalent_width = plateau_jump / max(max_gradient, 1.0e-30)
    return {
        "x_shock_over_c": shock_x,
        "window_start": float(local_x[0]),
        "window_end": float(local_x[-1]),
        "window_points": int(local_indices.size),
        "plateau_jump_abs_cp": plateau_jump,
        "max_adjacent_jump_abs_cp": max_adjacent_jump,
        "max_abs_dcp_dx": max_gradient,
        "equivalent_width_over_c": float(equivalent_width),
    }


def audit_inputs(root: Path, checkpoint_path: Path) -> dict[str, Any]:
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "dataset.py").is_file()
        else root
    )
    revision_metrics_path = Path(__file__).with_name("revision_metrics.py")
    files = {
        "script": Path(__file__).resolve(),
        "revision_metrics": revision_metrics_path.resolve(),
        "checkpoint": checkpoint_path.resolve(),
    }
    for split, case_id in CASES:
        files[f"reference_{case_id}"] = (
            root / "data" / "processed" / split / f"{case_id}.pt"
        ).resolve()
    files["dataset_module"] = (code_root / "dataset.py").resolve()
    files["model_module"] = (code_root / "model.py").resolve()
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing T17 inputs: {missing}")
    return {
        "status": "passed",
        "schema_version": SCHEMA_VERSION,
        "files": {
            name: {
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for name, path in files.items()
        },
        "cases": [
            {"split": split, "case_id": case_id}
            for split, case_id in CASES
        ],
        "definitions": {
            "field_effect_percent": "100*(cell_metric/node_metric - 1)",
            "shock_effect_percent": "100*(cell_diagnostic/node_diagnostic - 1)",
            "negative_percent": "quantity is reduced by node-to-cell averaging",
            "equivalent_shock_width": (
                "absolute local Cp plateau jump divided by maximum local |dCp/dx|"
            ),
        },
    }


def load_model(root: Path, device: torch.device) -> tuple[Any, Path]:
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "dataset.py").is_file()
        else root
    )
    sys.path.insert(0, str(code_root))
    from model import ParametricFlowNet

    checkpoint_path = next(
        path
        for path in (
            root / "run01" / "best_model.pt",
            root / "data_generation" / "run01" / "best_model.pt",
        )
        if path.is_file()
    )
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    cfg = checkpoint.get("config", {})
    model = ParametricFlowNet(
        hidden_dim=cfg.get("hidden_dim", 128),
        n_layers=cfg.get("n_layers", 5),
        fourier_features=cfg.get("fourier_features", 128),
        fourier_sigma=cfg.get("fourier_sigma", 1.0),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint_path


def get_dataset(root: Path, split: str, device: torch.device) -> Any:
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "dataset.py").is_file()
        else root
    )
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from dataset import ParametricFlowDataset

    with contextlib.redirect_stdout(io.StringIO()):
        return ParametricFlowDataset(
            root / "data" / "processed",
            split=split,
            device=device,
            normalize_params=True,
            preload_to_device=True,
        )


def analyse_case(
    model: Any,
    dataset: Any,
    case_id: str,
) -> dict[str, Any]:
    index = dataset.case_ids.index(case_id)
    sample = dataset[index]
    with torch.no_grad():
        prediction = model(
            sample["params"].unsqueeze(0),
            sample["coords"],
            params_raw=sample["params_raw"].unsqueeze(0),
        )[0]

    reference = sample["primitives"]
    coords = sample["coords"]
    ma = float(sample["params_raw"][0])
    alpha_deg = float(sample["params_raw"][1])
    field = dual_grid_metrics(
        prediction,
        reference,
        np.ones((prediction.shape[0], prediction.shape[1] - 1)),
    )

    prediction_np = prediction.detach().cpu().numpy()
    reference_np = reference.detach().cpu().numpy()
    coords_np = coords.detach().cpu().numpy()
    prediction_cells = nodes_to_cells(prediction_np)
    reference_cells = nodes_to_cells(reference_np)
    coordinate_cells = nodes_to_cells(coords_np)

    cp_scale = 0.5 * GAMMA * ma**2
    prediction_cp_nodes = (prediction_np[:, 0, 3] - 1.0) / cp_scale
    reference_cp_nodes = (reference_np[:, 0, 3] - 1.0) / cp_scale
    dataset_cp_nodes = sample["cp"][:, 0].detach().cpu().numpy()
    cp_consistency_max_abs = float(
        np.max(np.abs(reference_cp_nodes - dataset_cp_nodes))
    )
    if cp_consistency_max_abs > 1.0e-5:
        raise AssertionError(
            f"{case_id}: primitive/Cp inconsistency {cp_consistency_max_abs}"
        )

    prediction_cp_cells = (prediction_cells[:, 0, 3] - 1.0) / cp_scale
    reference_cp_cells = (reference_cells[:, 0, 3] - 1.0) / cp_scale
    node_cp_error = wall_cp_errors(
        prediction_cp_nodes,
        reference_cp_nodes,
        coords_np[:, 0, 0],
        coords_np[:, 0, 1],
        alpha_deg,
        smoothing_width=5,
    )
    cell_cp_error = wall_cp_errors(
        prediction_cp_cells,
        reference_cp_cells,
        coordinate_cells[:, 0, 0],
        coordinate_cells[:, 0, 1],
        alpha_deg,
        smoothing_width=5,
    )
    node_shock = shock_profile_diagnostics(
        reference_cp_nodes,
        coords_np[:, 0, 0],
        coords_np[:, 0, 1],
        alpha_deg,
    )
    cell_shock = shock_profile_diagnostics(
        reference_cp_cells,
        coordinate_cells[:, 0, 0],
        coordinate_cells[:, 0, 1],
        alpha_deg,
    )

    node_field = field["uniform_node"]
    cell_field = field["uniform_cell"]
    return {
        "case_id": case_id,
        "M_inf": ma,
        "alpha_deg": alpha_deg,
        "shape": {
            "nodes": list(prediction_np.shape),
            "cells": list(prediction_cells.shape),
        },
        "cp_consistency_max_abs": cp_consistency_max_abs,
        "nn_vs_su2": {
            "uniform_node": node_field,
            "uniform_cell": cell_field,
            "projection_effect_percent": {
                "rmse": percent_change(cell_field["rmse"], node_field["rmse"]),
                "rmae": percent_change(
                    cell_field["rmae_channel_mean"],
                    node_field["rmae_channel_mean"],
                ),
                "rmse_by_channel": {
                    channel: percent_change(
                        cell_field["rmse_by_channel"][channel],
                        node_field["rmse_by_channel"][channel],
                    )
                    for channel in ("rho", "u", "v", "p")
                },
            },
            "wall_cp": {
                "node": {
                    "full_rmse": node_cp_error["cp_full_rmse"],
                    "shockfoot_rmse": node_cp_error["cp_shockfoot_rmse"],
                    "abs_shock_location_error": node_cp_error[
                        "abs_shock_location_error"
                    ],
                },
                "cell": {
                    "full_rmse": cell_cp_error["cp_full_rmse"],
                    "shockfoot_rmse": cell_cp_error["cp_shockfoot_rmse"],
                    "abs_shock_location_error": cell_cp_error[
                        "abs_shock_location_error"
                    ],
                },
                "projection_effect_percent": {
                    "full_rmse": percent_change(
                        cell_cp_error["cp_full_rmse"],
                        node_cp_error["cp_full_rmse"],
                    ),
                    "shockfoot_rmse": percent_change(
                        cell_cp_error["cp_shockfoot_rmse"],
                        node_cp_error["cp_shockfoot_rmse"],
                    ),
                },
            },
        },
        "su2_reference_shock": {
            "node": node_shock,
            "cell": cell_shock,
            "projection_effect_percent": {
                "plateau_jump_abs_cp": percent_change(
                    cell_shock["plateau_jump_abs_cp"],
                    node_shock["plateau_jump_abs_cp"],
                ),
                "max_adjacent_jump_abs_cp": percent_change(
                    cell_shock["max_adjacent_jump_abs_cp"],
                    node_shock["max_adjacent_jump_abs_cp"],
                ),
                "max_abs_dcp_dx": percent_change(
                    cell_shock["max_abs_dcp_dx"],
                    node_shock["max_abs_dcp_dx"],
                ),
                "equivalent_width_over_c": percent_change(
                    cell_shock["equivalent_width_over_c"],
                    node_shock["equivalent_width_over_c"],
                ),
                "shock_location_delta_over_c": (
                    float(cell_shock["x_shock_over_c"])
                    - float(node_shock["x_shock_over_c"])
                ),
            },
        },
    }


def summary_row(case: dict[str, Any]) -> dict[str, Any]:
    field = case["nn_vs_su2"]
    cp = field["wall_cp"]
    shock = case["su2_reference_shock"]
    return {
        "case_id": case["case_id"],
        "M_inf": case["M_inf"],
        "alpha_deg": case["alpha_deg"],
        "node_rmse": field["uniform_node"]["rmse"],
        "cell_rmse": field["uniform_cell"]["rmse"],
        "cell_vs_node_rmse_percent": field["projection_effect_percent"]["rmse"],
        "node_shockfoot_cp_rmse": cp["node"]["shockfoot_rmse"],
        "cell_shockfoot_cp_rmse": cp["cell"]["shockfoot_rmse"],
        "cell_vs_node_shockfoot_cp_rmse_percent": cp[
            "projection_effect_percent"
        ]["shockfoot_rmse"],
        "reference_node_max_cp_jump": shock["node"]["max_adjacent_jump_abs_cp"],
        "reference_cell_max_cp_jump": shock["cell"]["max_adjacent_jump_abs_cp"],
        "reference_cp_jump_change_percent": shock["projection_effect_percent"][
            "max_adjacent_jump_abs_cp"
        ],
        "reference_node_equivalent_width": shock["node"][
            "equivalent_width_over_c"
        ],
        "reference_cell_equivalent_width": shock["cell"][
            "equivalent_width_over_c"
        ],
        "reference_width_change_percent": shock["projection_effect_percent"][
            "equivalent_width_over_c"
        ],
        "reference_shock_location_delta_over_c": shock[
            "projection_effect_percent"
        ]["shock_location_delta_over_c"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    root = find_project_root()
    checkpoint_path = next(
        path
        for path in (
            root / "run01" / "best_model.pt",
            root / "data_generation" / "run01" / "best_model.pt",
        )
        if path.is_file()
    )
    audit = audit_inputs(root, checkpoint_path)
    if args.audit_only:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return
    if args.output_dir is None:
        parser.error("--output-dir is required unless --audit-only is used")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint_path = load_model(root, device)
    datasets = {
        split: get_dataset(root, split, device)
        for split, _ in CASES
    }
    cases = [
        analyse_case(model, datasets[split], case_id)
        for split, case_id in CASES
    ]
    rows = [summary_row(case) for case in cases]

    results_path = output_dir / "T17_node_cell_smoothing_results.json"
    csv_path = output_dir / "T17_node_cell_smoothing_summary.csv"
    protocol_path = output_dir / "T17_node_cell_smoothing_protocol.json"
    results = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "cases": {case["case_id"]: case for case in cases},
    }
    write_json_atomic(results_path, results)
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "device": str(device),
            "cuda_device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        "scope": {
            "cases": [
                {"split": split, "case_id": case_id}
                for split, case_id in CASES
            ],
            "seed": 42,
            "solver_iterations": 0,
            "retuning": False,
            "interpolation": False,
        },
        "input_audit": audit,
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
