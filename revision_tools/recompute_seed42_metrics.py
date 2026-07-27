#!/usr/bin/env python3
"""Recompute the four seed-42 reference cases with the unified T04 metrics."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from revision_metrics import dual_grid_metrics, engineering_metrics


EXPECTED_NODE_RMSE = {
    "wassing_a": 0.003229334484785795,
    "wassing_b": 0.0030809487216174603,
    "wassing_c": 0.003248053602874279,
    "wassing_d": 0.005755980499088764,
}

SUBMITTED_TABLE2_RMAE_PERCENT = {
    "wassing_a": 0.32,
    "wassing_b": 0.31,
    "wassing_c": 0.32,
    "wassing_d": 0.58,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = find_project_root()
    device = torch.device(args.device)
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "dataset.py").is_file()
        else root
    )
    sys.path.insert(0, str(code_root))
    from dataset import ParametricFlowDataset
    from model import ParametricFlowNet
    from solver_core import compute_cell_geometry_torch

    with contextlib.redirect_stdout(io.StringIO()):
        dataset = ParametricFlowDataset(
            root / "data" / "processed",
            split="val_wassing",
            device=device,
            normalize_params=True,
            preload_to_device=True,
        )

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

    coords = dataset.coords
    coords_np = coords.detach().cpu().numpy()
    xx = np.r_[coords_np[:, :, 0], coords_np[:1, :, 0]]
    yy = np.r_[coords_np[:, :, 1], coords_np[:1, :, 1]]
    geom = compute_cell_geometry_torch(xx, yy, device=device)
    cell_area = geom["area"]

    cases = {}
    max_abs_rmse_delta = 0.0
    with torch.no_grad():
        for index, case_id in enumerate(dataset.case_ids):
            sample = dataset[index]
            prediction = model(
                sample["params"].unsqueeze(0),
                sample["coords"],
                params_raw=sample["params_raw"].unsqueeze(0),
            )[0]
            field = dual_grid_metrics(
                prediction, sample["primitives"], cell_area
            )
            node_rmse = field["uniform_node"]["rmse"]
            rmse_delta = node_rmse - EXPECTED_NODE_RMSE[case_id]
            max_abs_rmse_delta = max(max_abs_rmse_delta, abs(rmse_delta))

            ma = float(sample["params_raw"][0])
            alpha_deg = float(sample["params_raw"][1])
            pred_cp_wall = (
                prediction[:, 0, 3] - 1.0
            ) / (0.5 * 1.4 * ma**2)
            engineering = engineering_metrics(
                pred_cp_wall,
                sample["cp"][:, 0],
                sample["coords"][:, 0, 0],
                sample["coords"][:, 0, 1],
                alpha_deg,
            )
            cases[case_id] = {
                "M_inf": ma,
                "alpha_deg": alpha_deg,
                "field_metrics": field,
                "engineering_metrics": engineering,
                "legacy_expected_node_rmse": EXPECTED_NODE_RMSE[case_id],
                "node_rmse_minus_legacy": rmse_delta,
                "submitted_table2_audit": {
                    "submitted_label": "RMAE (%)",
                    "submitted_value": SUBMITTED_TABLE2_RMAE_PERCENT[case_id],
                    "reconstructed_as_100x_rmse_rounded_2dp": round(
                        100.0 * node_rmse, 2
                    ),
                    "eq13_rmae_percent": (
                        100.0
                        * field["uniform_node"]["rmae_channel_mean"]
                    ),
                    "global_l1_relative_mae_percent": (
                        100.0
                        * field["uniform_node"]["global_l1_relative_mae"]
                    ),
                },
            }

    if max_abs_rmse_delta > 5.0e-9:
        raise AssertionError(
            f"seed-42 legacy RMSE mismatch: max delta {max_abs_rmse_delta}"
        )
    result = {
        "status": "passed",
        "device": str(device),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256(checkpoint_path),
        },
        "grid": {
            "nodes": list(coords.shape[:-1]),
            "cells": list(cell_area.shape),
            "area_min": float(cell_area.min()),
            "area_max": float(cell_area.max()),
            "area_dynamic_range": float(cell_area.max() / cell_area.min()),
        },
        "compatibility": {
            "metric": "uniform_node.rmse",
            "tolerance": 5.0e-9,
            "max_abs_delta": max_abs_rmse_delta,
        },
        "submitted_table2_metric_audit": {
            "finding": (
                "All four submitted values labelled RMAE (%) equal "
                "100*uniform-node RMSE rounded to two decimals, not Eq. (13) RMAE."
            ),
            "all_four_values_exact_after_rounding": all(
                round(
                    100.0
                    * cases[case_id]["field_metrics"]["uniform_node"]["rmse"],
                    2,
                )
                == submitted_value
                for case_id, submitted_value
                in SUBMITTED_TABLE2_RMAE_PERCENT.items()
            ),
        },
        "cases": cases,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
