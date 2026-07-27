#!/usr/bin/env python3
"""POD + RBF interpolation baseline for reviewer item R1-3.

Hyperparameters are selected only on a deterministic 80/20 split of the 100
training cases.  The selected protocol is then refit on all 100 cases and
evaluated, without further tuning, on val_wassing, val_lhs, and test_ood.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.interpolate import RBFInterpolator


def discover_project_root() -> Path:
    script = Path(__file__).resolve()
    for candidate in (Path.cwd().resolve(), script.parents[1], script.parents[2]):
        if (candidate / "revision_tools" / "revision_metrics.py").is_file():
            return candidate
        if (candidate / "dataset.py").is_file() and (
            script.parent / "revision_metrics.py"
        ).is_file():
            return candidate
    raise FileNotFoundError("Cannot locate NNFoil project root")


PROJECT_ROOT = discover_project_root()
sys.path.insert(0, str(PROJECT_ROOT / "revision_tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from revision_metrics import (  # noqa: E402
    cell_areas_from_coordinates,
    dual_grid_metrics,
    engineering_metrics,
)


ENERGY_TARGETS = (0.99, 0.999, 0.9999)
SMOOTHING_VALUES = (0.0, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2)
EVAL_SPLITS = ("val_wassing", "val_lhs", "test_ood")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def load_case(processed_root: Path, record: dict[str, Any]) -> dict[str, Any]:
    path = (processed_root / record["pt_path"]).resolve()
    payload = torch.load(path, weights_only=False, map_location="cpu")
    return {
        "case_id": record["case_id"],
        "split": record["split"],
        "M_inf": float(record["M_inf"]),
        "alpha_deg": float(record["alpha_deg"]),
        "primitives": payload["primitives"].detach().cpu().numpy().astype(
            np.float32, copy=False
        ),
        "mach": payload["mach"].detach().cpu().numpy(),
        "cp": payload["cp"].detach().cpu().numpy(),
        "path": str(path),
        "sha256": sha256_file(path),
    }


def fit_pod(snapshots: np.ndarray) -> dict[str, Any]:
    mean = np.mean(snapshots, axis=0, dtype=np.float64).astype(np.float32)
    centered = snapshots - mean
    gram = np.asarray(centered @ centered.T, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    tolerance = max(float(eigenvalues[0]) * 1.0e-12, 1.0e-30)
    keep = eigenvalues > tolerance
    eigenvalues = eigenvalues[keep]
    eigenvectors = eigenvectors[:, keep]
    modes = (
        centered.T @ eigenvectors / np.sqrt(eigenvalues)[None, :]
    ).astype(np.float32)
    coefficients = (eigenvectors * np.sqrt(eigenvalues)[None, :]).astype(
        np.float64
    )
    energy = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    return {
        "mean": mean,
        "modes": modes,
        "coefficients": coefficients,
        "eigenvalues": eigenvalues,
        "cumulative_energy": energy,
    }


def rank_for_energy(cumulative_energy: np.ndarray, target: float) -> int:
    return int(np.searchsorted(cumulative_energy, target, side="left") + 1)


def normalize_parameters(
    parameters: np.ndarray,
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = np.mean(parameters, axis=0)
    if scale is None:
        scale = np.std(parameters, axis=0, ddof=1)
    if np.any(scale <= 0.0):
        raise ValueError("Parameter normalization has zero scale")
    return (parameters - mean) / scale, mean, scale


def predict(
    pod: dict[str, Any],
    train_parameters: np.ndarray,
    query_parameters: np.ndarray,
    rank: int,
    smoothing: float,
) -> np.ndarray:
    interpolator = RBFInterpolator(
        train_parameters,
        pod["coefficients"][:, :rank],
        kernel="thin_plate_spline",
        smoothing=smoothing,
        degree=1,
    )
    coefficients = interpolator(query_parameters)
    return (
        pod["mean"][None, :]
        + coefficients.astype(np.float32) @ pod["modes"][:, :rank].T
    )


def primitives_to_mach_cp(
    primitives: np.ndarray, mach_inf: float, gamma: float = 1.4
) -> tuple[np.ndarray, np.ndarray]:
    rho = np.maximum(primitives[..., 0], 1.0e-6)
    pressure = np.maximum(primitives[..., 3], 1.0e-6)
    speed = np.sqrt(primitives[..., 1] ** 2 + primitives[..., 2] ** 2)
    mach = speed / np.sqrt(gamma * pressure / rho)
    cp = (pressure - 1.0) / (0.5 * gamma * mach_inf**2)
    return mach, cp


def evaluate_prediction(
    prediction: np.ndarray,
    case: dict[str, Any],
    cell_area: np.ndarray,
    x_wall: np.ndarray,
    y_wall: np.ndarray,
) -> dict[str, Any]:
    mach, cp = primitives_to_mach_cp(prediction, case["M_inf"])
    field = dual_grid_metrics(prediction, case["primitives"], cell_area)
    engineering = engineering_metrics(
        cp[:, 0],
        case["cp"][:, 0],
        x_wall,
        y_wall,
        case["alpha_deg"],
    )
    return {
        "uniform_node_rmse": field["uniform_node"]["rmse"],
        "uniform_node_rmae": field["uniform_node"]["rmae"],
        "area_weighted_cell_rmse": field["area_weighted_cell"]["rmse"],
        "area_weighted_cell_rmae": field["area_weighted_cell"]["rmae"],
        "mach_rmse": float(np.sqrt(np.mean((mach - case["mach"]) ** 2))),
        "cp_field_rmse": float(np.sqrt(np.mean((cp - case["cp"]) ** 2))),
        "cp_wall_rmse": engineering["cp_full_rmse"],
        "cp_shockfoot_rmse": engineering["cp_shockfoot_rmse"],
        "abs_shock_location_error": engineering["abs_shock_location_error"],
        "shock_gradient_prominence_reference": engineering["reference_shock"][
            "gradient_prominence"
        ],
        "abs_CL_error": engineering["abs_CL_error"],
        "abs_CD_error": engineering["abs_CD_error"],
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "uniform_node_rmse",
        "uniform_node_rmae",
        "area_weighted_cell_rmse",
        "area_weighted_cell_rmae",
        "mach_rmse",
        "cp_field_rmse",
        "cp_wall_rmse",
        "abs_CL_error",
        "abs_CD_error",
    ]
    return {
        key: {
            "mean": float(np.mean([record["metrics"][key] for record in records])),
            "sample_std": float(
                np.std([record["metrics"][key] for record in records], ddof=1)
            )
            if len(records) > 1
            else 0.0,
            "max": float(np.max([record["metrics"][key] for record in records])),
        }
        for key in keys
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-seed", type=int, default=20260724)
    parser.add_argument("--validation-count", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists and will not be overwritten: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))

    meta_path = processed_root / "meta.json"
    grid_path = processed_root / "grid_info.pt"
    meta = load_json(meta_path)
    records = meta["cases"]
    train_records = [record for record in records if record["split"] == "train"]
    if len(train_records) != 100:
        raise RuntimeError(f"Expected 100 training cases, got {len(train_records)}")

    rng = np.random.default_rng(args.validation_seed)
    validation_indices = np.sort(
        rng.choice(len(train_records), size=args.validation_count, replace=False)
    )
    validation_set = set(int(value) for value in validation_indices)
    fit_indices = [index for index in range(100) if index not in validation_set]
    train_cases = [load_case(processed_root, record) for record in train_records]
    shape = train_cases[0]["primitives"].shape
    snapshots = np.stack(
        [case["primitives"].reshape(-1) for case in train_cases], axis=0
    )
    parameters = np.asarray(
        [[case["M_inf"], case["alpha_deg"]] for case in train_cases],
        dtype=np.float64,
    )

    fit_snapshots = snapshots[fit_indices]
    fit_parameters_raw = parameters[fit_indices]
    validation_parameters_raw = parameters[validation_indices]
    fit_parameters, parameter_mean, parameter_scale = normalize_parameters(
        fit_parameters_raw
    )
    validation_parameters, _, _ = normalize_parameters(
        validation_parameters_raw, parameter_mean, parameter_scale
    )
    validation_pod = fit_pod(fit_snapshots)

    selection: list[dict[str, Any]] = []
    for energy_target in ENERGY_TARGETS:
        rank = rank_for_energy(
            validation_pod["cumulative_energy"], energy_target
        )
        for smoothing in SMOOTHING_VALUES:
            predicted = predict(
                validation_pod,
                fit_parameters,
                validation_parameters,
                rank,
                smoothing,
            )
            errors = predicted - snapshots[validation_indices]
            per_case_rmse = np.sqrt(np.mean(errors.astype(np.float64) ** 2, axis=1))
            selection.append(
                {
                    "energy_target": energy_target,
                    "rank": rank,
                    "smoothing": smoothing,
                    "validation_rmse_mean": float(np.mean(per_case_rmse)),
                    "validation_rmse_max": float(np.max(per_case_rmse)),
                }
            )
    selected = min(
        selection,
        key=lambda row: (row["validation_rmse_mean"], row["rank"], row["smoothing"]),
    )

    all_parameters, full_parameter_mean, full_parameter_scale = normalize_parameters(
        parameters
    )
    final_pod = fit_pod(snapshots)
    final_rank = rank_for_energy(
        final_pod["cumulative_energy"], selected["energy_target"]
    )
    grid = torch.load(grid_path, weights_only=False, map_location="cpu")
    coords = grid["x_coords"].detach().cpu().numpy()
    cell_area = cell_areas_from_coordinates(coords)
    x_wall, y_wall = coords[:, 0, 0], coords[:, 0, 1]

    split_results: dict[str, Any] = {}
    for split in EVAL_SPLITS:
        split_records = [record for record in records if record["split"] == split]
        cases = [load_case(processed_root, record) for record in split_records]
        query_raw = np.asarray(
            [[case["M_inf"], case["alpha_deg"]] for case in cases],
            dtype=np.float64,
        )
        query, _, _ = normalize_parameters(
            query_raw, full_parameter_mean, full_parameter_scale
        )
        predictions = predict(
            final_pod,
            all_parameters,
            query,
            final_rank,
            selected["smoothing"],
        )
        rows = []
        for case, flat_prediction in zip(cases, predictions, strict=True):
            prediction = flat_prediction.reshape(shape)
            rows.append(
                {
                    "case_id": case["case_id"],
                    "M_inf": case["M_inf"],
                    "alpha_deg": case["alpha_deg"],
                    "metrics": evaluate_prediction(
                        prediction, case, cell_area, x_wall, y_wall
                    ),
                }
            )
        split_results[split] = {
            "n_cases": len(rows),
            "summary": aggregate(rows),
            "per_case": rows,
        }

    payload = {
        "schema_version": 1,
        "status": "complete",
        "purpose": "R1-3 POD+RBF interpolation baseline",
        "created_unix": time.time(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "data": {
            "processed_root": str(processed_root),
            "meta_sha256": sha256_file(meta_path),
            "grid_info_sha256": sha256_file(grid_path),
            "training_case_count": 100,
            "snapshot_shape": shape,
        },
        "selection_protocol": {
            "seed": args.validation_seed,
            "fit_case_ids": [train_cases[index]["case_id"] for index in fit_indices],
            "validation_case_ids": [
                train_cases[int(index)]["case_id"] for index in validation_indices
            ],
            "energy_targets": ENERGY_TARGETS,
            "smoothing_values": SMOOTHING_VALUES,
            "kernel": "thin_plate_spline",
            "degree": 1,
            "criterion": "mean uniform-node primitive RMSE on held-out train cases",
            "candidates": selection,
            "selected": selected,
        },
        "final_model": {
            "rank": final_rank,
            "retained_energy": float(final_pod["cumulative_energy"][final_rank - 1]),
            "parameter_mean": full_parameter_mean.tolist(),
            "parameter_scale": full_parameter_scale.tolist(),
        },
        "results": split_results,
    }
    write_json_atomic(output, payload)
    print(f"[OK] selected={selected}")
    for split, result in split_results.items():
        print(
            f"[{split}] node_RMSE="
            f"{result['summary']['uniform_node_rmse']['mean']:.6e}, "
            f"area_RMSE="
            f"{result['summary']['area_weighted_cell_rmse']['mean']:.6e}"
        )
    print(f"[OK] output={output}")
    print(f"[OK] sha256={sha256_file(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
