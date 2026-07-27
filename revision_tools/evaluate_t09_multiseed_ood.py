#!/usr/bin/env python3
"""Evaluate all ten OOD cases for three seeds with the unified T04 metrics.

This is the NN-only half of reviewer item R1-8/T09.  It is intentionally
device-selectable so it can run on CPU while a long solver batch owns the GPU.
The later NN-init refinement sweeps consume these same checkpoints/case ids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def discover_project_root() -> Path:
    script_path = Path(__file__).resolve()
    environment_root = os.environ.get("NNFOIL_PROJECT_ROOT")
    candidates = [
        Path(environment_root).expanduser().resolve()
        if environment_root
        else None,
        Path.cwd().resolve(),
        script_path.parents[1],
        script_path.parents[2],
    ]
    for candidate in candidates:
        if candidate is not None and all(
            (candidate / filename).is_file()
            for filename in ("dataset.py", "model.py")
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing dataset.py and model.py; "
        "run from the data_generation directory or set NNFOIL_PROJECT_ROOT"
    )


PROJECT_ROOT = discover_project_root()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import ParametricFlowDataset  # noqa: E402
from model import ParametricFlowNet  # noqa: E402
from revision_metrics import (  # noqa: E402
    cell_areas_from_coordinates,
    dual_grid_metrics,
    engineering_metrics,
)


OOD_CASES = [
    "ood_highM_1",
    "ood_highM_2",
    "ood_highM_3",
    "ood_highM_4",
    "ood_highA_1",
    "ood_highA_2",
    "ood_highA_3",
    "ood_highA_4",
    "ood_lowM_1",
    "ood_lowM_2",
]
ARCHITECTURE_KEYS = (
    "hidden_dim",
    "n_layers",
    "fourier_features",
    "fourier_sigma",
)
DEFAULT_ARCHITECTURE = {
    "hidden_dim": 128,
    "n_layers": 5,
    "fourier_features": 128,
    "fourier_sigma": 1.0,
}
AGGREGATE_METRICS = (
    "uniform_node_rmse",
    "uniform_node_rmae",
    "area_weighted_cell_rmse",
    "area_weighted_cell_rmae",
    "mach_rmse",
    "cp_field_rmse",
    "cp_wall_rmse",
    "cp_shockfoot_rmse",
    "abs_shock_location_error",
    "abs_CL_error",
    "abs_CD_error",
)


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


def parse_checkpoint_spec(specification: str) -> tuple[int, Path]:
    try:
        seed_text, path_text = specification.split("=", 1)
        seed = int(seed_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "checkpoint must have form SEED=/absolute/path/best_model.pt"
        ) from exc
    path = Path(path_text).expanduser().resolve()
    return seed, path


def resolve_architecture(checkpoint_path: Path) -> tuple[dict[str, Any], Path | None]:
    config_path = checkpoint_path.parent / "config.json"
    if config_path.is_file():
        config = load_json(config_path)
        architecture = {
            key: config.get(key, DEFAULT_ARCHITECTURE[key])
            for key in ARCHITECTURE_KEYS
        }
        return architecture, config_path
    return dict(DEFAULT_ARCHITECTURE), None


def load_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[ParametricFlowNet, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path, weights_only=False, map_location=device
    )
    architecture, config_path = resolve_architecture(checkpoint_path)
    embedded_config = checkpoint.get("config")
    if isinstance(embedded_config, dict):
        embedded_architecture = {
            key: embedded_config.get(key, DEFAULT_ARCHITECTURE[key])
            for key in ARCHITECTURE_KEYS
        }
        if embedded_architecture != architecture and config_path is not None:
            raise RuntimeError(
                f"Embedded/checkpoint-directory architecture differs for "
                f"{checkpoint_path}"
            )
        architecture = embedded_architecture

    model = ParametricFlowNet(
        hidden_dim=int(architecture["hidden_dim"]),
        n_layers=int(architecture["n_layers"]),
        fourier_features=int(architecture["fourier_features"]),
        fourier_sigma=float(architecture["fourier_sigma"]),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "config_path": str(config_path) if config_path else None,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "architecture": architecture,
        "checkpoint_iter": checkpoint.get("iter"),
        "checkpoint_val_rmse": checkpoint.get("val_rmse"),
    }


def primitives_to_mach_cp(
    primitives: torch.Tensor, mach_inf: float, gamma: float = 1.4
) -> tuple[torch.Tensor, torch.Tensor]:
    rho = primitives[..., 0].clamp(min=1.0e-6)
    u = primitives[..., 1]
    v = primitives[..., 2]
    pressure = primitives[..., 3].clamp(min=1.0e-6)
    mach = torch.sqrt(u * u + v * v) / torch.sqrt(gamma * pressure / rho)
    cp = (pressure - 1.0) / (0.5 * gamma * mach_inf * mach_inf)
    return mach, cp


def evaluate_case(
    model: ParametricFlowNet,
    sample: dict[str, Any],
    cell_area: np.ndarray,
    x_wall: np.ndarray,
    y_wall: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    with torch.no_grad():
        prediction = model(
            sample["params"].unsqueeze(0),
            sample["coords"],
            params_raw=sample["params_raw"].unsqueeze(0),
        )[0]
    inference_seconds = time.perf_counter() - started

    mach_inf = float(sample["params_raw"][0].item())
    alpha_deg = float(sample["params_raw"][1].item())
    predicted_mach, predicted_cp = primitives_to_mach_cp(prediction, mach_inf)
    target_mach = sample["mach"]
    target_cp = sample["cp"]
    field = dual_grid_metrics(prediction, sample["primitives"], cell_area)
    engineering = engineering_metrics(
        predicted_cp[:, 0],
        target_cp[:, 0],
        x_wall,
        y_wall,
        alpha_deg,
    )

    mach_rmse = torch.sqrt(torch.mean((predicted_mach - target_mach) ** 2)).item()
    cp_field_rmse = torch.sqrt(torch.mean((predicted_cp - target_cp) ** 2)).item()
    return {
        "case_id": sample["case_id"],
        "M_inf": mach_inf,
        "alpha_deg": alpha_deg,
        "inference_seconds": inference_seconds,
        "field_metrics": field,
        "engineering_metrics": engineering,
        "derived_field_metrics": {
            "mach_rmse": mach_rmse,
            "cp_field_rmse": cp_field_rmse,
        },
        "flat_metrics": {
            "uniform_node_rmse": field["uniform_node"]["rmse"],
            "uniform_node_rmae": field["uniform_node"]["rmae"],
            "area_weighted_cell_rmse": field["area_weighted_cell"]["rmse"],
            "area_weighted_cell_rmae": field["area_weighted_cell"]["rmae"],
            "mach_rmse": mach_rmse,
            "cp_field_rmse": cp_field_rmse,
            "cp_wall_rmse": engineering["cp_full_rmse"],
            "cp_shockfoot_rmse": engineering["cp_shockfoot_rmse"],
            "abs_shock_location_error": engineering["abs_shock_location_error"],
            "abs_CL_error": engineering["abs_CL_error"],
            "abs_CD_error": engineering["abs_CD_error"],
        },
    }


def aggregate(per_seed: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for case_id in OOD_CASES:
        case_summary: dict[str, Any] = {}
        for metric in AGGREGATE_METRICS:
            values = np.asarray(
                [
                    seed_result["cases"][case_id]["flat_metrics"][metric]
                    for seed_result in per_seed.values()
                ],
                dtype=np.float64,
            )
            case_summary[metric] = {
                "mean": float(np.mean(values)),
                "sample_std": float(np.std(values, ddof=1))
                if values.size > 1
                else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "values_by_seed": {
                    seed: float(seed_result["cases"][case_id]["flat_metrics"][metric])
                    for seed, seed_result in per_seed.items()
                },
            }
        summary[case_id] = case_summary
    return summary


def validate_dataset(processed_root: Path) -> dict[str, Any]:
    meta_path = processed_root / "meta.json"
    grid_path = processed_root / "grid_info.pt"
    if not meta_path.is_file() or not grid_path.is_file():
        raise FileNotFoundError(
            f"processed dataset lacks meta.json or grid_info.pt: {processed_root}"
        )
    meta = load_json(meta_path)
    records = {record["case_id"]: record for record in meta.get("cases", [])}
    missing = [case_id for case_id in OOD_CASES if case_id not in records]
    wrong_split = [
        case_id
        for case_id in OOD_CASES
        if case_id in records and records[case_id].get("split") != "test_ood"
    ]
    if missing or wrong_split:
        raise RuntimeError(
            f"OOD dataset mismatch; missing={missing}, wrong_split={wrong_split}"
        )
    return {
        "processed_root": str(processed_root),
        "meta_sha256": sha256_file(meta_path),
        "grid_info_sha256": sha256_file(grid_path),
        "case_ids": OOD_CASES,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="SEED=PATH",
        help="Repeat once per seed.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Output exists and will not be overwritten: {output_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_specs = [parse_checkpoint_spec(spec) for spec in args.checkpoint]
    checkpoint_map = dict(checkpoint_specs)
    if len(checkpoint_map) != len(checkpoint_specs):
        raise ValueError("Checkpoint seed labels must be unique")
    if sorted(checkpoint_map) != [42, 123, 2024]:
        raise ValueError(
            f"T09 frozen seeds are [42, 123, 2024], got {sorted(checkpoint_map)}"
        )
    for checkpoint_path in checkpoint_map.values():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be positive")
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    dataset_provenance = validate_dataset(processed_root)

    dataset = ParametricFlowDataset(
        processed_root,
        split="test_ood",
        device=device,
        preload_to_device=True,
    )
    if dataset.case_ids != OOD_CASES:
        if set(dataset.case_ids) != set(OOD_CASES):
            raise RuntimeError(
                f"Loaded OOD ids differ from frozen list: {dataset.case_ids}"
            )
    case_index = {case_id: dataset.case_ids.index(case_id) for case_id in OOD_CASES}
    coords = dataset.coords.detach().cpu().numpy()
    cell_area = cell_areas_from_coordinates(coords)
    x_wall = coords[:, 0, 0]
    y_wall = coords[:, 0, 1]

    started = time.time()
    per_seed: dict[str, Any] = {}
    checkpoint_provenance: dict[str, Any] = {}
    for seed in sorted(checkpoint_map):
        print(f"[SEED {seed}] loading {checkpoint_map[seed]}", flush=True)
        model, model_provenance = load_model(checkpoint_map[seed], device)
        checkpoint_provenance[str(seed)] = model_provenance
        cases: dict[str, Any] = {}
        for case_id in OOD_CASES:
            result = evaluate_case(
                model,
                dataset[case_index[case_id]],
                cell_area,
                x_wall,
                y_wall,
            )
            cases[case_id] = result
            print(
                f"  {case_id}: node_RMSE="
                f"{result['flat_metrics']['uniform_node_rmse']:.6e}, "
                f"area_RMSE="
                f"{result['flat_metrics']['area_weighted_cell_rmse']:.6e}",
                flush=True,
            )
        per_seed[str(seed)] = {"cases": cases}
        del model

    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete",
        "purpose": "T09/R1-8 three-seed NN-only evaluation on all ten OOD cases",
        "started_unix": started,
        "finished_unix": time.time(),
        "device": str(device),
        "torch_threads": args.torch_threads,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "dataset": dataset_provenance,
        "checkpoints": checkpoint_provenance,
        "metric_protocol": {
            "field": "T04 uniform-node, uniform-cell, and area-weighted-cell",
            "engineering": (
                "T04 full-wall/shock-foot Cp, deterministic shock position, "
                "pressure-only CL/CD"
            ),
            "sample_standard_deviation_ddof": 1,
        },
        "per_seed": per_seed,
        "summary_by_case": aggregate(per_seed),
    }
    payload["elapsed_seconds"] = payload["finished_unix"] - payload["started_unix"]
    write_json_atomic(output_path, payload)
    print(f"[OK] wrote {output_path}", flush=True)
    print(f"[OK] sha256={sha256_file(output_path)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
