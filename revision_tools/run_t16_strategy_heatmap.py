#!/usr/bin/env python3
"""Run the frozen T16 strategy map on the 6 x 5 reference grid.

The driver is intentionally independent of the SU2 reference-generation
driver.  It refuses to run until that protocol is complete and every
postprocessed case hash matches its manifest.  For each case it evaluates:

* seed-42 NN-only (K=0);
* NN initialization, direct MUSCL/HLLC at CFL=0.3, K=200/1000/2000/5000;
* freestream initialization, 1000 first-order steps at CFL=0.5 followed by
  MUSCL/HLLC at CFL=0.3, K=1000/2000/5000.

The primary strategy label minimizes the T04 area-weighted, cell-centred
four-variable RMSE.  Positivity-floor activations and non-finite values are
fatal; failed routes are recorded and never retuned or retried.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent


def discover_project_root() -> Path:
    for candidate in (SCRIPT_DIR.parent, *SCRIPT_DIR.parents):
        if (candidate / "dataset.py").is_file() and (candidate / "model.py").is_file():
            return candidate
        nested = candidate / "data_generation"
        if (nested / "dataset.py").is_file() and (nested / "model.py").is_file():
            return nested
    raise FileNotFoundError("could not locate dataset.py and model.py")


PROJECT_ROOT = discover_project_root()
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from model import ParametricFlowNet  # noqa: E402
from hybrid_runner_instrumented import (  # noqa: E402
    load_solver_geom,
    nn_to_solver_W,
    solver_to_nn_grid,
)
from solver_runner_instrumented import make_freestream_init, run_solver  # noqa: E402
from revision_metrics import (  # noqa: E402
    cell_areas_from_coordinates,
    dual_grid_metrics,
    engineering_metrics,
)


SCHEMA_VERSION = "T16-strategy-heatmap-v1"
PROTOCOL_NAME = "T16_strategy_heatmap_protocol.json"
RESULTS_NAME = "T16_strategy_heatmap_results.json"
SUMMARY_NAME = "T16_strategy_heatmap_summary.json"
EXPECTED_MODEL_SHA256 = (
    "b462d0d1bfe0aa17c7488ce9e576039b1a7b2b4c3c35996b8d8d1a6ca85f9de4"
)
EXPECTED_XFILE_SHA256 = (
    "7ad99726fce5a0ed4b1d247b69b5aec116cb0f28d09175398e05568c44845d01"
)
EXPECTED_MACH = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
EXPECTED_ALPHA = [0.0, 1.75, 3.5, 5.25, 7.0]
NN_K = [200, 1000, 2000, 5000]
FS_K = [1000, 2000, 5000]
ROUTES = {
    "nn_refine": {
        "initialization": "seed_42_nn",
        "schedule": "direct_second_order",
        "CFL": 0.3,
        "K": NN_K,
    },
    "fs_cfd": {
        "initialization": "freestream",
        "schedule": "1000_first_order_then_second_order",
        "CFL_first_order": 0.5,
        "CFL_second_order": 0.3,
        "warmup_iterations": 1000,
        "K": FS_K,
    },
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def write_json_gzip_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def finite(value: Any) -> Any:
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    return value


def json_safe_history(history: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in history.items():
        if isinstance(value, list):
            safe[key] = [finite(item) for item in value]
        elif isinstance(value, dict):
            safe[key] = {nested: finite(item) for nested, item in value.items()}
        else:
            safe[key] = finite(value)
    return safe


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[Any, dict[str, Any]]:
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != EXPECTED_MODEL_SHA256:
        raise RuntimeError(
            f"checkpoint SHA-256 {actual_hash} != frozen {EXPECTED_MODEL_SHA256}"
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get(
        "config",
        {
            "hidden_dim": 128,
            "n_layers": 5,
            "fourier_features": 128,
            "fourier_sigma": 1.0,
        },
    )
    model = ParametricFlowNet(
        hidden_dim=int(config.get("hidden_dim", 128)),
        n_layers=int(config.get("n_layers", 5)),
        fourier_features=int(config.get("fourier_features", 128)),
        fourier_sigma=float(config.get("fourier_sigma", 1.0)),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "path": str(checkpoint_path),
        "sha256": actual_hash,
        "config": config,
        "checkpoint_iter": checkpoint.get("iter"),
        "checkpoint_val_rmse": checkpoint.get("val_rmse"),
    }


def validate_reference_protocol(
    protocol_path: Path, reference_root: Path
) -> dict[str, Any]:
    protocol = load_json(protocol_path)
    if protocol.get("status") != "complete":
        raise RuntimeError(
            f"reference protocol status={protocol.get('status')!r}, expected complete"
        )
    summary = protocol.get("summary", {})
    if int(summary.get("passed", -1)) != 30 or int(summary.get("failed", -1)) != 0:
        raise RuntimeError(f"reference summary is not 30 passed / 0 failed: {summary}")
    processed = reference_root / "processed"
    meta_path = processed / "meta.json"
    grid_path = processed / "grid_info.pt"
    post = protocol.get("postprocess", {})
    if sha256_file(meta_path) != post.get("meta_sha256"):
        raise RuntimeError("reference meta.json hash differs from protocol")
    if sha256_file(grid_path) != post.get("grid_info_sha256"):
        raise RuntimeError("reference grid_info.pt hash differs from protocol")
    meta = load_json(meta_path)
    if int(meta.get("n_cases", -1)) != 30:
        raise RuntimeError(f"reference meta has {meta.get('n_cases')} cases")
    records = meta.get("cases", [])
    pairs = {
        (round(float(item["M_inf"]), 8), round(float(item["alpha_deg"]), 8))
        for item in records
    }
    expected = {(mach, alpha) for mach in EXPECTED_MACH for alpha in EXPECTED_ALPHA}
    if pairs != expected:
        raise RuntimeError(
            f"reference grid mismatch; missing={sorted(expected-pairs)}, "
            f"extra={sorted(pairs-expected)}"
        )
    case_ids: set[str] = set()
    for record in records:
        case_id = str(record["case_id"])
        if case_id in case_ids:
            raise RuntimeError(f"duplicate reference case {case_id}")
        case_ids.add(case_id)
        point_path = processed / record["pt_path"]
        actual = sha256_file(point_path)
        if actual != record["pt_sha256"]:
            raise RuntimeError(f"{case_id}: pt SHA-256 {actual} != manifest")
    return {
        "path": str(protocol_path),
        "sha256": sha256_file(protocol_path),
        "status": "complete",
        "summary": summary,
        "processed_root": str(processed),
        "meta_path": str(meta_path),
        "meta_sha256": sha256_file(meta_path),
        "grid_info_path": str(grid_path),
        "grid_info_sha256": sha256_file(grid_path),
        "case_count": len(records),
    }


def training_stats(original_processed_root: Path, device: torch.device) -> dict[str, Any]:
    meta_path = original_processed_root / "meta.json"
    grid_path = original_processed_root / "grid_info.pt"
    meta = load_json(meta_path)
    records = [item for item in meta["cases"] if item["split"] == "train"]
    if len(records) != 100:
        raise RuntimeError(f"expected 100 training cases, found {len(records)}")
    mach = torch.tensor([item["M_inf"] for item in records], dtype=torch.float32)
    alpha = torch.tensor([item["alpha_deg"] for item in records], dtype=torch.float32)
    mean = torch.stack((mach.mean(), alpha.mean())).to(device)
    std = torch.stack((mach.std(), alpha.std())).to(device)
    return {
        "mean_tensor": mean,
        "std_tensor": std,
        "record": {
            "path": str(original_processed_root),
            "meta_sha256": sha256_file(meta_path),
            "grid_info_sha256": sha256_file(grid_path),
            "train_case_count": len(records),
            "parameter_mean": [float(value) for value in mean.cpu().tolist()],
            "parameter_std_unbiased": [float(value) for value in std.cpu().tolist()],
        },
    }


def load_heatmap_samples(
    reference_root: Path,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    processed = reference_root / "processed"
    meta = load_json(processed / "meta.json")
    grid = torch.load(processed / "grid_info.pt", weights_only=False)
    coords = grid["x_coords"].to(dtype=torch.float32, device=device)
    samples: list[dict[str, Any]] = []
    for record in sorted(
        meta["cases"], key=lambda item: (float(item["M_inf"]), float(item["alpha_deg"]))
    ):
        point = torch.load(
            processed / record["pt_path"], weights_only=False, map_location="cpu"
        )
        raw = torch.tensor(
            [float(record["M_inf"]), float(record["alpha_deg"])],
            dtype=torch.float32,
            device=device,
        )
        samples.append(
            {
                "case_id": str(record["case_id"]),
                "M_inf": float(record["M_inf"]),
                "alpha_deg": float(record["alpha_deg"]),
                "params_raw": raw,
                "params": (raw - mean) / std,
                "coords": coords,
                "primitives": point["primitives"].to(
                    dtype=torch.float32, device=device
                ),
                "mach": point["mach"].to(dtype=torch.float32, device=device),
                "cp": point["cp"].to(dtype=torch.float32, device=device),
                "pt_path": str(processed / record["pt_path"]),
                "pt_sha256": record["pt_sha256"],
            }
        )
    return samples, coords


def infer(model: Any, sample: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, float]:
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        prediction = model(
            sample["params"].unsqueeze(0),
            sample["coords"],
            params_raw=sample["params_raw"].unsqueeze(0),
        )[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    return prediction, time.perf_counter() - started


def primitives_to_mach_cp(
    primitives: torch.Tensor, mach_inf: float, gamma: float = 1.4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the same derived-field formulas as the audited T09 evaluator."""
    rho = primitives[..., 0].clamp(min=1.0e-6)
    u = primitives[..., 1]
    v = primitives[..., 2]
    pressure = primitives[..., 3].clamp(min=1.0e-6)
    mach = torch.sqrt(u * u + v * v) / torch.sqrt(gamma * pressure / rho)
    cp = (pressure - 1.0) / (0.5 * gamma * mach_inf * mach_inf)
    return mach, cp


def metric_payload(
    prediction_nodes: torch.Tensor,
    sample: dict[str, Any],
    cell_area: np.ndarray,
    x_wall: np.ndarray,
    y_wall: np.ndarray,
) -> dict[str, Any]:
    predicted_mach, predicted_cp = primitives_to_mach_cp(
        prediction_nodes, sample["M_inf"]
    )
    field = dual_grid_metrics(
        prediction_nodes, sample["primitives"], cell_area
    )
    engineering = engineering_metrics(
        predicted_cp[:, 0],
        sample["cp"][:, 0],
        x_wall,
        y_wall,
        sample["alpha_deg"],
    )
    return {
        "field_metrics": field,
        "engineering_metrics": engineering,
        "derived_field_metrics": {
            "mach_rmse": float(
                torch.sqrt(torch.mean((predicted_mach - sample["mach"]) ** 2)).item()
            ),
            "cp_field_rmse": float(
                torch.sqrt(torch.mean((predicted_cp - sample["cp"]) ** 2)).item()
            ),
        },
        "primary_area_weighted_cell_rmse": float(
            field["area_weighted_cell"]["rmse"]
        ),
        "uniform_node_rmse": float(field["uniform_node"]["rmse"]),
        "cp_full_rmse": float(engineering["cp_full_rmse"]),
        "cp_shockfoot_rmse": float(engineering["cp_shockfoot_rmse"]),
        "abs_shock_location_error": float(
            engineering["abs_shock_location_error"]
        ),
        "abs_CL_error": float(engineering["abs_CL_error"]),
        "abs_CD_error": float(engineering["abs_CD_error"]),
    }


def history_diagnostics(history: dict[str, Any], expected_iterations: int) -> dict[str, Any]:
    actual_iterations = len(history.get("iter", []))
    reason = str(history.get("reason", ""))
    return {
        "expected_iterations": expected_iterations,
        "iterations": actual_iterations,
        "completed_requested_iterations": actual_iterations == expected_iterations,
        "reason": reason,
        "final_R_norm": finite(float(history.get("final_R_norm", float("nan")))),
        "final_CL": finite(float(history.get("final_CL", float("nan")))),
        "final_CD": finite(float(history.get("final_CD", float("nan")))),
        "min_rho_pre_floor": finite(
            float(history.get("min_rho_pre_floor", float("nan")))
        ),
        "min_p_pre_floor": finite(
            float(history.get("min_p_pre_floor", float("nan")))
        ),
        "rho_floor_activations": int(
            history.get("total_rho_floor_activations", 0)
        ),
        "p_floor_activations": int(
            history.get("total_p_floor_activations", 0)
        ),
        "nonfinite_values": int(history.get("total_nonfinite_values", 0)),
        "measured_seconds": float(history.get("total_time", 0.0)),
    }


def diagnostics_failed(diagnostics: dict[str, Any]) -> bool:
    reason = str(diagnostics["reason"]).lower()
    return bool(
        not diagnostics["completed_requested_iterations"]
        or diagnostics["rho_floor_activations"]
        or diagnostics["p_floor_activations"]
        or diagnostics["nonfinite_values"]
        or reason.startswith(("nan", "non-physical", "diverged"))
    )


def segment_specs(route: str, start_k: int, target_k: int) -> list[dict[str, Any]]:
    if route == "nn_refine":
        return [
            {
                "stage": "second_order",
                "start_K": start_k,
                "end_K": target_k,
                "iterations": target_k - start_k,
                "use_muscl": True,
                "CFL": 0.3,
            }
        ]
    specs: list[dict[str, Any]] = []
    cursor = start_k
    if cursor < 1000:
        end_k = min(target_k, 1000)
        specs.append(
            {
                "stage": "first_order_warmup",
                "start_K": cursor,
                "end_K": end_k,
                "iterations": end_k - cursor,
                "use_muscl": False,
                "CFL": 0.5,
            }
        )
        cursor = end_k
    if cursor < target_k:
        specs.append(
            {
                "stage": "second_order",
                "start_K": cursor,
                "end_K": target_k,
                "iterations": target_k - cursor,
                "use_muscl": True,
                "CFL": 0.3,
            }
        )
    return specs


def run_route(
    route: str,
    initial_state: torch.Tensor,
    sample: dict[str, Any],
    geom: dict[str, Any],
    checkpoints: list[int],
    route_dir: Path,
    cell_area: np.ndarray,
    x_wall: np.ndarray,
    y_wall: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    route_dir.mkdir(parents=True, exist_ok=False)
    state = initial_state.clone()
    completed_k = 0
    points: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    for target_k in checkpoints:
        for segment_index, spec in enumerate(
            segment_specs(route, completed_k, target_k), start=1
        ):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            state, history = run_solver(
                state,
                geom,
                Ma=sample["M_inf"],
                alpha_deg=sample["alpha_deg"],
                gamma=1.4,
                CFL=spec["CFL"],
                max_iter=spec["iterations"],
                tol=0.0,
                use_muscl=spec["use_muscl"],
                log_every=max(1, min(500, spec["iterations"])),
                check_physical=True,
                positivity_floor=1.0e-6,
                apply_floors=True,
                verbose=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            history_name = (
                f"history_K{spec['start_K']:05d}_to_{spec['end_K']:05d}_"
                f"{spec['stage']}_{segment_index}.json.gz"
            )
            history_path = route_dir / history_name
            write_json_gzip_atomic(history_path, json_safe_history(history))
            diagnostics = history_diagnostics(history, spec["iterations"])
            diagnostics.update(
                {
                    **spec,
                    "measured_external_seconds": elapsed,
                    "history_path": str(history_path),
                    "history_sha256": sha256_file(history_path),
                    "history_size_bytes": history_path.stat().st_size,
                }
            )
            segments.append(diagnostics)
            if diagnostics_failed(diagnostics):
                raise RuntimeError(
                    f"{sample['case_id']}/{route}/K{target_k} failed: {diagnostics}"
                )
        completed_k = target_k
        prediction_nodes = solver_to_nn_grid(state, sample["M_inf"])
        points.append(
            {
                "K": target_k,
                **metric_payload(
                    prediction_nodes, sample, cell_area, x_wall, y_wall
                ),
            }
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "case_id": sample["case_id"],
        "route": route,
        "status": "passed",
        "protocol": ROUTES[route],
        "points": points,
        "segments": segments,
    }
    result_path = route_dir / "route_result.json"
    write_json_atomic(result_path, payload)
    return {
        **payload,
        "route_result_path": str(result_path),
        "route_result_sha256": sha256_file(result_path),
    }


def classify_domain(mach: float, alpha: float) -> str:
    inside = 0.65 <= mach <= 0.80 and 0.0 <= alpha <= 5.0
    return "inside_training_box" if inside else "outside_training_box"


def summarize_case(case_result: dict[str, Any]) -> dict[str, Any]:
    nn_only = case_result["nn_only"]
    nn_best = min(
        case_result["routes"]["nn_refine"]["points"],
        key=lambda point: point["primary_area_weighted_cell_rmse"],
    )
    fs_best = min(
        case_result["routes"]["fs_cfd"]["points"],
        key=lambda point: point["primary_area_weighted_cell_rmse"],
    )
    candidates = [
        {
            "strategy": "nn_only",
            "K": 0,
            "primary_area_weighted_cell_rmse": nn_only[
                "primary_area_weighted_cell_rmse"
            ],
        },
        {
            "strategy": "nn_refine",
            "K": int(nn_best["K"]),
            "primary_area_weighted_cell_rmse": nn_best[
                "primary_area_weighted_cell_rmse"
            ],
        },
        {
            "strategy": "fs_cfd",
            "K": int(fs_best["K"]),
            "primary_area_weighted_cell_rmse": fs_best[
                "primary_area_weighted_cell_rmse"
            ],
        },
    ]
    ordered = sorted(
        candidates, key=lambda item: item["primary_area_weighted_cell_rmse"]
    )
    best, second = ordered[0], ordered[1]
    return {
        "case_id": case_result["case_id"],
        "M_inf": case_result["M_inf"],
        "alpha_deg": case_result["alpha_deg"],
        "domain": case_result["domain"],
        "candidates": candidates,
        "best_strategy": best["strategy"],
        "best_K": best["K"],
        "best_primary_area_weighted_cell_rmse": best[
            "primary_area_weighted_cell_rmse"
        ],
        "second_best_strategy": second["strategy"],
        "decision_margin_second_over_best": (
            second["primary_area_weighted_cell_rmse"]
            / best["primary_area_weighted_cell_rmse"]
        ),
    }


def summarize_all(results: dict[str, Any]) -> dict[str, Any]:
    cases = [summarize_case(result) for result in results.values()]
    counts = {
        strategy: sum(case["best_strategy"] == strategy for case in cases)
        for strategy in ("nn_only", "nn_refine", "fs_cfd")
    }
    inside = [case for case in cases if case["domain"] == "inside_training_box"]
    outside = [case for case in cases if case["domain"] == "outside_training_box"]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "primary_metric": "area_weighted_cell_four_variable_RMSE",
        "decision_margin": "second_best_primary_RMSE / best_primary_RMSE",
        "strategy_counts": counts,
        "inside_training_box_count": len(inside),
        "outside_training_box_count": len(outside),
        "inside_strategy_counts": {
            strategy: sum(case["best_strategy"] == strategy for case in inside)
            for strategy in counts
        },
        "outside_strategy_counts": {
            strategy: sum(case["best_strategy"] == strategy for case in outside)
            for strategy in counts
        },
        "cases": cases,
    }


def audit_inputs(args: argparse.Namespace) -> dict[str, Any]:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    reference_record = validate_reference_protocol(
        args.reference_protocol, args.reference_root
    )
    stats = training_stats(args.original_processed_root, device)
    xfile_hash = sha256_file(args.mesh_x)
    if xfile_hash != EXPECTED_XFILE_SHA256:
        raise RuntimeError(f"xfile SHA-256 {xfile_hash} != frozen")
    model, model_record = load_model(args.nn_checkpoint, device)
    samples, coords = load_heatmap_samples(
        args.reference_root,
        stats["mean_tensor"],
        stats["std_tensor"],
        device,
    )
    geom = load_solver_geom(str(args.mesh_x), device=args.device)
    first = samples[0]
    prediction_1, inference_seconds = infer(model, first, device)
    prediction_2, _ = infer(model, first, device)
    repeat_max_abs = float((prediction_1 - prediction_2).abs().max().item())
    if repeat_max_abs != 0.0:
        raise RuntimeError(f"deterministic inference max abs={repeat_max_abs}")
    nn_state, interface_diagnostics = nn_to_solver_W(
        prediction_1, M_inf=first["M_inf"], return_diagnostics=True
    )
    if any(
        int(interface_diagnostics[key])
        for key in (
            "rho_floor_activations",
            "p_floor_activations",
            "nonfinite_values",
        )
    ):
        raise RuntimeError(f"NN interface failed: {interface_diagnostics}")
    _, smoke_history = run_solver(
        nn_state,
        geom,
        Ma=first["M_inf"],
        alpha_deg=first["alpha_deg"],
        CFL=0.3,
        max_iter=args.audit_smoke_steps,
        tol=0.0,
        use_muscl=True,
        log_every=max(1, args.audit_smoke_steps),
        check_physical=True,
        positivity_floor=1.0e-6,
        apply_floors=True,
        verbose=False,
    )
    smoke = history_diagnostics(smoke_history, args.audit_smoke_steps)
    if diagnostics_failed(smoke):
        raise RuntimeError(f"solver smoke failed: {smoke}")
    return {
        "record": {
            "schema_version": SCHEMA_VERSION,
            "status": "passed",
            "reference_protocol": reference_record,
            "original_processed_root": stats["record"],
            "mesh_x": {"path": str(args.mesh_x), "sha256": xfile_hash},
            "checkpoint": model_record,
            "frozen_protocol": {
                "mach_values": EXPECTED_MACH,
                "alpha_values": EXPECTED_ALPHA,
                "case_count": 30,
                "routes": ROUTES,
                "strategy_labels": ["nn_only", "nn_refine", "fs_cfd"],
                "primary_metric": "area_weighted_cell_four_variable_RMSE",
                "selection": (
                    "minimum of NN-only K=0, best registered NN-refine K, "
                    "and best registered FS-CFD K"
                ),
                "decision_margin": "second_best_primary_RMSE / best_primary_RMSE",
                "positivity_or_nonfinite_is_fatal": True,
                "retry_or_retune": False,
            },
            "code": {
                "driver": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": sha256_file(Path(__file__).resolve()),
                },
                "solver_runner_instrumented": {
                    "path": str(SCRIPT_DIR / "solver_runner_instrumented.py"),
                    "sha256": sha256_file(
                        SCRIPT_DIR / "solver_runner_instrumented.py"
                    ),
                },
                "hybrid_runner_instrumented": {
                    "path": str(SCRIPT_DIR / "hybrid_runner_instrumented.py"),
                    "sha256": sha256_file(
                        SCRIPT_DIR / "hybrid_runner_instrumented.py"
                    ),
                },
                "revision_metrics": {
                    "path": str(SCRIPT_DIR / "revision_metrics.py"),
                    "sha256": sha256_file(SCRIPT_DIR / "revision_metrics.py"),
                },
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "device": args.device,
                "gpu": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None
                ),
            },
            "determinism": {
                "case_id": first["case_id"],
                "repeat_prediction_max_abs": repeat_max_abs,
                "inference_seconds": inference_seconds,
                "interface_diagnostics": interface_diagnostics,
            },
            "solver_smoke": smoke,
        },
        "model": model,
        "samples": samples,
        "coords": coords,
        "geom": geom,
        "device": device,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--reference-protocol", type=Path, required=True)
    parser.add_argument("--original-processed-root", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--nn-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-smoke-steps", type=int, default=2)
    args = parser.parse_args()
    for field in (
        "reference_root",
        "reference_protocol",
        "original_processed_root",
        "mesh_x",
        "nn_checkpoint",
        "output_root",
    ):
        setattr(args, field, getattr(args, field).expanduser().resolve())

    audit_bundle = audit_inputs(args)
    if args.audit_only:
        print(json.dumps(audit_bundle["record"], indent=2, ensure_ascii=False))
        return 0
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_root}")
    args.output_root.mkdir(parents=True)
    audit_path = args.output_root / "T16_strategy_heatmap_preflight_audit.json"
    write_json_atomic(audit_path, audit_bundle["record"])
    protocol_path = args.output_root / PROTOCOL_NAME
    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "purpose": "R1-10 strategy map over the frozen 6 x 5 Mach-incidence grid",
        "started_unix": time.time(),
        "preflight_audit_path": str(audit_path),
        "preflight_audit_sha256": sha256_file(audit_path),
        "frozen_protocol": audit_bundle["record"]["frozen_protocol"],
        "runs": {},
    }
    write_json_atomic(protocol_path, protocol)

    model = audit_bundle["model"]
    samples = audit_bundle["samples"]
    coords = audit_bundle["coords"]
    geom = audit_bundle["geom"]
    device = audit_bundle["device"]
    cell_area = cell_areas_from_coordinates(coords)
    x_wall = coords[:, 0, 0].detach().cpu().numpy()
    y_wall = coords[:, 0, 1].detach().cpu().numpy()
    results: dict[str, Any] = {}

    try:
        for index, sample in enumerate(samples, start=1):
            case_id = sample["case_id"]
            protocol["runs"][case_id] = {
                "status": "running",
                "case_index": index,
                "M_inf": sample["M_inf"],
                "alpha_deg": sample["alpha_deg"],
                "active_route": "nn_inference",
                "routes": {},
            }
            write_json_atomic(protocol_path, protocol)
            prediction, inference_seconds = infer(model, sample, device)
            nn_state, interface_diagnostics = nn_to_solver_W(
                prediction, M_inf=sample["M_inf"], return_diagnostics=True
            )
            if any(
                int(interface_diagnostics[key])
                for key in (
                    "rho_floor_activations",
                    "p_floor_activations",
                    "nonfinite_values",
                )
            ):
                raise RuntimeError(
                    f"{case_id}: NN interface diagnostics {interface_diagnostics}"
                )
            nn_only = metric_payload(
                prediction, sample, cell_area, x_wall, y_wall
            )
            nn_only["K"] = 0
            nn_only["inference_seconds"] = inference_seconds
            fs_state = make_freestream_init(
                geom, Ma=sample["M_inf"], alpha_deg=sample["alpha_deg"]
            )
            case_result: dict[str, Any] = {
                "case_id": case_id,
                "M_inf": sample["M_inf"],
                "alpha_deg": sample["alpha_deg"],
                "domain": classify_domain(sample["M_inf"], sample["alpha_deg"]),
                "reference_pt_path": sample["pt_path"],
                "reference_pt_sha256": sample["pt_sha256"],
                "nn_interface_diagnostics": interface_diagnostics,
                "nn_only": nn_only,
                "routes": {},
            }
            results[case_id] = case_result
            for route, initial, checkpoints in (
                ("nn_refine", nn_state, NN_K),
                ("fs_cfd", fs_state, FS_K),
            ):
                protocol["runs"][case_id]["active_route"] = route
                protocol["runs"][case_id]["routes"][route] = {
                    "status": "running",
                    "started_unix": time.time(),
                }
                write_json_atomic(protocol_path, protocol)
                route_result = run_route(
                    route,
                    initial,
                    sample,
                    geom,
                    checkpoints,
                    args.output_root / case_id / route,
                    cell_area,
                    x_wall,
                    y_wall,
                    device,
                )
                case_result["routes"][route] = route_result
                protocol["runs"][case_id]["routes"][route] = {
                    "status": "passed",
                    "finished_unix": time.time(),
                    "accepted_K": [point["K"] for point in route_result["points"]],
                    "route_result_path": route_result["route_result_path"],
                    "route_result_sha256": route_result["route_result_sha256"],
                }
                write_json_atomic(protocol_path, protocol)
            protocol["runs"][case_id].update(
                {
                    "status": "passed",
                    "active_route": None,
                    "finished_unix": time.time(),
                    "strategy": summarize_case(case_result),
                }
            )
            write_json_atomic(protocol_path, protocol)
            print(
                f"[{index:02d}/30] {case_id} passed; "
                f"best={protocol['runs'][case_id]['strategy']['best_strategy']}",
                flush=True,
            )

        results_path = args.output_root / RESULTS_NAME
        write_json_atomic(
            results_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "complete",
                "results": results,
            },
        )
        summary_path = args.output_root / SUMMARY_NAME
        write_json_atomic(summary_path, summarize_all(results))
        artifacts: list[dict[str, Any]] = []
        for path in sorted(args.output_root.rglob("*")):
            if (
                path.is_file()
                and path != protocol_path
                and not path.name.endswith(".tmp")
            ):
                artifacts.append(
                    {
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
        protocol.update(
            {
                "status": "complete",
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - protocol["started_unix"],
                "results_path": str(results_path),
                "results_sha256": sha256_file(results_path),
                "summary_path": str(summary_path),
                "summary_sha256": sha256_file(summary_path),
                "artifacts": artifacts,
            }
        )
        write_json_atomic(protocol_path, protocol)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "elapsed_seconds": protocol["elapsed_seconds"],
                    "summary": str(summary_path),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        protocol.update(
            {
                "status": "failed",
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - protocol["started_unix"],
                "failure": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        write_json_atomic(protocol_path, protocol)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
