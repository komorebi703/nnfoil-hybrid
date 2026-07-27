#!/usr/bin/env python3
"""T13 control experiment for initial state versus integration schedule.

The experiment is deliberately isolated from ``hybrid_pareto_v2.py``.  It
uses the same numerical kernels and error definitions, but applies five
pre-registered schedules to the same seed-42 prediction and freestream state:

* NN, direct MUSCL at CFL=0.3 (baseline reproduction);
* freestream, 1000 first-order steps then MUSCL (baseline schedule);
* NN, the identical 1000-step warm-up schedule (main control);
* freestream, direct MUSCL at CFL=0.15;
* freestream, direct MUSCL at CFL=0.10.

All segment histories are gzip-compressed, hashed, and registered in an
atomic protocol manifest.  The two low-CFL freestream routes are stability
attempts: a floor/non-finite event terminates that route and is recorded as
``attempted_unstable``.  Such an event is fatal for any of the three main
routes.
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

import torch


SCRIPT_DIR = Path(__file__).resolve().parent


def discover_project_root() -> Path:
    """Locate the repository root whether the driver is local or archived."""
    for candidate in (SCRIPT_DIR.parent, *SCRIPT_DIR.parents):
        if (candidate / "dataset.py").is_file() and (candidate / "model.py").is_file():
            return candidate
        data_generation = candidate / "data_generation"
        if (
            (data_generation / "dataset.py").is_file()
            and (data_generation / "model.py").is_file()
        ):
            return data_generation
    return SCRIPT_DIR.parent


PROJECT_ROOT = discover_project_root()
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import ParametricFlowDataset  # noqa: E402
from model import ParametricFlowNet  # noqa: E402
from hybrid_runner_instrumented import (  # noqa: E402
    compute_metrics_vs_truth,
    load_solver_geom,
    nn_to_solver_W,
)
from solver_runner_instrumented import make_freestream_init, run_solver  # noqa: E402


SCHEMA_VERSION = "T13-protocol-control-v1"
PROTOCOL_NAME = "T13_protocol_control.json"
SUMMARY_NAME = "T13_protocol_control_summary.json"
EXPECTED_MODEL_SHA256 = (
    "b462d0d1bfe0aa17c7488ce9e576039b1a7b2b4c3c35996b8d8d1a6ca85f9de4"
)
EXPECTED_WASSING_JSON_SHA256 = (
    "86504cc7f37202eb4ae0a42007d488f762226ebef63ba203722fca39278b09da"
)
EXPECTED_OOD_JSON_SHA256 = (
    "1f5936958ca2424464edfd6f84b48c21e08acae9578c9a6ad09cae5e644f3074"
)

WASSING_CASES = ["wassing_a", "wassing_b", "wassing_c", "wassing_d"]
OOD_U_SHAPE_CASES = [
    "ood_highM_3",
    "ood_highA_1",
    "ood_highA_3",
    "ood_lowM_1",
]
ALL_CASES = WASSING_CASES + OOD_U_SHAPE_CASES
K_BY_PROFILE = {
    "wassing": [0, 100, 1000, 5000, 10000],
    "ood_u_shape": [0, 50, 100, 200, 500, 1000, 2000],
}

ROUTES: dict[str, dict[str, Any]] = {
    "nn_direct_cfl030": {
        "initialization": "nn",
        "schedule": "direct",
        "cfl_second_order": 0.3,
        "fatal_on_diagnostic": True,
    },
    "fs_warmup1000": {
        "initialization": "freestream",
        "schedule": "warmup1000",
        "warmup_iterations": 1000,
        "cfl_first_order": 0.5,
        "cfl_second_order": 0.3,
        "fatal_on_diagnostic": True,
    },
    "nn_warmup1000": {
        "initialization": "nn",
        "schedule": "warmup1000",
        "warmup_iterations": 1000,
        "cfl_first_order": 0.5,
        "cfl_second_order": 0.3,
        "fatal_on_diagnostic": True,
    },
    "fs_direct_cfl015": {
        "initialization": "freestream",
        "schedule": "direct",
        "cfl_second_order": 0.15,
        "fatal_on_diagnostic": False,
    },
    "fs_direct_cfl010": {
        "initialization": "freestream",
        "schedule": "direct",
        "cfl_second_order": 0.10,
        "fatal_on_diagnostic": False,
    },
}

TIMING_MS = {
    "nn_inference_and_interface": 1.058,
    "instrumented_first_order_per_step": 19.441,
    "instrumented_second_order_per_step": 21.070,
    "source": "T05 fixed synchronized timing protocol on RTX 5090",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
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


def finite_number(value: Any) -> float | int | str | bool | None:
    """Return a JSON-safe scalar while preserving diagnostic meaning."""
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value == value and value not in (float("inf"), float("-inf")):
            return value
        return str(value)
    return value


def json_safe_history(history: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in history.items():
        if isinstance(value, list):
            safe[key] = [finite_number(item) for item in value]
        elif isinstance(value, dict):
            safe[key] = {
                nested_key: finite_number(nested_value)
                for nested_key, nested_value in value.items()
            }
        else:
            safe[key] = finite_number(value)
    return safe


def modeled_time_seconds(route_name: str, k: int) -> float:
    route = ROUTES[route_name]
    init_ms = (
        TIMING_MS["nn_inference_and_interface"]
        if route["initialization"] == "nn"
        else 0.0
    )
    if route["schedule"] == "warmup1000":
        first_order = min(k, int(route["warmup_iterations"]))
        second_order = max(k - int(route["warmup_iterations"]), 0)
    else:
        first_order = 0
        second_order = k
    total_ms = (
        init_ms
        + first_order * TIMING_MS["instrumented_first_order_per_step"]
        + second_order * TIMING_MS["instrumented_second_order_per_step"]
    )
    return total_ms / 1000.0


def profile_for_case(case_id: str) -> str:
    return "wassing" if case_id in WASSING_CASES else "ood_u_shape"


def validate_original_json(
    path: Path,
    expected_sha256: str,
    expected_cases: list[str],
    expected_two_stage: bool,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{path}: SHA-256 {actual_sha256} != frozen {expected_sha256}"
        )
    payload = load_json(path)
    config = payload.get("config", {})
    result_cases = {
        result.get("case_id")
        for result in payload.get("results", [])
        if isinstance(result, dict)
    }
    missing = sorted(set(expected_cases) - result_cases)
    if missing:
        raise RuntimeError(f"{path}: missing frozen cases {missing}")
    if bool(config.get("two_stage")) is not expected_two_stage:
        raise RuntimeError(
            f"{path}: two_stage={config.get('two_stage')!r}, "
            f"expected {expected_two_stage!r}"
        )
    return {
        "path": str(path),
        "sha256": actual_sha256,
        "two_stage": bool(config.get("two_stage")),
        "warmup_iter": config.get("warmup_iter"),
        "K_steps": config.get("K_steps"),
    }


def load_datasets(processed_root: Path, device: str) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for split in ("train", "val_wassing", "val_lhs", "test_ood"):
        try:
            datasets[split] = ParametricFlowDataset(
                str(processed_root), split=split, device=device
            )
        except Exception:
            continue
    indexed: dict[str, tuple[str, int]] = {}
    for split, dataset in datasets.items():
        for index, case_id in enumerate(dataset.case_ids):
            indexed[case_id] = (split, index)
    missing = sorted(set(ALL_CASES) - set(indexed))
    if missing:
        raise RuntimeError(f"processed dataset missing T13 cases: {missing}")
    return {"datasets": datasets, "index": indexed}


def load_model(checkpoint_path: Path, device: str) -> tuple[Any, dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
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
        hidden_dim=config.get("hidden_dim", 128),
        n_layers=config.get("n_layers", 5),
        fourier_features=config.get("fourier_features", 128),
        fourier_sigma=config.get("fourier_sigma", 1.0),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "path": str(checkpoint_path),
        "sha256": actual_hash,
        "checkpoint_config": config,
    }


def sample_for_case(
    case_id: str, dataset_bundle: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    split, index = dataset_bundle["index"][case_id]
    return split, dataset_bundle["datasets"][split][index]


def infer_nn(
    model: Any, sample: dict[str, Any], device: str
) -> tuple[torch.Tensor, float]:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        prediction = model(
            sample["params"].unsqueeze(0),
            sample["coords"],
            params_raw=sample["params_raw"].unsqueeze(0),
        )[0]
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return prediction, time.perf_counter() - started


def metric_payload(
    state: torch.Tensor,
    sample: dict[str, Any],
    mach: float,
) -> dict[str, Any]:
    metrics = compute_metrics_vs_truth(
        state,
        sample["primitives"],
        sample["mach"],
        sample["cp"],
        mach,
    )
    return {
        key: finite_number(float(metrics[key]))
        for key in (
            "rmse_total",
            "rmse_p_h",
            "mach_rmse",
            "cp_rmse",
            "cp_wall_rmse",
        )
    }


def segment_specs(
    route_name: str, start_k: int, target_k: int
) -> list[dict[str, Any]]:
    route = ROUTES[route_name]
    if target_k <= start_k:
        return []
    if route["schedule"] == "direct":
        return [
            {
                "stage": "second_order",
                "start_k": start_k,
                "end_k": target_k,
                "iterations": target_k - start_k,
                "use_muscl": True,
                "CFL": float(route["cfl_second_order"]),
            }
        ]

    warmup = int(route["warmup_iterations"])
    specs: list[dict[str, Any]] = []
    cursor = start_k
    if cursor < warmup:
        end = min(target_k, warmup)
        specs.append(
            {
                "stage": "first_order_warmup",
                "start_k": cursor,
                "end_k": end,
                "iterations": end - cursor,
                "use_muscl": False,
                "CFL": float(route["cfl_first_order"]),
            }
        )
        cursor = end
    if cursor < target_k:
        specs.append(
            {
                "stage": "second_order",
                "start_k": cursor,
                "end_k": target_k,
                "iterations": target_k - cursor,
                "use_muscl": True,
                "CFL": float(route["cfl_second_order"]),
            }
        )
    return specs


def history_diagnostics(history: dict[str, Any]) -> dict[str, Any]:
    return {
        "iterations": len(history.get("iter", [])),
        "reason": history.get("reason"),
        "initial_residual": finite_number(history.get("initial_residual")),
        "final_R_norm": finite_number(history.get("final_R_norm")),
        "final_CL": finite_number(history.get("final_CL")),
        "final_CD": finite_number(history.get("final_CD")),
        "min_rho_pre_floor": finite_number(history.get("min_rho_pre_floor")),
        "min_p_pre_floor": finite_number(history.get("min_p_pre_floor")),
        "rho_floor_activations": int(
            history.get("total_rho_floor_activations", 0)
        ),
        "p_floor_activations": int(
            history.get("total_p_floor_activations", 0)
        ),
        "nonfinite_values": int(history.get("total_nonfinite_values", 0)),
        "measured_wall_time_seconds": float(history.get("total_time", 0.0)),
    }


def diagnostic_failed(diagnostics: dict[str, Any]) -> bool:
    return bool(
        diagnostics["rho_floor_activations"]
        or diagnostics["p_floor_activations"]
        or diagnostics["nonfinite_values"]
        or str(diagnostics.get("reason", "")).lower().startswith(
            ("nan", "non-physical", "diverged")
        )
    )


def initialize_point(
    route_name: str,
    state: torch.Tensor,
    sample: dict[str, Any],
    mach: float,
    nn_inference_seconds: float,
) -> dict[str, Any]:
    point = {
        "K": 0,
        **metric_payload(state, sample, mach),
        "modeled_wall_time_seconds": modeled_time_seconds(route_name, 0),
        "measured_cumulative_seconds": (
            nn_inference_seconds
            if ROUTES[route_name]["initialization"] == "nn"
            else 0.0
        ),
        "accepted": True,
    }
    return point


def run_route(
    case_id: str,
    route_name: str,
    initial_state: torch.Tensor,
    sample: dict[str, Any],
    mach: float,
    alpha_deg: float,
    geom: dict[str, Any],
    k_steps: list[int],
    nn_inference_seconds: float,
    route_dir: Path,
    device: str,
) -> dict[str, Any]:
    route = ROUTES[route_name]
    route_dir.mkdir(parents=True, exist_ok=False)
    state = initial_state.clone()
    points = [
        initialize_point(
            route_name, state, sample, mach, nn_inference_seconds
        )
    ]
    segments: list[dict[str, Any]] = []
    measured_cumulative = float(points[0]["measured_cumulative_seconds"])
    completed_k = 0
    terminal_status = "passed"
    terminal_reason = "all_requested_K_completed"

    for target_k in [value for value in k_steps if value > 0]:
        target_accepted = True
        target_diagnostics: list[dict[str, Any]] = []
        for segment_index, spec in enumerate(
            segment_specs(route_name, completed_k, target_k), start=1
        ):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            started = time.perf_counter()
            state, history = run_solver(
                state,
                geom,
                Ma=mach,
                alpha_deg=alpha_deg,
                gamma=1.4,
                CFL=spec["CFL"],
                max_iter=spec["iterations"],
                tol=0.0,
                use_muscl=spec["use_muscl"],
                log_every=max(1, min(spec["iterations"], 500)),
                check_physical=True,
                positivity_floor=1e-6,
                apply_floors=True,
                verbose=True,
            )
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            measured = time.perf_counter() - started
            measured_cumulative += measured

            history_name = (
                f"history_K{spec['start_k']:05d}_to_{spec['end_k']:05d}"
                f"_{spec['stage']}_{segment_index}.json.gz"
            )
            history_path = route_dir / history_name
            write_json_gzip_atomic(history_path, json_safe_history(history))
            diagnostics = history_diagnostics(history)
            diagnostics.update(
                {
                    **spec,
                    "history_path": str(history_path),
                    "history_size_bytes": history_path.stat().st_size,
                    "history_sha256": sha256_file(history_path),
                    "measured_external_seconds": measured,
                }
            )
            segments.append(diagnostics)
            target_diagnostics.append(diagnostics)

            if diagnostic_failed(diagnostics):
                target_accepted = False
                if route["fatal_on_diagnostic"]:
                    terminal_status = "failed"
                    terminal_reason = (
                        f"fatal_diagnostic_at_K{spec['end_k']}: "
                        f"rho_floor={diagnostics['rho_floor_activations']}, "
                        f"p_floor={diagnostics['p_floor_activations']}, "
                        f"nonfinite={diagnostics['nonfinite_values']}, "
                        f"reason={diagnostics['reason']}"
                    )
                else:
                    terminal_status = "attempted_unstable"
                    terminal_reason = (
                        f"pre_registered_stability_attempt_failed_at_K"
                        f"{spec['end_k']}: rho_floor="
                        f"{diagnostics['rho_floor_activations']}, p_floor="
                        f"{diagnostics['p_floor_activations']}, nonfinite="
                        f"{diagnostics['nonfinite_values']}, reason="
                        f"{diagnostics['reason']}"
                    )
                break

        point = {
            "K": target_k,
            **metric_payload(state, sample, mach),
            "modeled_wall_time_seconds": modeled_time_seconds(
                route_name, target_k
            ),
            "measured_cumulative_seconds": measured_cumulative,
            "accepted": target_accepted,
            "segment_diagnostics": target_diagnostics,
        }
        points.append(point)
        completed_k = target_k
        if not target_accepted:
            break

    if terminal_status == "passed":
        actual_k = {int(point["K"]) for point in points if point["accepted"]}
        missing = sorted(set(k_steps) - actual_k)
        if missing:
            terminal_status = "failed"
            terminal_reason = f"missing_accepted_K_points:{missing}"

    payload = {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "route": route_name,
        "route_protocol": route,
        "status": terminal_status,
        "reason": terminal_reason,
        "requested_K": k_steps,
        "points": points,
        "segments": segments,
    }
    route_result_path = route_dir / "route_result.json"
    write_json_atomic(route_result_path, payload)
    payload["route_result_path"] = str(route_result_path)
    payload["route_result_sha256"] = sha256_file(route_result_path)
    return payload


def summarize(results: dict[str, Any]) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for case_id, case_result in results.items():
        route_summary: dict[str, Any] = {}
        for route_name, route_result in case_result["routes"].items():
            accepted = [
                point for point in route_result["points"] if point["accepted"]
            ]
            best = min(accepted, key=lambda point: point["rmse_total"])
            last = max(accepted, key=lambda point: point["K"])
            route_summary[route_name] = {
                "status": route_result["status"],
                "best_K": int(best["K"]),
                "best_rmse_total": float(best["rmse_total"]),
                "best_modeled_wall_time_seconds": float(
                    best["modeled_wall_time_seconds"]
                ),
                "last_accepted_K": int(last["K"]),
                "last_accepted_rmse_total": float(last["rmse_total"]),
            }

        nn_warm = route_summary["nn_warmup1000"]
        fs_warm = route_summary["fs_warmup1000"]
        nn_direct = route_summary["nn_direct_cfl030"]
        cases[case_id] = {
            "profile": case_result["profile"],
            "routes": route_summary,
            "same_schedule_best_ratio_nn_to_fs": (
                nn_warm["best_rmse_total"] / fs_warm["best_rmse_total"]
            ),
            "nn_schedule_best_ratio_warmup_to_direct": (
                nn_warm["best_rmse_total"] / nn_direct["best_rmse_total"]
            ),
            "nn_same_schedule_advantage_holds": (
                nn_warm["best_rmse_total"] < fs_warm["best_rmse_total"]
            ),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "timing_protocol_ms": TIMING_MS,
        "definitions": {
            "same_schedule_best_ratio_nn_to_fs": (
                "best RMSE of NN warm-up / best RMSE of FS warm-up; <1 favours NN"
            ),
            "nn_schedule_best_ratio_warmup_to_direct": (
                "best RMSE of NN warm-up / best RMSE of NN direct MUSCL"
            ),
        },
        "cases": cases,
    }


def audit_inputs(args: argparse.Namespace) -> dict[str, Any]:
    if not args.processed_root.is_dir():
        raise FileNotFoundError(args.processed_root)
    for required in ("meta.json", "grid_info.pt"):
        if not (args.processed_root / required).is_file():
            raise FileNotFoundError(args.processed_root / required)
    if not args.mesh_x.is_file():
        raise FileNotFoundError(args.mesh_x)
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is false")

    original_wassing = validate_original_json(
        args.original_wassing_json,
        EXPECTED_WASSING_JSON_SHA256,
        WASSING_CASES,
        True,
    )
    original_ood = validate_original_json(
        args.original_ood_json,
        EXPECTED_OOD_JSON_SHA256,
        OOD_U_SHAPE_CASES,
        False,
    )
    model, model_record = load_model(args.nn_checkpoint, args.device)
    dataset_bundle = load_datasets(args.processed_root, args.device)
    geom = load_solver_geom(str(args.mesh_x), device=args.device)

    split, sample = sample_for_case("wassing_a", dataset_bundle)
    prediction_1, inference_seconds = infer_nn(model, sample, args.device)
    prediction_2, _ = infer_nn(model, sample, args.device)
    repeat_max_abs = float((prediction_1 - prediction_2).abs().max().item())
    if repeat_max_abs != 0.0:
        raise RuntimeError(
            f"deterministic inference audit failed; max abs={repeat_max_abs}"
        )
    mach = float(sample["params_raw"][0].item())
    alpha = float(sample["params_raw"][1].item())
    nn_state, interface_diagnostics = nn_to_solver_W(
        prediction_1, M_inf=mach, return_diagnostics=True
    )
    if (
        interface_diagnostics["rho_floor_activations"]
        or interface_diagnostics["p_floor_activations"]
        or interface_diagnostics["nonfinite_values"]
    ):
        raise RuntimeError(
            f"NN interface diagnostics failed: {interface_diagnostics}"
        )
    k0_metrics = metric_payload(nn_state, sample, mach)
    original = load_json(args.original_wassing_json)
    original_wassing_a = next(
        result
        for result in original["results"]
        if result["case_id"] == "wassing_a"
    )
    frozen_k0 = next(
        point
        for point in original_wassing_a["nn_init"]
        if int(point["K"]) == 0
    )
    k0_abs_difference = abs(
        float(k0_metrics["rmse_total"]) - float(frozen_k0["rmse_total"])
    )
    if k0_abs_difference > 1e-12:
        raise RuntimeError(
            f"K=0 reproduction differs by {k0_abs_difference:.3e}"
        )

    fs_state = make_freestream_init(geom, Ma=mach, alpha_deg=alpha)
    smoke: dict[str, Any] = {}
    for label, state, use_muscl, cfl in (
        ("nn_direct", nn_state, True, 0.3),
        ("nn_first_order", nn_state, False, 0.5),
        ("fs_first_order", fs_state, False, 0.5),
        ("fs_direct_cfl015", fs_state, True, 0.15),
        ("fs_direct_cfl010", fs_state, True, 0.10),
    ):
        _, history = run_solver(
            state,
            geom,
            Ma=mach,
            alpha_deg=alpha,
            gamma=1.4,
            CFL=cfl,
            max_iter=args.audit_smoke_steps,
            tol=0.0,
            use_muscl=use_muscl,
            log_every=max(1, args.audit_smoke_steps),
            check_physical=True,
            positivity_floor=1e-6,
            apply_floors=True,
            verbose=False,
        )
        diagnostics = history_diagnostics(history)
        if diagnostic_failed(diagnostics):
            raise RuntimeError(f"smoke route {label} failed: {diagnostics}")
        smoke[label] = diagnostics

    records = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "project_root": str(args.project_root),
        "processed_root": {
            "path": str(args.processed_root),
            "meta_sha256": sha256_file(args.processed_root / "meta.json"),
            "grid_info_sha256": sha256_file(
                args.processed_root / "grid_info.pt"
            ),
        },
        "mesh_x": {
            "path": str(args.mesh_x),
            "sha256": sha256_file(args.mesh_x),
        },
        "checkpoint": model_record,
        "original_wassing": original_wassing,
        "original_ood": original_ood,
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
        "frozen_protocol": {
            "cases": ALL_CASES,
            "K_by_profile": K_BY_PROFILE,
            "routes": ROUTES,
            "timing_ms": TIMING_MS,
        },
        "determinism": {
            "case_id": "wassing_a",
            "split": split,
            "repeat_prediction_max_abs": repeat_max_abs,
            "inference_seconds": inference_seconds,
            "interface_diagnostics": interface_diagnostics,
            "K0_metrics": k0_metrics,
            "frozen_K0_rmse_total": float(frozen_k0["rmse_total"]),
            "K0_rmse_abs_difference": k0_abs_difference,
        },
        "smoke_steps": args.audit_smoke_steps,
        "smoke": smoke,
    }
    return {
        "record": records,
        "model": model,
        "datasets": dataset_bundle,
        "geom": geom,
    }


def ensure_new_output_root(output_root: Path) -> None:
    if output_root.exists():
        entries = list(output_root.iterdir()) if output_root.is_dir() else [output_root]
        if entries:
            raise FileExistsError(
                f"formal output root exists and is not empty: {output_root}"
            )
    else:
        output_root.mkdir(parents=True, exist_ok=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--processed-root", type=Path, default=PROJECT_ROOT / "data" / "processed"
    )
    parser.add_argument(
        "--mesh-x",
        type=Path,
        default=PROJECT_ROOT / "mesh" / "NACA0012_400_200.x",
    )
    parser.add_argument(
        "--nn-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "run01" / "best_model.pt",
    )
    parser.add_argument(
        "--original-wassing-json",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data_generation"
            / "hybrid_day4_wassing_full"
            / "pareto_v2.json"
        ),
    )
    parser.add_argument(
        "--original-ood-json",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data_generation"
            / "hybrid_day4_ood_full"
            / "pareto_v2.json"
        ),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-smoke-steps", type=int, default=2)
    args = parser.parse_args()

    for field in (
        "project_root",
        "processed_root",
        "mesh_x",
        "nn_checkpoint",
        "original_wassing_json",
        "original_ood_json",
        "output_root",
    ):
        setattr(args, field, getattr(args, field).expanduser().resolve())

    audit_bundle = audit_inputs(args)
    audit_record = audit_bundle["record"]
    if args.audit_only:
        print(json.dumps(audit_record, indent=2, ensure_ascii=False))
        return 0

    ensure_new_output_root(args.output_root)
    audit_path = args.output_root / "T13_preflight_audit.json"
    write_json_atomic(audit_path, audit_record)

    protocol_path = args.output_root / PROTOCOL_NAME
    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "purpose": (
            "R1-11 controlled decomposition of initial state and integration schedule"
        ),
        "started_unix": time.time(),
        "preflight_audit_path": str(audit_path),
        "preflight_audit_sha256": sha256_file(audit_path),
        "frozen_protocol": audit_record["frozen_protocol"],
        "inputs": {
            key: audit_record[key]
            for key in (
                "processed_root",
                "mesh_x",
                "checkpoint",
                "original_wassing",
                "original_ood",
                "code",
                "environment",
            )
        },
        "runs": {},
    }
    write_json_atomic(protocol_path, protocol)

    results: dict[str, Any] = {}
    model = audit_bundle["model"]
    datasets = audit_bundle["datasets"]
    geom = audit_bundle["geom"]

    try:
        for case_id in ALL_CASES:
            profile = profile_for_case(case_id)
            k_steps = K_BY_PROFILE[profile]
            split, sample = sample_for_case(case_id, datasets)
            mach = float(sample["params_raw"][0].item())
            alpha_deg = float(sample["params_raw"][1].item())
            prediction, inference_seconds = infer_nn(model, sample, args.device)
            nn_state, interface_diagnostics = nn_to_solver_W(
                prediction, M_inf=mach, return_diagnostics=True
            )
            if (
                interface_diagnostics["rho_floor_activations"]
                or interface_diagnostics["p_floor_activations"]
                or interface_diagnostics["nonfinite_values"]
            ):
                raise RuntimeError(
                    f"{case_id}: NN interface diagnostics {interface_diagnostics}"
                )
            fs_state = make_freestream_init(
                geom, Ma=mach, alpha_deg=alpha_deg
            )
            nn_only_rmse = float(
                torch.sqrt(
                    ((prediction - sample["primitives"]) ** 2).mean()
                ).item()
            )

            case_result: dict[str, Any] = {
                "case_id": case_id,
                "profile": profile,
                "split": split,
                "M_inf": mach,
                "alpha_deg": alpha_deg,
                "nn_only_rmse": nn_only_rmse,
                "nn_inference_measured_seconds": inference_seconds,
                "nn_interface_diagnostics": interface_diagnostics,
                "routes": {},
            }
            results[case_id] = case_result
            protocol["runs"][case_id] = {
                "status": "running",
                "profile": profile,
                "M_inf": mach,
                "alpha_deg": alpha_deg,
                "routes": {},
            }
            write_json_atomic(protocol_path, protocol)

            for route_name in ROUTES:
                protocol["runs"][case_id]["routes"][route_name] = {
                    "status": "running",
                    "started_unix": time.time(),
                }
                write_json_atomic(protocol_path, protocol)
                route_dir = args.output_root / case_id / route_name
                initial_state = (
                    nn_state
                    if ROUTES[route_name]["initialization"] == "nn"
                    else fs_state
                )
                route_result = run_route(
                    case_id=case_id,
                    route_name=route_name,
                    initial_state=initial_state,
                    sample=sample,
                    mach=mach,
                    alpha_deg=alpha_deg,
                    geom=geom,
                    k_steps=k_steps,
                    nn_inference_seconds=inference_seconds,
                    route_dir=route_dir,
                    device=args.device,
                )
                case_result["routes"][route_name] = route_result
                route_manifest = {
                    "status": route_result["status"],
                    "reason": route_result["reason"],
                    "finished_unix": time.time(),
                    "route_result_path": route_result["route_result_path"],
                    "route_result_sha256": route_result[
                        "route_result_sha256"
                    ],
                    "accepted_K": [
                        int(point["K"])
                        for point in route_result["points"]
                        if point["accepted"]
                    ],
                }
                protocol["runs"][case_id]["routes"][route_name] = route_manifest
                write_json_atomic(protocol_path, protocol)
                if route_result["status"] == "failed":
                    raise RuntimeError(
                        f"{case_id}/{route_name}: {route_result['reason']}"
                    )

            protocol["runs"][case_id]["status"] = "passed"
            write_json_atomic(protocol_path, protocol)

        results_path = args.output_root / "T13_protocol_control_results.json"
        write_json_atomic(
            results_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "complete",
                "results": results,
            },
        )
        summary_payload = summarize(results)
        summary_path = args.output_root / SUMMARY_NAME
        write_json_atomic(summary_path, summary_payload)

        artifacts = []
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
                    "status": protocol["status"],
                    "protocol_path": str(protocol_path),
                    "summary_path": str(summary_path),
                    "elapsed_seconds": protocol["elapsed_seconds"],
                },
                indent=2,
            )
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
