#!/usr/bin/env python3
"""Fixed-protocol GPU timing benchmark for reviewer-revision task T05.

The benchmark uses explicit CUDA synchronization around every timed region,
separates neural inference, NN-to-solver transforms, first-order FV steps, and
second-order MUSCL FV steps, and reports raw repetitions rather than only a
single rounded number.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_seconds(raw_seconds: list[float], divisor: int = 1) -> dict[str, Any]:
    per_unit = [value / divisor for value in raw_seconds]
    return {
        "repetitions": len(raw_seconds),
        "units_per_repetition": divisor,
        "raw_seconds": raw_seconds,
        "seconds_per_unit": per_unit,
        "mean_seconds_per_unit": statistics.fmean(per_unit),
        "median_seconds_per_unit": statistics.median(per_unit),
        "sample_std_seconds_per_unit": (
            statistics.stdev(per_unit) if len(per_unit) > 1 else 0.0
        ),
        "min_seconds_per_unit": min(per_unit),
        "max_seconds_per_unit": max(per_unit),
    }


def time_callable(
    function: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int,
    repetitions: int,
) -> list[float]:
    with torch.no_grad():
        for _ in range(warmup):
            function()
        synchronize(device)
        raw = []
        for _ in range(repetitions):
            synchronize(device)
            start = time.perf_counter()
            function()
            synchronize(device)
            raw.append(time.perf_counter() - start)
    return raw


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def benchmark_solver(
    solver_module: Any,
    state: torch.Tensor,
    geom: dict[str, Any],
    *,
    use_muscl: bool,
    steps: int,
    repetitions: int,
    device: torch.device,
    ma: float,
    alpha_deg: float,
) -> dict[str, Any]:
    common = {
        "Ma": ma,
        "alpha_deg": alpha_deg,
        "gamma": 1.4,
        "CFL": 0.3,
        "max_iter": steps,
        "tol": 0.0,
        "use_muscl": use_muscl,
        "log_every": steps,
        "check_physical": True,
        "verbose": False,
    }

    warm_state = state.clone()
    solver_module.run_solver(
        warm_state,
        geom,
        **{**common, "max_iter": min(10, steps)},
    )
    synchronize(device)

    raw = []
    final_summaries = []
    for _ in range(repetitions):
        run_state = state.clone()
        synchronize(device)
        start = time.perf_counter()
        _, history = solver_module.run_solver(run_state, geom, **common)
        synchronize(device)
        raw.append(time.perf_counter() - start)
        final_summaries.append(
            {
                "iterations_recorded": len(history["iter"]),
                "reason": history["reason"],
                "final_R_norm": history["final_R_norm"],
                "total_rho_floor_activations": history.get(
                    "total_rho_floor_activations"
                ),
                "total_p_floor_activations": history.get(
                    "total_p_floor_activations"
                ),
            }
        )
    result = summarize_seconds(raw, divisor=steps)
    result["mode"] = "second_order_muscl" if use_muscl else "first_order"
    result["final_summaries"] = final_summaries
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--case-id", default="wassing_a")
    parser.add_argument("--solver-steps", type=int, default=200)
    parser.add_argument("--solver-repetitions", type=int, default=3)
    parser.add_argument("--nn-warmup", type=int, default=20)
    parser.add_argument("--nn-repetitions", type=int, default=100)
    parser.add_argument(
        "--instrumented-module", default="solver_runner_instrumented"
    )
    parser.add_argument("--baseline-solver-path")
    args = parser.parse_args()

    root = find_project_root()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA timing requested but CUDA is unavailable")

    solver_code_dir = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    sys.path.insert(0, str(solver_code_dir))
    solver_core = importlib.import_module("solver_core")
    instrumented = importlib.import_module(args.instrumented_module)
    hybrid = importlib.import_module("hybrid_runner_instrumented")
    dataset_module = importlib.import_module("dataset")
    model_module = importlib.import_module("model")

    baseline_path = (
        Path(args.baseline_solver_path).resolve()
        if args.baseline_solver_path
        else solver_code_dir / "solver_runner.py"
    )
    baseline = load_module_from_path("solver_runner_timing_baseline", baseline_path)

    with contextlib.redirect_stdout(io.StringIO()):
        dataset = dataset_module.ParametricFlowDataset(
            root / "data" / "processed",
            split="val_wassing",
            device=device,
            normalize_params=True,
            preload_to_device=True,
        )
    case_index = dataset.case_ids.index(args.case_id)
    sample = dataset[case_index]
    ma = float(sample["params_raw"][0])
    alpha_deg = float(sample["params_raw"][1])

    grid_info = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    coords_np = grid_info["x_coords"].detach().cpu().numpy()
    xx = np.r_[coords_np[:, :, 0], coords_np[:1, :, 0]]
    yy = np.r_[coords_np[:, :, 1], coords_np[:1, :, 1]]
    geom = solver_core.compute_cell_geometry_torch(xx, yy, device=device)

    checkpoint_path = next(
        (
            path
            for path in (
                root / "run01" / "best_model.pt",
                root / "data_generation" / "run01" / "best_model.pt",
            )
            if path.is_file()
        ),
        None,
    )
    if checkpoint_path is None:
        raise FileNotFoundError("could not locate run01/best_model.pt")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    cfg = checkpoint.get(
        "config",
        {
            "hidden_dim": 128,
            "n_layers": 5,
            "fourier_features": 128,
            "fourier_sigma": 1.0,
        },
    )
    model = model_module.ParametricFlowNet(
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

    def forward_only():
        return model(
            sample["params"].unsqueeze(0),
            sample["coords"],
            params_raw=sample["params_raw"].unsqueeze(0),
        )[0]

    nn_raw = time_callable(
        forward_only,
        device=device,
        warmup=args.nn_warmup,
        repetitions=args.nn_repetitions,
    )

    def forward_and_transform():
        prediction = forward_only()
        return hybrid.nn_to_solver_W(prediction, M_inf=ma)

    pipeline_raw = time_callable(
        forward_and_transform,
        device=device,
        warmup=args.nn_warmup,
        repetitions=args.nn_repetitions,
    )

    with torch.no_grad():
        prediction = forward_only()
        nn_state = hybrid.nn_to_solver_W(prediction, M_inf=ma)
    freestream_state = instrumented.make_freestream_init(
        geom, Ma=ma, alpha_deg=alpha_deg, gamma=1.4
    )

    results = {
        "protocol": {
            "clock": "time.perf_counter",
            "cuda_synchronize_before_after_each_region": True,
            "solver_steps_per_repetition": args.solver_steps,
            "solver_repetitions": args.solver_repetitions,
            "nn_warmup_repetitions": args.nn_warmup,
            "nn_measured_repetitions": args.nn_repetitions,
            "solver_CFL": 0.3,
            "solver_tol": 0.0,
            "solver_verbose": False,
            "includes_state_clone": False,
            "includes_metric_postprocessing": False,
            "includes_instrumented_history": True,
        },
        "environment": {
            "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        "case": {
            "case_id": args.case_id,
            "M_inf": ma,
            "alpha_deg": alpha_deg,
            "nodes": list(sample["coords"].shape[:-1]),
            "cells": [geom["Mc"], geom["Nc"]],
        },
        "code": {
            "baseline_solver_path": str(baseline_path),
            "baseline_solver_sha256": sha256(baseline_path),
            "instrumented_solver_module": args.instrumented_module,
            "instrumented_solver_path": str(
                Path(instrumented.__file__).resolve()
            ),
            "instrumented_solver_sha256": sha256(
                Path(instrumented.__file__).resolve()
            ),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
        },
        "nn_forward": summarize_seconds(nn_raw),
        "nn_forward_plus_transform": summarize_seconds(pipeline_raw),
        "baseline_solver": {
            "first_order": benchmark_solver(
                baseline,
                freestream_state,
                geom,
                use_muscl=False,
                steps=args.solver_steps,
                repetitions=args.solver_repetitions,
                device=device,
                ma=ma,
                alpha_deg=alpha_deg,
            ),
            "second_order_muscl": benchmark_solver(
                baseline,
                nn_state,
                geom,
                use_muscl=True,
                steps=args.solver_steps,
                repetitions=args.solver_repetitions,
                device=device,
                ma=ma,
                alpha_deg=alpha_deg,
            ),
        },
        "instrumented_solver": {
            "first_order": benchmark_solver(
                instrumented,
                freestream_state,
                geom,
                use_muscl=False,
                steps=args.solver_steps,
                repetitions=args.solver_repetitions,
                device=device,
                ma=ma,
                alpha_deg=alpha_deg,
            ),
            "second_order_muscl": benchmark_solver(
                instrumented,
                nn_state,
                geom,
                use_muscl=True,
                steps=args.solver_steps,
                repetitions=args.solver_repetitions,
                device=device,
                ma=ma,
                alpha_deg=alpha_deg,
            ),
        },
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
