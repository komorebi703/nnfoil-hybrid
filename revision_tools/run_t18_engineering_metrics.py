#!/usr/bin/env python3
"""Freeze engineering metrics for 34 cases and three solver strategies.

T18 reuses the audited T16 results for 20 ``val_lhs`` and 10 ``test_ood``
cases.  Only the four Wassing cases are recomputed because their earlier
route records did not retain the complete T04 metric payload.

For every case the three reported strategies are:

* seed-42 NN-only, K=0;
* NN initialization with the T16 direct second-order route;
* freestream initialization with the T16 two-stage CFD route.

The K reported for each refinement route is selected solely by the frozen
area-weighted, cell-centred four-variable RMSE.  Engineering quantities never
participate in K selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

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

import run_t16_strategy_heatmap as kernel  # noqa: E402
from dataset import ParametricFlowDataset  # noqa: E402


SCHEMA_VERSION = "T18-engineering-metrics-v1"
PROTOCOL_NAME = "T18_engineering_metrics_protocol.json"
RESULTS_NAME = "T18_engineering_metrics_results.json"
SUMMARY_NAME = "T18_engineering_metrics_summary.json"
CSV_NAME = "T18_engineering_metrics_34cases_3strategies.csv"
WASSING_NAME = "T18_wassing_route_results.json"
EXPECTED_T16_RESULTS_SHA256 = (
    "bd9b0611bfd553ec1ee32f079a5968dd5727a49c614987644ea084ca6a4f5547"
)
EXPECTED_T16_PROTOCOL_SHA256 = (
    "374ce7f21516c3240af8310ce84869227e17b81b083a4b94bf58218187ec9686"
)
EXPECTED_WASSING = [
    ("wassing_a", 0.70, 4.00),
    ("wassing_b", 0.72, 3.00),
    ("wassing_c", 0.75, 2.00),
    ("wassing_d", 0.78, 3.00),
]
EXPECTED_WASSING_RMSE = {
    "wassing_a": 0.003229334484785795,
    "wassing_b": 0.0030809487216174603,
    "wassing_c": 0.003248053602874279,
    "wassing_d": 0.005755980499088764,
}
EXPECTED_T16_CASES = {
    *(f"val_lhs_{index:03d}" for index in range(1, 21)),
    *(f"ood_highM_{index}" for index in range(1, 5)),
    *(f"ood_highA_{index}" for index in range(1, 5)),
    "ood_lowM_1",
    "ood_lowM_2",
}
STRATEGIES = ("nn_only", "nn_refine", "fs_cfd")
METRICS = (
    "uniform_node_rmse",
    "uniform_cell_rmse",
    "area_weighted_cell_rmse",
    "cp_full_rmse",
    "cp_shockfoot_rmse",
    "abs_shock_location_error",
    "abs_CL_error",
    "abs_CD_error",
)


def load_t16(results_path: Path, protocol_path: Path) -> dict[str, Any]:
    if kernel.sha256_file(results_path) != EXPECTED_T16_RESULTS_SHA256:
        raise RuntimeError("T16 results SHA-256 differs from the frozen value")
    if kernel.sha256_file(protocol_path) != EXPECTED_T16_PROTOCOL_SHA256:
        raise RuntimeError("T16 protocol SHA-256 differs from the frozen value")
    results_document = kernel.load_json(results_path)
    protocol = kernel.load_json(protocol_path)
    results = results_document.get("results", {})
    if results_document.get("status") != "complete" or protocol.get("status") != "complete":
        raise RuntimeError("T16 source is not complete")
    if set(results) != EXPECTED_T16_CASES or len(results) != 30:
        raise RuntimeError("T16 case inventory differs from the frozen 30 cases")
    for case_id, case in results.items():
        if set(case["routes"]) != {"nn_refine", "fs_cfd"}:
            raise RuntimeError(f"{case_id}: incomplete T16 routes")
        if any(case["routes"][route]["status"] != "passed" for route in case["routes"]):
            raise RuntimeError(f"{case_id}: non-passed T16 route")
    return results


def load_wassing_samples(
    processed_root: Path, device: torch.device
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    dataset = ParametricFlowDataset(
        processed_root,
        split="val_wassing",
        device=device,
        normalize_params=True,
        preload_to_device=True,
    )
    items = {str(dataset[index]["case_id"]): dataset[index] for index in range(len(dataset))}
    if set(items) != {item[0] for item in EXPECTED_WASSING}:
        raise RuntimeError("Wassing case inventory differs from the frozen four cases")
    samples: list[dict[str, Any]] = []
    for case_id, mach, alpha in EXPECTED_WASSING:
        item = items[case_id]
        actual_mach = float(item["params_raw"][0].item())
        actual_alpha = float(item["params_raw"][1].item())
        if not math.isclose(actual_mach, mach, rel_tol=0.0, abs_tol=5.0e-7):
            raise RuntimeError(f"{case_id}: Mach differs from frozen value")
        if not math.isclose(actual_alpha, alpha, rel_tol=0.0, abs_tol=5.0e-6):
            raise RuntimeError(f"{case_id}: alpha differs from frozen value")
        samples.append(
            {
                **item,
                "case_id": case_id,
                "split": "val_wassing",
                "M_inf": mach,
                "alpha_deg": alpha,
                "domain": "inside_training_box",
            }
        )
    return samples, dataset.coords


def select_payload(case: dict[str, Any], strategy: str) -> tuple[int, dict[str, Any]]:
    if strategy == "nn_only":
        return 0, case["nn_only"]
    points = case["routes"][strategy]["points"]
    selected = min(
        points,
        key=lambda point: (
            float(point["primary_area_weighted_cell_rmse"]),
            int(point["K"]),
        ),
    )
    return int(selected["K"]), selected


def flatten_row(
    case: dict[str, Any], strategy: str, source_stage: str
) -> dict[str, Any]:
    selected_k, payload = select_payload(case, strategy)
    field = payload["field_metrics"]
    engineering = payload["engineering_metrics"]
    predicted_force = engineering["predicted_force"]
    reference_force = engineering["reference_force"]
    reference_shock = engineering["reference_shock"]
    predicted_shock = engineering["predicted_shock"]
    return {
        "case_id": case["case_id"],
        "split": case["split"],
        "source_stage": source_stage,
        "M_inf": float(case["M_inf"]),
        "alpha_deg": float(case["alpha_deg"]),
        "strategy": strategy,
        "K": selected_k,
        "selection_metric": "area_weighted_cell_four_variable_RMSE",
        "uniform_node_rmse": float(field["uniform_node"]["rmse"]),
        "uniform_cell_rmse": float(field["uniform_cell"]["rmse"]),
        "area_weighted_cell_rmse": float(field["area_weighted_cell"]["rmse"]),
        "cp_full_rmse": float(engineering["cp_full_rmse"]),
        "cp_shockfoot_rmse": float(engineering["cp_shockfoot_rmse"]),
        "shockfoot_window_lo": float(engineering["shockfoot_window"][0]),
        "shockfoot_window_hi": float(engineering["shockfoot_window"][1]),
        "reference_x_shock_over_c": float(reference_shock["x_shock_over_c"]),
        "predicted_x_shock_over_c": float(predicted_shock["x_shock_over_c"]),
        "abs_shock_location_error": float(engineering["abs_shock_location_error"]),
        "reference_CL": float(reference_force["CL"]),
        "predicted_CL": float(predicted_force["CL"]),
        "abs_CL_error": float(engineering["abs_CL_error"]),
        "reference_pressure_integrated_inviscid_CD": float(reference_force["CD"]),
        "predicted_pressure_integrated_inviscid_CD": float(predicted_force["CD"]),
        "abs_CD_error": float(engineering["abs_CD_error"]),
    }


def build_rows(
    wassing: dict[str, Any], t16: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_id, case in wassing.items():
        for strategy in STRATEGIES:
            rows.append(flatten_row(case, strategy, "T18_wassing_rerun"))
    for case_id, case in t16.items():
        for strategy in STRATEGIES:
            rows.append(flatten_row(case, strategy, "T16_reused"))
    rows.sort(key=lambda row: (row["split"], row["case_id"], STRATEGIES.index(row["strategy"])))
    if len(rows) != 102 or len({row["case_id"] for row in rows}) != 34:
        raise RuntimeError("combined T18 inventory is not 34 cases x 3 strategies")
    for row in rows:
        for metric in METRICS:
            if not math.isfinite(float(row[metric])):
                raise RuntimeError(f"{row['case_id']}/{row['strategy']}: non-finite {metric}")
    return rows


def group_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["case_id"], {})[row["strategy"]] = row
    return grouped


def ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return numerator / denominator


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = group_rows(rows)
    comparisons: dict[str, Any] = {}
    for metric in METRICS:
        nn_refine_ratios = []
        fs_ratios = []
        for strategies in grouped.values():
            nn_only = float(strategies["nn_only"][metric])
            nn_refine = float(strategies["nn_refine"][metric])
            fs_cfd = float(strategies["fs_cfd"][metric])
            nn_ratio = ratio(nn_refine, nn_only)
            fs_ratio = ratio(fs_cfd, nn_only)
            if nn_ratio is not None:
                nn_refine_ratios.append(nn_ratio)
            if fs_ratio is not None:
                fs_ratios.append(fs_ratio)
        comparisons[metric] = {
            "nn_refine_better_than_nn_only_cases": sum(value < 1.0 for value in nn_refine_ratios),
            "nn_refine_comparable_cases": len(nn_refine_ratios),
            "nn_refine_ratio_median": float(statistics.median(nn_refine_ratios)),
            "fs_cfd_better_than_nn_only_cases": sum(value < 1.0 for value in fs_ratios),
            "fs_cfd_comparable_cases": len(fs_ratios),
            "fs_cfd_ratio_median": float(statistics.median(fs_ratios)),
        }
    key_cases: dict[str, Any] = {}
    for case_id in ("wassing_d", "ood_highM_2"):
        strategies = grouped[case_id]
        key_cases[case_id] = {
            strategy: {
                "K": int(row["K"]),
                **{metric: float(row[metric]) for metric in METRICS},
            }
            for strategy, row in strategies.items()
        }
        key_cases[case_id]["nn_refine_over_nn_only"] = {
            metric: ratio(
                float(strategies["nn_refine"][metric]),
                float(strategies["nn_only"][metric]),
            )
            for metric in METRICS
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_count": 34,
        "strategy_count": 3,
        "row_count": 102,
        "split_counts": {
            split: len({row["case_id"] for row in rows if row["split"] == split})
            for split in ("val_wassing", "val_lhs", "test_ood")
        },
        "selection_contract": {
            "route_K_selected_by": "minimum area_weighted_cell_four_variable_RMSE",
            "engineering_metrics_used_for_K_selection": False,
            "tie_break": "smaller K",
            "nn_refine_K_grid": kernel.NN_K,
            "fs_cfd_K_grid": kernel.FS_K,
        },
        "metric_contract": {
            "shock_detector": (
                "maximum absolute dCp/d(x/c) on the suction side in "
                "0.15<=x/c<=0.95 after a five-point moving average"
            ),
            "shockfoot_window": "reference-centered +/-0.05c",
            "CL_CD": (
                "pressure integration around the closed wall contour; CD is "
                "pressure-integrated inviscid drag, not viscous/profile drag"
            ),
        },
        "comparisons": comparisons,
        "key_cases": key_cases,
    }


def audit_inputs(args: argparse.Namespace) -> dict[str, Any]:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    t16 = load_t16(args.t16_results, args.t16_protocol)
    if kernel.sha256_file(args.mesh_x) != kernel.EXPECTED_XFILE_SHA256:
        raise RuntimeError("mesh SHA-256 differs from the frozen T16 mesh")
    model, model_record = kernel.load_model(args.nn_checkpoint, device)
    samples, coords = load_wassing_samples(args.processed_root, device)
    geom = kernel.load_solver_geom(str(args.mesh_x), device=args.device)
    cell_area = kernel.cell_areas_from_coordinates(coords)
    first = samples[0]
    prediction_1, inference_seconds = kernel.infer(model, first, device)
    prediction_2, _ = kernel.infer(model, first, device)
    repeat_max_abs = float((prediction_1 - prediction_2).abs().max().item())
    if repeat_max_abs != 0.0:
        raise RuntimeError("seed-42 inference is not deterministic")
    nn_payload = kernel.metric_payload(
        prediction_1,
        first,
        cell_area,
        coords[:, 0, 0].detach().cpu().numpy(),
        coords[:, 0, 1].detach().cpu().numpy(),
    )
    delta = abs(
        float(nn_payload["uniform_node_rmse"])
        - EXPECTED_WASSING_RMSE[first["case_id"]]
    )
    if delta > 5.0e-9:
        raise RuntimeError(f"T04 Wassing compatibility delta {delta}")
    nn_state, interface = kernel.nn_to_solver_W(
        prediction_1, M_inf=first["M_inf"], return_diagnostics=True
    )
    if any(
        int(interface[key])
        for key in ("rho_floor_activations", "p_floor_activations", "nonfinite_values")
    ):
        raise RuntimeError(f"NN interface failed: {interface}")
    _, nn_smoke_history = kernel.run_solver(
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
    nn_smoke = kernel.history_diagnostics(nn_smoke_history, args.audit_smoke_steps)
    if kernel.diagnostics_failed(nn_smoke):
        raise RuntimeError(f"NN-refine smoke failed: {nn_smoke}")
    fs_state = kernel.make_freestream_init(
        geom, Ma=first["M_inf"], alpha_deg=first["alpha_deg"]
    )
    _, fs_smoke_history = kernel.run_solver(
        fs_state,
        geom,
        Ma=first["M_inf"],
        alpha_deg=first["alpha_deg"],
        CFL=0.5,
        max_iter=args.audit_smoke_steps,
        tol=0.0,
        use_muscl=False,
        log_every=max(1, args.audit_smoke_steps),
        check_physical=True,
        positivity_floor=1.0e-6,
        apply_floors=True,
        verbose=False,
    )
    fs_smoke = kernel.history_diagnostics(fs_smoke_history, args.audit_smoke_steps)
    if kernel.diagnostics_failed(fs_smoke):
        raise RuntimeError(f"FS warm-up smoke failed: {fs_smoke}")
    return {
        "record": {
            "schema_version": SCHEMA_VERSION,
            "status": "passed",
            "purpose": "R1-5 engineering metrics for 34 cases x 3 strategies",
            "sources": {
                "T16_results": {
                    "path": str(args.t16_results),
                    "sha256": kernel.sha256_file(args.t16_results),
                    "reused_cases": 30,
                },
                "T16_protocol": {
                    "path": str(args.t16_protocol),
                    "sha256": kernel.sha256_file(args.t16_protocol),
                },
                "processed_root": str(args.processed_root),
                "mesh_x": {
                    "path": str(args.mesh_x),
                    "sha256": kernel.sha256_file(args.mesh_x),
                },
                "checkpoint": model_record,
            },
            "frozen_protocol": {
                "wassing_cases_recomputed": [item[0] for item in EXPECTED_WASSING],
                "T16_cases_reused": sorted(t16),
                "routes": kernel.ROUTES,
                "selection_metric": "area_weighted_cell_four_variable_RMSE",
                "engineering_metrics_used_for_K_selection": False,
                "retry_or_retune": False,
            },
            "compatibility": {
                "case_id": first["case_id"],
                "T04_uniform_node_RMSE_delta": delta,
                "tolerance": 5.0e-9,
                "repeat_prediction_max_abs": repeat_max_abs,
                "inference_seconds": inference_seconds,
                "interface_diagnostics": interface,
                "solver_smoke": {
                    "nn_refine": nn_smoke,
                    "fs_warmup": fs_smoke,
                },
            },
            "code": {
                "driver": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": kernel.sha256_file(Path(__file__).resolve()),
                },
                "route_kernel": {
                    "path": str(Path(kernel.__file__).resolve()),
                    "sha256": kernel.sha256_file(Path(kernel.__file__).resolve()),
                },
                "revision_metrics": {
                    "path": str(SCRIPT_DIR / "revision_metrics.py"),
                    "sha256": kernel.sha256_file(SCRIPT_DIR / "revision_metrics.py"),
                },
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "device": args.device,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
        },
        "t16": t16,
        "model": model,
        "samples": samples,
        "coords": coords,
        "geom": geom,
        "cell_area": cell_area,
        "device": device,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--nn-checkpoint", type=Path, required=True)
    parser.add_argument("--t16-results", type=Path, required=True)
    parser.add_argument("--t16-protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-smoke-steps", type=int, default=2)
    args = parser.parse_args()
    for name in (
        "processed_root",
        "mesh_x",
        "nn_checkpoint",
        "t16_results",
        "t16_protocol",
        "output_root",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve())

    kernel.SCHEMA_VERSION = SCHEMA_VERSION
    audit = audit_inputs(args)
    if args.audit_only:
        print(json.dumps(audit["record"], indent=2, ensure_ascii=False))
        return 0
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_root}")
    args.output_root.mkdir(parents=True)
    audit_path = args.output_root / "T18_preflight_audit.json"
    kernel.write_json_atomic(audit_path, audit["record"])
    protocol_path = args.output_root / PROTOCOL_NAME
    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "started_unix": time.time(),
        "preflight_audit_path": str(audit_path),
        "preflight_audit_sha256": kernel.sha256_file(audit_path),
        "runs": {},
    }
    kernel.write_json_atomic(protocol_path, protocol)

    model = audit["model"]
    samples = audit["samples"]
    coords = audit["coords"]
    geom = audit["geom"]
    cell_area = audit["cell_area"]
    device = audit["device"]
    x_wall = coords[:, 0, 0].detach().cpu().numpy()
    y_wall = coords[:, 0, 1].detach().cpu().numpy()
    wassing_results: dict[str, Any] = {}
    try:
        for index, sample in enumerate(samples, start=1):
            case_id = sample["case_id"]
            protocol["runs"][case_id] = {
                "status": "running",
                "case_index": index,
                "active_route": "nn_inference",
                "routes": {},
            }
            kernel.write_json_atomic(protocol_path, protocol)
            prediction, inference_seconds = kernel.infer(model, sample, device)
            nn_state, interface = kernel.nn_to_solver_W(
                prediction, M_inf=sample["M_inf"], return_diagnostics=True
            )
            if any(
                int(interface[key])
                for key in ("rho_floor_activations", "p_floor_activations", "nonfinite_values")
            ):
                raise RuntimeError(f"{case_id}: NN interface diagnostics {interface}")
            nn_only = kernel.metric_payload(
                prediction, sample, cell_area, x_wall, y_wall
            )
            nn_only.update({"K": 0, "inference_seconds": inference_seconds})
            fs_state = kernel.make_freestream_init(
                geom, Ma=sample["M_inf"], alpha_deg=sample["alpha_deg"]
            )
            case_result: dict[str, Any] = {
                "case_id": case_id,
                "split": sample["split"],
                "M_inf": sample["M_inf"],
                "alpha_deg": sample["alpha_deg"],
                "domain": sample["domain"],
                "nn_interface_diagnostics": interface,
                "nn_only": nn_only,
                "routes": {},
            }
            wassing_results[case_id] = case_result
            for route, initial, checkpoints in (
                ("nn_refine", nn_state, kernel.NN_K),
                ("fs_cfd", fs_state, kernel.FS_K),
            ):
                protocol["runs"][case_id]["active_route"] = route
                protocol["runs"][case_id]["routes"][route] = {"status": "running"}
                kernel.write_json_atomic(protocol_path, protocol)
                route_result = kernel.run_route(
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
                    "accepted_K": [point["K"] for point in route_result["points"]],
                    "route_result_path": route_result["route_result_path"],
                    "route_result_sha256": route_result["route_result_sha256"],
                }
                kernel.write_json_atomic(protocol_path, protocol)
            protocol["runs"][case_id].update(
                {
                    "status": "passed",
                    "active_route": None,
                    "strategy": kernel.summarize_case(case_result),
                }
            )
            kernel.write_json_atomic(protocol_path, protocol)
            print(f"[{index}/4] {case_id} passed", flush=True)

        wassing_path = args.output_root / WASSING_NAME
        kernel.write_json_atomic(
            wassing_path,
            {"schema_version": SCHEMA_VERSION, "status": "complete", "results": wassing_results},
        )
        rows = build_rows(wassing_results, audit["t16"])
        summary = summarize(rows)
        results_path = args.output_root / RESULTS_NAME
        kernel.write_json_atomic(
            results_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "complete",
                "selection_contract": summary["selection_contract"],
                "metric_contract": summary["metric_contract"],
                "rows": rows,
            },
        )
        summary_path = args.output_root / SUMMARY_NAME
        kernel.write_json_atomic(summary_path, summary)
        csv_path = args.output_root / CSV_NAME
        write_csv(csv_path, rows)
        artifacts = []
        for path in sorted(args.output_root.rglob("*")):
            if path.is_file() and path != protocol_path and not path.name.endswith(".tmp"):
                artifacts.append(
                    {
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "sha256": kernel.sha256_file(path),
                    }
                )
        protocol.update(
            {
                "status": "complete",
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - protocol["started_unix"],
                "results_path": str(results_path),
                "results_sha256": kernel.sha256_file(results_path),
                "summary_path": str(summary_path),
                "summary_sha256": kernel.sha256_file(summary_path),
                "csv_path": str(csv_path),
                "csv_sha256": kernel.sha256_file(csv_path),
                "artifacts": artifacts,
            }
        )
        kernel.write_json_atomic(protocol_path, protocol)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "case_count": 34,
                    "row_count": 102,
                    "elapsed_seconds": protocol["elapsed_seconds"],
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
        kernel.write_json_atomic(protocol_path, protocol)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
