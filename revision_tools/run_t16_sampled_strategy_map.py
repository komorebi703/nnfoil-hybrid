#!/usr/bin/env python3
"""Run the frozen T16 sampled strategy map on 20 val_lhs + 10 OOD cases.

This recovery branch is deliberately distinct from the incomplete 6 x 5
regular-grid heatmap.  It uses only independently converged reference cases
already present in the original processed dataset and never interpolates
between evaluated operating points.

For every frozen case it evaluates the unchanged T16 routes:

* seed-42 NN-only (K=0);
* NN initialization, direct MUSCL/HLLC at CFL=0.3,
  K={200,1000,2000,5000};
* freestream initialization, 1000 first-order steps at CFL=0.5 followed by
  MUSCL/HLLC at CFL=0.3, K={1000,2000,5000}.

The selected label minimizes the T04 area-weighted, cell-centred,
four-variable RMSE.  Positivity-floor activations, non-finite values, or
incomplete requested iteration counts are fatal and are not retried.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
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


SCHEMA_VERSION = "T16-sampled-strategy-map-v1"
PROTOCOL_NAME = "T16_sampled_strategy_protocol.json"
RESULTS_NAME = "T16_sampled_strategy_results.json"
SUMMARY_NAME = "T16_sampled_strategy_summary.json"
AUDIT_NAME = "T16_sampled_strategy_preflight_audit.json"

EXPECTED_META_SHA256 = (
    "f33001c0074bca0dd86cc0fb782cfef3fb90df098ae7cd48be96c955217abe75"
)
EXPECTED_GRID_SHA256 = (
    "59ad42eb3953f724129c9a10874bb28bda6905bc8357321614a4d2fb789742cd"
)
EXPECTED_CASES = [
    ("val_lhs_001", "val_lhs", 0.79496, 1.6931),
    ("val_lhs_002", "val_lhs", 0.69240, 4.3476),
    ("val_lhs_003", "val_lhs", 0.66515, 1.8472),
    ("val_lhs_004", "val_lhs", 0.77143, 2.9347),
    ("val_lhs_005", "val_lhs", 0.73800, 3.4286),
    ("val_lhs_006", "val_lhs", 0.68400, 4.1152),
    ("val_lhs_007", "val_lhs", 0.70051, 3.9924),
    ("val_lhs_008", "val_lhs", 0.78537, 0.7720),
    ("val_lhs_009", "val_lhs", 0.78264, 4.6455),
    ("val_lhs_010", "val_lhs", 0.76762, 3.2125),
    ("val_lhs_011", "val_lhs", 0.70858, 1.3037),
    ("val_lhs_012", "val_lhs", 0.66422, 1.1824),
    ("val_lhs_013", "val_lhs", 0.65735, 0.1957),
    ("val_lhs_014", "val_lhs", 0.67273, 0.3383),
    ("val_lhs_015", "val_lhs", 0.73002, 0.5527),
    ("val_lhs_016", "val_lhs", 0.74350, 3.6720),
    ("val_lhs_017", "val_lhs", 0.75054, 2.0550),
    ("val_lhs_018", "val_lhs", 0.72273, 2.5394),
    ("val_lhs_019", "val_lhs", 0.75558, 2.4520),
    ("val_lhs_020", "val_lhs", 0.71224, 4.8820),
    ("ood_highM_1", "test_ood", 0.8179, 1.861),
    ("ood_highM_2", "test_ood", 0.8288, 3.735),
    ("ood_highM_3", "test_ood", 0.8092, 2.923),
    ("ood_highM_4", "test_ood", 0.8267, 3.012),
    ("ood_highA_1", "test_ood", 0.6896, 5.029),
    ("ood_highA_2", "test_ood", 0.6847, 6.779),
    ("ood_highA_3", "test_ood", 0.7843, 5.137),
    ("ood_highA_4", "test_ood", 0.7106, 6.699),
    ("ood_lowM_1", "test_ood", 0.6479, 2.786),
    ("ood_lowM_2", "test_ood", 0.5817, 3.000),
]
EXPECTED_CASE_IDS = [item[0] for item in EXPECTED_CASES]
NEAR_BOX_CASE_IDS = ["ood_lowM_1", "ood_highA_1", "ood_highA_3"]


def normalized_box_distance(mach: float, alpha: float) -> float:
    """Return the frozen normalized Euclidean distance outside the train box."""
    mach_excess = max(0.0, 0.65 - mach, mach - 0.80) / 0.15
    alpha_excess = max(0.0, -alpha, alpha - 5.0) / 5.0
    return math.sqrt(mach_excess * mach_excess + alpha_excess * alpha_excess)


def domain_group(mach: float, alpha: float) -> tuple[str, float]:
    distance = normalized_box_distance(mach, alpha)
    if distance == 0.0:
        return "inside", distance
    if distance <= 0.20:
        return "near_box", distance
    return "far_extrapolation", distance


def validate_original_processed_root(root: Path) -> dict[str, Any]:
    meta_path = root / "meta.json"
    grid_path = root / "grid_info.pt"
    meta_hash = kernel.sha256_file(meta_path)
    grid_hash = kernel.sha256_file(grid_path)
    if meta_hash != EXPECTED_META_SHA256:
        raise RuntimeError(f"meta SHA-256 {meta_hash} != frozen {EXPECTED_META_SHA256}")
    if grid_hash != EXPECTED_GRID_SHA256:
        raise RuntimeError(f"grid SHA-256 {grid_hash} != frozen {EXPECTED_GRID_SHA256}")
    meta = kernel.load_json(meta_path)
    records = {
        str(record["case_id"]): record
        for record in meta["cases"]
        if record["split"] in ("val_lhs", "test_ood")
    }
    if set(records) != set(EXPECTED_CASE_IDS) or len(records) != 30:
        raise RuntimeError(
            "original validation/OOD case IDs differ from the frozen 30-case list"
        )
    point_records: list[dict[str, Any]] = []
    for expected_id, expected_split, expected_mach, expected_alpha in EXPECTED_CASES:
        record = records[expected_id]
        actual = (
            str(record["split"]),
            float(record["M_inf"]),
            float(record["alpha_deg"]),
        )
        expected = (expected_split, expected_mach, expected_alpha)
        if actual[0] != expected[0] or not math.isclose(
            actual[1], expected[1], rel_tol=0.0, abs_tol=1.0e-12
        ) or not math.isclose(
            actual[2], expected[2], rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise RuntimeError(f"{expected_id}: metadata {actual} != frozen {expected}")
        point_path = root / record["pt_path"]
        point_records.append(
            {
                "case_id": expected_id,
                "split": expected_split,
                "M_inf": expected_mach,
                "alpha_deg": expected_alpha,
                "pt_path": str(point_path),
                "pt_size_bytes": point_path.stat().st_size,
                "pt_sha256": kernel.sha256_file(point_path),
            }
        )
    return {
        "root": str(root),
        "meta_path": str(meta_path),
        "meta_sha256": meta_hash,
        "grid_info_path": str(grid_path),
        "grid_info_sha256": grid_hash,
        "case_count": 30,
        "split_counts": {"val_lhs": 20, "test_ood": 10},
        "cases": point_records,
    }


def load_samples(
    processed_root: Path, device: torch.device, processed_record: dict[str, Any]
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    dataset = ParametricFlowDataset(
        processed_root,
        split=["val_lhs", "test_ood"],
        device=device,
        normalize_params=True,
        preload_to_device=True,
    )
    items = {str(dataset[index]["case_id"]): dataset[index] for index in range(len(dataset))}
    records = {item["case_id"]: item for item in processed_record["cases"]}
    samples: list[dict[str, Any]] = []
    for expected_id, expected_split, expected_mach, expected_alpha in EXPECTED_CASES:
        item = items[expected_id]
        record = records[expected_id]
        raw_mach = float(item["params_raw"][0].item())
        raw_alpha = float(item["params_raw"][1].item())
        if not math.isclose(raw_mach, expected_mach, rel_tol=0.0, abs_tol=5.0e-7):
            raise RuntimeError(f"{expected_id}: tensor Mach {raw_mach} != frozen")
        if not math.isclose(raw_alpha, expected_alpha, rel_tol=0.0, abs_tol=5.0e-6):
            raise RuntimeError(f"{expected_id}: tensor alpha {raw_alpha} != frozen")
        group, distance = domain_group(expected_mach, expected_alpha)
        samples.append(
            {
                **item,
                "case_id": expected_id,
                "split": expected_split,
                "M_inf": expected_mach,
                "alpha_deg": expected_alpha,
                "domain": group,
                "normalized_box_distance": distance,
                "pt_path": record["pt_path"],
                "pt_sha256": record["pt_sha256"],
            }
        )
    return samples, dataset.coords


def summarize_sampled(results: dict[str, Any]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for case_id in EXPECTED_CASE_IDS:
        summary = kernel.summarize_case(results[case_id])
        summary.update(
            {
                "sample_label": f"S{len(cases) + 1:02d}",
                "split": results[case_id]["split"],
                "domain": results[case_id]["domain"],
                "normalized_box_distance": results[case_id][
                    "normalized_box_distance"
                ],
            }
        )
        cases.append(summary)
    strategies = ("nn_only", "nn_refine", "fs_cfd")
    groups = ("inside", "near_box", "far_extrapolation")

    def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return {
            strategy: sum(row["best_strategy"] == strategy for row in rows)
            for strategy in strategies
        }

    grouped = {group: [row for row in cases if row["domain"] == group] for group in groups}
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "map_type": "sampled_strategy_map_no_interpolation",
        "primary_metric": "area_weighted_cell_four_variable_RMSE",
        "decision_margin": "second_best_primary_RMSE / best_primary_RMSE",
        "case_count": len(cases),
        "split_counts": {
            split: sum(row["split"] == split for row in cases)
            for split in ("val_lhs", "test_ood")
        },
        "domain_counts": {group: len(rows) for group, rows in grouped.items()},
        "strategy_counts": counts(cases),
        "strategy_counts_by_domain": {
            group: counts(rows) for group, rows in grouped.items()
        },
        "near_box_case_ids": [
            row["case_id"] for row in cases if row["domain"] == "near_box"
        ],
        "reviewer_highlighted_near_box_examples": NEAR_BOX_CASE_IDS,
        "interpretation_contract": {
            "describes_evaluated_points_only": True,
            "interpolation": False,
            "voronoi_or_inferred_boundary": False,
            "classifier_validation_claim": False,
            "required_wording": "qualitative guidance, not a validated classifier",
        },
        "cases": cases,
    }


def audit_inputs(args: argparse.Namespace) -> dict[str, Any]:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    processed_record = validate_original_processed_root(args.processed_root)
    xfile_hash = kernel.sha256_file(args.mesh_x)
    if xfile_hash != kernel.EXPECTED_XFILE_SHA256:
        raise RuntimeError(f"xfile SHA-256 {xfile_hash} != frozen")
    model, model_record = kernel.load_model(args.nn_checkpoint, device)
    samples, coords = load_samples(args.processed_root, device, processed_record)
    geom = kernel.load_solver_geom(str(args.mesh_x), device=args.device)
    first = samples[0]
    prediction_1, inference_seconds = kernel.infer(model, first, device)
    prediction_2, _ = kernel.infer(model, first, device)
    repeat_max_abs = float((prediction_1 - prediction_2).abs().max().item())
    if repeat_max_abs != 0.0:
        raise RuntimeError(f"deterministic inference max abs={repeat_max_abs}")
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
    frozen_cases = [
        {
            "sample_label": f"S{index:02d}",
            "case_id": sample["case_id"],
            "split": sample["split"],
            "M_inf": sample["M_inf"],
            "alpha_deg": sample["alpha_deg"],
            "domain": sample["domain"],
            "normalized_box_distance": sample["normalized_box_distance"],
        }
        for index, sample in enumerate(samples, start=1)
    ]
    record = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "original_processed": processed_record,
        "mesh_x": {"path": str(args.mesh_x), "sha256": xfile_hash},
        "checkpoint": model_record,
        "frozen_protocol": {
            "sample_source": ["val_lhs", "test_ood"],
            "case_count": 30,
            "cases": frozen_cases,
            "training_box": {"M_inf": [0.65, 0.80], "alpha_deg": [0.0, 5.0]},
            "normalized_box_distance": (
                "sqrt((max(0,0.65-M,M-0.80)/0.15)^2 + "
                "(max(0,-alpha,alpha-5)/5)^2)"
            ),
            "domain_groups": {
                "inside": "d == 0",
                "near_box": "0 < d <= 0.20",
                "far_extrapolation": "d > 0.20",
            },
            "routes": kernel.ROUTES,
            "strategy_labels": ["nn_only", "nn_refine", "fs_cfd"],
            "primary_metric": "area_weighted_cell_four_variable_RMSE",
            "decision_margin": "second_best_primary_RMSE / best_primary_RMSE",
            "positivity_or_nonfinite_is_fatal": True,
            "retry_or_retune": False,
            "visualization": "sampled scatter map; no interpolation or inferred boundary",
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
            "solver_runner_instrumented": {
                "path": str(SCRIPT_DIR / "solver_runner_instrumented.py"),
                "sha256": kernel.sha256_file(SCRIPT_DIR / "solver_runner_instrumented.py"),
            },
            "hybrid_runner_instrumented": {
                "path": str(SCRIPT_DIR / "hybrid_runner_instrumented.py"),
                "sha256": kernel.sha256_file(SCRIPT_DIR / "hybrid_runner_instrumented.py"),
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
            "cuda_available": torch.cuda.is_available(),
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "determinism": {
            "case_id": first["case_id"],
            "repeat_prediction_max_abs": repeat_max_abs,
            "inference_seconds": inference_seconds,
            "interface_diagnostics": interface,
        },
        "solver_smoke": {"nn_refine": nn_smoke, "fs_warmup": fs_smoke},
    }
    return {
        "record": record,
        "model": model,
        "samples": samples,
        "coords": coords,
        "geom": geom,
        "device": device,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--nn-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-smoke-steps", type=int, default=2)
    args = parser.parse_args()
    for field in ("processed_root", "mesh_x", "nn_checkpoint", "output_root"):
        setattr(args, field, getattr(args, field).expanduser().resolve())

    # The reused route writer should identify this recovery branch explicitly.
    kernel.SCHEMA_VERSION = SCHEMA_VERSION
    audit_bundle = audit_inputs(args)
    if args.audit_only:
        print(json.dumps(audit_bundle["record"], indent=2, ensure_ascii=False))
        return 0
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_root}")
    args.output_root.mkdir(parents=True)
    audit_path = args.output_root / AUDIT_NAME
    kernel.write_json_atomic(audit_path, audit_bundle["record"])
    protocol_path = args.output_root / PROTOCOL_NAME
    protocol: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "purpose": (
            "R1-10 sampled strategy map on the frozen original 20 val_lhs "
            "+ 10 test_ood reference cases"
        ),
        "started_unix": time.time(),
        "preflight_audit_path": str(audit_path),
        "preflight_audit_sha256": kernel.sha256_file(audit_path),
        "frozen_protocol": audit_bundle["record"]["frozen_protocol"],
        "runs": {},
    }
    kernel.write_json_atomic(protocol_path, protocol)

    model = audit_bundle["model"]
    samples = audit_bundle["samples"]
    coords = audit_bundle["coords"]
    geom = audit_bundle["geom"]
    device = audit_bundle["device"]
    cell_area = kernel.cell_areas_from_coordinates(coords)
    x_wall = coords[:, 0, 0].detach().cpu().numpy()
    y_wall = coords[:, 0, 1].detach().cpu().numpy()
    results: dict[str, Any] = {}

    try:
        for index, sample in enumerate(samples, start=1):
            case_id = sample["case_id"]
            protocol["runs"][case_id] = {
                "status": "running",
                "case_index": index,
                "sample_label": f"S{index:02d}",
                "split": sample["split"],
                "M_inf": sample["M_inf"],
                "alpha_deg": sample["alpha_deg"],
                "domain": sample["domain"],
                "normalized_box_distance": sample["normalized_box_distance"],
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
                for key in (
                    "rho_floor_activations",
                    "p_floor_activations",
                    "nonfinite_values",
                )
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
                "sample_label": f"S{index:02d}",
                "split": sample["split"],
                "M_inf": sample["M_inf"],
                "alpha_deg": sample["alpha_deg"],
                "domain": sample["domain"],
                "normalized_box_distance": sample["normalized_box_distance"],
                "reference_pt_path": sample["pt_path"],
                "reference_pt_sha256": sample["pt_sha256"],
                "nn_interface_diagnostics": interface,
                "nn_only": nn_only,
                "routes": {},
            }
            results[case_id] = case_result
            for route, initial, checkpoints in (
                ("nn_refine", nn_state, kernel.NN_K),
                ("fs_cfd", fs_state, kernel.FS_K),
            ):
                protocol["runs"][case_id]["active_route"] = route
                protocol["runs"][case_id]["routes"][route] = {
                    "status": "running",
                    "started_unix": time.time(),
                }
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
                    "finished_unix": time.time(),
                    "accepted_K": [point["K"] for point in route_result["points"]],
                    "route_result_path": route_result["route_result_path"],
                    "route_result_sha256": route_result["route_result_sha256"],
                }
                kernel.write_json_atomic(protocol_path, protocol)
            strategy = kernel.summarize_case(case_result)
            strategy.update(
                {
                    "sample_label": f"S{index:02d}",
                    "split": sample["split"],
                    "domain": sample["domain"],
                    "normalized_box_distance": sample["normalized_box_distance"],
                }
            )
            protocol["runs"][case_id].update(
                {
                    "status": "passed",
                    "active_route": None,
                    "finished_unix": time.time(),
                    "strategy": strategy,
                }
            )
            kernel.write_json_atomic(protocol_path, protocol)
            print(
                f"[{index:02d}/30] {case_id} passed; "
                f"domain={sample['domain']}; best={strategy['best_strategy']}",
                flush=True,
            )

        results_path = args.output_root / RESULTS_NAME
        kernel.write_json_atomic(
            results_path,
            {"schema_version": SCHEMA_VERSION, "status": "complete", "results": results},
        )
        summary_path = args.output_root / SUMMARY_NAME
        kernel.write_json_atomic(summary_path, summarize_sampled(results))
        artifacts: list[dict[str, Any]] = []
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
                "artifacts": artifacts,
            }
        )
        kernel.write_json_atomic(protocol_path, protocol)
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
        kernel.write_json_atomic(protocol_path, protocol)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
