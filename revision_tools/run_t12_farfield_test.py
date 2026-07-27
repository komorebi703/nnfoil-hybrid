#!/usr/bin/env python3
"""Run the T12 characteristic-far-field control on Wassing case (a).

The experiment reuses the passed R=30, 400x200 Wassing-(a) SU2 reference and
the passed in-house Dirichlet result from T11.  Geometry, initialization,
spatial discretization, RK4 integration, convergence gates, positivity audit,
and error definitions remain frozen; only the outer ghost-state construction
changes from fixed freestream (Dirichlet) to the characteristic operator in
``t12_farfield_boundary.py``.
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
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch


CASE = {
    "case_id": "wassing_a",
    "split": "val_wassing",
    "M_inf": 0.7,
    "alpha_deg": 4.0,
}

INTERNAL_PROTOCOL = {
    "warmup_iterations": 1000,
    "warmup_max_iterations": 20000,
    "warmup_gate": 1.0e-2,
    "warmup_cfl": 0.5,
    "warmup_scheme": "first-order",
    "main_iterations": 9000,
    "main_continuation_iterations": 1000,
    "main_max_iterations": 100000,
    "main_window": 1000,
    "main_residual_gate": 1.0e-3,
    "main_cl_relative_range_gate": 2.0e-3,
    "main_cl_relative_change_gate": 1.0e-3,
    "main_cl_absolute_range_gate": 2.0e-5,
    "main_cl_absolute_change_gate": 1.0e-5,
    "main_cfl": 0.3,
    "main_scheme": "MUSCL + van Albada",
    "early_stopping_tolerance": 1.0e-15,
    "positivity_floor": 1.0e-6,
}

ORIGINAL_MANUSCRIPT_FLOOR = 8.34e-3
T11_PROTOCOL_NAME = "T11_grid_sensitivity_protocol.json"
T12_PROTOCOL_NAME = "T12_farfield_protocol.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    header = path.read_text(encoding="ascii", errors="strict").splitlines()[0]
    dims = [int(token) for token in header.split()]
    if len(dims) != 2:
        raise ValueError(f"unexpected PLOT3D header: {header!r}")
    raw = np.loadtxt(path, skiprows=1)
    half = round(raw.shape[0] / 2)
    xx = raw[:half].T
    yy = raw[half:].T
    if xx.shape != tuple(dims) or yy.shape != xx.shape:
        raise ValueError(
            f"PLOT3D shape mismatch: header={dims}, x={xx.shape}, y={yy.shape}"
        )
    coords = np.stack([xx, yy], axis=-1)
    if not np.all(np.isfinite(coords)):
        raise ValueError("non-finite PLOT3D coordinates")
    return coords, xx, yy


def code_root(project_root: Path) -> Path:
    candidate = project_root / "data_generation"
    return candidate if (candidate / "solver_core.py").is_file() else project_root


def record_matches(record: dict[str, Any]) -> bool:
    path = Path(record["path"])
    return (
        path.is_file()
        and path.stat().st_size == int(record["size_bytes"])
        and sha256_file(path) == record["sha256"]
    )


def audit_inputs(args: argparse.Namespace) -> dict[str, Any]:
    t11_protocol_path = args.t11_root / T11_PROTOCOL_NAME
    if not t11_protocol_path.is_file():
        raise FileNotFoundError(t11_protocol_path)
    t11 = json.loads(t11_protocol_path.read_text(encoding="utf-8"))
    su2_task = t11["tasks"]["su2/coarse/wassing_a"]
    baseline_task = t11["tasks"]["internal/coarse/wassing_a"]
    mesh_record = baseline_task["mesh"]
    reference_record = su2_task["postprocess"]["reference"]
    baseline_record = baseline_task["output"]
    frozen_internal = t11["protocol"]["internal_solver"]
    shared_expected = {
        key: t11["inputs"][key]
        for key in (
            "solver_runner_instrumented",
            "hybrid_runner_instrumented",
            "relabel_helpers",
            "revision_metrics",
        )
    }
    shared_observed = {
        "solver_runner_instrumented": file_record(
            args.shared_tools / "solver_runner_instrumented.py"
        ),
        "hybrid_runner_instrumented": file_record(
            args.shared_tools / "hybrid_runner_instrumented.py"
        ),
        "relabel_helpers": file_record(
            args.shared_tools / "relabel_internal_solver_batch.py"
        ),
        "revision_metrics": file_record(
            args.shared_tools / "revision_metrics.py"
        ),
    }
    coords, _, _ = load_plot3d(args.mesh_x)
    far_radius = np.sqrt(np.sum(coords[:, -1, :] ** 2, axis=-1))
    baseline_node_rmse = float(
        baseline_task["field_metrics_vs_su2"]["uniform_node"]["rmse"]
    )
    checks = {
        "relevant_T11_SU2_task_passed": su2_task["status"] == "passed",
        "relevant_T11_internal_task_passed": baseline_task["status"] == "passed",
        "T11_internal_protocol_exact_match": frozen_internal == INTERNAL_PROTOCOL,
        "mesh_argument_matches_T11_path": args.mesh_x.resolve()
        == Path(mesh_record["path"]).resolve(),
        "mesh_hash_matches_T11": record_matches(mesh_record),
        "reference_hash_matches_T11": record_matches(reference_record),
        "baseline_output_hash_matches_T11": record_matches(baseline_record),
        "mesh_shape_400x200": list(coords.shape[:2]) == [400, 200],
        "mesh_farfield_is_R30": bool(
            np.max(np.abs(far_radius - 30.0)) <= 1.0e-10
        ),
        "shared_tools_match_T11": all(
            shared_observed[key]["sha256"] == shared_expected[key]["sha256"]
            and shared_observed[key]["size_bytes"]
            == shared_expected[key]["size_bytes"]
            for key in shared_expected
        ),
        "boundary_module_exists": (
            args.shared_tools / "t12_farfield_boundary.py"
        ).is_file(),
        "driver_is_current_file": Path(__file__).resolve().is_file(),
        "baseline_node_rmse_finite_positive": math.isfinite(baseline_node_rmse)
        and baseline_node_rmse > 0.0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "t11_protocol": file_record(t11_protocol_path),
        "t11_overall_status": t11.get("status"),
        "note_on_t11_status": (
            "T11 overall status is failed because the fine-grid OOD in-house "
            "task failed; the two coarse-grid Wassing-(a) inputs required by "
            "T12 are independently passed and hash-verified."
        ),
        "mesh": {
            **file_record(args.mesh_x),
            "shape": list(coords.shape[:2]),
            "farfield_radius": {
                "minimum": float(far_radius.min()),
                "maximum": float(far_radius.max()),
                "maximum_abs_error_from_30": float(
                    np.max(np.abs(far_radius - 30.0))
                ),
            },
        },
        "reference": file_record(Path(reference_record["path"])),
        "baseline_output": file_record(Path(baseline_record["path"])),
        "baseline_uniform_node_rmse_vs_su2": baseline_node_rmse,
        "original_manuscript_floor": ORIGINAL_MANUSCRIPT_FLOOR,
        "method_description_discrepancy": {
            "manuscript_claimed_farfield_radius": 20.0,
            "audited_mesh_farfield_radius": 30.0,
            "action": "revise all manuscript method statements to R=30",
        },
        "shared_tools_expected": shared_expected,
        "shared_tools_observed": shared_observed,
        "new_code": {
            "driver": file_record(Path(__file__)),
            "boundary": file_record(
                args.shared_tools / "t12_farfield_boundary.py"
            ),
        },
    }


def load_modules(args: argparse.Namespace) -> dict[str, Any]:
    solver_root = code_root(args.project_root)
    for path in (args.shared_tools, solver_root, args.project_root):
        string = str(path)
        if string not in sys.path:
            sys.path.insert(0, string)
    import solver_core
    import solver_runner_instrumented as runner
    from hybrid_runner_instrumented import solver_to_nn_grid
    from relabel_internal_solver_batch import (
        cumulative_history_summary,
        history_summary,
        main_acceptance,
        window_stats,
    )
    from revision_metrics import dual_grid_metrics, engineering_metrics
    from t12_farfield_boundary import (
        compute_residual_characteristic,
        self_test,
    )

    baseline_residual = solver_core.compute_residual
    runner.compute_residual = compute_residual_characteristic
    return {
        "baseline_residual": baseline_residual,
        "characteristic_residual": compute_residual_characteristic,
        "boundary_self_test": self_test,
        "compute_cell_geometry_torch": solver_core.compute_cell_geometry_torch,
        "make_freestream_init": runner.make_freestream_init,
        "run_solver": runner.run_solver,
        "save_solver_history": runner.save_solver_history,
        "solver_to_nn_grid": solver_to_nn_grid,
        "cumulative_history_summary": cumulative_history_summary,
        "history_summary": history_summary,
        "main_acceptance": main_acceptance,
        "window_stats": window_stats,
        "dual_grid_metrics": dual_grid_metrics,
        "engineering_metrics": engineering_metrics,
    }


def boundary_operator_audit(
    args: argparse.Namespace,
    modules: dict[str, Any],
) -> dict[str, Any]:
    ghost_test = modules["boundary_self_test"]()
    coords, xx_nodes, yy_nodes = load_plot3d(args.mesh_x)
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    geom = modules["compute_cell_geometry_torch"](xx, yy, device="cpu")
    W = modules["make_freestream_init"](
        geom, Ma=CASE["M_inf"], alpha_deg=CASE["alpha_deg"], gamma=1.4
    )
    comparisons: dict[str, Any] = {}
    for use_muscl in (False, True):
        baseline, _ = modules["baseline_residual"](
            W,
            geom,
            Ma=CASE["M_inf"],
            alpha_deg=CASE["alpha_deg"],
            gamma=1.4,
            use_muscl=use_muscl,
        )
        characteristic, diagnostics = modules["characteristic_residual"](
            W,
            geom,
            Ma=CASE["M_inf"],
            alpha_deg=CASE["alpha_deg"],
            gamma=1.4,
            use_muscl=use_muscl,
        )
        max_abs = float(torch.max(torch.abs(baseline - characteristic)).item())
        comparisons["MUSCL" if use_muscl else "first_order"] = {
            "max_abs_residual_difference_for_uniform_state": max_abs,
            "passed": max_abs <= 1.0e-10,
            "characteristic_diagnostics": diagnostics["farfield"],
        }
    passed = (
        ghost_test["status"] == "passed"
        and all(item["passed"] for item in comparisons.values())
    )
    return {
        "passed": passed,
        "ghost_operator_self_test": ghost_test,
        "actual_mesh_uniform_residual_equivalence": comparisons,
        "scientific_meaning": (
            "The two residual operators are identical for a uniform "
            "freestream state; any T12 difference therefore arises after "
            "the flow disturbance reaches the outer boundary."
        ),
    }


def cumulative_summary(
    modules: dict[str, Any],
    segments: list[dict[str, Any]],
) -> dict[str, Any]:
    return modules["cumulative_history_summary"](
        [
            item["history_summary"] if "history_summary" in item else item
            for item in segments
        ]
    )


def frozen_signature(audit: dict[str, Any]) -> str:
    return sha256_json(
        {
            "case": CASE,
            "protocol": INTERNAL_PROTOCOL,
            "input_hashes": {
                "mesh": audit["mesh"]["sha256"],
                "reference": audit["reference"]["sha256"],
                "baseline_output": audit["baseline_output"]["sha256"],
                "runner": audit["shared_tools_observed"][
                    "solver_runner_instrumented"
                ]["sha256"],
                "hybrid": audit["shared_tools_observed"][
                    "hybrid_runner_instrumented"
                ]["sha256"],
                "relabel": audit["shared_tools_observed"]["relabel_helpers"][
                    "sha256"
                ],
                "metrics": audit["shared_tools_observed"]["revision_metrics"][
                    "sha256"
                ],
                "boundary": audit["new_code"]["boundary"]["sha256"],
                "driver": audit["new_code"]["driver"]["sha256"],
            },
            "single_changed_axis": "outer far-field ghost-state treatment",
        }
    )


def initialise_manifest(
    args: argparse.Namespace,
    audit: dict[str, Any],
    operator_audit: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    signature = frozen_signature(audit)
    manifest_path = args.output_root / T12_PROTOCOL_NAME
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("frozen_signature_sha256") != signature:
            raise RuntimeError(
                "existing T12 output has a different frozen signature; "
                "refusing to overwrite or mix protocols"
            )
        return manifest_path, manifest
    args.output_root.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "started_unix": time.time(),
        "active": {"stage": "initialised", "detail": {}},
        "case": CASE,
        "protocol": {
            "scientific_control": (
                "R=30 400x200 geometry, Wassing-(a), SU2 reference, "
                "freestream initialization, HLLC, first-order warm-up, MUSCL "
                "plus van Albada main stage, explicit RK4, CFLs, convergence "
                "gates, positivity audit and metrics are frozen from T11; "
                "only the in-house outer ghost changes from Dirichlet "
                "freestream to the characteristic Riemann-invariant operator."
            ),
            "internal_solver": INTERNAL_PROTOCOL,
            "changed_axis": "outer far-field boundary condition",
            "baseline_boundary": "fixed freestream Dirichlet ghost",
            "variant_boundary": (
                "one-dimensional local-normal characteristic/Riemann-invariant "
                "ghost on the same R=30 mesh"
            ),
        },
        "inputs": audit,
        "operator_audit": operator_audit,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": args.device,
        },
        "frozen_signature_sha256": signature,
        "task": {"status": "running"},
    }
    atomic_json(manifest_path, manifest)
    return manifest_path, manifest


def set_active(
    manifest_path: Path,
    manifest: dict[str, Any],
    stage: str,
    **detail: Any,
) -> None:
    manifest["active"] = {"stage": stage, "detail": detail}
    atomic_json(manifest_path, manifest)


def run_experiment(
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
    modules: dict[str, Any],
) -> None:
    if manifest["task"].get("status") == "passed":
        print("[skip] T12 existing result is passed", flush=True)
        return
    coords, xx_nodes, yy_nodes = load_plot3d(args.mesh_x)
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    device = torch.device(args.device)
    geom = modules["compute_cell_geometry_torch"](xx, yy, device=device)
    reference_path = Path(manifest["inputs"]["reference"]["path"])
    baseline_path = Path(manifest["inputs"]["baseline_output"]["path"])
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    baseline = torch.load(baseline_path, map_location="cpu", weights_only=False)
    task_dir = args.output_root / "characteristic_R30" / "wassing_a"
    task_dir.mkdir(parents=True, exist_ok=True)
    task = manifest["task"]
    task.update(
        {
            "status": "running",
            "started_unix": task.get("started_unix", time.time()),
            "work_dir": str(task_dir.resolve()),
        }
    )

    warm_state_path = task_dir / "warmup_state.pt"
    if warm_state_path.is_file():
        payload = torch.load(
            warm_state_path, map_location=device, weights_only=False
        )
        warm_state = payload["W"].to(device)
        warm_segments = payload["segments"]
    else:
        warm_state = modules["make_freestream_init"](
            geom,
            Ma=CASE["M_inf"],
            alpha_deg=CASE["alpha_deg"],
            gamma=1.4,
        )
        warm_segments = []
    warm_summary = (
        cumulative_summary(modules, warm_segments) if warm_segments else None
    )
    while (
        warm_summary is None
        or (
            np.isfinite(float(warm_summary["final_R_norm"]))
            and float(warm_summary["final_R_norm"])
            >= INTERNAL_PROTOCOL["warmup_gate"]
            and int(warm_summary["total_nonfinite_values"] or 0) == 0
            and int(warm_summary["total_rho_floor_activations"] or 0) == 0
            and int(warm_summary["total_p_floor_activations"] or 0) == 0
            and int(warm_summary["iterations"])
            < INTERNAL_PROTOCOL["warmup_max_iterations"]
        )
    ):
        completed = int(warm_summary["iterations"]) if warm_summary else 0
        count = min(
            INTERNAL_PROTOCOL["warmup_iterations"],
            INTERNAL_PROTOCOL["warmup_max_iterations"] - completed,
        )
        if count <= 0:
            break
        segment_number = len(warm_segments) + 1
        set_active(
            manifest_path,
            manifest,
            "warmup",
            segment=segment_number,
            cumulative_iterations=completed,
        )
        warm_state, history = modules["run_solver"](
            warm_state,
            geom,
            Ma=CASE["M_inf"],
            alpha_deg=CASE["alpha_deg"],
            gamma=1.4,
            CFL=INTERNAL_PROTOCOL["warmup_cfl"],
            max_iter=count,
            tol=INTERNAL_PROTOCOL["early_stopping_tolerance"],
            use_muscl=False,
            log_every=100,
            check_physical=True,
            positivity_floor=INTERNAL_PROTOCOL["positivity_floor"],
            verbose=True,
        )
        prefix = task_dir / f"warmup_history_segment_{segment_number:05d}"
        modules["save_solver_history"](history, prefix)
        warm_segments.append(modules["history_summary"](history))
        warm_summary = cumulative_summary(modules, warm_segments)
        torch.save(
            {
                "W": warm_state.detach().cpu(),
                "segments": warm_segments,
                "history_summary": warm_summary,
            },
            warm_state_path,
        )
        task["warmup"] = {
            "segments": warm_segments,
            "cumulative": warm_summary,
        }
        set_active(
            manifest_path,
            manifest,
            "warmup",
            segment=segment_number,
            cumulative_iterations=warm_summary["iterations"],
            final_R_norm=warm_summary["final_R_norm"],
        )
    assert warm_summary is not None
    warm_passed = (
        np.isfinite(float(warm_summary["final_R_norm"]))
        and float(warm_summary["final_R_norm"])
        < INTERNAL_PROTOCOL["warmup_gate"]
        and int(warm_summary["total_nonfinite_values"] or 0) == 0
        and int(warm_summary["total_rho_floor_activations"] or 0) == 0
        and int(warm_summary["total_p_floor_activations"] or 0) == 0
    )
    task["warmup"] = {
        "segments": warm_segments,
        "cumulative": warm_summary,
        "passed": warm_passed,
    }
    if not warm_passed:
        raise RuntimeError("T12 failed the frozen warm-up acceptance gate")

    main_state_path = task_dir / "main_state.pt"
    if main_state_path.is_file():
        payload = torch.load(
            main_state_path, map_location=device, weights_only=False
        )
        final_state = payload["W"].to(device)
        main_segments = payload["segments"]
    else:
        final_state = warm_state
        main_segments = []
    main_summary = (
        cumulative_summary(modules, main_segments) if main_segments else None
    )
    main_gate = (
        modules["main_acceptance"](
            main_summary,
            main_segments[-1]["latest_window"],
            INTERNAL_PROTOCOL["main_residual_gate"],
            INTERNAL_PROTOCOL["main_cl_relative_range_gate"],
            INTERNAL_PROTOCOL["main_cl_relative_change_gate"],
            INTERNAL_PROTOCOL["main_cl_absolute_range_gate"],
            INTERNAL_PROTOCOL["main_cl_absolute_change_gate"],
        )
        if main_segments
        else None
    )
    while (
        main_gate is None
        or (
            not main_gate["passed"]
            and int(main_summary["iterations"])
            < INTERNAL_PROTOCOL["main_max_iterations"]
            and int(main_summary["total_nonfinite_values"] or 0) == 0
        )
    ):
        completed = int(main_summary["iterations"]) if main_summary else 0
        count = (
            INTERNAL_PROTOCOL["main_iterations"]
            if completed == 0
            else min(
                INTERNAL_PROTOCOL["main_continuation_iterations"],
                INTERNAL_PROTOCOL["main_max_iterations"] - completed,
            )
        )
        if count <= 0:
            break
        segment_number = len(main_segments) + 1
        set_active(
            manifest_path,
            manifest,
            "main",
            segment=segment_number,
            cumulative_iterations=completed,
        )
        final_state, history = modules["run_solver"](
            final_state,
            geom,
            Ma=CASE["M_inf"],
            alpha_deg=CASE["alpha_deg"],
            gamma=1.4,
            CFL=INTERNAL_PROTOCOL["main_cfl"],
            max_iter=count,
            tol=INTERNAL_PROTOCOL["early_stopping_tolerance"],
            use_muscl=True,
            log_every=max(100, count // 10),
            check_physical=True,
            positivity_floor=INTERNAL_PROTOCOL["positivity_floor"],
            verbose=True,
        )
        prefix = task_dir / f"main_history_segment_{segment_number:05d}"
        modules["save_solver_history"](history, prefix)
        summary = modules["history_summary"](history)
        item = {
            "segment": segment_number,
            "segment_iterations": summary["iterations"],
            "cumulative_end_iteration": completed + summary["iterations"],
            "history_summary": summary,
            "latest_window": modules["window_stats"](
                history, INTERNAL_PROTOCOL["main_window"]
            ),
        }
        main_segments.append(item)
        main_summary = cumulative_summary(modules, main_segments)
        main_gate = modules["main_acceptance"](
            main_summary,
            item["latest_window"],
            INTERNAL_PROTOCOL["main_residual_gate"],
            INTERNAL_PROTOCOL["main_cl_relative_range_gate"],
            INTERNAL_PROTOCOL["main_cl_relative_change_gate"],
            INTERNAL_PROTOCOL["main_cl_absolute_range_gate"],
            INTERNAL_PROTOCOL["main_cl_absolute_change_gate"],
        )
        torch.save(
            {
                "W": final_state.detach().cpu(),
                "segments": main_segments,
                "history_summary": main_summary,
                "acceptance": main_gate,
            },
            main_state_path,
        )
        task["main"] = {
            "segments": main_segments,
            "cumulative": main_summary,
            "acceptance": main_gate,
        }
        set_active(
            manifest_path,
            manifest,
            "main",
            segment=segment_number,
            cumulative_iterations=main_summary["iterations"],
            final_R_norm=main_summary["final_R_norm"],
            acceptance_passed=main_gate["passed"],
        )
    assert main_summary is not None and main_gate is not None
    task["main"] = {
        "segments": main_segments,
        "cumulative": main_summary,
        "acceptance": main_gate,
    }
    if not main_gate["passed"]:
        raise RuntimeError("T12 failed the frozen main-stage acceptance gate")

    set_active(manifest_path, manifest, "evaluation")
    primitives = modules["solver_to_nn_grid"](
        final_state, CASE["M_inf"]
    ).detach().cpu()
    rho, u, v, pressure = (
        primitives[..., 0],
        primitives[..., 1],
        primitives[..., 2],
        primitives[..., 3],
    )
    mach = torch.sqrt(u * u + v * v) / torch.sqrt(1.4 * pressure / rho)
    cp = (pressure - 1.0) / (0.5 * 1.4 * CASE["M_inf"] ** 2)
    cell_area = geom["area"].detach().cpu()
    field_vs_su2 = modules["dual_grid_metrics"](
        primitives, reference["primitives"].detach().cpu(), cell_area
    )
    engineering_vs_su2 = modules["engineering_metrics"](
        cp[:, 0],
        reference["cp"][:, 0],
        coords[:, 0, 0],
        coords[:, 0, 1],
        CASE["alpha_deg"],
    )
    field_vs_dirichlet = modules["dual_grid_metrics"](
        primitives, baseline["primitives"].detach().cpu(), cell_area
    )
    engineering_vs_dirichlet = modules["engineering_metrics"](
        cp[:, 0],
        baseline["cp"][:, 0],
        coords[:, 0, 0],
        coords[:, 0, 1],
        CASE["alpha_deg"],
    )
    baseline_rmse = float(
        manifest["inputs"]["baseline_uniform_node_rmse_vs_su2"]
    )
    variant_rmse = float(field_vs_su2["uniform_node"]["rmse"])
    signed_reduction = (baseline_rmse - variant_rmse) / baseline_rmse
    comparison = {
        "metric": (
            "uniform-node RMSE over four NN-nondimensional primitive channels"
        ),
        "reaudited_T11_Dirichlet_R30_baseline": baseline_rmse,
        "T12_characteristic_R30": variant_rmse,
        "signed_fraction_of_reaudited_baseline_removed": signed_reduction,
        "fraction_of_reaudited_baseline_remaining": variant_rmse / baseline_rmse,
        "original_manuscript_floor": ORIGINAL_MANUSCRIPT_FLOOR,
        "fraction_of_original_manuscript_floor_remaining": (
            variant_rmse / ORIGINAL_MANUSCRIPT_FLOOR
        ),
        "warning": (
            "The original 0.00834 value and the re-audited T11 value were "
            "produced under different run/convergence evidence.  The causal "
            "far-field share is the same-grid T11-to-T12 comparison; the "
            "0.00834 ratio is supplied only to answer the reviewer's wording."
        ),
    }
    output_path = task_dir / "wassing_a_R30_characteristic_internal.pt"
    torch.save(
        {
            "primitives": primitives,
            "mach": mach,
            "cp": cp,
            "W_cells_solver_nondim": final_state.detach().cpu(),
            "coords": torch.from_numpy(coords).float(),
            **CASE,
            "source": (
                "in_house_solver_fs_init_characteristic_farfield_R30_"
                f"{warm_summary['iterations']}FO_{main_summary['iterations']}SO"
            ),
            "warmup_history_summary": warm_summary,
            "main_history_summary": main_summary,
            "main_convergence_acceptance": main_gate,
            "metrics_vs_su2": {
                "field": field_vs_su2,
                "engineering": engineering_vs_su2,
            },
            "metrics_vs_dirichlet_baseline": {
                "field": field_vs_dirichlet,
                "engineering": engineering_vs_dirichlet,
            },
            "farfield_contribution": comparison,
        },
        output_path,
    )
    artifacts = [
        file_record(path)
        for path in sorted(task_dir.glob("*"))
        if path.is_file()
    ]
    task.update(
        {
            "status": "passed",
            "finished_unix": time.time(),
            "output": file_record(output_path),
            "field_metrics_vs_su2": field_vs_su2,
            "engineering_metrics_vs_su2": engineering_vs_su2,
            "field_metrics_vs_dirichlet_baseline": field_vs_dirichlet,
            "engineering_metrics_vs_dirichlet_baseline": (
                engineering_vs_dirichlet
            ),
            "farfield_contribution": comparison,
            "artifacts": artifacts,
        }
    )
    manifest["status"] = "complete"
    manifest["finished_unix"] = time.time()
    manifest["active"] = {"stage": "complete", "detail": {}}
    atomic_json(manifest_path, manifest)
    print(
        f"[passed] T12 characteristic R30: node RMSE={variant_rmse:.8e}, "
        f"signed reduction vs T11 Dirichlet={signed_reduction:.3%}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    revision = Path(
        "/root/autodl-tmp/NNFoil_new_v3/CAFD2600733_revision"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("/root/autodl-tmp/NNFoil_new_v3"),
    )
    parser.add_argument(
        "--shared-tools", type=Path, default=revision / "03_shared_tools"
    )
    parser.add_argument(
        "--mesh-x",
        type=Path,
        default=Path(
            "/root/autodl-tmp/NNFoil_new/mesh_generation/mesh/"
            "NACA0012_400_200.x"
        ),
    )
    parser.add_argument(
        "--t11-root",
        type=Path,
        default=(
            revision
            / "02_review_items"
            / "R1_02_grid_sensitivity"
            / "T11_dual_solver_grid_sensitivity_v2"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            revision
            / "02_review_items"
            / "R1_06_farfield"
            / "T12_characteristic_R30"
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = audit_inputs(args)
    modules = load_modules(args)
    operator_audit = boundary_operator_audit(args, modules)
    startup = {
        "input_audit": audit,
        "operator_audit": operator_audit,
        "passed": audit["passed"] and operator_audit["passed"],
    }
    if args.audit_only:
        print(json.dumps(startup, indent=2, sort_keys=True), flush=True)
        return
    if not startup["passed"]:
        raise RuntimeError("T12 startup audit failed")
    manifest_path, manifest = initialise_manifest(args, audit, operator_audit)
    try:
        run_experiment(args, manifest_path, manifest, modules)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failed_unix"] = time.time()
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        manifest["traceback"] = traceback.format_exc()
        manifest["task"]["status"] = "failed"
        manifest["task"]["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
