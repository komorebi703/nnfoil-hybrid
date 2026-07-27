#!/usr/bin/env python3
"""Run the paired coarse/fine two-solver grid-sensitivity experiment.

The R1-2 protocol deliberately changes only grid resolution:

* cases: Wassing (a), M=0.70, alpha=4 deg; ood_highM_2,
  M=0.8288, alpha=3.735 deg;
* grids: paired R=30 PLOT3D/SU2 files at 400x200 and 800x400;
* SU2: identical original Roe/MUSCL/Venkatakrishnan configuration and
  rms[Rho] <= -3.5 stopping rule, with a common 4000-step upper bound;
* in-house solver: identical T06 FS-init two-stage scheme and convergence gates.

The driver is resumable at complete task boundaries, writes an atomic protocol
manifest after every material transition, and refuses to reuse an output tree
whose frozen input signature differs from the current invocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


CASES = {
    "wassing_a": {
        "split": "val_wassing",
        "M_inf": 0.7,
        "alpha_deg": 4.0,
        "role": "in_distribution",
    },
    "ood_highM_2": {
        "split": "test_ood",
        "M_inf": 0.8288,
        "alpha_deg": 3.735,
        "role": "high_Mach_OOD",
    },
}

GRID_EXPECTATIONS = {
    "coarse": {
        "circumferential_nodes": 400,
        "radial_nodes": 200,
        "nodes": 80000,
        "su2_elements": 79600,
        "boundary_elements": 400,
    },
    "fine": {
        "circumferential_nodes": 800,
        "radial_nodes": 400,
        "nodes": 320000,
        "su2_elements": 319200,
        "boundary_elements": 800,
    },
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

SU2_ACCEPTANCE = {
    "max_iterations": 4000,
    "history_window": 100,
    "final_rms_density_max": -3.5,
    "cl_relative_range_gate": 2.0e-3,
    "cl_relative_change_gate": 1.0e-3,
    "cl_absolute_range_gate": 1.0e-3,
    "cl_absolute_change_gate": 5.0e-4,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def code_root(project_root: Path) -> Path:
    candidate = project_root / "data_generation"
    return candidate if (candidate / "solver_core.py").is_file() else project_root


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
        raise ValueError(f"unexpected PLOT3D header in {path}: {header!r}")
    circumferential, radial = dims
    raw = np.loadtxt(path, skiprows=1)
    half = round(raw.shape[0] / 2)
    xx = raw[:half].T
    yy = raw[half:].T
    if xx.shape != (circumferential, radial) or yy.shape != xx.shape:
        raise ValueError(
            f"PLOT3D shape mismatch for {path}: header={dims}, "
            f"x={xx.shape}, y={yy.shape}"
        )
    coords = np.stack([xx, yy], axis=-1)
    if not np.all(np.isfinite(coords)):
        raise ValueError(f"non-finite PLOT3D coordinates in {path}")
    return coords, xx, yy


def parse_su2_topology(path: Path) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "points": None,
        "elements": None,
        "markers": {},
    }
    current_marker: str | None = None
    with path.open("r", encoding="ascii", errors="strict") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if line.startswith("NPOIN="):
                counts["points"] = int(line.split("=", 1)[1])
            elif line.startswith("NELEM="):
                counts["elements"] = int(line.split("=", 1)[1])
            elif line.startswith("MARKER_TAG="):
                current_marker = line.split("=", 1)[1].strip()
            elif line.startswith("MARKER_ELEMS="):
                if current_marker is None:
                    raise ValueError("MARKER_ELEMS appears before MARKER_TAG")
                counts["markers"][current_marker] = int(line.split("=", 1)[1])
                current_marker = None
    return counts


def audit_grid(
    label: str,
    plot3d: Path,
    su2: Path,
) -> dict[str, Any]:
    expected = GRID_EXPECTATIONS[label]
    coords, _, _ = load_plot3d(plot3d)
    topology = parse_su2_topology(su2)
    far_radius = np.sqrt(np.sum(coords[:, -1, :] ** 2, axis=-1))
    checks = {
        "plot3d_shape": list(coords.shape[:2])
        == [
            expected["circumferential_nodes"],
            expected["radial_nodes"],
        ],
        "plot3d_node_count": int(np.prod(coords.shape[:2]))
        == expected["nodes"],
        "farfield_radius_R30": bool(
            np.max(np.abs(far_radius - 30.0)) <= 1.0e-10
        ),
        "su2_point_count": topology["points"] == expected["nodes"],
        "su2_element_count": topology["elements"]
        == expected["su2_elements"],
        "airfoil_boundary_count": topology["markers"].get("airfoil")
        == expected["boundary_elements"],
        "farfield_boundary_count": topology["markers"].get("farfield")
        == expected["boundary_elements"],
    }
    return {
        "label": label,
        "plot3d": file_record(plot3d),
        "su2": file_record(su2),
        "shape": list(coords.shape[:2]),
        "farfield_radius": {
            "minimum": float(far_radius.min()),
            "maximum": float(far_radius.max()),
            "maximum_abs_error_from_30": float(
                np.max(np.abs(far_radius - 30.0))
            ),
        },
        "su2_topology": topology,
        "checks": checks,
        "passed": all(checks.values()),
    }


def validate_source_cases(project_root: Path) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for case_id, spec in CASES.items():
        path = (
            project_root
            / "data"
            / "processed"
            / spec["split"]
            / f"{case_id}.pt"
        )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        observed = {
            "M_inf": float(payload["M_inf"]),
            "alpha_deg": float(payload["alpha_deg"]),
            "shape": list(payload["primitives"].shape),
        }
        checks = {
            "M_inf": math.isclose(
                observed["M_inf"], spec["M_inf"], rel_tol=0.0, abs_tol=1e-12
            ),
            "alpha_deg": math.isclose(
                observed["alpha_deg"],
                spec["alpha_deg"],
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            "coarse_shape": observed["shape"] == [400, 200, 4],
        }
        records[case_id] = {
            "source": file_record(path),
            "observed": observed,
            "expected": spec,
            "checks": checks,
            "passed": all(checks.values()),
        }
    return records


def build_frozen_inputs(args: argparse.Namespace) -> dict[str, Any]:
    grids = {
        "coarse": audit_grid("coarse", args.coarse_x, args.coarse_su2),
        "fine": audit_grid("fine", args.fine_x, args.fine_su2),
    }
    sources = validate_source_cases(args.project_root)
    inputs = {
        "driver": file_record(Path(__file__)),
        "su2_template": file_record(args.su2_template),
        "su2_executable": file_record(args.su2_exe),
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
        "postprocess_su2": file_record(
            code_root(args.project_root) / "postprocess_su2.py"
        ),
        "grids": grids,
        "source_cases": sources,
    }
    checks = {
        "all_grids_passed": all(item["passed"] for item in grids.values()),
        "all_source_cases_passed": all(
            item["passed"] for item in sources.values()
        ),
        "shared_modules_distinct_from_legacy": (
            inputs["solver_runner_instrumented"]["sha256"]
            != sha256_file(code_root(args.project_root) / "solver_runner.py")
        ),
    }
    inputs["checks"] = checks
    inputs["passed"] = all(checks.values())
    return inputs


def frozen_signature(inputs: dict[str, Any]) -> str:
    signature_payload = {
        "cases": CASES,
        "internal_protocol": INTERNAL_PROTOCOL,
        "su2_acceptance": SU2_ACCEPTANCE,
        "input_hashes": {
            "driver": inputs["driver"]["sha256"],
            "su2_template": inputs["su2_template"]["sha256"],
            "su2_executable": inputs["su2_executable"]["sha256"],
            "solver_runner_instrumented": inputs[
                "solver_runner_instrumented"
            ]["sha256"],
            "hybrid_runner_instrumented": inputs[
                "hybrid_runner_instrumented"
            ]["sha256"],
            "relabel_helpers": inputs["relabel_helpers"]["sha256"],
            "revision_metrics": inputs["revision_metrics"]["sha256"],
            "postprocess_su2": inputs["postprocess_su2"]["sha256"],
            "coarse_x": inputs["grids"]["coarse"]["plot3d"]["sha256"],
            "coarse_su2": inputs["grids"]["coarse"]["su2"]["sha256"],
            "fine_x": inputs["grids"]["fine"]["plot3d"]["sha256"],
            "fine_su2": inputs["grids"]["fine"]["su2"]["sha256"],
            "source_cases": {
                key: value["source"]["sha256"]
                for key, value in inputs["source_cases"].items()
            },
        },
    }
    return sha256_json(signature_payload)


def init_manifest(
    args: argparse.Namespace,
    inputs: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    manifest_path = args.output_root / "T11_grid_sensitivity_protocol.json"
    signature = frozen_signature(inputs)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("frozen_signature_sha256") != signature:
            raise RuntimeError(
                "existing T11 output uses a different frozen input signature"
            )
        if manifest.get("status") in {"complete", "failed"}:
            raise RuntimeError(
                f"existing protocol is terminal: {manifest.get('status')}"
            )
        manifest["resumed_unix"] = time.time()
        return manifest_path, manifest
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(
            f"refusing non-empty output without protocol: {args.output_root}"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running",
        "started_unix": time.time(),
        "frozen_signature_sha256": signature,
        "project_root": str(args.project_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": args.device,
        },
        "cases": CASES,
        "protocol": {
            "scientific_control": (
                "geometry, R=30, physics, numerical schemes, initialization, "
                "convergence gates and error definitions are frozen; only "
                "400x200 versus 800x400 resolution changes"
            ),
            "su2": SU2_ACCEPTANCE,
            "internal_solver": INTERNAL_PROTOCOL,
            "execution_order": (
                "all SU2 references, then all in-house FS-init runs; strictly "
                "sequential within one driver"
            ),
        },
        "inputs": inputs,
        "tasks": {},
    }
    atomic_json(manifest_path, manifest)
    return manifest_path, manifest


def set_active(
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    stage: str,
    task_key: str,
    detail: dict[str, Any] | None = None,
) -> None:
    active = {
        "stage": stage,
        "task_key": task_key,
        "updated_unix": time.time(),
    }
    if detail:
        active.update(detail)
    manifest["active"] = active
    atomic_json(manifest_path, manifest)


def history_column(
    rows: list[dict[str, str]],
    *names: str,
) -> list[float]:
    for name in names:
        if rows and name in rows[0]:
            return [float(row[name]) for row in rows]
    raise KeyError(f"none of history columns found: {names}")


def parse_su2_history(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [
            {str(key).strip().strip('"'): str(value).strip() for key, value in row.items()}
            for row in reader
        ]
    if not rows:
        raise ValueError(f"empty SU2 history: {path}")
    rms = np.asarray(
        history_column(rows, "rms[Rho]", "RMS_DENSITY"), dtype=np.float64
    )
    cl = np.asarray(history_column(rows, "CL", "LIFT"), dtype=np.float64)
    cd = np.asarray(history_column(rows, "CD", "DRAG"), dtype=np.float64)
    if not np.all(np.isfinite(rms)) or not np.all(np.isfinite(cl)):
        raise ValueError("SU2 history contains non-finite residual or CL")
    count = min(SU2_ACCEPTANCE["history_window"], len(rows))
    window_cl = cl[-count:]
    cl_mean = float(np.mean(window_cl))
    cl_range = float(np.ptp(window_cl))
    cl_change = float(window_cl[-1] - window_cl[0])
    relative_scale = max(abs(cl_mean), 1.0e-12)
    residual_gate_reached = bool(
        float(rms[-1]) <= SU2_ACCEPTANCE["final_rms_density_max"]
    )
    maximum_iterations_reached = bool(
        len(rows) >= SU2_ACCEPTANCE["max_iterations"]
    )
    cl_range_stable = bool(
        cl_range / relative_scale
        < SU2_ACCEPTANCE["cl_relative_range_gate"]
        or cl_range < SU2_ACCEPTANCE["cl_absolute_range_gate"]
    )
    cl_change_stable = bool(
        abs(cl_change) / relative_scale
        < SU2_ACCEPTANCE["cl_relative_change_gate"]
        or abs(cl_change) < SU2_ACCEPTANCE["cl_absolute_change_gate"]
    )
    checks = {
        "residual_gate_reached": residual_gate_reached,
        "maximum_iterations_reached": maximum_iterations_reached,
        "CL_range_below_relative_or_absolute_gate": cl_range_stable,
        "CL_change_below_relative_or_absolute_gate": cl_change_stable,
        "original_termination_rule_satisfied": bool(
            residual_gate_reached
            or (
                maximum_iterations_reached
                and cl_range_stable
                and cl_change_stable
            )
        ),
    }
    required_checks = ("original_termination_rule_satisfied",)
    return {
        "rows": len(rows),
        "initial_rms_density": float(rms[0]),
        "final_rms_density": float(rms[-1]),
        "residual_drop_orders": float(rms[0] - rms[-1]),
        "final_CL": float(cl[-1]),
        "final_CD": float(cd[-1]),
        "latest_window": {
            "points": count,
            "CL_mean": cl_mean,
            "CL_range": cl_range,
            "CL_change": cl_change,
            "CL_relative_range": cl_range / relative_scale,
            "CL_relative_change": abs(cl_change) / relative_scale,
        },
        "checks": checks,
        "required_checks": list(required_checks),
        "passed": all(checks[key] for key in required_checks),
        "note": (
            "Residual-gated exits reproduce the original training-reference "
            "termination rule. CL stability is diagnostic for those exits "
            "and becomes mandatory only if the common iteration cap is hit."
        ),
    }


def render_su2_config(
    template: str,
    *,
    case_id: str,
    grid_label: str,
    spec: dict[str, Any],
    mesh_name: str,
) -> tuple[str, str]:
    run_id = f"{case_id}_{grid_label}"
    return run_id, template.format(
        MACH_NUMBER=f"{spec['M_inf']:.8f}",
        AOA=f"{spec['alpha_deg']:.8f}",
        MESH_FILE=mesh_name,
        RUN_ID=run_id,
    )


def process_su2_vtu(
    args: argparse.Namespace,
    *,
    grid_label: str,
    x_path: Path,
    vtu_path: Path,
    output_path: Path,
    spec: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    sys.path.append(str(code_root(args.project_root)))
    from postprocess_su2 import (
        build_kdtree_mapping,
        load_x_mesh,
        process_case,
        read_vtu,
    )

    x_coords = load_x_mesh(x_path)
    vtu_data = read_vtu(vtu_path)
    idx_map, max_dist = build_kdtree_mapping(
        x_coords, vtu_data["coords"], tol=1.0e-9
    )
    result = process_case(vtu_path, idx_map)
    payload = {
        "primitives": torch.from_numpy(result["primitives_nondim"]),
        "mach": torch.from_numpy(result["mach"]),
        "cp": torch.from_numpy(result["cp"]),
        "coords": torch.from_numpy(x_coords).float(),
        "M_inf": spec["M_inf"],
        "alpha_deg": spec["alpha_deg"],
        "case_id": case_id,
        "split": spec["split"],
        "grid_label": grid_label,
        "source": (
            "SU2_8_5_paired_grid_original_rmsRho_minus3p5_"
            "max4000_steps"
        ),
        "kdtree_max_distance": float(max_dist),
    }
    torch.save(payload, output_path)
    return {
        "reference": file_record(output_path),
        "shape": list(payload["primitives"].shape),
        "kdtree_max_distance": float(max_dist),
        "finite": bool(torch.isfinite(payload["primitives"]).all().item()),
    }


def run_su2_task(
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    case_id: str,
    spec: dict[str, Any],
    grid_label: str,
    x_path: Path,
    mesh_path: Path,
) -> None:
    task_key = f"su2/{grid_label}/{case_id}"
    existing = manifest["tasks"].get(task_key, {})
    if existing.get("status") == "passed":
        print(f"[skip] {task_key}: existing passed result", flush=True)
        return
    task_dir = args.output_root / "su2" / grid_label / case_id
    if task_dir.exists() and any(task_dir.iterdir()):
        raise RuntimeError(
            "refusing to overwrite a partial SU2 task directory; preserve it "
            f"for failure audit: {task_dir}"
        )
    task_dir.mkdir(parents=True)
    mesh_link = task_dir / mesh_path.name
    mesh_link.symlink_to(mesh_path.resolve())
    template = args.su2_template.read_text(encoding="utf-8")
    run_id, cfg_text = render_su2_config(
        template,
        case_id=case_id,
        grid_label=grid_label,
        spec=spec,
        mesh_name=mesh_link.name,
    )
    cfg_path = task_dir / f"{run_id}.cfg"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    log_path = task_dir / "su2_stdout_stderr.log"
    record = {
        "status": "running",
        "solver": "SU2",
        "case_id": case_id,
        "grid_label": grid_label,
        "started_unix": time.time(),
        "config": file_record(cfg_path),
        "mesh": file_record(mesh_path),
        "work_dir": str(task_dir.resolve()),
    }
    manifest["tasks"][task_key] = record
    set_active(
        manifest_path,
        manifest,
        stage="su2",
        task_key=task_key,
        detail={"run_id": run_id},
    )
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    start = time.perf_counter()
    with log_path.open("wb") as log_stream:
        completed = subprocess.run(
            [str(args.su2_exe), cfg_path.name],
            cwd=task_dir,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=args.su2_timeout,
            check=False,
        )
    record["returncode"] = completed.returncode
    record["wall_time_seconds"] = time.perf_counter() - start
    record["log"] = file_record(log_path)
    history_path = task_dir / f"history_{run_id}.csv"
    vtu_path = task_dir / f"flow_{run_id}.vtu"
    surface_path = task_dir / f"surface_{run_id}.csv"
    required = {
        "history": history_path.is_file(),
        "vtu": vtu_path.is_file(),
        "surface": surface_path.is_file(),
        "returncode_zero": completed.returncode == 0,
    }
    record["required_outputs"] = required
    if not all(required.values()):
        record["status"] = "failed"
        record["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise RuntimeError(f"{task_key} missing required SU2 outputs: {required}")
    history = parse_su2_history(history_path)
    record["history"] = history
    record["history_file"] = file_record(history_path)
    record["vtu"] = file_record(vtu_path)
    record["surface"] = file_record(surface_path)
    if not history["passed"]:
        record["status"] = "failed"
        record["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise RuntimeError(f"{task_key} failed SU2 convergence gates")
    reference_path = task_dir / f"{run_id}_reference.pt"
    postprocess = process_su2_vtu(
        args,
        grid_label=grid_label,
        x_path=x_path,
        vtu_path=vtu_path,
        output_path=reference_path,
        spec=spec,
        case_id=case_id,
    )
    if not postprocess["finite"] or postprocess["shape"] != [
        GRID_EXPECTATIONS[grid_label]["circumferential_nodes"],
        GRID_EXPECTATIONS[grid_label]["radial_nodes"],
        4,
    ]:
        record["status"] = "failed"
        record["postprocess"] = postprocess
        record["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise RuntimeError(f"{task_key} failed postprocessing audit")
    record["postprocess"] = postprocess
    record["status"] = "passed"
    record["finished_unix"] = time.time()
    atomic_json(manifest_path, manifest)
    print(
        f"[passed] {task_key}: rms[Rho]={history['final_rms_density']:.6e}, "
        f"CL={history['final_CL']:.8f}",
        flush=True,
    )


def load_solver_modules(args: argparse.Namespace) -> dict[str, Any]:
    solver_code_root = code_root(args.project_root)
    sys.path.insert(0, str(args.shared_tools))
    sys.path.append(str(solver_code_root))
    sys.path.append(str(args.project_root))
    from hybrid_runner_instrumented import solver_to_nn_grid
    from relabel_internal_solver_batch import (
        cumulative_history_summary,
        history_summary,
        main_acceptance,
        window_stats,
    )
    from revision_metrics import dual_grid_metrics, engineering_metrics
    from solver_core import compute_cell_geometry_torch
    from solver_runner_instrumented import (
        make_freestream_init,
        run_solver,
        save_solver_history,
    )

    return {
        "solver_to_nn_grid": solver_to_nn_grid,
        "cumulative_history_summary": cumulative_history_summary,
        "history_summary": history_summary,
        "main_acceptance": main_acceptance,
        "window_stats": window_stats,
        "dual_grid_metrics": dual_grid_metrics,
        "engineering_metrics": engineering_metrics,
        "compute_cell_geometry_torch": compute_cell_geometry_torch,
        "make_freestream_init": make_freestream_init,
        "run_solver": run_solver,
        "save_solver_history": save_solver_history,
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


def run_internal_task(
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
    modules: dict[str, Any],
    *,
    case_id: str,
    spec: dict[str, Any],
    grid_label: str,
    x_path: Path,
) -> None:
    task_key = f"internal/{grid_label}/{case_id}"
    existing = manifest["tasks"].get(task_key, {})
    if existing.get("status") == "passed":
        print(f"[skip] {task_key}: existing passed result", flush=True)
        return
    reference_key = f"su2/{grid_label}/{case_id}"
    reference_record = manifest["tasks"].get(reference_key, {})
    if reference_record.get("status") != "passed":
        raise RuntimeError(f"reference task is not passed: {reference_key}")
    task_dir = args.output_root / "internal" / grid_label / case_id
    task_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{case_id}_{grid_label}"
    reference_path = (
        args.output_root
        / "su2"
        / grid_label
        / case_id
        / f"{run_id}_reference.pt"
    )
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    coords, xx_nodes, yy_nodes = load_plot3d(x_path)
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    device = torch.device(args.device)
    geom = modules["compute_cell_geometry_torch"](xx, yy, device=device)
    record = existing or {
        "status": "running",
        "solver": "in_house",
        "case_id": case_id,
        "grid_label": grid_label,
        "started_unix": time.time(),
        "mesh": file_record(x_path),
        "reference": file_record(reference_path),
        "M_inf": spec["M_inf"],
        "alpha_deg": spec["alpha_deg"],
    }
    record["status"] = "running"
    manifest["tasks"][task_key] = record
    set_active(
        manifest_path,
        manifest,
        stage="internal_warmup",
        task_key=task_key,
        detail={"cumulative_iterations": 0},
    )
    warm_state_path = task_dir / "warmup_state.pt"
    if warm_state_path.is_file():
        warm_payload = torch.load(
            warm_state_path, map_location=device, weights_only=False
        )
        warm_state = warm_payload["W"].to(device)
        warm_segments = warm_payload["segments"]
    else:
        warm_state = modules["make_freestream_init"](
            geom,
            Ma=spec["M_inf"],
            alpha_deg=spec["alpha_deg"],
            gamma=1.4,
        )
        warm_segments = []
    warm_summary: dict[str, Any] | None = (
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
        completed_iterations = (
            int(warm_summary["iterations"]) if warm_summary else 0
        )
        segment_iterations = min(
            INTERNAL_PROTOCOL["warmup_iterations"],
            INTERNAL_PROTOCOL["warmup_max_iterations"] - completed_iterations,
        )
        if segment_iterations <= 0:
            break
        segment_number = len(warm_segments) + 1
        warm_state, history = modules["run_solver"](
            warm_state,
            geom,
            Ma=spec["M_inf"],
            alpha_deg=spec["alpha_deg"],
            gamma=1.4,
            CFL=INTERNAL_PROTOCOL["warmup_cfl"],
            max_iter=segment_iterations,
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
        record["warmup"] = {
            "segments": warm_segments,
            "cumulative": warm_summary,
        }
        set_active(
            manifest_path,
            manifest,
            stage="internal_warmup",
            task_key=task_key,
            detail={
                "cumulative_iterations": warm_summary["iterations"],
                "final_R_norm": warm_summary["final_R_norm"],
            },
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
    record["warmup"] = {
        "segments": warm_segments,
        "cumulative": warm_summary,
        "passed": warm_passed,
    }
    if not warm_passed:
        record["status"] = "failed"
        record["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise RuntimeError(f"{task_key} failed warm-up gate")

    main_state_path = task_dir / "main_state.pt"
    if main_state_path.is_file():
        main_payload = torch.load(
            main_state_path, map_location=device, weights_only=False
        )
        final_state = main_payload["W"].to(device)
        main_segments = main_payload["segments"]
    else:
        final_state = warm_state
        main_segments = []
    main_summary: dict[str, Any] | None = (
        cumulative_summary(modules, main_segments) if main_segments else None
    )
    main_gate: dict[str, Any] | None = (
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
        completed_iterations = (
            int(main_summary["iterations"]) if main_summary else 0
        )
        segment_iterations = (
            INTERNAL_PROTOCOL["main_iterations"]
            if completed_iterations == 0
            else min(
                INTERNAL_PROTOCOL["main_continuation_iterations"],
                INTERNAL_PROTOCOL["main_max_iterations"]
                - completed_iterations,
            )
        )
        if segment_iterations <= 0:
            break
        segment_number = len(main_segments) + 1
        set_active(
            manifest_path,
            manifest,
            stage="internal_main",
            task_key=task_key,
            detail={"cumulative_iterations": completed_iterations},
        )
        final_state, history = modules["run_solver"](
            final_state,
            geom,
            Ma=spec["M_inf"],
            alpha_deg=spec["alpha_deg"],
            gamma=1.4,
            CFL=INTERNAL_PROTOCOL["main_cfl"],
            max_iter=segment_iterations,
            tol=INTERNAL_PROTOCOL["early_stopping_tolerance"],
            use_muscl=True,
            log_every=max(100, segment_iterations // 10),
            check_physical=True,
            positivity_floor=INTERNAL_PROTOCOL["positivity_floor"],
            verbose=True,
        )
        prefix = task_dir / f"main_history_segment_{segment_number:05d}"
        modules["save_solver_history"](history, prefix)
        item = {
            "segment": segment_number,
            "segment_iterations": segment_iterations,
            "cumulative_end_iteration": (
                completed_iterations + segment_iterations
            ),
            "history_summary": modules["history_summary"](history),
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
        record["main"] = {
            "segments": main_segments,
            "cumulative": main_summary,
            "acceptance": main_gate,
        }
        set_active(
            manifest_path,
            manifest,
            stage="internal_main",
            task_key=task_key,
            detail={
                "cumulative_iterations": main_summary["iterations"],
                "final_R_norm": main_summary["final_R_norm"],
                "acceptance_passed": main_gate["passed"],
            },
        )
    assert main_summary is not None and main_gate is not None
    record["main"] = {
        "segments": main_segments,
        "cumulative": main_summary,
        "acceptance": main_gate,
    }
    if not main_gate["passed"]:
        record["status"] = "failed"
        record["finished_unix"] = time.time()
        atomic_json(manifest_path, manifest)
        raise RuntimeError(f"{task_key} failed main convergence gate")

    primitives = modules["solver_to_nn_grid"](
        final_state, spec["M_inf"]
    ).detach().cpu()
    rho = primitives[..., 0]
    u = primitives[..., 1]
    v = primitives[..., 2]
    pressure = primitives[..., 3]
    mach = torch.sqrt(u**2 + v**2) / torch.sqrt(
        1.4 * pressure / rho
    )
    cp = (pressure - 1.0) / (0.5 * 1.4 * spec["M_inf"] ** 2)
    reference_primitives = reference["primitives"].detach().cpu()
    cell_area = geom["area"].detach().cpu()
    field_metrics = modules["dual_grid_metrics"](
        primitives, reference_primitives, cell_area
    )
    engineering = modules["engineering_metrics"](
        cp[:, 0],
        reference["cp"][:, 0],
        coords[:, 0, 0],
        coords[:, 0, 1],
        spec["alpha_deg"],
    )
    output_path = task_dir / f"{run_id}_internal.pt"
    torch.save(
        {
            "primitives": primitives,
            "mach": mach,
            "cp": cp,
            "W_cells_solver_nondim": final_state.detach().cpu(),
            "coords": torch.from_numpy(coords).float(),
            "M_inf": spec["M_inf"],
            "alpha_deg": spec["alpha_deg"],
            "case_id": case_id,
            "split": spec["split"],
            "grid_label": grid_label,
            "source": (
                "in_house_solver_fs_init_"
                f"{warm_summary['iterations']}FO_"
                f"{main_summary['iterations']}SO"
            ),
            "warmup_history_summary": warm_summary,
            "main_history_summary": main_summary,
            "main_convergence_acceptance": main_gate,
            "metrics_vs_su2": {
                "field_metrics": field_metrics,
                "engineering_metrics": engineering,
            },
        },
        output_path,
    )
    record.update(
        {
            "status": "passed",
            "finished_unix": time.time(),
            "output": file_record(output_path),
            "field_metrics_vs_su2": field_metrics,
            "engineering_metrics_vs_su2": engineering,
        }
    )
    atomic_json(manifest_path, manifest)
    print(
        f"[passed] {task_key}: node RMSE="
        f"{field_metrics['uniform_node']['rmse']:.6e}",
        flush=True,
    )
    del final_state, warm_state, geom
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def baseline_crosscheck(
    args: argparse.Namespace,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    if args.t06_manifest is None or not args.t06_manifest.is_file():
        return None
    baseline = json.loads(args.t06_manifest.read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "source": file_record(args.t06_manifest),
        "cases": {},
    }
    for case_id in CASES:
        old = baseline["cases"][case_id]["field_metrics_vs_su2"]
        new = manifest["tasks"][f"internal/coarse/{case_id}"][
            "field_metrics_vs_su2"
        ]
        result["cases"][case_id] = {
            metric: {
                "T06": float(old[metric]["rmse"]),
                "T11_coarse_rerun": float(new[metric]["rmse"]),
                "absolute_difference": abs(
                    float(new[metric]["rmse"]) - float(old[metric]["rmse"])
                ),
            }
            for metric in (
                "uniform_node",
                "uniform_cell",
                "area_weighted_cell",
            )
        }
    return result


def finalize(
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> None:
    summary: dict[str, Any] = {
        "status": "complete",
        "cases": {},
        "interpretation_note": (
            "fine/coarse ratios below one indicate movement of the "
            "in-house-to-SU2 layer gap toward zero under paired refinement; "
            "the manuscript conclusion must use the observed magnitudes."
        ),
    }
    for case_id in CASES:
        resolutions = {
            label: manifest["tasks"][f"internal/{label}/{case_id}"][
                "field_metrics_vs_su2"
            ]
            for label in ("coarse", "fine")
        }
        metrics: dict[str, Any] = {}
        for metric in (
            "uniform_node",
            "uniform_cell",
            "area_weighted_cell",
        ):
            coarse = float(resolutions["coarse"][metric]["rmse"])
            fine = float(resolutions["fine"][metric]["rmse"])
            ratio = fine / coarse
            metrics[metric] = {
                "coarse_rmse": coarse,
                "fine_rmse": fine,
                "fine_over_coarse": ratio,
                "change_percent": 100.0 * (fine - coarse) / coarse,
                "reduction_percent": 100.0 * (coarse - fine) / coarse,
            }
        summary["cases"][case_id] = {"metrics": metrics}
    summary["T06_coarse_crosscheck"] = baseline_crosscheck(args, manifest)
    summary_path = args.output_root / "T11_grid_sensitivity_summary.json"
    atomic_json(summary_path, summary)
    manifest["summary"] = file_record(summary_path)
    manifest["status"] = "complete"
    manifest["finished_unix"] = time.time()
    manifest["active"] = None
    atomic_json(manifest_path, manifest)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--shared-tools", type=Path, required=True)
    parser.add_argument("--su2-exe", type=Path, required=True)
    parser.add_argument("--su2-template", type=Path, required=True)
    parser.add_argument("--coarse-x", type=Path, required=True)
    parser.add_argument("--coarse-su2", type=Path, required=True)
    parser.add_argument("--fine-x", type=Path, required=True)
    parser.add_argument("--fine-su2", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--t06-manifest", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--su2-timeout", type=int, default=21600)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for name in (
        "project_root",
        "shared_tools",
        "su2_exe",
        "su2_template",
        "coarse_x",
        "coarse_su2",
        "fine_x",
        "fine_su2",
    ):
        value = getattr(args, name).resolve()
        setattr(args, name, value)
        if not value.exists():
            raise FileNotFoundError(value)
    args.output_root = args.output_root.resolve()
    if args.t06_manifest is not None:
        args.t06_manifest = args.t06_manifest.resolve()
    return args


def main() -> None:
    args = parse_args()
    inputs = build_frozen_inputs(args)
    audit = {
        "status": "passed" if inputs["passed"] else "failed",
        "frozen_signature_sha256": frozen_signature(inputs),
        "inputs": inputs,
        "cases": CASES,
        "internal_protocol": INTERNAL_PROTOCOL,
        "su2_acceptance": SU2_ACCEPTANCE,
    }
    if args.audit_only:
        print(json.dumps(audit, indent=2, sort_keys=True), flush=True)
        if not inputs["passed"]:
            raise SystemExit(1)
        return
    if not inputs["passed"]:
        raise RuntimeError("T11 startup audit failed")
    manifest_path, manifest = init_manifest(args, inputs)
    try:
        grids = {
            "coarse": (args.coarse_x, args.coarse_su2),
            "fine": (args.fine_x, args.fine_su2),
        }
        for grid_label, (x_path, mesh_path) in grids.items():
            for case_id, spec in CASES.items():
                run_su2_task(
                    args,
                    manifest_path,
                    manifest,
                    case_id=case_id,
                    spec=spec,
                    grid_label=grid_label,
                    x_path=x_path,
                    mesh_path=mesh_path,
                )
        modules = load_solver_modules(args)
        for grid_label, (x_path, _) in grids.items():
            for case_id, spec in CASES.items():
                run_internal_task(
                    args,
                    manifest_path,
                    manifest,
                    modules,
                    case_id=case_id,
                    spec=spec,
                    grid_label=grid_label,
                    x_path=x_path,
                )
        finalize(args, manifest_path, manifest)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["failed_unix"] = time.time()
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        atomic_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
