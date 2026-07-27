#!/usr/bin/env python3
"""Diagnose the T11 fine-grid high-Mach residual plateau with CFL probes.

Every probe starts from the same preserved T11 v2 state.  The spatial
discretization, boundary conditions, physical parameters, MUSCL reconstruction,
limiter, positivity checks, and residual definition are unchanged.  Only the
pseudo-time CFL is varied.  These runs are diagnostic and are not formal T11
grid-sensitivity results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


CASE = {
    "case_id": "ood_highM_2",
    "M_inf": 0.8288,
    "alpha_deg": 3.735,
    "grid": "fine_800x400_R30",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def load_plot3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    header = path.read_text(encoding="ascii", errors="strict").splitlines()[0]
    dimensions = [int(token) for token in header.split()]
    if dimensions != [800, 400]:
        raise ValueError(f"expected 800x400 grid, observed {dimensions}")
    values = np.loadtxt(path, skiprows=1)
    half = values.shape[0] // 2
    xx = values[:half].T
    yy = values[half:].T
    if xx.shape != (800, 400) or yy.shape != xx.shape:
        raise ValueError(f"unexpected PLOT3D arrays: x={xx.shape}, y={yy.shape}")
    return xx, yy


def window_stats(values: list[float], window: int) -> dict[str, float | int]:
    count = min(window, len(values))
    data = np.asarray(values[-count:], dtype=np.float64)
    return {
        "points": int(count),
        "first": float(data[0]),
        "last": float(data[-1]),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
        "mean": float(data.mean()),
        "range": float(data.max() - data.min()),
        "change": float(data[-1] - data[0]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--shared-tools", type=Path, required=True)
    parser.add_argument("--fine-x", type=Path, required=True)
    parser.add_argument("--source-state", type=Path, required=True)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--cfls",
        type=float,
        nargs="+",
        default=[0.15, 0.10, 0.05],
    )
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for name in (
        "project_root",
        "shared_tools",
        "fine_x",
        "source_state",
        "source_protocol",
    ):
        value = getattr(args, name).resolve()
        setattr(args, name, value)
        if not value.exists():
            raise FileNotFoundError(value)
    args.output_root = args.output_root.resolve()
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")
    if args.window <= 0 or args.window > args.iterations:
        raise ValueError("--window must be in [1, iterations]")
    if not args.cfls or any(cfl <= 0.0 or cfl >= 0.3 for cfl in args.cfls):
        raise ValueError("all probe CFL values must be in (0, 0.3)")
    if len(set(args.cfls)) != len(args.cfls):
        raise ValueError("probe CFL values must be unique")
    return args


def main() -> None:
    args = parse_args()
    source_protocol = json.loads(
        args.source_protocol.read_text(encoding="utf-8")
    )
    source_task = source_protocol["tasks"]["internal/fine/ood_highM_2"]
    source_main = source_task["main"]["cumulative"]
    source_acceptance = source_task["main"]["acceptance"]
    checks = {
        "source_protocol_failed": source_protocol.get("status") == "failed",
        "source_task_failed": source_task.get("status") == "failed",
        "source_iterations_100000": source_main.get("iterations") == 100000,
        "source_residual_gate_failed": not source_acceptance["checks"][
            "residual_below_gate"
        ],
        "source_other_checks_passed": all(
            passed
            for name, passed in source_acceptance["checks"].items()
            if name != "residual_below_gate"
        ),
        "fine_grid_800x400": (
            args.fine_x.read_text(
                encoding="ascii", errors="strict"
            ).splitlines()[0].split()
            == ["800", "400"]
        ),
    }
    audit = {
        "status": "passed" if all(checks.values()) else "failed",
        "purpose": (
            "diagnose whether lower pseudo-time CFL damps the preserved T11 v2 "
            "fine-grid high-Mach residual plateau"
        ),
        "scientific_boundary": (
            "diagnostic only; every CFL starts from the identical preserved v2 "
            "state; no probe is a formal grid-sensitivity result"
        ),
        "case": CASE,
        "checks": checks,
        "inputs": {
            "script": file_record(Path(__file__)),
            "fine_x": file_record(args.fine_x),
            "source_state": file_record(args.source_state),
            "source_protocol": file_record(args.source_protocol),
        },
        "protocol": {
            "cfls": args.cfls,
            "iterations_per_probe": args.iterations,
            "window": args.window,
            "scheme": "MUSCL + van Albada",
            "positivity_floor": 1.0e-6,
            "residual_gate_for_diagnosis": 1.0e-3,
            "independent_restart_from_same_source_state": True,
        },
        "source_terminal": {
            "iterations": source_main["iterations"],
            "final_R_norm": source_main["final_R_norm"],
            "final_CL": source_main["final_CL"],
            "final_CD": source_main["final_CD"],
            "acceptance": source_acceptance,
        },
    }
    if args.audit_only:
        print(json.dumps(audit, indent=2, sort_keys=True), flush=True)
        if audit["status"] != "passed":
            raise SystemExit(1)
        return
    if audit["status"] != "passed":
        raise RuntimeError("CFL probe startup audit failed")
    if args.output_root.exists():
        raise FileExistsError(
            f"refusing to overwrite existing probe directory: {args.output_root}"
        )
    args.output_root.mkdir(parents=True)
    manifest_path = args.output_root / "T11_cfl_probe_manifest.json"
    manifest = {
        **audit,
        "status": "running",
        "started_unix": time.time(),
        "active_cfl": None,
        "results": {},
    }
    atomic_json(manifest_path, manifest)

    solver_code_root = (
        args.project_root / "data_generation"
        if (args.project_root / "data_generation" / "solver_core.py").is_file()
        else args.project_root
    )
    sys.path.insert(0, str(args.shared_tools))
    sys.path.append(str(solver_code_root))
    sys.path.append(str(args.project_root))
    from solver_core import compute_cell_geometry_torch
    from solver_runner_instrumented import run_solver, save_solver_history

    device = torch.device(args.device)
    xx_nodes, yy_nodes = load_plot3d(args.fine_x)
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    geometry = compute_cell_geometry_torch(xx, yy, device=device)
    payload = torch.load(
        args.source_state, map_location="cpu", weights_only=False
    )
    source_w = payload["W"].detach().cpu()

    try:
        for cfl in args.cfls:
            label = f"cfl_{cfl:.3f}".replace(".", "p")
            run_dir = args.output_root / label
            run_dir.mkdir()
            manifest["active_cfl"] = cfl
            atomic_json(manifest_path, manifest)
            initial = source_w.to(device)
            final, history = run_solver(
                initial,
                geometry,
                Ma=CASE["M_inf"],
                alpha_deg=CASE["alpha_deg"],
                gamma=1.4,
                CFL=cfl,
                max_iter=args.iterations,
                tol=1.0e-15,
                use_muscl=True,
                log_every=max(100, args.iterations // 10),
                check_physical=True,
                positivity_floor=1.0e-6,
                verbose=True,
            )
            history_prefix = run_dir / "probe_history"
            save_solver_history(history, history_prefix)
            state_path = run_dir / "probe_final_state.pt"
            torch.save({"W": final.detach().cpu()}, state_path)
            result = {
                "status": "passed",
                "CFL": cfl,
                "iterations": args.iterations,
                "history": {
                    "json": file_record(
                        history_prefix.with_suffix(".json")
                    ),
                    "csv": file_record(history_prefix.with_suffix(".csv")),
                },
                "final_state": file_record(state_path),
                "summary": {
                    key: history.get(key)
                    for key in (
                        "final_R_norm",
                        "final_CL",
                        "final_CD",
                        "total_time",
                        "total_rho_floor_activations",
                        "total_p_floor_activations",
                        "total_nonfinite_values",
                        "min_rho_pre_floor",
                        "min_p_pre_floor",
                    )
                },
                "last_window": {
                    key: window_stats(history[key], args.window)
                    for key in ("R_norm", "CL", "CD")
                },
            }
            result["diagnostic_residual_gate_reached"] = bool(
                result["summary"]["final_R_norm"] < 1.0e-3
            )
            manifest["results"][label] = result
            atomic_json(manifest_path, manifest)
        manifest["status"] = "complete"
        manifest["active_cfl"] = None
        manifest["finished_unix"] = time.time()
        manifest["best_by_final_R_norm"] = min(
            manifest["results"],
            key=lambda key: manifest["results"][key]["summary"][
                "final_R_norm"
            ],
        )
        atomic_json(manifest_path, manifest)
        print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["active_cfl"] = manifest.get("active_cfl")
        manifest["failed_unix"] = time.time()
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        atomic_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
