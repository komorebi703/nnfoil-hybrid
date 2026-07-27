#!/usr/bin/env python3
"""Generate matched in-house-solver labels with resumable two-stage runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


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


def history_summary(history: dict[str, object]) -> dict[str, object]:
    keys = (
        "converged",
        "reason",
        "final_R_norm",
        "total_time",
        "total_rho_floor_activations",
        "total_p_floor_activations",
        "total_nonfinite_values",
        "min_rho_pre_floor",
        "min_p_pre_floor",
        "final_CL",
        "final_CD",
    )
    result = {key: history.get(key) for key in keys}
    result["iterations"] = len(history.get("iter", []))
    return result


def cumulative_history_summary(
    segments: list[dict[str, object]],
) -> dict[str, object]:
    """Combine resumable warm-up segment summaries without hiding failures."""
    if not segments:
        raise ValueError("at least one history segment is required")
    final = dict(segments[-1])
    result = {
        "converged": bool(final.get("converged", False)),
        "reason": final.get("reason"),
        "final_R_norm": final.get("final_R_norm"),
        "final_CL": final.get("final_CL"),
        "final_CD": final.get("final_CD"),
        "iterations": sum(int(item.get("iterations") or 0) for item in segments),
        "total_time": sum(float(item.get("total_time") or 0.0) for item in segments),
        "total_rho_floor_activations": sum(
            int(item.get("total_rho_floor_activations") or 0)
            for item in segments
        ),
        "total_p_floor_activations": sum(
            int(item.get("total_p_floor_activations") or 0)
            for item in segments
        ),
        "total_nonfinite_values": sum(
            int(item.get("total_nonfinite_values") or 0)
            for item in segments
        ),
    }
    for key in ("min_rho_pre_floor", "min_p_pre_floor"):
        values = [
            float(item[key])
            for item in segments
            if item.get(key) is not None
        ]
        result[key] = min(values) if values else None
    return result


def window_stats(history: dict[str, object], window: int) -> dict[str, object]:
    """Summarize the latest residual and force window for convergence gating."""
    available = len(history["R_norm"])
    count = min(window, available)
    if count <= 0:
        raise ValueError("solver history is empty")
    result = {"points": count}
    for key in ("R_norm", "CL", "CD"):
        values = np.asarray(history[key][-count:], dtype=np.float64)
        result[key] = {
            "first": float(values[0]),
            "last": float(values[-1]),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "range": float(values.max() - values.min()),
            "change": float(values[-1] - values[0]),
        }
    cl_scale = max(abs(result["CL"]["mean"]), 1.0e-12)
    result["CL"]["relative_range"] = result["CL"]["range"] / cl_scale
    result["CL"]["relative_change"] = abs(result["CL"]["change"]) / cl_scale
    return result


def main_acceptance(
    summary: dict[str, object],
    latest_window: dict[str, object],
    residual_gate: float,
    cl_relative_range_gate: float,
    cl_relative_change_gate: float,
    cl_absolute_range_gate: float,
    cl_absolute_change_gate: float,
) -> dict[str, object]:
    cl_relative_range_ok = bool(
        float(latest_window["CL"]["relative_range"])
        < cl_relative_range_gate
    )
    cl_relative_change_ok = bool(
        float(latest_window["CL"]["relative_change"])
        < cl_relative_change_gate
    )
    cl_absolute_range_ok = bool(
        float(latest_window["CL"]["range"]) < cl_absolute_range_gate
    )
    cl_absolute_change_ok = bool(
        abs(float(latest_window["CL"]["change"]))
        < cl_absolute_change_gate
    )
    checks = {
        "finite_residual": bool(
            np.isfinite(float(summary["final_R_norm"]))
        ),
        "residual_below_gate": bool(
            float(summary["final_R_norm"]) < residual_gate
        ),
        "CL_relative_range_below_gate": cl_relative_range_ok,
        "CL_relative_change_below_gate": cl_relative_change_ok,
        "CL_absolute_range_below_gate": cl_absolute_range_ok,
        "CL_absolute_change_below_gate": cl_absolute_change_ok,
        "CL_range_below_relative_or_absolute_gate": bool(
            cl_relative_range_ok or cl_absolute_range_ok
        ),
        "CL_change_below_relative_or_absolute_gate": bool(
            cl_relative_change_ok or cl_absolute_change_ok
        ),
        "zero_floor_activations": bool(
            int(summary["total_rho_floor_activations"] or 0) == 0
            and int(summary["total_p_floor_activations"] or 0) == 0
        ),
        "zero_nonfinite_values": bool(
            int(summary["total_nonfinite_values"] or 0) == 0
        ),
    }
    required_checks = (
        "finite_residual",
        "residual_below_gate",
        "CL_range_below_relative_or_absolute_gate",
        "CL_change_below_relative_or_absolute_gate",
        "zero_floor_activations",
        "zero_nonfinite_values",
    )
    return {
        "passed": all(checks[key] for key in required_checks),
        "checks": checks,
        "required_checks": list(required_checks),
        "gates": {
            "residual": residual_gate,
            "CL_relative_range": cl_relative_range_gate,
            "CL_relative_change": cl_relative_change_gate,
            "CL_absolute_range": cl_absolute_range_gate,
            "CL_absolute_change": cl_absolute_change_gate,
        },
        "latest_window": latest_window,
        "note": (
            "CD is logged but is not a stopping gate because near-zero "
            "inviscid pressure drag makes relative CD changes ill-conditioned."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--case-ids", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--warmup-iterations", type=int, default=1000)
    parser.add_argument("--warmup-max-iterations", type=int, default=5000)
    parser.add_argument("--main-iterations", type=int, default=9000)
    parser.add_argument("--main-max-iterations", type=int, default=30000)
    parser.add_argument("--main-continuation-iterations", type=int, default=1000)
    parser.add_argument("--main-window", type=int, default=1000)
    parser.add_argument("--main-residual-gate", type=float, default=1.0e-3)
    parser.add_argument(
        "--main-cl-relative-range-gate", type=float, default=2.0e-3
    )
    parser.add_argument(
        "--main-cl-relative-change-gate", type=float, default=1.0e-3
    )
    parser.add_argument(
        "--main-cl-absolute-range-gate", type=float, default=2.0e-5
    )
    parser.add_argument(
        "--main-cl-absolute-change-gate", type=float, default=1.0e-5
    )
    parser.add_argument("--warmup-cfl", type=float, default=0.5)
    parser.add_argument("--main-cfl", type=float, default=0.3)
    parser.add_argument("--warmup-gate", type=float, default=1.0e-2)
    args = parser.parse_args()
    if args.warmup_iterations <= 0:
        raise ValueError("--warmup-iterations must be positive")
    if args.warmup_max_iterations < args.warmup_iterations:
        raise ValueError(
            "--warmup-max-iterations must be at least --warmup-iterations"
        )
    if args.main_iterations <= 0 or args.main_continuation_iterations <= 0:
        raise ValueError("main-stage iteration counts must be positive")
    if args.main_max_iterations < args.main_iterations:
        raise ValueError(
            "--main-max-iterations must be at least --main-iterations"
        )
    if args.main_window <= 0:
        raise ValueError("--main-window must be positive")

    root = find_project_root()
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    # Keep this shared-tools directory first so the instrumented solver_runner
    # beside this script is selected; append the immutable project code for
    # solver_core and grid-conversion helpers.
    sys.path.append(str(code_root))
    # Import the instrumented sibling before hybrid_runner, because the latter
    # prepends its own legacy code directory to sys.path.
    from solver_runner import make_freestream_init, run_solver, save_solver_history
    from hybrid_runner import solver_to_nn_grid
    from revision_metrics import dual_grid_metrics, engineering_metrics
    from solver_core import compute_cell_geometry_torch

    device = torch.device(args.device)
    xxyy = np.loadtxt(args.mesh_x, skiprows=1)
    half = round(xxyy.shape[0] / 2)
    xx_nodes = xxyy[:half].T
    yy_nodes = xxyy[half:].T
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    geom = compute_cell_geometry_torch(xx, yy, device=device)
    cell_area = geom["area"]

    grid = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    coords = grid["x_coords"].detach().cpu().numpy()
    selected = set(args.case_ids or [])
    case_paths = []
    for split in args.splits:
        split_dir = root / "data" / "processed" / split
        case_paths.extend(
            (split, path)
            for path in sorted(split_dir.glob("*.pt"))
            if not selected or path.stem in selected
        )
    if selected:
        found = {path.stem for _, path in case_paths}
        missing = sorted(selected - found)
        if missing:
            raise KeyError(f"requested case IDs not found: {missing}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "relabel_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "status": "running",
            "project_root": str(root),
            "mesh_x": {
                "path": str(args.mesh_x.resolve()),
                "sha256": sha256(args.mesh_x),
            },
            "protocol": {
                "warmup_iterations": args.warmup_iterations,
                "warmup_max_iterations": args.warmup_max_iterations,
                "main_iterations": args.main_iterations,
                "main_max_iterations": args.main_max_iterations,
                "main_continuation_iterations": (
                    args.main_continuation_iterations
                ),
                "main_window": args.main_window,
                "main_residual_gate": args.main_residual_gate,
                "main_cl_relative_range_gate": (
                    args.main_cl_relative_range_gate
                ),
                "main_cl_relative_change_gate": (
                    args.main_cl_relative_change_gate
                ),
                "main_cl_absolute_range_gate": (
                    args.main_cl_absolute_range_gate
                ),
                "main_cl_absolute_change_gate": (
                    args.main_cl_absolute_change_gate
                ),
                "warmup_cfl": args.warmup_cfl,
                "main_cfl": args.main_cfl,
                "warmup_gate": args.warmup_gate,
                "warmup_scheme": "first-order",
                "main_scheme": "MUSCL + van Albada",
                "early_stopping_tolerance": 1.0e-15,
            },
            "device": str(device),
            "cases": {},
        }
    manifest["protocol"].update(
        {
            "warmup_iterations": args.warmup_iterations,
            "warmup_max_iterations": args.warmup_max_iterations,
            "main_iterations": args.main_iterations,
            "main_max_iterations": args.main_max_iterations,
            "main_continuation_iterations": args.main_continuation_iterations,
            "main_window": args.main_window,
            "main_residual_gate": args.main_residual_gate,
            "main_cl_relative_range_gate": (
                args.main_cl_relative_range_gate
            ),
            "main_cl_relative_change_gate": (
                args.main_cl_relative_change_gate
            ),
            "main_cl_absolute_range_gate": (
                args.main_cl_absolute_range_gate
            ),
            "main_cl_absolute_change_gate": (
                args.main_cl_absolute_change_gate
            ),
            "warmup_cfl": args.warmup_cfl,
            "main_cfl": args.main_cfl,
            "warmup_gate": args.warmup_gate,
        }
    )

    for split, source_path in case_paths:
        case_id = source_path.stem
        case_dir = args.output_root / split / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        final_path = case_dir / f"{case_id}.pt"
        existing = manifest["cases"].get(case_id, {})
        if final_path.is_file() and existing.get("status") == "passed":
            print(f"[skip] {case_id}: existing passed result")
            continue

        source = torch.load(source_path, map_location="cpu", weights_only=False)
        ma = float(source["M_inf"])
        alpha = float(source["alpha_deg"])
        record = {
            "status": "running",
            "split": split,
            "source_path": str(source_path),
            "M_inf": ma,
            "alpha_deg": alpha,
            "started_unix": time.time(),
        }
        manifest["cases"][case_id] = record
        atomic_json(manifest_path, manifest)

        warm_path = case_dir / "warmup_state.pt"
        if warm_path.is_file():
            warm_payload = torch.load(
                warm_path, map_location=device, weights_only=False
            )
            warm_state = warm_payload["W"].to(device)
            warm_segments = warm_payload.get("segments")
            if warm_segments is None:
                warm_segments = [warm_payload["history_summary"]]
        else:
            initial = make_freestream_init(
                geom, Ma=ma, alpha_deg=alpha, gamma=1.4
            )
            warm_state, warm_history = run_solver(
                initial,
                geom,
                Ma=ma,
                alpha_deg=alpha,
                gamma=1.4,
                CFL=args.warmup_cfl,
                max_iter=args.warmup_iterations,
                tol=1.0e-15,
                use_muscl=False,
                log_every=max(1, args.warmup_iterations // 10),
                verbose=True,
                check_physical=True,
            )
            save_solver_history(
                warm_history, case_dir / "warmup_history"
            )
            warm_segments = [history_summary(warm_history)]
            torch.save(
                {
                    "W": warm_state.detach().cpu(),
                    "history_summary": cumulative_history_summary(warm_segments),
                    "segments": warm_segments,
                },
                warm_path,
            )
        warm_summary = cumulative_history_summary(warm_segments)
        while (
            np.isfinite(float(warm_summary["final_R_norm"]))
            and float(warm_summary["final_R_norm"]) >= args.warmup_gate
            and int(warm_summary["total_nonfinite_values"] or 0) == 0
            and int(warm_summary["total_rho_floor_activations"] or 0) == 0
            and int(warm_summary["total_p_floor_activations"] or 0) == 0
            and int(warm_summary["iterations"]) < args.warmup_max_iterations
        ):
            segment_iterations = min(
                args.warmup_iterations,
                args.warmup_max_iterations - int(warm_summary["iterations"]),
            )
            segment_number = len(warm_segments) + 1
            warm_state, warm_history = run_solver(
                warm_state,
                geom,
                Ma=ma,
                alpha_deg=alpha,
                gamma=1.4,
                CFL=args.warmup_cfl,
                max_iter=segment_iterations,
                tol=1.0e-15,
                use_muscl=False,
                log_every=max(1, segment_iterations // 10),
                verbose=True,
                check_physical=True,
            )
            save_solver_history(
                warm_history,
                case_dir / f"warmup_history_segment_{segment_number:05d}",
            )
            warm_segments.append(history_summary(warm_history))
            warm_summary = cumulative_history_summary(warm_segments)
            torch.save(
                {
                    "W": warm_state.detach().cpu(),
                    "history_summary": warm_summary,
                    "segments": warm_segments,
                },
                warm_path,
            )
            record["warmup"] = {
                "cumulative": warm_summary,
                "segments": warm_segments,
            }
            atomic_json(manifest_path, manifest)
        record["warmup"] = {
            "cumulative": warm_summary,
            "segments": warm_segments,
        }
        atomic_json(manifest_path, manifest)

        if (
            not np.isfinite(float(warm_summary["final_R_norm"]))
            or float(warm_summary["final_R_norm"]) >= args.warmup_gate
            or int(warm_summary["total_nonfinite_values"] or 0) > 0
            or int(warm_summary["total_rho_floor_activations"] or 0) > 0
            or int(warm_summary["total_p_floor_activations"] or 0) > 0
        ):
            record["status"] = "warmup_gate_failed"
            record["finished_unix"] = time.time()
            atomic_json(manifest_path, manifest)
            print(
                f"[fail] {case_id}: warmup R_norm="
                f"{warm_summary['final_R_norm']} gate={args.warmup_gate}"
            )
            continue

        main_state_path = case_dir / "main_state.pt"
        if main_state_path.is_file():
            main_payload = torch.load(
                main_state_path, map_location=device, weights_only=False
            )
            final_state = main_payload["W"].to(device)
            main_segments = main_payload["segments"]
        else:
            final_state, main_history = run_solver(
                warm_state,
                geom,
                Ma=ma,
                alpha_deg=alpha,
                gamma=1.4,
                CFL=args.main_cfl,
                max_iter=args.main_iterations,
                tol=1.0e-15,
                use_muscl=True,
                log_every=max(1, args.main_iterations // 20),
                verbose=True,
                check_physical=True,
            )
            save_solver_history(main_history, case_dir / "main_history")
            main_segments = [
                {
                    "segment": 1,
                    "segment_iterations": args.main_iterations,
                    "cumulative_end_iteration": args.main_iterations,
                    "history_summary": history_summary(main_history),
                    "latest_window": window_stats(
                        main_history, args.main_window
                    ),
                }
            ]

        main_summary = cumulative_history_summary(
            [item["history_summary"] for item in main_segments]
        )
        main_gate = main_acceptance(
            main_summary,
            main_segments[-1]["latest_window"],
            args.main_residual_gate,
            args.main_cl_relative_range_gate,
            args.main_cl_relative_change_gate,
            args.main_cl_absolute_range_gate,
            args.main_cl_absolute_change_gate,
        )
        torch.save(
            {
                "W": final_state.detach().cpu(),
                "history_summary": main_summary,
                "segments": main_segments,
                "acceptance": main_gate,
            },
            main_state_path,
        )
        while (
            not main_gate["passed"]
            and int(main_summary["iterations"]) < args.main_max_iterations
            and int(main_summary["total_nonfinite_values"] or 0) == 0
        ):
            segment_iterations = min(
                args.main_continuation_iterations,
                args.main_max_iterations - int(main_summary["iterations"]),
            )
            segment_number = len(main_segments) + 1
            final_state, main_history = run_solver(
                final_state,
                geom,
                Ma=ma,
                alpha_deg=alpha,
                gamma=1.4,
                CFL=args.main_cfl,
                max_iter=segment_iterations,
                tol=1.0e-15,
                use_muscl=True,
                log_every=max(1, segment_iterations // 10),
                verbose=True,
                check_physical=True,
            )
            save_solver_history(
                main_history,
                case_dir / f"main_history_segment_{segment_number:05d}",
            )
            main_segments.append(
                {
                    "segment": segment_number,
                    "segment_iterations": segment_iterations,
                    "cumulative_end_iteration": (
                        int(main_summary["iterations"]) + segment_iterations
                    ),
                    "history_summary": history_summary(main_history),
                    "latest_window": window_stats(
                        main_history, args.main_window
                    ),
                }
            )
            main_summary = cumulative_history_summary(
                [item["history_summary"] for item in main_segments]
            )
            main_gate = main_acceptance(
                main_summary,
                main_segments[-1]["latest_window"],
                args.main_residual_gate,
                args.main_cl_relative_range_gate,
                args.main_cl_relative_change_gate,
                args.main_cl_absolute_range_gate,
                args.main_cl_absolute_change_gate,
            )
            torch.save(
                {
                    "W": final_state.detach().cpu(),
                    "history_summary": main_summary,
                    "segments": main_segments,
                    "acceptance": main_gate,
                },
                main_state_path,
            )
            record["main"] = {
                "cumulative": main_summary,
                "segments": main_segments,
                "acceptance": main_gate,
            }
            atomic_json(manifest_path, manifest)

        record["main"] = {
            "cumulative": main_summary,
            "segments": main_segments,
            "acceptance": main_gate,
        }
        atomic_json(manifest_path, manifest)
        if not main_gate["passed"]:
            record["status"] = "main_gate_failed"
            record["finished_unix"] = time.time()
            atomic_json(manifest_path, manifest)
            print(
                f"[fail] {case_id}: main convergence gate failed after "
                f"{main_summary['iterations']} iterations"
            )
            continue

        primitives = solver_to_nn_grid(final_state, ma).detach().cpu()
        rho = primitives[..., 0]
        u = primitives[..., 1]
        v = primitives[..., 2]
        pressure = primitives[..., 3]
        mach = torch.sqrt(u**2 + v**2) / torch.sqrt(
            1.4 * pressure / rho
        )
        cp = (pressure - 1.0) / (0.5 * 1.4 * ma**2)
        reference_primitives = source["primitives"].detach().cpu()
        field_metrics = dual_grid_metrics(
            primitives, reference_primitives, cell_area.detach().cpu()
        )
        engineering = engineering_metrics(
            cp[:, 0],
            source["cp"][:, 0],
            coords[:, 0, 0],
            coords[:, 0, 1],
            alpha,
        )
        payload = {
            "primitives": primitives,
            "mach": mach,
            "cp": cp,
            "W_cells_solver_nondim": final_state.detach().cpu(),
            "M_inf": ma,
            "alpha_deg": alpha,
            "case_id": case_id,
            "split": split,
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
        }
        torch.save(payload, final_path)
        record.update(
            {
                "status": "passed",
                "finished_unix": time.time(),
                "output_path": str(final_path),
                "output_sha256": sha256(final_path),
                "field_metrics_vs_su2": field_metrics,
                "engineering_metrics_vs_su2": engineering,
            }
        )
        atomic_json(manifest_path, manifest)
        print(
            f"[passed] {case_id}: node RMSE="
            f"{field_metrics['uniform_node']['rmse']:.6e}"
        )

    statuses = [case["status"] for case in manifest["cases"].values()]
    manifest["status"] = (
        "passed"
        if statuses and all(status == "passed" for status in statuses)
        else "partial"
    )
    manifest["finished_unix"] = time.time()
    atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
