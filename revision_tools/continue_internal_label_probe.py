#!/usr/bin/env python3
"""Continue a generated in-house label to audit late-stage convergence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_stats(values: list[float], window: int) -> dict[str, float]:
    data = np.asarray(values[-window:], dtype=np.float64)
    return {
        "points": int(data.size),
        "first": float(data[0]),
        "last": float(data[-1]),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
        "mean": float(data.mean()),
        "range": float(data.max() - data.min()),
        "change": float(data[-1] - data[0]),
    }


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-label", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=9000)
    parser.add_argument("--cfl", type=float, default=0.3)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = find_project_root()
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "solver_core.py").is_file()
        else root
    )
    sys.path.append(str(code_root))
    from solver_runner import run_solver, save_solver_history
    from hybrid_runner import solver_to_nn_grid
    from revision_metrics import dual_grid_metrics, engineering_metrics
    from solver_core import compute_cell_geometry_torch

    args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    label = torch.load(args.input_label, map_location=device, weights_only=False)
    source_path = (
        root / "data" / "processed" / args.split / f"{args.case_id}.pt"
    )
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    ma = float(source["M_inf"])
    alpha = float(source["alpha_deg"])

    values = np.loadtxt(args.mesh_x, skiprows=1)
    half = values.shape[0] // 2
    xx_nodes = values[:half].T
    yy_nodes = values[half:].T
    xx = np.r_[xx_nodes, xx_nodes[:1]]
    yy = np.r_[yy_nodes, yy_nodes[:1]]
    geom = compute_cell_geometry_torch(xx, yy, device=device)

    initial = label["W_cells_solver_nondim"].to(device)
    final, history = run_solver(
        initial,
        geom,
        Ma=ma,
        alpha_deg=alpha,
        gamma=1.4,
        CFL=args.cfl,
        max_iter=args.iterations,
        tol=1.0e-15,
        use_muscl=True,
        log_every=max(1, args.iterations // 20),
        verbose=True,
        check_physical=True,
    )
    save_solver_history(history, args.output_root / "continuation_history")

    grid = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    coords = grid["x_coords"].detach().cpu().numpy()
    primitives = solver_to_nn_grid(final, ma).detach().cpu()
    rho = primitives[..., 0]
    u = primitives[..., 1]
    v = primitives[..., 2]
    pressure = primitives[..., 3]
    mach = torch.sqrt(u**2 + v**2) / torch.sqrt(1.4 * pressure / rho)
    cp = (pressure - 1.0) / (0.5 * 1.4 * ma**2)
    field = dual_grid_metrics(
        primitives,
        source["primitives"],
        geom["area"].detach().cpu(),
    )
    engineering = engineering_metrics(
        cp[:, 0],
        source["cp"][:, 0],
        coords[:, 0, 0],
        coords[:, 0, 1],
        alpha,
    )
    output_path = args.output_root / f"{args.case_id}_continued.pt"
    torch.save(
        {
            "primitives": primitives,
            "mach": mach,
            "cp": cp,
            "W_cells_solver_nondim": final.detach().cpu(),
            "M_inf": ma,
            "alpha_deg": alpha,
            "case_id": args.case_id,
            "split": args.split,
            "source": f"continued_{args.iterations}_SO_steps",
            "metrics_vs_su2": {
                "field_metrics": field,
                "engineering_metrics": engineering,
            },
        },
        output_path,
    )
    window = min(args.window, len(history["R_norm"]))
    summary = {
        "status": "passed",
        "input_label": {
            "path": str(args.input_label),
            "sha256": sha256(args.input_label),
        },
        "output_label": {
            "path": str(output_path),
            "sha256": sha256(output_path),
        },
        "case_id": args.case_id,
        "M_inf": ma,
        "alpha_deg": alpha,
        "protocol": {
            "scheme": "MUSCL + van Albada",
            "iterations": args.iterations,
            "CFL": args.cfl,
            "window": window,
        },
        "history_summary": {
            key: history.get(key)
            for key in (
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
        },
        "last_window": {
            key: window_stats(history[key], window)
            for key in ("R_norm", "CL", "CD")
        },
        "metrics_vs_su2": {
            "field_metrics": field,
            "engineering_metrics": engineering,
        },
    }
    summary_path = args.output_root / "continuation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
