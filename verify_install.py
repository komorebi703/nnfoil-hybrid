"""Static and runtime verification for the public NNFoil-Hybrid package."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = [
    "solver_core.py",
    "solver_runner.py",
    "vendor/v5_solver.py",
    "mesh/NACA0012_400_200.x",
    "mesh/NACA0012_su2.su2",
    "checkpoints/run_seed42/best_model.pt",
    "checkpoints/run_seed42/config.json",
    "checkpoints/run_seed42/eval_summary.json",
    "paper_data/wassing_pareto.json",
    "paper_data/ood_pareto.json",
    "paper_data/revision_summary.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def static_checks() -> dict:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    python_files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "vendor").glob("*.py"))
    syntax_errors = []
    for path in python_files:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            syntax_errors.append({"path": path.relative_to(ROOT).as_posix(), "error": str(exc)})

    plot3d_header = (ROOT / "mesh/NACA0012_400_200.x").read_text(
        encoding="ascii", errors="strict"
    ).splitlines()[0].split()
    plot3d_dimensions = [int(value) for value in plot3d_header[:2]]

    su2_prefix = (ROOT / "mesh/NACA0012_su2.su2").read_text(
        encoding="ascii", errors="strict"
    )[:4096]
    ndime_match = re.search(r"NDIME\s*=\s*(\d+)", su2_prefix)
    npoin_match = re.search(r"NPOIN\s*=\s*(\d+)", su2_prefix)
    su2_dimensions = {
        "ndime": int(ndime_match.group(1)) if ndime_match else None,
        "npoin": int(npoin_match.group(1)) if npoin_match else None,
    }

    json_errors = []
    for relative in [
        "checkpoints/run_seed42/config.json",
        "checkpoints/run_seed42/eval_summary.json",
        "paper_data/wassing_pareto.json",
        "paper_data/ood_pareto.json",
        "paper_data/revision_summary.json",
    ]:
        try:
            json.loads((ROOT / relative).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            json_errors.append({"path": relative, "error": str(exc)})

    checks = {
        "required_files_present": not missing,
        "python_syntax_valid": not syntax_errors,
        "plot3d_dimensions_400_by_200": plot3d_dimensions == [400, 200],
        "su2_is_2d_with_80000_nodes": su2_dimensions == {
            "ndime": 2,
            "npoin": 80000,
        },
        "json_files_parse": not json_errors,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "missing": missing,
        "syntax_errors": syntax_errors,
        "json_errors": json_errors,
        "plot3d_dimensions": plot3d_dimensions,
        "su2_dimensions": su2_dimensions,
        "required_file_sha256": {
            path: sha256(ROOT / path)
            for path in REQUIRED_FILES
            if (ROOT / path).is_file()
        },
    }


def runtime_checks() -> dict:
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    from solver_core import compute_cell_geometry_torch
    from solver_runner import make_freestream_init, run_solver

    mesh = np.loadtxt(ROOT / "mesh/NACA0012_400_200.x", skiprows=1)
    xx = mesh[: round(mesh.shape[0] / 2)].T
    yy = mesh[round(mesh.shape[0] / 2) :].T
    xx = np.r_[xx, xx[0:1]]
    yy = np.r_[yy, yy[0:1]]

    geometry = compute_cell_geometry_torch(xx, yy, device="cpu")
    initial = make_freestream_init(geometry, Ma=0.7, alpha_deg=4.0)
    final, history = run_solver(
        initial,
        geometry,
        Ma=0.7,
        alpha_deg=4.0,
        CFL=0.1,
        max_iter=1,
        tol=0.0,
        use_muscl=False,
        log_every=1,
    )
    checks = {
        "torch_imported": True,
        "geometry_shape_400_by_199_cells": tuple(geometry["area"].shape)
        == (400, 199),
        "geometry_area_positive": bool(torch.all(geometry["area"] > 0)),
        "one_step_state_finite": bool(torch.all(torch.isfinite(final))),
        "one_step_density_positive": float(final[..., 0].min()) > 0.0,
        "one_step_pressure_positive": float(final[..., 3].min()) > 0.0,
        "one_step_history_recorded": len(history["R_norm"]) == 1,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "torch_version": torch.__version__,
        "final_residual": history["R_norm"][-1] if history["R_norm"] else None,
        "rho_min": float(final[..., 0].min()),
        "p_min": float(final[..., 3].min()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="Run packaging checks without importing PyTorch.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = {
        "schema": "nnfoil-hybrid.verify-install.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "static": static_checks(),
        "runtime": None if args.static_only else runtime_checks(),
    }
    payload["status"] = (
        "passed"
        if payload["static"]["status"] == "passed"
        and (args.static_only or payload["runtime"]["status"] == "passed")
        else "failed"
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
