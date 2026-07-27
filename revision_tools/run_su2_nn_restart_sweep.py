#!/usr/bin/env python3
"""Run independent SU2 refinements from one NN ASCII restart."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_config(
    base_cfg: Path,
    mesh: Path,
    iterations: int,
    output_cfg: Path,
) -> None:
    replacements = {
        "MESH_FILENAME": str(mesh.resolve()),
        "RESTART_SOL": "YES",
        "READ_BINARY_RESTART": "NO",
        "SOLUTION_FILENAME": "solution_nn",
        "ITER": str(iterations),
        "CONV_RESIDUAL_MINVAL": "-20.0",
        "CONV_STARTITER": str(iterations + 1000),
        "OUTPUT_FILES": "(RESTART_ASCII, SURFACE_CSV)",
        "OUTPUT_WRT_FREQ": str(iterations),
        "RESTART_FILENAME": "restart_refined",
        "CONV_FILENAME": "history_refined",
        "SURFACE_FILENAME": "surface_refined",
        "SCREEN_WRT_FREQ_INNER": str(max(1, iterations // 10)),
    }
    text = base_cfg.read_text(encoding="utf-8")
    seen: set[str] = set()
    output_lines = []
    pattern = re.compile(r"^(\s*)([A-Z][A-Z0-9_]*)\s*=.*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match and match.group(2) in replacements:
            key = match.group(2)
            output_lines.append(f"{key}= {replacements[key]}")
            seen.add(key)
        else:
            output_lines.append(line)
    for key in sorted(set(replacements) - seen):
        output_lines.append(f"{key}= {replacements[key]}")
    output_cfg.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def parse_last_history_row(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        rows = list(reader)
    if not rows:
        raise ValueError(f"no history rows in {path}")
    return {
        key.strip().strip('"'): value.strip()
        for key, value in rows[-1].items()
        if key is not None
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-cfg", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--su2-cfd", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", required=True)
    args = parser.parse_args()

    checkpoints = sorted(set(args.checkpoints))
    if not checkpoints or checkpoints[0] <= 0:
        raise ValueError("all checkpoints must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "running",
        "base_cfg": str(args.base_cfg.resolve()),
        "mesh": str(args.mesh.resolve()),
        "solution": {
            "path": str(args.solution.resolve()),
            "sha256": sha256(args.solution),
        },
        "su2_cfd": str(args.su2_cfd.resolve()),
        "checkpoints": checkpoints,
        "runs": [],
    }

    for checkpoint in checkpoints:
        run_dir = args.output_root / f"K_{checkpoint:05d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        solution_link = run_dir / "solution_nn.csv"
        if solution_link.exists() or solution_link.is_symlink():
            solution_link.unlink()
        os.symlink(args.solution.resolve(), solution_link)
        cfg_path = run_dir / "run.cfg"
        write_config(args.base_cfg, args.mesh, checkpoint, cfg_path)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        start = time.perf_counter()
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            completed = subprocess.run(
                [str(args.su2_cfd), cfg_path.name],
                cwd=run_dir,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        elapsed = time.perf_counter() - start
        history_path = run_dir / "history_refined.csv"
        restart_path = run_dir / "restart_refined.csv"
        surface_path = run_dir / "surface_refined.csv"
        run_record = {
            "requested_iterations": checkpoint,
            "returncode": completed.returncode,
            "wall_time_seconds": elapsed,
            "run_dir": str(run_dir),
            "stderr_bytes": stderr_path.stat().st_size,
            "history_exists": history_path.is_file(),
            "restart_exists": restart_path.is_file(),
            "surface_exists": surface_path.is_file(),
        }
        if history_path.is_file():
            run_record["last_history_row"] = parse_last_history_row(history_path)
        if restart_path.is_file():
            run_record["restart_sha256"] = sha256(restart_path)
        manifest["runs"].append(run_record)
        manifest_path = args.output_root / "sweep_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            manifest["status"] = "failed"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            raise SystemExit(completed.returncode)

    manifest["status"] = "passed"
    manifest["total_wall_time_seconds"] = sum(
        run["wall_time_seconds"] for run in manifest["runs"]
    )
    (args.output_root / "sweep_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
