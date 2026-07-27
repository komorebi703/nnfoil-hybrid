#!/usr/bin/env python3
"""Repeatable single-core SU2 wall-clock benchmark for T05."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def first_allowed_cpu() -> int | None:
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        return allowed[0] if allowed else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--su2-exe", required=True)
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--pin-cpu", action="store_true")
    args = parser.parse_args()

    su2_exe = Path(args.su2_exe).resolve()
    cfg_source = Path(args.cfg).resolve()
    mesh_source = Path(args.mesh).resolve()
    output_root = Path(args.output_root).resolve()
    for path in (su2_exe, cfg_source, mesh_source):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty timing directory: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    cfg_text = cfg_source.read_text(encoding="utf-8", errors="replace")
    mesh_match = re.search(
        r"(?im)^\s*MESH_FILENAME\s*=\s*(\S+)\s*$", cfg_text
    )
    if mesh_match is None:
        raise ValueError("MESH_FILENAME not found in cfg")
    cfg_mesh_name = Path(mesh_match.group(1)).name

    cpu = first_allowed_cpu() if args.pin_cpu else None
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    base_command = [str(su2_exe), cfg_source.name]
    if cpu is not None and shutil.which("taskset"):
        command = ["taskset", "-c", str(cpu), *base_command]
    else:
        command = base_command

    repetitions = []
    for repeat_index in range(1, args.repetitions + 1):
        run_dir = output_root / f"repeat_{repeat_index:02d}"
        run_dir.mkdir()
        cfg_path = run_dir / cfg_source.name
        shutil.copy2(cfg_source, cfg_path)
        mesh_link = run_dir / cfg_mesh_name
        mesh_link.symlink_to(mesh_source)
        log_path = run_dir / "su2_stdout_stderr.log"

        start_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        start = time.perf_counter()
        with log_path.open("wb") as log_stream:
            completed = subprocess.run(
                command,
                cwd=run_dir,
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed = time.perf_counter() - start
        end_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if completed.returncode != 0:
            raise RuntimeError(
                f"SU2 repeat {repeat_index} exited {completed.returncode}; "
                f"see {log_path}"
            )
        generated = sorted(
            path
            for path in run_dir.iterdir()
            if path.is_file() and path not in (cfg_path, log_path)
        )
        repetitions.append(
            {
                "repeat": repeat_index,
                "start_local": start_wall,
                "end_local": end_wall,
                "elapsed_seconds": elapsed,
                "returncode": completed.returncode,
                "log": file_record(log_path),
                "outputs": [file_record(path) for path in generated],
            }
        )

    raw = [record["elapsed_seconds"] for record in repetitions]
    output_hash_sets = [
        {
            Path(item["path"]).name: item["sha256"]
            for item in record["outputs"]
        }
        for record in repetitions
    ]
    result = {
        "protocol": {
            "clock": "time.perf_counter",
            "single_process": True,
            "thread_environment": {
                key: env[key]
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES",
                )
            },
            "cpu_affinity": cpu,
            "command": command,
            "setup_time_excluded": True,
            "filesystem_cache_not_flushed": True,
        },
        "environment": {
            "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "inputs": {
            "su2_executable": file_record(su2_exe),
            "cfg": file_record(cfg_source),
            "mesh": file_record(mesh_source),
        },
        "repetitions": repetitions,
        "summary": {
            "raw_seconds": raw,
            "mean_seconds": statistics.fmean(raw),
            "median_seconds": statistics.median(raw),
            "sample_std_seconds": (
                statistics.stdev(raw) if len(raw) > 1 else 0.0
            ),
            "min_seconds": min(raw),
            "max_seconds": max(raw),
            "all_output_hash_sets_identical": all(
                hashes == output_hash_sets[0] for hashes in output_hash_sets[1:]
            ),
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
