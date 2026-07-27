#!/usr/bin/env python3
"""Run T10 matched-solver Pareto scans for nested N=25/50 models."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from run_t07_matched_pareto import (
    PROFILES,
    make_command,
    sha256_file,
    summarize_result,
    validate_result,
)
from run_t07_matched_training import load_json, write_json_atomic


SUBSET_MANIFEST = "T10_subset_manifest.json"
MATCHED_MANIFEST = "matched_dataset_manifest.json"
TRAINING_PROTOCOL = "T10_training_ablation_protocol.json"
SCAN_PROTOCOL = "T10_pareto_ablation_protocol.json"


def parse_dataset_specs(values: list[str]) -> dict[int, Path]:
    parsed: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset spec must be N=PATH, got {value!r}")
        size_raw, path_raw = value.split("=", 1)
        size = int(size_raw)
        if size in parsed:
            raise ValueError(f"Duplicate N={size}")
        parsed[size] = Path(path_raw).resolve()
    if not parsed:
        raise ValueError("No datasets supplied")
    return dict(sorted(parsed.items()))


def validate_dataset(root: Path, size: int) -> dict[str, Any]:
    subset_path = root / SUBSET_MANIFEST
    matched_path = root / MATCHED_MANIFEST
    for path in (subset_path, matched_path, root / "meta.json", root / "grid_info.pt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    subset = load_json(subset_path)
    matched = load_json(matched_path)
    if subset.get("status") != "complete" or matched.get("status") != "complete":
        raise RuntimeError(f"N={size}: incomplete dataset")
    if int(subset.get("train_size", -1)) != size:
        raise RuntimeError(f"N={size}: subset train size mismatch")
    if sha256_file(matched_path) != subset.get("output_matched_manifest_sha256"):
        raise RuntimeError(f"N={size}: matched manifest SHA mismatch")
    cases = matched.get("cases")
    if not isinstance(cases, dict):
        raise ValueError(f"N={size}: matched cases missing")
    required = set(PROFILES["wassing"]["case_ids"] + PROFILES["ood"]["case_ids"])
    missing = sorted(required - set(cases))
    wrong = sorted(
        value
        for value in required & set(cases)
        if cases[value].get("label_source") != "internal_solver_t06"
    )
    if missing or wrong:
        raise RuntimeError(
            f"N={size}: invalid evaluation labels; missing={missing}, non_internal={wrong}"
        )
    return {
        "root": str(root),
        "subset_manifest_sha256": sha256_file(subset_path),
        "matched_manifest_sha256": sha256_file(matched_path),
        "selected_train_case_ids": subset.get("selected_train_case_ids"),
        "t06_manifest_sha256": matched.get("t06_manifest_sha256"),
    }


def validate_training(
    training_root: Path,
    sizes: list[int],
    seeds: list[int],
) -> tuple[dict[str, Any], dict[tuple[int, int], Path]]:
    protocol_path = training_root / TRAINING_PROTOCOL
    if not protocol_path.is_file():
        raise FileNotFoundError(protocol_path)
    protocol = load_json(protocol_path)
    if protocol.get("status") != "complete":
        raise RuntimeError(
            f"T10 training status is {protocol.get('status')!r}, not 'complete'"
        )
    checkpoints: dict[tuple[int, int], Path] = {}
    for size in sizes:
        for seed in seeds:
            key = f"N{size}:seed_{seed}"
            run = protocol.get("runs", {}).get(key, {})
            if run.get("status") != "passed":
                raise RuntimeError(f"T10 training run {key} is not passed")
            checkpoint = training_root / f"N{size}" / f"seed_{seed}" / "best_model.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            actual = sha256_file(checkpoint)
            recorded = run.get("best_model.pt_sha256")
            if recorded and actual != recorded:
                raise RuntimeError(f"{key}: checkpoint SHA differs from protocol")
            checkpoints[(size, seed)] = checkpoint
    return protocol, checkpoints


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True, metavar="N=PATH")
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument(
        "--profiles",
        choices=tuple(PROFILES),
        nargs="+",
        default=list(PROFILES),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--pareto-script", type=Path, default=project_root / "hybrid_pareto_v2.py"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_roots = parse_dataset_specs(args.datasets)
    training_root = args.training_root.resolve()
    mesh_x = args.mesh_x.resolve()
    output_root = args.output_root.resolve()
    pareto_script = args.pareto_script.resolve()
    for path in (mesh_x, pareto_script):
        if not path.is_file():
            raise FileNotFoundError(path)

    datasets = {
        size: validate_dataset(root, size) for size, root in dataset_roots.items()
    }
    training, checkpoints = validate_training(
        training_root, list(dataset_roots), args.seeds
    )

    commands: dict[str, list[str]] = {}
    for size, processed_root in dataset_roots.items():
        for seed in args.seeds:
            for profile_name in args.profiles:
                key = f"N{size}:seed_{seed}:{profile_name}"
                commands[key] = make_command(
                    pareto_script=pareto_script,
                    processed_root=processed_root,
                    mesh_x=mesh_x,
                    checkpoint=checkpoints[(size, seed)],
                    output_dir=(
                        output_root
                        / f"N{size}"
                        / f"seed_{seed}"
                        / profile_name
                    ),
                    device=args.device,
                    profile=PROFILES[profile_name],
                )

    print("[OK] T10 Pareto preflight passed")
    for key, command in commands.items():
        print(f"  {key}: {subprocess.list2cmdline(command)}")
    if args.dry_run:
        return 0

    protocol_path = output_root / SCAN_PROTOCOL
    if output_root.exists():
        if not args.resume:
            raise FileExistsError(
                f"Output exists; pass --resume to use its protocol: {output_root}"
            )
        if not protocol_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without protocol: {protocol_path}"
            )
        protocol = load_json(protocol_path)
        if protocol.get("commands") != commands:
            raise RuntimeError("Resume command set differs from existing protocol")
    else:
        output_root.mkdir(parents=True)
        protocol = {
            "schema_version": 1,
            "status": "running",
            "purpose": "T10 N=25/50 matched-label/internal-solver Pareto ablation",
            "started_unix": time.time(),
            "sizes": list(dataset_roots),
            "seeds": args.seeds,
            "profiles": {name: PROFILES[name] for name in args.profiles},
            "datasets": {str(size): info for size, info in datasets.items()},
            "training_root": str(training_root),
            "training_protocol_sha256": sha256_file(
                training_root / TRAINING_PROTOCOL
            ),
            "training_source_sha256": training.get("source_sha256"),
            "mesh_x": str(mesh_x),
            "mesh_x_sha256": sha256_file(mesh_x),
            "pareto_script": str(pareto_script),
            "pareto_script_sha256": sha256_file(pareto_script),
            "driver_sha256": sha256_file(Path(__file__).resolve()),
            "python": {
                "executable": sys.executable,
                "version": sys.version,
                "platform": platform.platform(),
            },
            "commands": commands,
            "runs": {},
        }
        write_json_atomic(protocol_path, protocol)

    for size in dataset_roots:
        for seed in args.seeds:
            for profile_name in args.profiles:
                key = f"N{size}:seed_{seed}:{profile_name}"
                existing = protocol["runs"].get(key, {})
                if existing.get("status") == "passed":
                    validate_result(
                        Path(existing["result_path"]), PROFILES[profile_name]
                    )
                    print(f"[SKIP] {key} already passed")
                    continue

                output_dir = (
                    output_root / f"N{size}" / f"seed_{seed}" / profile_name
                )
                if output_dir.exists():
                    raise FileExistsError(
                        f"{key} output exists but is not passed; preserved: {output_dir}"
                    )
                output_dir.mkdir(parents=True)
                log_path = output_dir / "scan.log"
                started = time.time()
                protocol["runs"][key] = {
                    "status": "running",
                    "started_unix": started,
                    "output_dir": str(output_dir),
                    "log_path": str(log_path),
                    "checkpoint_sha256": sha256_file(checkpoints[(size, seed)]),
                    "subset_manifest_sha256": datasets[size][
                        "subset_manifest_sha256"
                    ],
                }
                write_json_atomic(protocol_path, protocol)

                print(f"[RUN] {key}; log={log_path}", flush=True)
                with log_path.open("w", encoding="utf-8", newline="\n") as log:
                    completed = subprocess.run(
                        commands[key],
                        cwd=pareto_script.parent,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )

                run = protocol["runs"][key]
                run["finished_unix"] = time.time()
                run["elapsed_seconds"] = run["finished_unix"] - started
                run["returncode"] = completed.returncode
                if completed.returncode != 0:
                    run["status"] = "failed"
                    protocol["status"] = "failed"
                    protocol["failed_run"] = key
                    write_json_atomic(protocol_path, protocol)
                    print(f"[FAIL] {key}; inspect {log_path}", file=sys.stderr)
                    return completed.returncode

                result_path = output_dir / "pareto_v2.json"
                payload = validate_result(result_path, PROFILES[profile_name])
                summary_path = output_dir / "matched_pareto_summary.json"
                write_json_atomic(summary_path, summarize_result(payload))
                run.update(
                    {
                        "status": "passed",
                        "result_path": str(result_path),
                        "result_sha256": sha256_file(result_path),
                        "summary_path": str(summary_path),
                        "summary_sha256": sha256_file(summary_path),
                    }
                )
                write_json_atomic(protocol_path, protocol)
                print(f"[OK] {key}", flush=True)

    protocol["status"] = "complete"
    protocol["finished_unix"] = time.time()
    protocol["elapsed_seconds"] = protocol["finished_unix"] - protocol["started_unix"]
    write_json_atomic(protocol_path, protocol)
    print(f"[OK] T10 Pareto ablation complete: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
