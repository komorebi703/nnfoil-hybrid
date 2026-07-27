#!/usr/bin/env python3
"""Run the T10 N=25/50 matched-label training ablation.

Every size/seed run calls the unmodified train_main.py with the exact frozen
T07 architecture and optimizer arguments.  The driver validates nested subset
provenance, records hashes, runs sequentially, and supports conservative resume
that skips only fully passed runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from run_t07_matched_training import (
    FROZEN_TRAINING_ARGS,
    load_json,
    sha256_file,
    training_command,
    write_json_atomic,
)


SUBSET_MANIFEST = "T10_subset_manifest.json"
MATCHED_MANIFEST = "matched_dataset_manifest.json"
PROTOCOL_FILENAME = "T10_training_ablation_protocol.json"
EXPECTED_EVAL_COUNTS = {"val_wassing": 4, "val_lhs": 20, "test_ood": 10}


def parse_dataset_specs(values: list[str]) -> dict[int, Path]:
    parsed: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Dataset spec must be N=PATH, got {value!r}")
        size_raw, path_raw = value.split("=", 1)
        size = int(size_raw)
        if size in parsed:
            raise ValueError(f"Duplicate dataset size N={size}")
        parsed[size] = Path(path_raw).resolve()
    if not parsed:
        raise ValueError("No T10 datasets supplied")
    return dict(sorted(parsed.items()))


def validate_dataset(root: Path, expected_size: int) -> dict[str, Any]:
    subset_path = root / SUBSET_MANIFEST
    matched_path = root / MATCHED_MANIFEST
    meta_path = root / "meta.json"
    for path in (subset_path, matched_path, meta_path, root / "grid_info.pt"):
        if not path.is_file():
            raise FileNotFoundError(path)

    subset = load_json(subset_path)
    matched = load_json(matched_path)
    meta = load_json(meta_path)
    if subset.get("status") != "complete" or matched.get("status") != "complete":
        raise RuntimeError(f"N={expected_size}: incomplete dataset manifest")
    if int(subset.get("train_size", -1)) != expected_size:
        raise RuntimeError(f"N={expected_size}: subset train_size mismatch")
    if int(matched.get("train_size", -1)) != expected_size:
        raise RuntimeError(f"N={expected_size}: matched train_size mismatch")
    if sha256_file(meta_path) != subset.get("output_meta_sha256"):
        raise RuntimeError(f"N={expected_size}: meta SHA differs from subset manifest")
    if sha256_file(matched_path) != subset.get("output_matched_manifest_sha256"):
        raise RuntimeError(
            f"N={expected_size}: matched manifest SHA differs from subset manifest"
        )

    records = list(meta.get("cases", []))
    counts = Counter(str(record["split"]) for record in records)
    if counts.get("train") != expected_size:
        raise RuntimeError(
            f"N={expected_size}: metadata has {counts.get('train')} train cases"
        )
    for split, count in EXPECTED_EVAL_COUNTS.items():
        if counts.get(split) != count:
            raise RuntimeError(
                f"N={expected_size}: metadata has {counts.get(split)} {split} cases"
            )
    selected = list(subset.get("selected_train_case_ids", []))
    if len(selected) != expected_size or len(set(selected)) != expected_size:
        raise RuntimeError(f"N={expected_size}: selected case list is invalid")

    cases = matched.get("cases")
    if not isinstance(cases, dict):
        raise ValueError(f"N={expected_size}: matched cases are missing")
    problems: list[str] = []
    for record in records:
        value = str(record["case_id"])
        split = str(record["split"])
        expected_source = (
            "internal_solver_t06"
            if split in ("train", "val_wassing", "test_ood")
            else "original_su2"
        )
        if record.get("label_source") != expected_source:
            problems.append(f"{value}: metadata label source mismatch")
        entry = cases.get(value)
        if not isinstance(entry, dict) or entry.get("label_source") != expected_source:
            problems.append(f"{value}: matched manifest label source mismatch")
        if not (root / record["pt_path"]).is_file():
            problems.append(f"{value}: dataset file missing")
    if problems:
        raise RuntimeError(
            f"N={expected_size}: dataset validation failed:\n"
            + "\n".join(f"  - {problem}" for problem in problems[:30])
        )
    return {
        "root": str(root),
        "subset": subset,
        "subset_manifest_sha256": sha256_file(subset_path),
        "matched_manifest_sha256": sha256_file(matched_path),
        "meta_sha256": sha256_file(meta_path),
        "selected_train_case_ids": selected,
    }


def validate_nesting(datasets: dict[int, dict[str, Any]]) -> None:
    sizes = sorted(datasets)
    for smaller, larger in zip(sizes, sizes[1:]):
        small_ids = set(datasets[smaller]["selected_train_case_ids"])
        large_ids = set(datasets[larger]["selected_train_case_ids"])
        if not small_ids < large_ids:
            raise RuntimeError(
                f"T10 subsets are not strictly nested: N={smaller} !< N={larger}"
            )
        small_order = datasets[smaller]["subset"].get("selection_order")
        large_order = datasets[larger]["subset"].get("selection_order")
        if small_order != large_order:
            raise RuntimeError(
                f"T10 selection order differs between N={smaller} and N={larger}"
            )


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        metavar="N=PATH",
        help="Nested T10 processed views, e.g. 25=/path/N25 50=/path/N50.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--train-script", type=Path, default=project_root / "train_main.py"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_roots = parse_dataset_specs(args.datasets)
    output_root = args.output_root.resolve()
    train_script = args.train_script.resolve()
    project_root = train_script.parent

    datasets = {
        size: validate_dataset(root, size) for size, root in dataset_roots.items()
    }
    validate_nesting(datasets)

    source_files = [
        train_script,
        project_root / "dataset.py",
        project_root / "model.py",
        project_root / "losses.py",
        Path(__file__).resolve(),
    ]
    missing = [path for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing frozen training source(s): {missing}")

    commands: dict[str, list[str]] = {}
    for size, root in dataset_roots.items():
        for seed in args.seeds:
            key = f"N{size}:seed_{seed}"
            commands[key] = training_command(
                python_executable=sys.executable,
                train_script=train_script,
                processed_root=root,
                output_dir=output_root / f"N{size}" / f"seed_{seed}",
                seed=seed,
                device=args.device,
            )

    print("[OK] T10 training preflight passed")
    print(
        "  only intended experimental variable: nested matched-label train size; "
        f"frozen args={json.dumps(FROZEN_TRAINING_ARGS, sort_keys=True)}"
    )
    for size, info in datasets.items():
        print(
            f"  N={size}: subset_sha256={info['subset_manifest_sha256']}, "
            f"matched_sha256={info['matched_manifest_sha256']}"
        )
    for key, command in commands.items():
        print(f"  {key}: {subprocess.list2cmdline(command)}")
    if args.dry_run:
        return 0

    protocol_path = output_root / PROTOCOL_FILENAME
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
            "purpose": "T10 nested N=25/50 matched-label training ablation",
            "started_unix": time.time(),
            "sizes": list(dataset_roots),
            "seeds": args.seeds,
            "device": args.device,
            "datasets": {
                str(size): {
                    key: value
                    for key, value in info.items()
                    if key != "subset"
                }
                for size, info in datasets.items()
            },
            "selection_algorithm": next(
                iter(datasets.values())
            )["subset"].get("selection_algorithm"),
            "frozen_training_args": FROZEN_TRAINING_ARGS,
            "source_sha256": {
                path.name: sha256_file(path) for path in source_files
            },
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
            key = f"N{size}:seed_{seed}"
            existing = protocol["runs"].get(key, {})
            if existing.get("status") == "passed":
                output_dir = output_root / f"N{size}" / f"seed_{seed}"
                for filename in ("config.json", "best_model.pt", "eval_summary.json"):
                    artifact = output_dir / filename
                    if not artifact.is_file():
                        raise FileNotFoundError(artifact)
                    recorded = existing.get(f"{filename}_sha256")
                    if recorded and sha256_file(artifact) != recorded:
                        raise RuntimeError(f"{key}: {filename} SHA mismatch on resume")
                print(f"[SKIP] {key} already passed")
                continue

            output_dir = output_root / f"N{size}" / f"seed_{seed}"
            if output_dir.exists():
                raise FileExistsError(
                    f"{key} output exists but is not passed; preserved: {output_dir}"
                )
            output_dir.mkdir(parents=True)
            log_path = output_dir / "train.log"
            started = time.time()
            protocol["runs"][key] = {
                "status": "running",
                "started_unix": started,
                "output_dir": str(output_dir),
                "log_path": str(log_path),
                "subset_manifest_sha256": datasets[size][
                    "subset_manifest_sha256"
                ],
            }
            write_json_atomic(protocol_path, protocol)

            print(f"[RUN] {key}; log={log_path}", flush=True)
            with log_path.open("w", encoding="utf-8", newline="\n") as log:
                completed = subprocess.run(
                    commands[key],
                    cwd=project_root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

            run = protocol["runs"][key]
            run["finished_unix"] = time.time()
            run["elapsed_seconds"] = run["finished_unix"] - started
            run["returncode"] = completed.returncode
            run["status"] = "passed" if completed.returncode == 0 else "failed"
            if completed.returncode == 0:
                for filename in ("config.json", "best_model.pt", "eval_summary.json"):
                    artifact = output_dir / filename
                    if not artifact.is_file():
                        raise RuntimeError(
                            f"{key} returned 0 but is missing {artifact}"
                        )
                    run[f"{filename}_sha256"] = sha256_file(artifact)
            write_json_atomic(protocol_path, protocol)

            if completed.returncode != 0:
                protocol["status"] = "failed"
                protocol["failed_run"] = key
                write_json_atomic(protocol_path, protocol)
                print(f"[FAIL] {key}; inspect {log_path}", file=sys.stderr)
                return completed.returncode
            print(f"[OK] {key}", flush=True)

    protocol["status"] = "complete"
    protocol["finished_unix"] = time.time()
    protocol["elapsed_seconds"] = protocol["finished_unix"] - protocol["started_unix"]
    write_json_atomic(protocol_path, protocol)
    print(f"[OK] T10 training ablation complete: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
