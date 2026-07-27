#!/usr/bin/env python3
"""Run T07 matched-label training with the frozen historical configuration.

This wrapper deliberately calls the unmodified train_main.py.  It verifies the
dataset provenance, records code/data hashes, and passes every architecture and
optimizer option explicitly so the only intended experimental change is the
training/evaluation label source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROVENANCE_FILENAME = "matched_dataset_manifest.json"
MATCHED_SPLITS = ("train", "val_wassing", "test_ood")
EXPECTED_MATCHED_COUNTS = {"train": 100, "val_wassing": 4, "test_ood": 10}
FROZEN_TRAINING_ARGS = {
    "hidden_dim": 128,
    "n_layers": 5,
    "fourier_features": 128,
    "fourier_sigma": 1.0,
    "batch_size": 16,
    "adam_iter": 10000,
    "lr": 1e-3,
    "lr_min": 1e-5,
    "lbfgs_iter": 300,
    "lbfgs_max_iter": 20,
    "lbfgs_history_size": 100,
    "lbfgs_batch_size": 8,
    "eval_every": 500,
    "log_every": 100,
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temp_path, path)


def validate_dataset(processed_root: Path) -> dict[str, Any]:
    provenance_path = processed_root / PROVENANCE_FILENAME
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Missing dataset provenance: {provenance_path}")
    provenance = load_json(provenance_path)
    if provenance.get("status") != "complete":
        raise RuntimeError(
            f"Dataset provenance status is {provenance.get('status')!r}, not 'complete'"
        )
    cases = provenance.get("cases")
    if not isinstance(cases, dict):
        raise ValueError("Dataset provenance 'cases' must be an object")

    problems: list[str] = []
    for split, expected in EXPECTED_MATCHED_COUNTS.items():
        matched = [
            case_id
            for case_id, record in cases.items()
            if record.get("split") == split
            and record.get("label_source") == "internal_solver_t06"
        ]
        if len(matched) != expected:
            problems.append(
                f"{split}: {len(matched)} internal-solver labels, expected {expected}"
            )
    for case_id, record in cases.items():
        if record.get("split") in MATCHED_SPLITS:
            if record.get("label_source") != "internal_solver_t06":
                problems.append(
                    f"{case_id}: split {record.get('split')} is not internally labelled"
                )
            label_path = processed_root / record["pt_path"]
            if not label_path.is_file():
                problems.append(f"{case_id}: dataset label is missing: {label_path}")

    if problems:
        raise RuntimeError(
            "T07 dataset validation failed:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )
    return provenance


def training_command(
    python_executable: str,
    train_script: Path,
    processed_root: Path,
    output_dir: Path,
    seed: int,
    device: str,
) -> list[str]:
    args = [
        python_executable,
        str(train_script),
        "--processed_root",
        str(processed_root),
        "--output",
        str(output_dir),
        "--device",
        device,
        "--seed",
        str(seed),
    ]
    for key, value in FROZEN_TRAINING_ARGS.items():
        args.extend([f"--{key}", str(value)])
    return args


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--train-script", type=Path, default=project_root / "train_main.py"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print commands without creating output or starting training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    output_root = args.output_root.resolve()
    train_script = args.train_script.resolve()
    project_root = train_script.parent

    provenance = validate_dataset(processed_root)
    source_files = [
        train_script,
        project_root / "dataset.py",
        project_root / "model.py",
        project_root / "losses.py",
    ]
    missing = [path for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing frozen training source(s): {missing}")

    commands = {
        str(seed): training_command(
            python_executable=sys.executable,
            train_script=train_script,
            processed_root=processed_root,
            output_dir=output_root / f"seed_{seed}",
            seed=seed,
            device=args.device,
        )
        for seed in args.seeds
    }
    print("[OK] T07 preflight passed")
    print(
        "  matched labels: train=100, val_wassing=4, test_ood=10; "
        "val_lhs remains an explicitly marked SU2 diagnostic"
    )
    for seed, command in commands.items():
        print(f"  seed {seed}: {subprocess.list2cmdline(command)}")
    if args.dry_run:
        return 0

    if output_root.exists():
        raise FileExistsError(
            f"Output root already exists and will not be overwritten: {output_root}"
        )
    output_root.mkdir(parents=True)

    protocol: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "purpose": "T07 same-architecture retraining on T06 internal-solver labels",
        "started_unix": time.time(),
        "processed_root": str(processed_root),
        "dataset_provenance_path": str(
            processed_root / PROVENANCE_FILENAME
        ),
        "dataset_provenance_sha256": sha256_file(
            processed_root / PROVENANCE_FILENAME
        ),
        "t06_manifest_sha256": provenance.get("t06_manifest_sha256"),
        "seeds": args.seeds,
        "device": args.device,
        "frozen_training_args": FROZEN_TRAINING_ARGS,
        "source_sha256": {
            path.name: sha256_file(path) for path in source_files
        },
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "scientific_scope_note": provenance.get("scientific_scope_note"),
        "commands": commands,
        "runs": {},
    }
    protocol_path = output_root / "T07_training_protocol.json"
    write_json_atomic(protocol_path, protocol)

    for seed in args.seeds:
        output_dir = output_root / f"seed_{seed}"
        output_dir.mkdir()
        log_path = output_dir / "train.log"
        command = commands[str(seed)]
        run_start = time.time()
        protocol["runs"][str(seed)] = {
            "status": "running",
            "started_unix": run_start,
            "output_dir": str(output_dir),
            "log_path": str(log_path),
        }
        write_json_atomic(protocol_path, protocol)

        print(f"[RUN] seed {seed}; log={log_path}", flush=True)
        with log_path.open("w", encoding="utf-8", newline="\n") as log_stream:
            completed = subprocess.run(
                command,
                cwd=project_root,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        run_record = protocol["runs"][str(seed)]
        run_record["finished_unix"] = time.time()
        run_record["elapsed_seconds"] = run_record["finished_unix"] - run_start
        run_record["returncode"] = completed.returncode
        run_record["status"] = "passed" if completed.returncode == 0 else "failed"
        if completed.returncode == 0:
            for filename in ("config.json", "best_model.pt", "eval_summary.json"):
                artifact = output_dir / filename
                if not artifact.is_file():
                    raise RuntimeError(
                        f"seed {seed} returned 0 but is missing {artifact}"
                    )
                run_record[f"{filename}_sha256"] = sha256_file(artifact)
        write_json_atomic(protocol_path, protocol)

        if completed.returncode != 0:
            protocol["status"] = "failed"
            protocol["failed_seed"] = seed
            write_json_atomic(protocol_path, protocol)
            print(
                f"[FAIL] seed {seed} returned {completed.returncode}; inspect {log_path}",
                file=sys.stderr,
            )
            return completed.returncode
        print(f"[OK] seed {seed} completed", flush=True)

    protocol["status"] = "complete"
    protocol["finished_unix"] = time.time()
    protocol["elapsed_seconds"] = protocol["finished_unix"] - protocol["started_unix"]
    write_json_atomic(protocol_path, protocol)
    print(f"[OK] T07 training complete: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
