#!/usr/bin/env python3
"""Run the T07 matched-solver Pareto scans after matched-label training.

The wrapper deliberately reuses the unmodified hybrid_pareto_v2.py so the
refinement protocol is directly comparable with the submitted-paper scans.
It fixes the complete ten-case OOD list, validates dataset/model provenance,
runs each seed/profile in an isolated directory, and maintains an atomic,
resumable protocol manifest.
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


DATASET_MANIFEST = "matched_dataset_manifest.json"
TRAINING_PROTOCOL = "T07_training_protocol.json"
SCAN_PROTOCOL = "T07_pareto_protocol.json"

PROFILES: dict[str, dict[str, Any]] = {
    "wassing": {
        "case_ids": ["wassing_a", "wassing_b", "wassing_c", "wassing_d"],
        "K_steps": [0, 100, 1000, 5000, 10000],
        "CFL": 0.3,
        "use_muscl": True,
        "two_stage": True,
        "warmup_iter": 1000,
        "reference_protocol": "submitted-paper Wassing full scan",
    },
    "ood": {
        "case_ids": [
            "ood_highM_1",
            "ood_highM_2",
            "ood_highM_3",
            "ood_highM_4",
            "ood_highA_1",
            "ood_highA_2",
            "ood_highA_3",
            "ood_highA_4",
            "ood_lowM_1",
            "ood_lowM_2",
        ],
        "K_steps": [0, 50, 100, 200, 500, 1000, 2000],
        "CFL": 0.3,
        "use_muscl": True,
        "two_stage": False,
        "warmup_iter": 500,
        "reference_protocol": (
            "submitted-paper OOD full scan, with the case-list typo corrected "
            "to the ten cases declared in samples_list.csv"
        ),
    },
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def validate_dataset(processed_root: Path) -> dict[str, Any]:
    manifest_path = processed_root / DATASET_MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing matched dataset manifest: {manifest_path}")
    manifest = load_json(manifest_path)
    if manifest.get("status") != "complete":
        raise RuntimeError(
            f"Matched dataset status is {manifest.get('status')!r}, not 'complete'"
        )
    cases = manifest.get("cases")
    if not isinstance(cases, dict):
        raise ValueError("Matched dataset manifest 'cases' must be an object")

    required = set(PROFILES["wassing"]["case_ids"] + PROFILES["ood"]["case_ids"])
    missing = sorted(required - set(cases))
    wrong_source = sorted(
        case_id
        for case_id in required & set(cases)
        if cases[case_id].get("label_source") != "internal_solver_t06"
    )
    if missing or wrong_source:
        raise RuntimeError(
            f"Matched scan dataset invalid; missing={missing}, "
            f"non_internal_labels={wrong_source}"
        )
    return manifest


def validate_training(
    training_root: Path, seeds: list[int]
) -> tuple[dict[str, Any], dict[int, Path]]:
    protocol_path = training_root / TRAINING_PROTOCOL
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Missing T07 training protocol: {protocol_path}")
    protocol = load_json(protocol_path)
    if protocol.get("status") != "complete":
        raise RuntimeError(
            f"T07 training status is {protocol.get('status')!r}, not 'complete'"
        )

    checkpoints: dict[int, Path] = {}
    for seed in seeds:
        run = protocol.get("runs", {}).get(str(seed), {})
        if run.get("status") != "passed":
            raise RuntimeError(f"T07 seed {seed} is not marked passed")
        checkpoint = training_root / f"seed_{seed}" / "best_model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing seed-{seed} checkpoint: {checkpoint}")
        recorded_hash = run.get("best_model.pt_sha256")
        actual_hash = sha256_file(checkpoint)
        if recorded_hash and str(recorded_hash).lower() != actual_hash:
            raise RuntimeError(
                f"seed {seed} checkpoint SHA-256 differs from training protocol"
            )
        checkpoints[seed] = checkpoint
    return protocol, checkpoints


def make_command(
    pareto_script: Path,
    processed_root: Path,
    mesh_x: Path,
    checkpoint: Path,
    output_dir: Path,
    device: str,
    profile: dict[str, Any],
) -> list[str]:
    command = [
        sys.executable,
        str(pareto_script),
        "--processed_root",
        str(processed_root),
        "--xfile",
        str(mesh_x),
        "--nn_ckpt",
        str(checkpoint),
        "--case_ids",
        *profile["case_ids"],
        "--K_steps",
        *(str(value) for value in profile["K_steps"]),
        "--CFL",
        str(profile["CFL"]),
        "--warmup_iter",
        str(profile["warmup_iter"]),
        "--output",
        str(output_dir),
        "--device",
        device,
    ]
    if profile["use_muscl"]:
        command.append("--use_muscl")
    if profile["two_stage"]:
        command.append("--two_stage")
    return command


def validate_result(result_path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    payload = load_json(result_path)
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"{result_path}: missing results list")
    by_case = {result.get("case_id"): result for result in results}
    missing = [case_id for case_id in profile["case_ids"] if case_id not in by_case]
    errors = {
        case_id: by_case[case_id].get("error")
        for case_id in profile["case_ids"]
        if case_id in by_case and by_case[case_id].get("error")
    }
    if missing or errors:
        raise RuntimeError(
            f"{result_path}: missing cases={missing}, case errors={errors}"
        )

    expected_k = set(profile["K_steps"])
    incomplete: dict[str, list[int]] = {}
    for case_id in profile["case_ids"]:
        actual_k = {
            int(point["K"]) for point in by_case[case_id].get("nn_init", [])
        }
        missing_k = sorted(expected_k - actual_k)
        if missing_k:
            incomplete[case_id] = missing_k
    if incomplete:
        raise RuntimeError(f"{result_path}: incomplete NN-init K points={incomplete}")
    return payload


def summarize_result(payload: dict[str, Any]) -> dict[str, Any]:
    cases: dict[str, Any] = {}
    for result in payload["results"]:
        points = result["nn_init"]
        raw_nn_only = float(result["nn_only_rmse"])
        best = min(points, key=lambda point: point["rmse_total"])
        last = max(points, key=lambda point: point["K"])
        cases[result["case_id"]] = {
            "raw_nn_only_rmse": raw_nn_only,
            "projected_K0_rmse": float(
                next(point["rmse_total"] for point in points if point["K"] == 0)
            ),
            "best_refined_rmse": float(best["rmse_total"]),
            "best_K": int(best["K"]),
            "best_change_vs_raw_percent": (
                100.0 * (float(best["rmse_total"]) - raw_nn_only) / raw_nn_only
            ),
            "last_K": int(last["K"]),
            "last_rmse": float(last["rmse_total"]),
            "last_change_vs_raw_percent": (
                100.0 * (float(last["rmse_total"]) - raw_nn_only) / raw_nn_only
            ),
        }
    return {"cases": cases}


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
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
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print commands without starting scans.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing protocol, skipping passed seed/profile runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    training_root = args.training_root.resolve()
    mesh_x = args.mesh_x.resolve()
    output_root = args.output_root.resolve()
    pareto_script = args.pareto_script.resolve()

    dataset = validate_dataset(processed_root)
    training, checkpoints = validate_training(training_root, args.seeds)
    for path in (mesh_x, pareto_script):
        if not path.is_file():
            raise FileNotFoundError(path)

    commands: dict[str, list[str]] = {}
    for seed in args.seeds:
        for profile_name in args.profiles:
            key = f"seed_{seed}:{profile_name}"
            output_dir = output_root / f"seed_{seed}" / profile_name
            commands[key] = make_command(
                pareto_script,
                processed_root,
                mesh_x,
                checkpoints[seed],
                output_dir,
                args.device,
                PROFILES[profile_name],
            )

    print("[OK] T07 Pareto preflight passed")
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
                f"Cannot resume without existing protocol: {protocol_path}"
            )
        protocol = load_json(protocol_path)
        if protocol.get("commands") != commands:
            raise RuntimeError("Resume command set differs from existing protocol")
    else:
        output_root.mkdir(parents=True)
        protocol = {
            "schema_version": 1,
            "status": "running",
            "purpose": "T07 matched-label NN-init/internal-solver Pareto control",
            "started_unix": time.time(),
            "processed_root": str(processed_root),
            "matched_dataset_manifest_sha256": sha256_file(
                processed_root / DATASET_MANIFEST
            ),
            "t06_manifest_sha256": dataset.get("t06_manifest_sha256"),
            "training_root": str(training_root),
            "training_protocol_sha256": sha256_file(
                training_root / TRAINING_PROTOCOL
            ),
            "training_source_sha256": training.get("source_sha256"),
            "mesh_x": str(mesh_x),
            "mesh_x_sha256": sha256_file(mesh_x),
            "pareto_script": str(pareto_script),
            "pareto_script_sha256": sha256_file(pareto_script),
            "python": {
                "executable": sys.executable,
                "version": sys.version,
                "platform": platform.platform(),
            },
            "seeds": args.seeds,
            "profiles": {name: PROFILES[name] for name in args.profiles},
            "commands": commands,
            "runs": {},
        }
        write_json_atomic(protocol_path, protocol)

    for seed in args.seeds:
        for profile_name in args.profiles:
            key = f"seed_{seed}:{profile_name}"
            existing = protocol["runs"].get(key, {})
            if existing.get("status") == "passed":
                result_path = Path(existing["result_path"])
                validate_result(result_path, PROFILES[profile_name])
                print(f"[SKIP] {key} already passed")
                continue

            output_dir = output_root / f"seed_{seed}" / profile_name
            if output_dir.exists():
                raise FileExistsError(
                    f"{key} output exists but is not passed; preserved for "
                    f"inspection: {output_dir}"
                )
            output_dir.mkdir(parents=True)
            log_path = output_dir / "scan.log"
            started = time.time()
            protocol["runs"][key] = {
                "status": "running",
                "started_unix": started,
                "output_dir": str(output_dir),
                "log_path": str(log_path),
                "checkpoint_sha256": sha256_file(checkpoints[seed]),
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
                write_json_atomic(protocol_path, protocol)
                print(f"[FAIL] {key}; inspect {log_path}", file=sys.stderr)
                return completed.returncode

            result_path = output_dir / "pareto_v2.json"
            payload = validate_result(result_path, PROFILES[profile_name])
            summary = summarize_result(payload)
            summary_path = output_dir / "matched_pareto_summary.json"
            write_json_atomic(summary_path, summary)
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
    print(f"[OK] T07 matched Pareto scans complete: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
