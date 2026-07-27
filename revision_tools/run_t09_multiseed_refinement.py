#!/usr/bin/env python3
"""Run and summarize the three-seed, ten-case T09 NN-init K sweeps.

The submitted-paper OOD protocol is preserved: second-order MUSCL,
CFL=0.3, and K={0,50,100,200,500,1000,2000}.  Freestream-init is
deterministic and therefore skipped here instead of being repeated per seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SEEDS = [42, 123, 2024]
CASE_IDS = [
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
]
K_STEPS = [0, 50, 100, 200, 500, 1000, 2000]
PROTOCOL_NAME = "T09_refinement_protocol.json"
SUMMARY_NAME = "T09_refinement_summary.json"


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


def parse_checkpoint_spec(specification: str) -> tuple[int, Path]:
    try:
        seed_text, path_text = specification.split("=", 1)
        seed = int(seed_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "checkpoint must have form SEED=/absolute/path/best_model.pt"
        ) from exc
    return seed, Path(path_text).expanduser().resolve()


def validate_dataset(processed_root: Path) -> dict[str, Any]:
    meta_path = processed_root / "meta.json"
    grid_path = processed_root / "grid_info.pt"
    if not meta_path.is_file() or not grid_path.is_file():
        raise FileNotFoundError(f"Incomplete processed dataset: {processed_root}")
    meta = load_json(meta_path)
    records = {record["case_id"]: record for record in meta.get("cases", [])}
    missing = [case_id for case_id in CASE_IDS if case_id not in records]
    wrong_split = [
        case_id
        for case_id in CASE_IDS
        if case_id in records and records[case_id].get("split") != "test_ood"
    ]
    if missing or wrong_split:
        raise RuntimeError(
            f"OOD dataset mismatch; missing={missing}, wrong_split={wrong_split}"
        )
    return {
        "processed_root": str(processed_root),
        "meta_sha256": sha256_file(meta_path),
        "grid_info_sha256": sha256_file(grid_path),
        "case_ids": CASE_IDS,
    }


def validate_checkpoints(specifications: list[str]) -> dict[int, dict[str, Any]]:
    parsed = [parse_checkpoint_spec(specification) for specification in specifications]
    paths = dict(parsed)
    if len(paths) != len(parsed) or sorted(paths) != SEEDS:
        raise ValueError(f"Exactly one checkpoint is required for seeds {SEEDS}")
    output: dict[int, dict[str, Any]] = {}
    for seed, checkpoint in paths.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        config = checkpoint.parent / "config.json"
        if not config.is_file():
            raise FileNotFoundError(config)
        config_payload = load_json(config)
        actual_seed = int(config_payload.get("seed", -1))
        if actual_seed != seed:
            raise RuntimeError(
                f"seed label {seed} disagrees with {config}: {actual_seed}"
            )
        output[seed] = {
            "path": checkpoint,
            "sha256": sha256_file(checkpoint),
            "config_path": config,
            "config_sha256": sha256_file(config),
        }
    return output


def make_command(
    pareto_script: Path,
    processed_root: Path,
    mesh_x: Path,
    checkpoint: Path,
    output_dir: Path,
    device: str,
) -> list[str]:
    return [
        sys.executable,
        str(pareto_script),
        "--processed_root",
        str(processed_root),
        "--xfile",
        str(mesh_x),
        "--nn_ckpt",
        str(checkpoint),
        "--case_ids",
        *CASE_IDS,
        "--K_steps",
        *(str(value) for value in K_STEPS),
        "--CFL",
        "0.3",
        "--use_muscl",
        "--skip_freestream",
        "--output",
        str(output_dir),
        "--device",
        device,
    ]


def validate_seed_result(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError(f"{path}: no results list")
    by_case = {result.get("case_id"): result for result in results}
    missing = [case_id for case_id in CASE_IDS if case_id not in by_case]
    errors = {
        case_id: by_case[case_id].get("error")
        for case_id in CASE_IDS
        if case_id in by_case and by_case[case_id].get("error")
    }
    incomplete: dict[str, list[int]] = {}
    for case_id in CASE_IDS:
        if case_id not in by_case or by_case[case_id].get("error"):
            continue
        actual = {int(point["K"]) for point in by_case[case_id]["nn_init"]}
        missing_k = sorted(set(K_STEPS) - actual)
        if missing_k:
            incomplete[case_id] = missing_k
    if missing or errors or incomplete:
        raise RuntimeError(
            f"{path}: missing={missing}, errors={errors}, incomplete_K={incomplete}"
        )
    return payload


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize(seed_payloads: dict[int, dict[str, Any]]) -> dict[str, Any]:
    indexed = {
        seed: {result["case_id"]: result for result in payload["results"]}
        for seed, payload in seed_payloads.items()
    }
    cases: dict[str, Any] = {}
    for case_id in CASE_IDS:
        per_seed: dict[str, Any] = {}
        for seed in SEEDS:
            result = indexed[seed][case_id]
            points = {int(point["K"]): point for point in result["nn_init"]}
            raw = float(result["nn_only_rmse"])
            refined = [points[k] for k in K_STEPS if k > 0]
            best = min(refined, key=lambda point: float(point["rmse_total"]))
            last = points[max(K_STEPS)]
            best_rmse = float(best["rmse_total"])
            last_rmse = float(last["rmse_total"])
            u_shape = (
                int(best["K"]) < max(K_STEPS)
                and last_rmse > 1.01 * best_rmse
                and best_rmse < raw
            )
            per_seed[str(seed)] = {
                "raw_nn_only_rmse": raw,
                "projected_K0_rmse": float(points[0]["rmse_total"]),
                "best_refined_K": int(best["K"]),
                "best_refined_rmse": best_rmse,
                "best_ratio_to_raw": best_rmse / raw,
                "max_K_rmse": last_rmse,
                "max_K_ratio_to_raw": last_rmse / raw,
                "best_improves_raw": best_rmse < raw,
                "max_K_improves_raw": last_rmse < raw,
                "u_shape_1pct_definition": u_shape,
                "points": {
                    str(k): {
                        metric: float(points[k][metric])
                        for metric in (
                            "rmse_total",
                            "cp_wall_rmse",
                            "mach_rmse",
                        )
                    }
                    for k in K_STEPS
                },
            }

        by_k: dict[str, Any] = {}
        for k in K_STEPS:
            by_k[str(k)] = {
                metric: mean_std(
                    [
                        per_seed[str(seed)]["points"][str(k)][metric]
                        for seed in SEEDS
                    ]
                )
                for metric in ("rmse_total", "cp_wall_rmse", "mach_rmse")
            }
        raw_values = [
            per_seed[str(seed)]["raw_nn_only_rmse"] for seed in SEEDS
        ]
        cases[case_id] = {
            "raw_nn_only_rmse": mean_std(raw_values),
            "metrics_by_K": by_k,
            "best_K_by_seed": {
                str(seed): per_seed[str(seed)]["best_refined_K"] for seed in SEEDS
            },
            "n_seeds_best_improves_raw": sum(
                per_seed[str(seed)]["best_improves_raw"] for seed in SEEDS
            ),
            "n_seeds_max_K_improves_raw": sum(
                per_seed[str(seed)]["max_K_improves_raw"] for seed in SEEDS
            ),
            "n_seeds_u_shape_1pct": sum(
                per_seed[str(seed)]["u_shape_1pct_definition"] for seed in SEEDS
            ),
            "per_seed": per_seed,
        }
    return {
        "schema_version": 1,
        "status": "complete",
        "definitions": {
            "raw_nn_only": "direct network output before node-to-cell projection",
            "projected_K0": "solver-grid initialization mapped back to nodes",
            "best_refined": "minimum RMSE among K>0 requested checkpoints",
            "u_shape_1pct": (
                "best K is interior, best refined RMSE improves raw NN-only, "
                "and RMSE at K=2000 is >1% above the best"
            ),
            "sample_standard_deviation_ddof": 1,
        },
        "cases": cases,
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--mesh-x", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="SEED=PATH"
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--pareto-script", type=Path, default=project_root / "hybrid_pareto_v2.py"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    mesh_x = args.mesh_x.resolve()
    output_root = args.output_root.resolve()
    pareto_script = args.pareto_script.resolve()
    dataset = validate_dataset(processed_root)
    checkpoints = validate_checkpoints(args.checkpoint)
    for path in (mesh_x, pareto_script):
        if not path.is_file():
            raise FileNotFoundError(path)

    commands = {
        str(seed): make_command(
            pareto_script,
            processed_root,
            mesh_x,
            checkpoints[seed]["path"],
            output_root / f"seed_{seed}",
            args.device,
        )
        for seed in SEEDS
    }
    print("[OK] T09 refinement preflight passed")
    for seed, command in commands.items():
        print(f"  seed {seed}: {subprocess.list2cmdline(command)}")
    if args.dry_run:
        return 0

    protocol_path = output_root / PROTOCOL_NAME
    if output_root.exists():
        if not args.resume:
            raise FileExistsError(f"Output exists; use --resume: {output_root}")
        protocol = load_json(protocol_path)
        if protocol.get("commands") != commands:
            raise RuntimeError("Resume command set differs from protocol")
    else:
        output_root.mkdir(parents=True)
        protocol = {
            "schema_version": 1,
            "status": "running",
            "purpose": "T09/R1-8 three-seed NN-init OOD K sweeps",
            "started_unix": time.time(),
            "dataset": dataset,
            "mesh_x": str(mesh_x),
            "mesh_x_sha256": sha256_file(mesh_x),
            "checkpoints": {
                str(seed): {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in record.items()
                }
                for seed, record in checkpoints.items()
            },
            "pareto_script": str(pareto_script),
            "pareto_script_sha256": sha256_file(pareto_script),
            "protocol": {
                "case_ids": CASE_IDS,
                "K_steps": K_STEPS,
                "CFL": 0.3,
                "use_muscl": True,
                "skip_freestream": True,
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "device": args.device,
            },
            "commands": commands,
            "runs": {},
        }
        write_json_atomic(protocol_path, protocol)

    seed_payloads: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        key = str(seed)
        existing = protocol["runs"].get(key, {})
        if existing.get("status") == "passed":
            result_path = Path(existing["result_path"])
            seed_payloads[seed] = validate_seed_result(result_path)
            print(f"[SKIP] seed {seed} already passed")
            continue
        output_dir = output_root / f"seed_{seed}"
        if output_dir.exists():
            raise FileExistsError(
                f"Unfinished output preserved for inspection: {output_dir}"
            )
        output_dir.mkdir(parents=True)
        log_path = output_dir / "scan.log"
        started = time.time()
        protocol["runs"][key] = {
            "status": "running",
            "started_unix": started,
            "log_path": str(log_path),
        }
        write_json_atomic(protocol_path, protocol)
        print(f"[RUN] seed {seed}; log={log_path}", flush=True)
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
            return completed.returncode
        result_path = output_dir / "pareto_v2.json"
        seed_payloads[seed] = validate_seed_result(result_path)
        run.update(
            {
                "status": "passed",
                "result_path": str(result_path),
                "result_sha256": sha256_file(result_path),
            }
        )
        write_json_atomic(protocol_path, protocol)

    summary = summarize(seed_payloads)
    summary_path = output_root / SUMMARY_NAME
    write_json_atomic(summary_path, summary)
    protocol.update(
        {
            "status": "complete",
            "finished_unix": time.time(),
            "summary_path": str(summary_path),
            "summary_sha256": sha256_file(summary_path),
        }
    )
    protocol["elapsed_seconds"] = (
        protocol["finished_unix"] - protocol["started_unix"]
    )
    write_json_atomic(protocol_path, protocol)
    print(f"[OK] T09 refinement complete: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
