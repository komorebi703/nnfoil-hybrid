#!/usr/bin/env python3
"""Evaluate the 20 val_lhs cases for three seeds with the T04 metrics.

This is the reference-free NN-only baseline for T16 (R1-10/R2-5).  It runs on
CPU while the long T06 relabelling job owns the GPU.  Strategy-map refinement
results can later be joined to this file by case_id and seed.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluate_t09_multiseed_ood import (
    AGGREGATE_METRICS,
    ParametricFlowDataset,
    cell_areas_from_coordinates,
    evaluate_case,
    load_model,
    parse_checkpoint_spec,
    sha256_file,
    write_json_atomic,
)


VAL_LHS_CASES = [f"val_lhs_{index:03d}" for index in range(1, 21)]


def aggregate(per_seed: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for case_id in VAL_LHS_CASES:
        case_summary: dict[str, Any] = {}
        for metric in AGGREGATE_METRICS:
            values = np.asarray(
                [
                    seed_result["cases"][case_id]["flat_metrics"][metric]
                    for seed_result in per_seed.values()
                ],
                dtype=np.float64,
            )
            case_summary[metric] = {
                "mean": float(np.mean(values)),
                "sample_std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "values_by_seed": {
                    seed: float(
                        seed_result["cases"][case_id]["flat_metrics"][metric]
                    )
                    for seed, seed_result in per_seed.items()
                },
            }
        summary[case_id] = case_summary
    return summary


def validate_dataset(processed_root: Path) -> dict[str, Any]:
    import json

    meta_path = processed_root / "meta.json"
    grid_path = processed_root / "grid_info.pt"
    if not meta_path.is_file() or not grid_path.is_file():
        raise FileNotFoundError(
            f"processed dataset lacks meta.json or grid_info.pt: {processed_root}"
        )
    with meta_path.open("r", encoding="utf-8") as stream:
        meta = json.load(stream)
    records = {record["case_id"]: record for record in meta.get("cases", [])}
    missing = [case_id for case_id in VAL_LHS_CASES if case_id not in records]
    wrong_split = [
        case_id
        for case_id in VAL_LHS_CASES
        if case_id in records and records[case_id].get("split") != "val_lhs"
    ]
    if missing or wrong_split:
        raise RuntimeError(
            f"val_lhs dataset mismatch; missing={missing}, wrong_split={wrong_split}"
        )
    return {
        "processed_root": str(processed_root),
        "meta_sha256": sha256_file(meta_path),
        "grid_info_sha256": sha256_file(grid_path),
        "case_ids": VAL_LHS_CASES,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="SEED=PATH",
        help="Repeat once per seed.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    processed_root = args.processed_root.resolve()
    output_path = args.output.resolve()
    if output_path.exists():
        raise FileExistsError(
            f"Output exists and will not be overwritten: {output_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_specs = [parse_checkpoint_spec(spec) for spec in args.checkpoint]
    checkpoint_map = dict(checkpoint_specs)
    if len(checkpoint_map) != len(checkpoint_specs):
        raise ValueError("Checkpoint seed labels must be unique")
    if sorted(checkpoint_map) != [42, 123, 2024]:
        raise ValueError(
            f"T16 frozen seeds are [42, 123, 2024], got {sorted(checkpoint_map)}"
        )
    for checkpoint_path in checkpoint_map.values():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
    if args.torch_threads <= 0:
        raise ValueError("--torch-threads must be positive")

    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    dataset_provenance = validate_dataset(processed_root)
    dataset = ParametricFlowDataset(
        processed_root,
        split="val_lhs",
        device=device,
        preload_to_device=True,
    )
    if set(dataset.case_ids) != set(VAL_LHS_CASES):
        raise RuntimeError(
            f"Loaded val_lhs ids differ from frozen list: {dataset.case_ids}"
        )
    case_index = {
        case_id: dataset.case_ids.index(case_id) for case_id in VAL_LHS_CASES
    }
    coords = dataset.coords.detach().cpu().numpy()
    cell_area = cell_areas_from_coordinates(coords)
    x_wall = coords[:, 0, 0]
    y_wall = coords[:, 0, 1]

    started = time.time()
    per_seed: dict[str, Any] = {}
    checkpoint_provenance: dict[str, Any] = {}
    for seed in sorted(checkpoint_map):
        print(f"[SEED {seed}] loading {checkpoint_map[seed]}", flush=True)
        model, model_provenance = load_model(checkpoint_map[seed], device)
        checkpoint_provenance[str(seed)] = model_provenance
        cases: dict[str, Any] = {}
        for case_id in VAL_LHS_CASES:
            result = evaluate_case(
                model,
                dataset[case_index[case_id]],
                cell_area,
                x_wall,
                y_wall,
            )
            cases[case_id] = result
            print(
                f"  {case_id}: node_RMSE="
                f"{result['flat_metrics']['uniform_node_rmse']:.6e}, "
                f"area_RMSE="
                f"{result['flat_metrics']['area_weighted_cell_rmse']:.6e}",
                flush=True,
            )
        per_seed[str(seed)] = {"cases": cases}
        del model

    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete",
        "purpose": (
            "T16/R1-10/R2-5 three-seed NN-only evaluation on 20 val_lhs cases"
        ),
        "started_unix": started,
        "finished_unix": time.time(),
        "device": str(device),
        "torch_threads": args.torch_threads,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "dataset": dataset_provenance,
        "checkpoints": checkpoint_provenance,
        "metric_protocol": {
            "field": "T04 uniform-node, uniform-cell, and area-weighted-cell",
            "engineering": (
                "T04 full-wall/shock-foot Cp, deterministic shock position, "
                "pressure-only CL/CD"
            ),
            "sample_standard_deviation_ddof": 1,
        },
        "per_seed": per_seed,
        "summary_by_case": aggregate(per_seed),
    }
    payload["elapsed_seconds"] = payload["finished_unix"] - payload["started_unix"]
    write_json_atomic(output_path, payload)
    print(f"[OK] wrote {output_path}", flush=True)
    print(f"[OK] sha256={sha256_file(output_path)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
