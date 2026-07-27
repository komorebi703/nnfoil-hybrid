#!/usr/bin/env python3
"""Generate and postprocess the frozen 6x5 SU2 reference grid for T16."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent


def discover_project_root() -> Path:
    for candidate in (SCRIPT_DIR.parent, *SCRIPT_DIR.parents):
        if (candidate / "run_su2_batch.py").is_file():
            return candidate
        nested = candidate / "data_generation"
        if (nested / "run_su2_batch.py").is_file():
            return nested
    raise FileNotFoundError("Could not locate run_su2_batch.py")


PROJECT_ROOT = discover_project_root()
sys.path.insert(0, str(PROJECT_ROOT))

import postprocess_su2 as post  # noqa: E402
import run_su2_batch as batch  # noqa: E402


SCHEMA_VERSION = "T16-heatmap-reference-grid-v1"
PROTOCOL_NAME = "T16_heatmap_reference_protocol.json"
EXPECTED_MACH = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
EXPECTED_ALPHA = [0.0, 1.75, 3.5, 5.25, 7.0]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, path)


def validate_samples(samples: list[dict[str, Any]]) -> None:
    if len(samples) != 30:
        raise ValueError(f"expected 30 heatmap cases, found {len(samples)}")
    ids = [row["case_id"] for row in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("heatmap case ids are not unique")
    pairs = {
        (round(float(row["M_inf"]), 8), round(float(row["alpha_deg"]), 8))
        for row in samples
    }
    expected = {(mach, alpha) for mach in EXPECTED_MACH for alpha in EXPECTED_ALPHA}
    if pairs != expected:
        raise ValueError(
            f"heatmap grid mismatch; missing={sorted(expected-pairs)}, "
            f"extra={sorted(pairs-expected)}"
        )


def write_batch_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "case_id",
        "split",
        "M_inf",
        "alpha_deg",
        "success",
        "attempts",
        "returncode",
        "elapsed_s",
        "has_vtu",
        "case_dir",
        "history",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item["case_id"]):
            row = {field: result.get(field) for field in fields}
            row["history"] = json.dumps(row["history"], ensure_ascii=False)
            writer.writerow(row)


def postprocess_grid(
    samples: list[dict[str, Any]],
    raw_root: Path,
    processed_root: Path,
    xfile: Path,
) -> dict[str, Any]:
    processed_root.mkdir(parents=True, exist_ok=False)
    coordinates = post.load_x_mesh(xfile)
    mn, nn = coordinates.shape[:2]
    first = samples[0]
    reference_vtu = (
        raw_root
        / first["split"]
        / first["case_id"]
        / f"flow_{first['case_id']}.vtu"
    )
    reference_data = post.read_vtu(reference_vtu)
    index_map, max_distance = post.build_kdtree_mapping(
        coordinates, reference_data["coords"], tol=1.0e-6
    )
    if not np.isfinite(max_distance) or max_distance > 1.0e-6:
        raise RuntimeError(f"PLOT3D/VTU mapping max distance={max_distance}")

    torch.save(
        {
            "x_coords": torch.from_numpy(coordinates).float(),
            "idx_map": torch.from_numpy(index_map).long(),
            "Mn": mn,
            "Nn": nn,
            "max_match_dist": float(max_distance),
            "note": "T16 heatmap reference grid; PLOT3D node to SU2 VTU map",
        },
        processed_root / "grid_info.pt",
    )

    records: list[dict[str, Any]] = []
    for sample in samples:
        case_id = sample["case_id"]
        split = sample["split"]
        vtu_path = raw_root / split / case_id / f"flow_{case_id}.vtu"
        result = post.process_case(vtu_path, index_map)
        split_root = processed_root / split
        split_root.mkdir(exist_ok=True)
        point_path = split_root / f"{case_id}.pt"
        torch.save(
            {
                "primitives": torch.from_numpy(result["primitives_nondim"]),
                "mach": torch.from_numpy(result["mach"]),
                "cp": torch.from_numpy(result["cp"]),
                "M_inf": float(sample["M_inf"]),
                "alpha_deg": float(sample["alpha_deg"]),
                "case_id": case_id,
                "split": split,
            },
            point_path,
        )
        records.append(
            {
                "case_id": case_id,
                "split": split,
                "M_inf": float(sample["M_inf"]),
                "alpha_deg": float(sample["alpha_deg"]),
                "pt_path": str(point_path.relative_to(processed_root)),
                "pt_sha256": sha256_file(point_path),
                "mach_max": float(result["mach"].max()),
                "mach_min": float(result["mach"].min()),
            }
        )

    meta = {
        "schema_version": SCHEMA_VERSION,
        "n_cases": len(records),
        "technical_split_note": (
            "test_ood is a storage-path compatibility label only; "
            "domain membership is determined geometrically from the training box"
        ),
        "grid": {"Mn": mn, "Nn": nn},
        "normalization": {
            "P_inf": post.P_INF,
            "T_inf": post.T_INF,
            "rho_inf": float(post.RHO_INF),
            "velocity_scale": float(post.V_SCALE),
        },
        "kdtree_match": {
            "reference_case": first["case_id"],
            "max_dist": float(max_distance),
            "unique_indices": int(np.unique(index_map).size),
        },
        "cases": records,
    }
    meta_path = processed_root / "meta.json"
    write_json_atomic(meta_path, meta)
    return {
        "processed_root": str(processed_root),
        "case_count": len(records),
        "grid_shape": [mn, nn],
        "mapping_max_distance": float(max_distance),
        "mapping_unique_indices": int(np.unique(index_map).size),
        "meta_sha256": sha256_file(meta_path),
        "grid_info_sha256": sha256_file(processed_root / "grid_info.pt"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--xfile", type=Path, required=True)
    parser.add_argument("--su2-cmd", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for field in ("samples", "mesh", "template", "xfile", "su2_cmd", "output_root"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    for required in (args.samples, args.mesh, args.template, args.xfile, args.su2_cmd):
        if not required.is_file():
            raise FileNotFoundError(required)
    if args.max_workers < 1 or args.max_workers > 30:
        raise ValueError("--max-workers must be in [1, 30]")

    samples = batch.load_samples(args.samples)
    validate_samples(samples)
    audit = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "samples": {
            "path": str(args.samples),
            "sha256": sha256_file(args.samples),
            "case_count": len(samples),
            "mach_values": EXPECTED_MACH,
            "alpha_values": EXPECTED_ALPHA,
        },
        "inputs": {
            "mesh": {"path": str(args.mesh), "sha256": sha256_file(args.mesh)},
            "template": {
                "path": str(args.template),
                "sha256": sha256_file(args.template),
            },
            "xfile": {"path": str(args.xfile), "sha256": sha256_file(args.xfile)},
            "su2_cmd": {
                "path": str(args.su2_cmd),
                "sha256": sha256_file(args.su2_cmd),
            },
            "driver": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "run_su2_batch": {
                "path": str(Path(batch.__file__).resolve()),
                "sha256": sha256_file(Path(batch.__file__).resolve()),
            },
            "postprocess_su2": {
                "path": str(Path(post.__file__).resolve()),
                "sha256": sha256_file(Path(post.__file__).resolve()),
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
        },
        "frozen_protocol": {
            "max_workers": args.max_workers,
            "timeout_seconds_per_case": args.timeout,
            "retry": 0,
            "fail_if_any_case_fails": True,
        },
    }
    if args.audit_only:
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0
    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_root}")

    args.output_root.mkdir(parents=True)
    raw_root = args.output_root / "raw_su2"
    raw_root.mkdir()
    protocol_path = args.output_root / PROTOCOL_NAME
    protocol: dict[str, Any] = {
        **audit,
        "status": "running",
        "started_unix": time.time(),
        "runs": {},
    }
    write_json_atomic(protocol_path, protocol)

    try:
        template_text = args.template.read_text(encoding="utf-8")
        task_args = [
            (
                sample,
                str(raw_root),
                str(args.mesh),
                template_text,
                str(args.su2_cmd),
                args.timeout,
                0,
            )
            for sample in samples
        ]
        results: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
            future_map = {
                executor.submit(batch.run_single_case, task): task[0]["case_id"]
                for task in task_args
            }
            for future in as_completed(future_map):
                case_id = future_map[future]
                result = future.result()
                results.append(result)
                protocol["runs"][case_id] = result
                write_json_atomic(protocol_path, protocol)
                print(
                    f"[{len(results):02d}/30] {case_id}: "
                    f"{'passed' if result.get('success') else 'failed'} "
                    f"{result.get('elapsed_s')} s",
                    flush=True,
                )

        report_path = args.output_root / "T16_heatmap_reference_batch.csv"
        write_batch_csv(report_path, results)
        failed = [result for result in results if not result.get("success")]
        if failed:
            raise RuntimeError(
                f"{len(failed)} SU2 reference cases failed: "
                f"{[item['case_id'] for item in failed]}"
            )

        processed_record = postprocess_grid(
            samples=samples,
            raw_root=raw_root,
            processed_root=args.output_root / "processed",
            xfile=args.xfile,
        )
        artifacts: list[dict[str, Any]] = []
        for path in sorted(args.output_root.rglob("*")):
            if path.is_file() and path != protocol_path and not path.name.endswith(".tmp"):
                artifacts.append(
                    {
                        "path": str(path),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
        elapsed_values = [float(result["elapsed_s"]) for result in results]
        protocol.update(
            {
                "status": "complete",
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - protocol["started_unix"],
                "summary": {
                    "passed": len(results),
                    "failed": 0,
                    "case_elapsed_seconds_min": min(elapsed_values),
                    "case_elapsed_seconds_mean": float(np.mean(elapsed_values)),
                    "case_elapsed_seconds_max": max(elapsed_values),
                },
                "postprocess": processed_record,
                "artifacts": artifacts,
                "batch_report_path": str(report_path),
                "batch_report_sha256": sha256_file(report_path),
            }
        )
        write_json_atomic(protocol_path, protocol)
        print(json.dumps(protocol["summary"], indent=2), flush=True)
        return 0
    except Exception as exc:
        protocol.update(
            {
                "status": "failed",
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - protocol["started_unix"],
                "failure": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
        write_json_atomic(protocol_path, protocol)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
