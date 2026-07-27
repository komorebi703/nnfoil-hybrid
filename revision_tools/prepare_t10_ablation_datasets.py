#!/usr/bin/env python3
"""Create auditable nested N=25/50 matched-label views for T10.

The parent T07 matched dataset is never modified.  Training cases are selected
with a deterministic greedy maximin design in normalized (Mach, alpha) space.
All evaluation splits are retained unchanged.  Each output is an independent
symlink/hardlink/copy view with its own metadata and provenance manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any


PARENT_MANIFEST = "matched_dataset_manifest.json"
SUBSET_MANIFEST = "T10_subset_manifest.json"
EVAL_COUNTS = {"val_wassing": 4, "val_lhs": 20, "test_ood": 10}
MATCHED_SPLITS = ("train", "val_wassing", "test_ood")
ALGORITHM = "deterministic_normalized_greedy_maximin_v1"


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


def expose_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    if mode == "symlink":
        destination.symlink_to(source)
    elif mode == "hardlink":
        os.link(source, destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:  # pragma: no cover
        raise ValueError(mode)


def case_id(record: dict[str, Any]) -> str:
    return str(record.get("case_id") or Path(record["pt_path"]).stem)


def normalized_points(
    train_records: list[dict[str, Any]],
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    mach = [float(record["M_inf"]) for record in train_records]
    alpha = [float(record["alpha_deg"]) for record in train_records]
    bounds = {
        "mach_min": min(mach),
        "mach_max": max(mach),
        "alpha_min": min(alpha),
        "alpha_max": max(alpha),
    }
    mach_span = bounds["mach_max"] - bounds["mach_min"]
    alpha_span = bounds["alpha_max"] - bounds["alpha_min"]
    if mach_span <= 0 or alpha_span <= 0:
        raise ValueError(f"Degenerate training parameter bounds: {bounds}")
    points = {
        case_id(record): (
            (float(record["M_inf"]) - bounds["mach_min"]) / mach_span,
            (float(record["alpha_deg"]) - bounds["alpha_min"]) / alpha_span,
        )
        for record in train_records
    }
    return points, bounds


def distance_sq(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def maximin_order(train_records: list[dict[str, Any]]) -> tuple[list[str], dict[str, float]]:
    points, bounds = normalized_points(train_records)
    ids = sorted(points)
    if len(ids) < 2:
        return ids, bounds

    best_pair: tuple[str, str] | None = None
    best_distance = -1.0
    for index, left in enumerate(ids[:-1]):
        for right in ids[index + 1 :]:
            candidate = distance_sq(points[left], points[right])
            pair = (left, right)
            if candidate > best_distance + 1e-15 or (
                math.isclose(candidate, best_distance, rel_tol=0.0, abs_tol=1e-15)
                and (best_pair is None or pair < best_pair)
            ):
                best_distance = candidate
                best_pair = pair
    assert best_pair is not None

    selected = list(best_pair)
    remaining = set(ids) - set(selected)
    while remaining:
        best_id: str | None = None
        best_min_distance = -1.0
        for candidate_id in sorted(remaining):
            candidate_min = min(
                distance_sq(points[candidate_id], points[selected_id])
                for selected_id in selected
            )
            if candidate_min > best_min_distance + 1e-15 or (
                math.isclose(
                    candidate_min,
                    best_min_distance,
                    rel_tol=0.0,
                    abs_tol=1e-15,
                )
                and (best_id is None or candidate_id < best_id)
            ):
                best_id = candidate_id
                best_min_distance = candidate_min
        assert best_id is not None
        selected.append(best_id)
        remaining.remove(best_id)
    return selected, bounds


def selection_stats(
    selected_ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    records = [records_by_id[value] for value in selected_ids]
    points, _ = normalized_points(list(records_by_id.values()))
    nearest: list[float] = []
    for current in selected_ids:
        distances = [
            math.sqrt(distance_sq(points[current], points[other]))
            for other in selected_ids
            if other != current
        ]
        nearest.append(min(distances) if distances else 0.0)
    return {
        "count": len(selected_ids),
        "mach_min": min(float(record["M_inf"]) for record in records),
        "mach_max": max(float(record["M_inf"]) for record in records),
        "alpha_min": min(float(record["alpha_deg"]) for record in records),
        "alpha_max": max(float(record["alpha_deg"]) for record in records),
        "normalized_nearest_neighbor_min": min(nearest),
        "normalized_nearest_neighbor_mean": sum(nearest) / len(nearest),
    }


def validate_parent(
    parent_root: Path,
    verify_hashes: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    meta_path = parent_root / "meta.json"
    grid_path = parent_root / "grid_info.pt"
    manifest_path = parent_root / PARENT_MANIFEST
    for path in (meta_path, grid_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    meta = load_json(meta_path)
    manifest = load_json(manifest_path)
    if manifest.get("status") != "complete":
        raise RuntimeError(
            f"Parent matched manifest status is {manifest.get('status')!r}"
        )
    records = list(meta.get("cases", []))
    cases = manifest.get("cases")
    if not records or not isinstance(cases, dict):
        raise ValueError("Parent metadata or provenance cases are missing")

    counts = Counter(str(record["split"]) for record in records)
    if counts.get("train", 0) != 100:
        raise RuntimeError(f"Parent train count is {counts.get('train', 0)}, expected 100")
    for split, expected in EVAL_COUNTS.items():
        if counts.get(split, 0) != expected:
            raise RuntimeError(
                f"Parent {split} count is {counts.get(split, 0)}, expected {expected}"
            )

    ids = [case_id(record) for record in records]
    duplicates = sorted(value for value, count in Counter(ids).items() if count != 1)
    if duplicates:
        raise ValueError(f"Duplicate parent case ids: {duplicates}")

    problems: list[str] = []
    for record in records:
        value = case_id(record)
        source = parent_root / record["pt_path"]
        provenance = cases.get(value)
        if not source.is_file():
            problems.append(f"{value}: missing {source}")
            continue
        if not isinstance(provenance, dict):
            problems.append(f"{value}: missing from parent manifest")
            continue
        split = str(record["split"])
        expected_source = (
            "internal_solver_t06" if split in MATCHED_SPLITS else "original_su2"
        )
        if record.get("label_source") != expected_source:
            problems.append(
                f"{value}: metadata source {record.get('label_source')!r}, "
                f"expected {expected_source!r}"
            )
        if provenance.get("label_source") != expected_source:
            problems.append(
                f"{value}: manifest source {provenance.get('label_source')!r}, "
                f"expected {expected_source!r}"
            )
        recorded_hash = str(
            record.get("label_sha256") or provenance.get("source_sha256") or ""
        ).lower()
        if not recorded_hash:
            problems.append(f"{value}: missing label SHA-256")
        elif verify_hashes:
            actual_hash = sha256_file(source.resolve())
            if actual_hash != recorded_hash:
                problems.append(
                    f"{value}: SHA mismatch, recorded={recorded_hash}, actual={actual_hash}"
                )
    if problems:
        raise RuntimeError(
            "T10 parent preflight failed:\n"
            + "\n".join(f"  - {problem}" for problem in problems[:30])
        )
    return meta, manifest, records


def build_view(
    parent_root: Path,
    output_root: Path,
    size: int,
    selected_ids: list[str],
    selection_order: list[str],
    bounds: dict[str, float],
    meta: dict[str, Any],
    parent_manifest: dict[str, Any],
    records: list[dict[str, Any]],
    link_mode: str,
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"Output exists and will not be overwritten: {output_root}")
    parent = output_root.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{output_root.name}.building-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir()

    selected = set(selected_ids)
    included = [
        record
        for record in records
        if record["split"] != "train" or case_id(record) in selected
    ]
    records_by_id = {case_id(record): record for record in records if record["split"] == "train"}

    try:
        expose_file(parent_root / "grid_info.pt", staging / "grid_info.pt", link_mode)
        for record in included:
            relative = Path(record["pt_path"])
            expose_file(parent_root / relative, staging / relative, link_mode)

        output_meta = dict(meta)
        output_meta["n_cases"] = len(included)
        output_meta["cases"] = included
        output_meta["revision_provenance"] = {
            "purpose": "T10 matched-label training-size ablation",
            "train_size": size,
            "selection_algorithm": ALGORITHM,
            "selected_train_case_ids": selected_ids,
            "parent_root": str(parent_root.resolve()),
            "parent_meta_sha256": sha256_file(parent_root / "meta.json"),
            "parent_matched_manifest_sha256": sha256_file(
                parent_root / PARENT_MANIFEST
            ),
        }
        write_json_atomic(staging / "meta.json", output_meta)

        parent_cases = parent_manifest["cases"]
        output_cases = {
            case_id(record): parent_cases[case_id(record)] for record in included
        }
        counts = Counter(
            f"{record['split']}:{record['label_source']}" for record in included
        )
        matched_manifest = {
            "schema_version": 1,
            "created_unix": time.time(),
            "status": "complete",
            "purpose": "T10 matched-label training-size ablation",
            "train_size": size,
            "link_mode": link_mode,
            "parent_processed_root": str(parent_root.resolve()),
            "parent_matched_manifest_sha256": sha256_file(
                parent_root / PARENT_MANIFEST
            ),
            "t06_manifest_sha256": parent_manifest.get("t06_manifest_sha256"),
            "counts_by_split_and_source": dict(sorted(counts.items())),
            "selected_train_case_ids": selected_ids,
            "selection_algorithm": ALGORITHM,
            "scientific_scope_note": parent_manifest.get("scientific_scope_note"),
            "cases": output_cases,
        }
        write_json_atomic(staging / PARENT_MANIFEST, matched_manifest)

        subset_manifest = {
            "schema_version": 1,
            "created_unix": time.time(),
            "status": "complete",
            "purpose": "T10 nested matched-label data-budget ablation",
            "train_size": size,
            "selection_algorithm": ALGORITHM,
            "selection_space": ["M_inf", "alpha_deg"],
            "selection_normalization": "full-N100 min-max to [0,1] per dimension",
            "full_train_parameter_bounds": bounds,
            "selection_order_sha256": hashlib.sha256(
                ("\n".join(selection_order) + "\n").encode("utf-8")
            ).hexdigest(),
            "selection_order": selection_order,
            "selected_train_case_ids": selected_ids,
            "selection_stats": selection_stats(selected_ids, records_by_id),
            "parent_root": str(parent_root.resolve()),
            "parent_meta_sha256": sha256_file(parent_root / "meta.json"),
            "parent_matched_manifest_sha256": sha256_file(
                parent_root / PARENT_MANIFEST
            ),
            "output_meta_sha256": sha256_file(staging / "meta.json"),
            "output_matched_manifest_sha256": sha256_file(
                staging / PARENT_MANIFEST
            ),
            "link_mode": link_mode,
        }
        write_json_atomic(staging / SUBSET_MANIFEST, subset_manifest)
        os.replace(staging, output_root)
        return subset_manifest
    except BaseException:
        print(f"[ERROR] Preserved incomplete staging directory: {staging}")
        raise


def audit_view(
    output_root: Path,
    expected_size: int,
    expected_ids: list[str],
    verify_hashes: bool,
) -> None:
    subset_path = output_root / SUBSET_MANIFEST
    meta_path = output_root / "meta.json"
    matched_path = output_root / PARENT_MANIFEST
    for path in (subset_path, meta_path, matched_path, output_root / "grid_info.pt"):
        if not path.is_file():
            raise FileNotFoundError(path)
    subset = load_json(subset_path)
    meta = load_json(meta_path)
    matched = load_json(matched_path)
    if subset.get("status") != "complete" or matched.get("status") != "complete":
        raise RuntimeError(f"{output_root}: incomplete manifest")
    if int(subset.get("train_size", -1)) != expected_size:
        raise RuntimeError(f"{output_root}: wrong train size")
    if subset.get("selected_train_case_ids") != expected_ids:
        raise RuntimeError(f"{output_root}: selection differs from deterministic order")
    records = list(meta.get("cases", []))
    counts = Counter(str(record["split"]) for record in records)
    if counts.get("train") != expected_size:
        raise RuntimeError(f"{output_root}: metadata train count mismatch")
    for split, expected in EVAL_COUNTS.items():
        if counts.get(split) != expected:
            raise RuntimeError(f"{output_root}: metadata {split} count mismatch")
    if sha256_file(meta_path) != subset.get("output_meta_sha256"):
        raise RuntimeError(f"{output_root}: meta SHA mismatch")
    if sha256_file(matched_path) != subset.get("output_matched_manifest_sha256"):
        raise RuntimeError(f"{output_root}: matched manifest SHA mismatch")
    for record in records:
        path = output_root / record["pt_path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if verify_hashes and sha256_file(path.resolve()) != str(
            record["label_sha256"]
        ).lower():
            raise RuntimeError(f"{case_id(record)}: label SHA mismatch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--output-parent", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50])
    parser.add_argument(
        "--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--skip-file-hashes",
        action="store_true",
        help="Skip expensive source-label hashes; metadata/provenance checks still run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    parent_root = args.parent_root.resolve()
    output_parent = args.output_parent.resolve()
    sizes = sorted(set(args.sizes))
    if not sizes or sizes[0] < 2 or sizes[-1] > 100:
        raise ValueError(f"Invalid sizes: {sizes}")

    meta, parent_manifest, records = validate_parent(
        parent_root, verify_hashes=not args.skip_file_hashes
    )
    train_records = [record for record in records if record["split"] == "train"]
    selection_order, bounds = maximin_order(train_records)
    records_by_id = {case_id(record): record for record in train_records}

    print("[OK] T10 parent matched dataset preflight passed")
    print(f"  algorithm: {ALGORITHM}")
    print(f"  parent train cases: {len(train_records)}")
    for size in sizes:
        selected = selection_order[:size]
        stats = selection_stats(selected, records_by_id)
        print(
            f"  N={size}: M=[{stats['mach_min']:.5f}, {stats['mach_max']:.5f}], "
            f"alpha=[{stats['alpha_min']:.4f}, {stats['alpha_max']:.4f}], "
            f"NN_min={stats['normalized_nearest_neighbor_min']:.4f}"
        )
        print(f"    ids: {' '.join(selected)}")

    if args.dry_run:
        return 0

    if args.audit_only:
        for size in sizes:
            audit_view(
                output_parent / f"N{size}_matched_processed",
                expected_size=size,
                expected_ids=selection_order[:size],
                verify_hashes=not args.skip_file_hashes,
            )
            print(f"[OK] audited N={size}")
        return 0

    outputs = [output_parent / f"N{size}_matched_processed" for size in sizes]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"T10 output(s) already exist: {existing}")

    for size, output_root in zip(sizes, outputs, strict=True):
        manifest = build_view(
            parent_root=parent_root,
            output_root=output_root,
            size=size,
            selected_ids=selection_order[:size],
            selection_order=selection_order,
            bounds=bounds,
            meta=meta,
            parent_manifest=parent_manifest,
            records=records,
            link_mode=args.link_mode,
        )
        print(
            f"[OK] created N={size}: {output_root}; "
            f"subset_manifest_sha256={sha256_file(output_root / SUBSET_MANIFEST)}"
        )
        print(
            f"  matched_manifest_sha256="
            f"{manifest['output_matched_manifest_sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
