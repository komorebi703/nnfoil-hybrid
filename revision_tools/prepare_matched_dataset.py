#!/usr/bin/env python3
"""Build an auditable processed-data view for the T07 matched-label training.

The original processed dataset is never modified.  For the splits relabelled
by T06 (train, val_wassing, and test_ood), this script exposes only accepted
in-house-solver labels.  Other splits, notably val_lhs, remain linked to the
original SU2 data and are marked explicitly as such in both meta.json and the
dataset provenance manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


RELABELLED_SPLITS = ("train", "val_wassing", "test_ood")
EXPECTED_COUNTS = {"train": 100, "val_wassing": 4, "test_ood": 10}
PROVENANCE_FILENAME = "matched_dataset_manifest.json"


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


def expose_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        destination.symlink_to(source.resolve())
    elif mode == "hardlink":
        os.link(source, destination)
    elif mode == "copy":
        shutil.copy2(source, destination)
    else:  # pragma: no cover - argparse constrains this
        raise ValueError(f"Unsupported link mode: {mode}")


def case_key(record: dict[str, Any]) -> str:
    return str(record.get("case_id") or Path(record["pt_path"]).stem)


def validate_inputs(
    original_root: Path,
    relabel_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    meta_path = original_root / "meta.json"
    grid_path = original_root / "grid_info.pt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing original metadata: {meta_path}")
    if not grid_path.is_file():
        raise FileNotFoundError(f"Missing original grid: {grid_path}")
    if not relabel_manifest_path.is_file():
        raise FileNotFoundError(f"Missing T06 manifest: {relabel_manifest_path}")

    meta = load_json(meta_path)
    manifest = load_json(relabel_manifest_path)
    records = list(meta.get("cases", []))
    if not records:
        raise ValueError(f"No cases found in {meta_path}")

    relabel_cases = manifest.get("cases")
    if not isinstance(relabel_cases, dict):
        raise ValueError("T06 manifest field 'cases' must be an object keyed by case_id")

    original_ids = [case_key(record) for record in records]
    duplicate_ids = sorted(
        case_id for case_id, count in Counter(original_ids).items() if count != 1
    )
    if duplicate_ids:
        raise ValueError(f"Duplicate case ids in original metadata: {duplicate_ids}")

    original_counts = Counter(record["split"] for record in records)
    problems: list[str] = []
    validated_rows: list[dict[str, Any]] = []

    for split in RELABELLED_SPLITS:
        expected = EXPECTED_COUNTS[split]
        actual = original_counts.get(split, 0)
        if actual != expected:
            problems.append(
                f"original split {split!r} has {actual} cases; expected {expected}"
            )

    for record in records:
        case_id = case_key(record)
        split = str(record["split"])
        original_path = (original_root / record["pt_path"]).resolve()
        if not original_path.is_file():
            problems.append(f"{case_id}: missing original label {original_path}")
            continue

        row: dict[str, Any] = {
            "case_id": case_id,
            "split": split,
            "original_path": original_path,
            "original_record": record,
        }
        if split in RELABELLED_SPLITS:
            entry = relabel_cases.get(case_id)
            if not isinstance(entry, dict):
                problems.append(f"{case_id}: missing from T06 manifest")
                continue
            if entry.get("split") != split:
                problems.append(
                    f"{case_id}: T06 split {entry.get('split')!r} != original {split!r}"
                )
            if entry.get("status") != "passed":
                problems.append(
                    f"{case_id}: T06 status is {entry.get('status')!r}, not 'passed'"
                )
                continue
            output_path_raw = entry.get("output_path")
            output_sha = entry.get("output_sha256")
            if not output_path_raw or not output_sha:
                problems.append(f"{case_id}: T06 output path or SHA-256 is missing")
                continue
            output_path = Path(output_path_raw).resolve()
            if not output_path.is_file():
                problems.append(f"{case_id}: T06 label is missing: {output_path}")
                continue
            actual_sha = sha256_file(output_path)
            if actual_sha.lower() != str(output_sha).lower():
                problems.append(
                    f"{case_id}: T06 SHA-256 mismatch "
                    f"(manifest={output_sha}, actual={actual_sha})"
                )
                continue
            row.update(
                {
                    "source_path": output_path,
                    "source_sha256": actual_sha,
                    "label_source": "internal_solver_t06",
                    "t06_entry": entry,
                }
            )
        else:
            row.update(
                {
                    "source_path": original_path,
                    "source_sha256": sha256_file(original_path),
                    "label_source": "original_su2",
                }
            )
        validated_rows.append(row)

    if problems:
        preview = "\n".join(f"  - {problem}" for problem in problems[:30])
        remainder = len(problems) - min(len(problems), 30)
        if remainder:
            preview += f"\n  - ... and {remainder} more"
        raise RuntimeError(
            f"Matched dataset preflight failed with {len(problems)} problem(s):\n"
            f"{preview}"
        )

    relabelled_counts = Counter(
        row["split"]
        for row in validated_rows
        if row["label_source"] == "internal_solver_t06"
    )
    for split, expected in EXPECTED_COUNTS.items():
        if relabelled_counts.get(split, 0) != expected:
            raise RuntimeError(
                f"Validated T06 count for {split} is "
                f"{relabelled_counts.get(split, 0)}, expected {expected}"
            )

    return meta, manifest, validated_rows


def build_dataset(
    original_root: Path,
    relabel_manifest_path: Path,
    output_root: Path,
    link_mode: str,
) -> dict[str, Any]:
    meta, relabel_manifest, rows = validate_inputs(
        original_root, relabel_manifest_path
    )
    if output_root.exists():
        raise FileExistsError(
            f"Output already exists and will not be overwritten: {output_root}"
        )

    parent = output_root.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{output_root.name}.building-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"Staging path already exists: {staging}")
    staging.mkdir()

    try:
        expose_file(
            (original_root / "grid_info.pt").resolve(),
            staging / "grid_info.pt",
            link_mode,
        )

        output_records: list[dict[str, Any]] = []
        provenance_cases: dict[str, dict[str, Any]] = {}
        for row in rows:
            record = dict(row["original_record"])
            relative_path = Path(record["pt_path"])
            expose_file(row["source_path"], staging / relative_path, link_mode)

            record["case_id"] = row["case_id"]
            record["label_source"] = row["label_source"]
            record["label_sha256"] = row["source_sha256"]
            output_records.append(record)

            provenance_cases[row["case_id"]] = {
                "split": row["split"],
                "pt_path": relative_path.as_posix(),
                "label_source": row["label_source"],
                "source_path": str(row["source_path"]),
                "source_sha256": row["source_sha256"],
            }

        output_meta = dict(meta)
        output_meta["cases"] = output_records
        output_meta["revision_provenance"] = {
            "purpose": "T07 matched-label retraining",
            "source_meta": str((original_root / "meta.json").resolve()),
            "source_meta_sha256": sha256_file(original_root / "meta.json"),
            "t06_manifest": str(relabel_manifest_path.resolve()),
            "t06_manifest_sha256": sha256_file(relabel_manifest_path),
            "label_policy": {
                "internal_solver_t06": list(RELABELLED_SPLITS),
                "original_su2": sorted(
                    {
                        row["split"]
                        for row in rows
                        if row["label_source"] == "original_su2"
                    }
                ),
            },
        }
        write_json_atomic(staging / "meta.json", output_meta)

        source_counts = Counter(row["label_source"] for row in rows)
        split_source_counts = Counter(
            f"{row['split']}:{row['label_source']}" for row in rows
        )
        provenance: dict[str, Any] = {
            "schema_version": 1,
            "created_unix": time.time(),
            "status": "complete",
            "purpose": "T07 matched-label retraining without modifying SU2 data",
            "link_mode": link_mode,
            "original_processed_root": str(original_root.resolve()),
            "original_meta_sha256": sha256_file(original_root / "meta.json"),
            "grid_info_sha256": sha256_file(original_root / "grid_info.pt"),
            "t06_manifest_path": str(relabel_manifest_path.resolve()),
            "t06_manifest_sha256": sha256_file(relabel_manifest_path),
            "t06_manifest_status": relabel_manifest.get("status"),
            "t06_protocol": relabel_manifest.get("protocol"),
            "counts_by_label_source": dict(sorted(source_counts.items())),
            "counts_by_split_and_source": dict(sorted(split_source_counts.items())),
            "relabelled_splits": list(RELABELLED_SPLITS),
            "unchanged_splits": sorted(
                {
                    row["split"]
                    for row in rows
                    if row["label_source"] == "original_su2"
                }
            ),
            "scientific_scope_note": (
                "train, val_wassing, and test_ood use accepted T06 internal-solver "
                "labels. val_lhs was not relabelled by T06 and remains SU2-labelled; "
                "it must be reported as a cross-solver diagnostic, not as a matched-"
                "label validation set."
            ),
            "cases": provenance_cases,
        }
        write_json_atomic(staging / PROVENANCE_FILENAME, provenance)

        os.replace(staging, output_root)
        return provenance
    except BaseException:
        # Preserve the staging tree for forensic inspection; never delete user data.
        print(f"[ERROR] Incomplete staging directory preserved at {staging}", file=sys.stderr)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--t06-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--link-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How labels/grid are exposed in the independent dataset tree.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate all expected T06 outputs and hashes without creating a dataset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    original_root = args.original_root.resolve()
    relabel_manifest_path = args.t06_manifest.resolve()
    output_root = args.output_root.resolve()

    if args.audit_only:
        _, manifest, rows = validate_inputs(original_root, relabel_manifest_path)
        counts = Counter(
            f"{row['split']}:{row['label_source']}" for row in rows
        )
        print("[OK] T06 labels and source hashes passed dataset preflight")
        print(f"  T06 manifest status: {manifest.get('status')}")
        for key, count in sorted(counts.items()):
            print(f"  {key}: {count}")
        return 0

    provenance = build_dataset(
        original_root=original_root,
        relabel_manifest_path=relabel_manifest_path,
        output_root=output_root,
        link_mode=args.link_mode,
    )
    print(f"[OK] Matched dataset created: {output_root}")
    for key, count in provenance["counts_by_split_and_source"].items():
        print(f"  {key}: {count}")
    print(f"  provenance: {output_root / PROVENANCE_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
