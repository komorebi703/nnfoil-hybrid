#!/usr/bin/env python3
"""Audit the T33 Highlights file against the frozen manuscript and response."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


EXPECTED_HIGHLIGHTS = [
    "Neural refinement is governed by discrete fixed-point consistency.",
    "Matched solvers improved all 12 seed-case pairs; mean RMSE fell 82.56%.",
    "All 30 OOD pairs improved post hoc; mean best reduction was 59.86% ± 0.52%.",
    "High-Mach OOD recovery improved field, lift, and pressure-drag errors.",
    "Reference-free monitors did not identify the SU2-relative optimal budget.",
]

NUMERIC_ANCHORS = ["12", "82.56", "30", "59.86", "0.52"]

MANUSCRIPT_EVIDENCE = [
    "discrete fixed-point",
    "all 12",
    "82.56",
    "three seeds and ten out-of-distribution",
    "59.86",
    "0.52",
    "High-Mach OOD recovery",
    "do not locate the SU2-relative optimum",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--highlights", type=Path, required=True)
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    highlights_text = args.highlights.read_text(encoding="utf-8")
    manuscript = args.manuscript.read_text(encoding="utf-8")
    response = args.response.read_text(encoding="utf-8")
    lines = highlights_text.splitlines()
    bullet_lines = [line for line in lines if line.startswith("• ")]
    bullet_text = [line[2:] for line in bullet_lines]

    character_audit = [
        {
            "index": index,
            "text": text,
            "content_characters": len(text),
            "file_line_characters_including_bullet": len(raw),
            "within_85_characters": len(raw) <= 85,
        }
        for index, (raw, text) in enumerate(
            zip(bullet_lines, bullet_text, strict=True), start=1
        )
    ]

    forbidden = {
        "placeholder": bool(re.search(r"⟨[^⟩]+⟩", highlights_text)),
        "chinese_text": bool(re.search(r"[\u4e00-\u9fff]", highlights_text)),
        "future_promise": bool(
            re.search(r"\b(?:we will|we plan to)\b", highlights_text, re.IGNORECASE)
        ),
        "cross_hardware_speedup": bool(
            re.search(r"\b(?:speedup|faster than SU2)\b", highlights_text, re.IGNORECASE)
        ),
        "grid_independence": bool(
            re.search(r"\bgrid[- ]independent\b", highlights_text, re.IGNORECASE)
        ),
    }

    numeric_audit = {
        anchor: {
            "in_highlights": anchor in highlights_text,
            "in_manuscript": anchor in manuscript,
            "in_response": anchor in response,
        }
        for anchor in NUMERIC_ANCHORS
    }
    for item in numeric_audit.values():
        item["passed"] = all(item.values())

    evidence_audit = {
        phrase: {
            "in_manuscript": phrase.lower() in manuscript.lower(),
            "passed": phrase.lower() in manuscript.lower(),
        }
        for phrase in MANUSCRIPT_EVIDENCE
    }

    checks = {
        "filename_contains_highlights": "highlights" in args.highlights.name.lower(),
        "editable_text_file": args.highlights.suffix.lower() == ".txt",
        "title": bool(lines) and lines[0] == "Highlights",
        "bullet_count_3_to_5": 3 <= len(bullet_lines) <= 5,
        "exact_frozen_text": bullet_text == EXPECTED_HIGHLIGHTS,
        "all_lines_within_85_characters": all(
            item["within_85_characters"] for item in character_audit
        ),
        "no_forbidden_claims": not any(forbidden.values()),
        "numeric_anchors": all(item["passed"] for item in numeric_audit.values()),
        "manuscript_evidence": all(item["passed"] for item in evidence_audit.values()),
        "required_files": all(
            path.is_file() for path in (args.highlights, args.manuscript, args.response)
        ),
    }

    report = {
        "schema": "cafd2600733.t33.highlights_audit.v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "character_audit": character_audit,
        "maximum_file_line_characters_including_bullet": max(
            (item["file_line_characters_including_bullet"] for item in character_audit),
            default=0,
        ),
        "forbidden_claims": forbidden,
        "numeric_anchor_audit": numeric_audit,
        "manuscript_evidence_audit": evidence_audit,
        "files": {
            "highlights": {
                "path": str(args.highlights.resolve()),
                "sha256": sha256(args.highlights),
            },
            "manuscript": {
                "path": str(args.manuscript.resolve()),
                "sha256": sha256(args.manuscript),
            },
            "response": {
                "path": str(args.response.resolve()),
                "sha256": sha256(args.response),
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "bullet_count": len(bullet_lines),
                "character_counts_including_bullet": [
                    item["file_line_characters_including_bullet"]
                    for item in character_audit
                ],
                "checks": checks,
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
