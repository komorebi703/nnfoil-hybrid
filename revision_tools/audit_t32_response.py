#!/usr/bin/env python3
"""Audit the T32 response letter against the frozen manuscript and aux map."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


EXPECTED_LABELS = {
    "tab:grid-paired-audit": ("5", "15"),
    "tab:matched-controls": ("7", "16"),
    "fig:matched-solver-controls": ("7", "18"),
    "tab:data-budget": ("8", "18"),
    "fig:training-size-ablation": ("8", "19"),
    "tab:ood-results": ("9", "21"),
    "tab:stopping-proxy": ("10", "21"),
    "fig:stopping-proxy": ("10", "22"),
    "tab:engineering-direction": ("11", "24"),
    "tab:engineering-ood": ("12", "24"),
    "fig:protocol-control": ("12", "25"),
    "tab:cost-wall": ("14", "27"),
    "tab:disc-decomp": ("15", "27"),
    "fig:sampled-strategy-map": ("14", "28"),
    "tab:appendix-admissibility": ("A.16", "30"),
    "fig:appendix-solver-histories": ("A.15", "31"),
    "tab:appendix-projection": ("B.17", "32"),
}

SHARED_LITERALS = [
    "59.86",
    "0.52",
    "4.05",
    "9.24",
    "0.93",
    "35.1",
    "3.24",
    "2.68",
    "1.207",
    "2.4184",
    "0.4219",
    "82.56",
    "87.41",
    "94.86",
    "77.01",
    "94.41",
    "2.9762",
    "85.36",
    "82.61",
    "59.45",
    "62.31",
    "59.15",
    "4.0831",
    "5.7560",
    "4.2810",
    "10.4",
    "20.3",
    "0.00741",
    "0.00414",
    "0.00722",
    "3.71",
    "3.25",
    "150.709",
    "146.428",
    "146.887",
    "42.1403",
    "209.0677",
]

FORBIDDEN_PATTERNS = {
    "placeholder": r"⟨[^⟩]+⟩",
    "author_note": r"作者注",
    "internal_task_id": r"\bT\d{2}\b",
    "unfinished_promise": r"\b(?:we will|we plan to)\b",
    "internal_checklist": r"提交前|待填|分支[ABC]?",
    "chinese_text": r"[\u4e00-\u9fff]",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_aux(aux_text: str) -> dict[str, tuple[str, str]]:
    labels: dict[str, tuple[str, str]] = {}
    pattern = re.compile(
        r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}",
        flags=re.MULTILINE,
    )
    for label, number, page in pattern.findall(aux_text):
        labels[label] = (number, page)
    return labels


def line_numbers(text: str, pattern: str, flags: int = 0) -> list[int]:
    rx = re.compile(pattern, flags)
    return [
        index
        for index, line in enumerate(text.splitlines(), start=1)
        if rx.search(line)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--aux", type=Path, required=True)
    parser.add_argument("--marked-pdf", type=Path, required=True)
    parser.add_argument("--revised-pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    response = args.response.read_text(encoding="utf-8")
    manuscript = args.manuscript.read_text(encoding="utf-8")
    aux_text = args.aux.read_text(encoding="utf-8", errors="replace")
    aux_labels = parse_aux(aux_text)

    r1 = line_numbers(response, r"^### Reviewer 1, Comment \d+\b")
    r2 = line_numbers(response, r"^### Reviewer 2, Comment \d+\b")
    locations = line_numbers(response, r"^\*\*Location:")

    forbidden = {
        name: line_numbers(response, pattern, re.IGNORECASE)
        for name, pattern in FORBIDDEN_PATTERNS.items()
    }
    forbidden = {name: hits for name, hits in forbidden.items() if hits}

    label_audit = {}
    for label, expected in EXPECTED_LABELS.items():
        actual = aux_labels.get(label)
        label_audit[label] = {
            "expected_number": expected[0],
            "expected_page": int(expected[1]),
            "actual_number": actual[0] if actual else None,
            "actual_page": int(actual[1]) if actual else None,
            "passed": actual == expected,
        }

    literal_audit = {}
    for literal in SHARED_LITERALS:
        literal_audit[literal] = {
            "in_response": literal in response,
            "in_manuscript": literal in manuscript,
            "passed": literal in response and literal in manuscript,
        }

    marked_lines = [int(value) for value in re.findall(r"marked(?: manuscript)? lines? (\d+)", response)]
    marked_line_ends = [int(value) for value in re.findall(r"marked(?: manuscript)? lines? \d+[–-](\d+)", response)]
    all_marked_lines = marked_lines + marked_line_ends
    revised_pages = [
        int(value)
        for value in re.findall(r"revised manuscript p(?:p)?\.? (\d+)", response)
    ]
    marked_pages = [
        int(value)
        for value in re.findall(r"marked manuscript p(?:p)?\.? (\d+)", response)
    ]

    structure = {
        "reviewer_1_comments": len(r1),
        "reviewer_2_comments": len(r2),
        "location_blocks": len(locations),
        "unique_comment_headings": len(
            set(re.findall(r"^### Reviewer [12], Comment \d+\b", response, re.MULTILINE))
        ),
        "contains_cover_letter": "Dear Professor Cinnella," in response,
        "contains_change_matrix": "## Part 4 — Summary of Manuscript Changes and Locations" in response,
    }

    range_audit = {
        "maximum_marked_line_cited": max(all_marked_lines, default=None),
        "maximum_revised_page_cited": max(revised_pages, default=None),
        "maximum_marked_page_cited": max(marked_pages, default=None),
        "marked_line_within_pdf": bool(all_marked_lines) and max(all_marked_lines) <= 2028,
        "revised_page_within_pdf": not revised_pages or max(revised_pages) <= 33,
        "marked_page_within_pdf": not marked_pages or max(marked_pages) <= 34,
    }

    checks = {
        "structure": (
            structure["reviewer_1_comments"] == 14
            and structure["reviewer_2_comments"] == 7
            and structure["location_blocks"] == 21
            and structure["unique_comment_headings"] == 21
            and structure["contains_cover_letter"]
            and structure["contains_change_matrix"]
        ),
        "no_forbidden_internal_content": not forbidden,
        "aux_label_map": all(item["passed"] for item in label_audit.values()),
        "shared_numeric_literals": all(item["passed"] for item in literal_audit.values()),
        "citation_ranges": all(
            (
                range_audit["marked_line_within_pdf"],
                range_audit["revised_page_within_pdf"],
                range_audit["marked_page_within_pdf"],
            )
        ),
        "required_files": all(
            path.is_file()
            for path in (
                args.response,
                args.manuscript,
                args.aux,
                args.marked_pdf,
                args.revised_pdf,
            )
        ),
    }

    report = {
        "schema": "cafd2600733.t32.response_audit.v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "structure": structure,
        "forbidden_hits": forbidden,
        "range_audit": range_audit,
        "label_audit": label_audit,
        "shared_literal_audit": literal_audit,
        "files": {
            "response": {
                "path": str(args.response.resolve()),
                "sha256": sha256(args.response),
            },
            "manuscript": {
                "path": str(args.manuscript.resolve()),
                "sha256": sha256(args.manuscript),
            },
            "aux": {"path": str(args.aux.resolve()), "sha256": sha256(args.aux)},
            "marked_pdf": {
                "path": str(args.marked_pdf.resolve()),
                "sha256": sha256(args.marked_pdf),
            },
            "revised_pdf": {
                "path": str(args.revised_pdf.resolve()),
                "sha256": sha256(args.revised_pdf),
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": report["status"], "checks": checks}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
