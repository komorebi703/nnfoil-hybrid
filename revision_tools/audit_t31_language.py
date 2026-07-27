#!/usr/bin/env python3
"""Audit the revised manuscript for T31 language and terminology consistency."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


FORBIDDEN_PATTERNS = {
    "american_behavior": r"\bbehaviors?\b",
    "american_favor": r"\bfavor(?:able|ably|ed|ing|s)?\b",
    "american_artifact": r"\bartifacts?\b",
    "american_centered": r"\bcentered\b",
    "american_neighbor": r"\bneighbors?\b",
    "american_modeled": r"\bmodeled\b",
    "mixed_ise_analyse": r"\b(?:analyse|analysed|analysing)\b",
    "mixed_ise_characterise": r"\bcharacteris(?:e|ed|es|ing)\b",
    "mixed_ise_generalise": r"\bgeneralis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_initialise": r"\binitialis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_minimise": r"\bminimis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_normalise": r"\bnormalis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_optimise": r"\boptimis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_standardise": r"\bstandardis(?:e|ed|es|ing|ation)\b",
    "mixed_ise_discretise": r"\bdiscretis(?:e|ed|es|ing|ation)\b",
    "mixed_term_node_uniform": r"\bnode-uniform\b",
    "response_placeholder": r"⟨N:",
}

GRAMMAR_PATTERNS = {
    "duplicate_word": r"\b([A-Za-z]{2,})\s+\1\b",
    "plural_criteria_singular_verb": r"\bcriteria\s+(?:is|was|has|does|locates|shows|indicates)\b",
    "all_other_configuration": r"\ball other configuration\b",
    "article_a_vowel": r"\ba\s+(?:independent|explicit|offline|incomplete|area-weighted)\b",
}

TERM_PATTERNS = {
    "uniform-node": r"\buniform-node\b",
    "cell-centred": r"\bcell-centred\b",
    "area-weighted": r"\barea-weighted\b",
    "in-distribution": r"\bin-distribution\b",
    "out-of-distribution": r"\bout-of-distribution\b",
    "freestream": r"\bfreestream\b",
    "far-field": r"\bfar-field\b",
    "post-hoc": r"\bpost-hoc\b",
    "Oxford_-ize": (
        r"\b(?:analyz|characteriz|generaliz|initializ|minimiz|normaliz|"
        r"optimiz|standardiz|discretiz)\w*\b"
    ),
}


def strip_comments_and_protected_tex(source: str) -> str:
    """Return prose-like text while excluding comments and literal identifiers."""
    kept_lines: list[str] = []
    for line in source.splitlines():
        if line.lstrip().startswith("%"):
            continue
        chars: list[str] = []
        escaped = False
        for char in line:
            if char == "%" and not escaped:
                break
            chars.append(char)
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        kept_lines.append("".join(chars))
    text = "\n".join(kept_lines)
    text = re.sub(r"\\verb(.).*?\1", " LITERAL ", text)
    text = re.sub(r"\\texttt\{[^{}]*\}", " IDENTIFIER ", text)
    text = re.sub(r"\\url\{[^{}]*\}", " URL ", text)
    text = re.sub(r"\$.*?\$", " MATH ", text, flags=re.DOTALL)
    return text


def strip_comments(source: str) -> str:
    """Remove TeX comments while preserving mathematics and literal commands."""
    kept_lines: list[str] = []
    for line in source.splitlines():
        if line.lstrip().startswith("%"):
            continue
        chars: list[str] = []
        escaped = False
        for char in line:
            if char == "%" and not escaped:
                break
            chars.append(char)
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        kept_lines.append("".join(chars))
    return "\n".join(kept_lines)


def line_matches(source: str, pattern: str) -> list[dict[str, object]]:
    regex = re.compile(pattern, re.IGNORECASE)
    matches: list[dict[str, object]] = []
    for line_no, line in enumerate(source.splitlines(), 1):
        for match in regex.finditer(line):
            matches.append(
                {
                    "line": line_no,
                    "match": match.group(0),
                    "context": line.strip(),
                }
            )
    return matches


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    raw = args.source.read_text(encoding="utf-8")
    uncommented = strip_comments(raw)
    prose = strip_comments_and_protected_tex(raw)

    checks: dict[str, dict[str, object]] = {}
    for name, pattern in {**FORBIDDEN_PATTERNS, **GRAMMAR_PATTERNS}.items():
        matches = line_matches(prose, pattern)
        if name == "duplicate_word":
            matches = [
                item
                for item in matches
                if str(item["match"]).split()[0]
                not in {"MATH", "IDENTIFIER", "LITERAL", "URL"}
            ]
        checks[name] = {
            "passed": not matches,
            "count": len(matches),
            "matches": matches,
        }

    punctuation_matches = line_matches(
        uncommented,
        r"[A-Za-z0-9}\)]\s+[,;:!?]",
    )
    checks["space_before_punctuation"] = {
        "passed": not punctuation_matches,
        "count": len(punctuation_matches),
        "matches": punctuation_matches,
    }

    terms = {
        name: len(re.findall(pattern, prose, flags=re.IGNORECASE))
        for name, pattern in TERM_PATTERNS.items()
    }
    failed = [name for name, result in checks.items() if not result["passed"]]
    report = {
        "task": "T31",
        "source": str(args.source.resolve()),
        "policy": {
            "regional_convention": "British English",
            "ize_policy": "Oxford -ize",
            "protected_content": [
                "LaTeX comments",
                "\\verb literals",
                "\\texttt identifiers",
                "\\url values",
            ],
        },
        "summary": {
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "status": "passed" if not failed else "failed",
        },
        "checks": checks,
        "preferred_term_counts": terms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    if failed:
        print("failed_checks=" + ",".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
