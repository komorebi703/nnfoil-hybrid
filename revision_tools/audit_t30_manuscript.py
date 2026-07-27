#!/usr/bin/env python3
"""Static and PDF-integrity audit for the CAFD2600733 T30 manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


GRAPHIC_EXTENSIONS = ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps")
REF_COMMANDS = ("ref", "eqref", "pageref", "autoref", "cref", "Cref")
CITE_PATTERN = re.compile(
    r"\\cite(?:p|t|alp|alt|author|year|yearpar|num)?"
    r"(?:\[[^\]]*\]){0,2}\{([^}]*)\}"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        lines.append(line[: match.start()] if match else line)
    return "\n".join(lines)


def resolve_with_extensions(base: Path, value: str, extensions: tuple[str, ...]) -> Path | None:
    value = value.strip()
    for extension in extensions:
        candidate = base / f"{value}{extension}"
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_tex_closure(root: Path) -> tuple[list[Path], str, list[str]]:
    visited: list[Path] = []
    missing_inputs: list[str] = []
    chunks: list[str] = []

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        visited.append(resolved)
        text = strip_comments(resolved.read_text(encoding="utf-8"))
        chunks.append(text)
        for value in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
            child = resolve_with_extensions(resolved.parent, value, ("", ".tex"))
            if child is None:
                missing_inputs.append(f"{resolved}:{value}")
            else:
                visit(child)

    visit(root)
    return visited, "\n".join(chunks), missing_inputs


def bib_keys(paths: list[Path]) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    for path in paths:
        text = strip_comments(path.read_text(encoding="utf-8"))
        keys.extend(re.findall(r"@\w+\s*\{\s*([^,\s]+)", text))
    duplicate = sorted(key for key, count in Counter(keys).items() if count > 1)
    return keys, duplicate


def font_inventory(reader: PdfReader) -> list[dict[str, object]]:
    inventory: dict[str, dict[str, object]] = {}
    for page_number, page in enumerate(reader.pages, start=1):
        resources = page.get("/Resources")
        if resources is None:
            continue
        resources = resources.get_object()
        fonts = resources.get("/Font")
        if fonts is None:
            continue
        for _, font_ref in fonts.get_object().items():
            font = font_ref.get_object()
            name = str(font.get("/BaseFont", "unknown"))
            descriptor_ref = font.get("/FontDescriptor")
            embedded = False
            if descriptor_ref is not None:
                descriptor = descriptor_ref.get_object()
                embedded = any(
                    key in descriptor for key in ("/FontFile", "/FontFile2", "/FontFile3")
                )
            entry = inventory.setdefault(
                name,
                {
                    "base_font": name,
                    "subtype": str(font.get("/Subtype", "unknown")),
                    "embedded": embedded,
                    "pages": [],
                },
            )
            entry["embedded"] = bool(entry["embedded"]) or embedded
            entry["pages"].append(page_number)
    return sorted(inventory.values(), key=lambda item: str(item["base_font"]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tex = args.tex.resolve()
    pdf = args.pdf.resolve()
    source_files, source, missing_inputs = load_tex_closure(tex)

    labels = re.findall(r"\\label\{([^}]+)\}", source)
    refs: list[str] = []
    for command in REF_COMMANDS:
        refs.extend(re.findall(rf"\\{command}\{{([^}}]+)\}}", source))
    duplicate_labels = sorted(key for key, count in Counter(labels).items() if count > 1)
    unresolved_refs = sorted(set(refs) - set(labels))

    bibliography_values: list[str] = []
    for group in re.findall(r"\\bibliography\{([^}]+)\}", source):
        bibliography_values.extend(value.strip() for value in group.split(","))
    bibliography_files: list[Path] = []
    missing_bibliographies: list[str] = []
    for value in bibliography_values:
        path = resolve_with_extensions(tex.parent, value, ("", ".bib"))
        if path is None:
            missing_bibliographies.append(value)
        else:
            bibliography_files.append(path)
    keys, duplicate_bib_keys = bib_keys(bibliography_files)
    citations: list[str] = []
    for group in CITE_PATTERN.findall(source):
        citations.extend(key.strip() for key in group.split(",") if key.strip())
    missing_citations = sorted(set(citations) - set(keys))

    graphic_values = re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source
    )
    resolved_graphics: list[Path] = []
    missing_graphics: list[str] = []
    for value in graphic_values:
        path = resolve_with_extensions(tex.parent, value, GRAPHIC_EXTENSIONS)
        if path is None:
            missing_graphics.append(value)
        else:
            resolved_graphics.append(path)

    begins = Counter(re.findall(r"\\begin\{([^}]+)\}", source))
    ends = Counter(re.findall(r"\\end\{([^}]+)\}", source))
    environment_mismatches = {
        name: {"begin": begins[name], "end": ends[name]}
        for name in sorted(set(begins) | set(ends))
        if begins[name] != ends[name]
    }

    placeholder_patterns = {
        "TODO": r"\bTODO\b",
        "TBD": r"\bTBD\b",
        "FIXME": r"\bFIXME\b",
        "question_marks": r"\?\?",
        "angle_placeholder": r"[<⟨][A-Za-z][^>⟩\n]{0,60}[>⟩]",
    }
    placeholders = {
        name: [match.group(0) for match in re.finditer(pattern, source)]
        for name, pattern in placeholder_patterns.items()
    }
    placeholders = {name: hits for name, hits in placeholders.items() if hits}

    number_pattern = re.compile(
        r"(?<![A-Za-z])[-+]?(?:\d+\.\d+|\d+)(?:\\times10\^\{[-+]?\d+\})?\\?%?"
    )
    numeric_inventory = Counter(number_pattern.findall(source))

    reader = PdfReader(str(pdf))
    page_text_lengths: list[int] = []
    blank_pages: list[int] = []
    pdf_question_mark_pages: list[int] = []
    media_boxes: Counter[str] = Counter()
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        length = len(text.strip())
        page_text_lengths.append(length)
        if length < 80:
            blank_pages.append(page_number)
        if "??" in text:
            pdf_question_mark_pages.append(page_number)
        box = page.mediabox
        media_boxes[
            f"{float(box.width):.3f}x{float(box.height):.3f}"
        ] += 1

    fonts = font_inventory(reader)
    unembedded_fonts = [
        item["base_font"]
        for item in fonts
        if not item["embedded"] and item["subtype"] != "/Type3"
    ]

    checks = {
        "inputs_resolve": not missing_inputs,
        "labels_unique": not duplicate_labels,
        "references_resolve": not unresolved_refs,
        "bibliographies_resolve": not missing_bibliographies,
        "bibliography_keys_unique": not duplicate_bib_keys,
        "citations_resolve": not missing_citations,
        "graphics_resolve": not missing_graphics,
        "environments_balanced": not environment_mismatches,
        "no_placeholders": not placeholders,
        "pdf_has_pages": len(reader.pages) > 0,
        "pdf_has_no_blank_pages": not blank_pages,
        "pdf_has_no_question_mark_refs": not pdf_question_mark_pages,
        "pdf_uniform_media_box": len(media_boxes) == 1,
        "pdf_fonts_embedded": not unembedded_fonts,
    }

    payload = {
        "schema": "CAFD2600733.T30.manuscript-audit.v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "source": {
            "root": str(tex),
            "files": [str(path) for path in source_files],
            "file_count": len(source_files),
            "sha256": {str(path): sha256(path) for path in source_files},
            "missing_inputs": missing_inputs,
            "labels": {"count": len(labels), "duplicate": duplicate_labels},
            "references": {"count": len(refs), "unresolved": unresolved_refs},
            "citations": {"count": len(citations), "missing": missing_citations},
            "bibliographies": {
                "files": [str(path) for path in bibliography_files],
                "missing": missing_bibliographies,
                "key_count": len(keys),
                "duplicate_keys": duplicate_bib_keys,
            },
            "graphics": {
                "count": len(graphic_values),
                "resolved": [str(path) for path in resolved_graphics],
                "missing": missing_graphics,
            },
            "environment_mismatches": environment_mismatches,
            "placeholders": placeholders,
            "numeric_token_count": sum(numeric_inventory.values()),
            "numeric_unique_count": len(numeric_inventory),
            "numeric_inventory": dict(sorted(numeric_inventory.items())),
        },
        "pdf": {
            "path": str(pdf),
            "sha256": sha256(pdf),
            "bytes": pdf.stat().st_size,
            "pages": len(reader.pages),
            "page_text_lengths": page_text_lengths,
            "blank_pages": blank_pages,
            "question_mark_pages": pdf_question_mark_pages,
            "media_boxes": dict(media_boxes),
            "fonts": fonts,
            "unembedded_fonts": unembedded_fonts,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": payload["status"], "checks": checks}, indent=2))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
