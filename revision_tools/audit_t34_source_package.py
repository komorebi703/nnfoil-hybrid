#!/usr/bin/env python3
"""Audit the CAFD2600733 T34 editable-source submission package."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image
from pypdf import PdfReader


GRAPHIC_EXTENSIONS = ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps")
BUILD_SUFFIXES = {
    ".aux",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".log",
    ".out",
    ".spl",
    ".synctex.gz",
    ".toc",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        lines.append(line[: match.start()] if match else line)
    return "\n".join(lines)


def resolve(base: Path, value: str, extensions: tuple[str, ...]) -> Path | None:
    for extension in extensions:
        candidate = base / f"{value.strip()}{extension}"
        if candidate.is_file():
            return candidate.resolve()
    return None


def tex_to_words(value: str) -> list[str]:
    value = re.sub(r"\\(?:texttt|textit|emph|mathrm|mathbf)\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\(?:Mach|aoa|rmse|rmae)\b", " metric ", value)
    value = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", " ", value)
    value = re.sub(r"[$^_{}~\\]", " ", value)
    return re.findall(r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*", value)


def unembedded_pdf_fonts(path: Path) -> list[str]:
    """Return individual PDF font resources that have no embedded font program."""
    missing: set[str] = set()
    reader = PdfReader(str(path))
    for page in reader.pages:
        resources = page.get("/Resources")
        if resources is None:
            continue
        fonts = resources.get_object().get("/Font")
        if fonts is None:
            continue
        for font_ref in fonts.get_object().values():
            font = font_ref.get_object()
            subtype = str(font.get("/Subtype", ""))
            if subtype == "/Type3":
                continue
            descendants = font.get("/DescendantFonts")
            candidates = (
                [item.get_object() for item in descendants]
                if descendants is not None
                else [font]
            )
            for candidate in candidates:
                descriptor_ref = candidate.get("/FontDescriptor")
                embedded = False
                if descriptor_ref is not None:
                    descriptor = descriptor_ref.get_object()
                    embedded = any(
                        key in descriptor for key in ("/FontFile", "/FontFile2", "/FontFile3")
                    )
                if not embedded:
                    missing.add(str(candidate.get("/BaseFont", font.get("/BaseFont", "unknown"))))
    return sorted(missing)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.package.resolve()
    main_tex = root / "main.tex"
    source = strip_comments(main_tex.read_text(encoding="utf-8"))
    files = sorted(path for path in root.rglob("*") if path.is_file())

    graphics: list[dict[str, object]] = []
    missing_graphics: list[str] = []
    for value in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source):
        path = resolve(root, value, GRAPHIC_EXTENSIONS)
        if path is None:
            missing_graphics.append(value)
            continue
        record: dict[str, object] = {
            "reference": value,
            "path": path.relative_to(root).as_posix(),
            "suffix": path.suffix.lower(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        if path.suffix.lower() == ".pdf":
            record["unembedded_fonts"] = unembedded_pdf_fonts(path)
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(path) as image:
                record["pixels"] = [image.width, image.height]
                record["dpi"] = list(image.info.get("dpi", (None, None)))
        graphics.append(record)

    missing_inputs: list[str] = []
    inputs: list[str] = []
    for value in re.findall(r"\\(?:input|include)\{([^}]+)\}", source):
        path = resolve(root, value, ("", ".tex"))
        if path is None:
            missing_inputs.append(value)
        else:
            inputs.append(path.relative_to(root).as_posix())

    bibliography_values = [
        item.strip()
        for group in re.findall(r"\\bibliography\{([^}]+)\}", source)
        for item in group.split(",")
    ]
    missing_bibliographies = [
        value for value in bibliography_values if resolve(root, value, ("", ".bib")) is None
    ]

    abstract_match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, flags=re.DOTALL
    )
    keyword_match = re.search(
        r"\\begin\{keyword\}(.*?)\\end\{keyword\}", source, flags=re.DOTALL
    )
    abstract_words = tex_to_words(abstract_match.group(1)) if abstract_match else []
    keywords = (
        [item.strip() for item in re.split(r"\\sep", keyword_match.group(1)) if item.strip()]
        if keyword_match
        else []
    )

    highlights = root / "CAFD2600733_Highlights_T33.txt"
    highlight_lines = (
        [
            line
            for line in highlights.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith(("•", "-", "*"))
        ]
        if highlights.is_file()
        else []
    )
    highlight_lengths = [len(line) for line in highlight_lines]

    labels = re.findall(r"\\label\{([^}]+)\}", source)
    duplicate_labels = sorted(
        label for label, count in Counter(labels).items() if count > 1
    )
    build_artifacts = [
        path.relative_to(root).as_posix()
        for path in files
        if path.name.endswith(".synctex.gz") or path.suffix.lower() in BUILD_SUFFIXES
    ]
    manuscript_pdfs = [
        path.relative_to(root).as_posix()
        for path in files
        if path.suffix.lower() == ".pdf"
        and path.relative_to(root).as_posix()
        not in {item["path"] for item in graphics}
    ]

    required_sections = {
        "code_and_data_availability": r"\\section\*\{Code and data availability\}",
        "competing_interest": r"\\section\*\{Declaration of competing interest\}",
        "generative_ai_declaration": (
            r"\\section\*\{Declaration of generative AI and AI-assisted "
            r"technologies in the manuscript preparation process\}"
        ),
        "acknowledgements": r"\\section\*\{Acknowledgements\}",
    }
    section_presence = {
        name: bool(re.search(pattern, source)) for name, pattern in required_sections.items()
    }
    ai_before_ack = (
        source.find("Declaration of generative AI")
        < source.find(r"\section*{Acknowledgements}")
        < source.find(r"\bibliographystyle")
    )
    credit_present = bool(re.search(r"CRediT|Author contributions", source, flags=re.I))

    checks = {
        "main_tex_present": main_tex.is_file(),
        "editable_tex_primary": main_tex.suffix.lower() == ".tex",
        "elsarticle_class": bool(
            re.search(r"\\documentclass\[[^\]]*authoryear[^\]]*\]\{elsarticle\}", source)
        ),
        "bibliography_style": r"\bibliographystyle{elsarticle-harv}" in source,
        "bibliography_resolves": not missing_bibliographies,
        "all_inputs_resolve": not missing_inputs,
        "all_graphics_resolve": not missing_graphics,
        "fifteen_graphics": len(graphics) == 15,
        "accepted_graphic_formats": all(
            item["suffix"] in {".pdf", ".png", ".jpg", ".jpeg", ".eps"}
            for item in graphics
        ),
        "all_pdf_graphic_fonts_embedded": all(
            not item.get("unembedded_fonts") for item in graphics
        ),
        "no_build_artifacts": not build_artifacts,
        "no_compiled_manuscript_pdf": not manuscript_pdfs,
        "labels_unique": not duplicate_labels,
        "abstract_present": abstract_match is not None,
        "abstract_at_most_250_words": len(abstract_words) <= 250,
        "keywords_1_to_7": 1 <= len(keywords) <= 7,
        "highlights_present": highlights.is_file(),
        "highlights_3_to_5": 3 <= len(highlight_lines) <= 5,
        "highlights_at_most_85_chars": bool(highlight_lengths)
        and max(highlight_lengths) <= 85,
        "required_declaration_sections": all(section_presence.values()),
        "ai_declaration_before_acknowledgements_and_references": ai_before_ack,
    }

    warnings = {
        "credit_roles_require_author_confirmation": not credit_present,
        "corresponding_author_phone_requires_submission_metadata": True,
        "training_curve_below_full_width_combination_art_recommendation": any(
            item["path"] == "run01_training_curves.png"
            and item.get("pixels", [0])[0] < 3740
            for item in graphics
        ),
    }

    payload = {
        "schema": "CAFD2600733.T34.source-package-audit.v1",
        "status": "passed_with_author_actions" if all(checks.values()) else "failed",
        "checks": checks,
        "warnings": warnings,
        "package": {
            "path": str(root),
            "file_count": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "files": [
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for path in files
            ],
            "build_artifacts": build_artifacts,
            "unexpected_pdfs": manuscript_pdfs,
        },
        "manuscript": {
            "main_tex_sha256": sha256(main_tex),
            "abstract_word_count": len(abstract_words),
            "keywords": keywords,
            "label_count": len(labels),
            "duplicate_labels": duplicate_labels,
            "inputs": inputs,
            "missing_inputs": missing_inputs,
            "missing_bibliographies": missing_bibliographies,
            "section_presence": section_presence,
            "credit_statement_present": credit_present,
        },
        "graphics": graphics,
        "highlights": {
            "path": highlights.name,
            "line_count": len(highlight_lines),
            "line_lengths": highlight_lengths,
            "sha256": sha256(highlights) if highlights.is_file() else None,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"status": payload["status"], "checks": checks, "warnings": warnings},
            indent=2,
        )
    )
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
