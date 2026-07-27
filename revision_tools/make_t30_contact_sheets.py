#!/usr/bin/env python3
"""Create legible 2x2 contact sheets for exhaustive T30 PDF page review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    page_paths = sorted(
        args.pages.glob("page-*.png"),
        key=lambda path: int(path.stem.rsplit("-", 1)[1]),
    )
    if not page_paths:
        raise SystemExit("no rendered pages found")

    args.output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=24)
    sheets: list[dict[str, object]] = []
    thumb_width = 900
    gap = 28
    label_height = 44
    margin = 36

    for offset in range(0, len(page_paths), 4):
        group = page_paths[offset : offset + 4]
        thumbnails: list[tuple[Path, Image.Image]] = []
        for path in group:
            with Image.open(path) as source:
                ratio = thumb_width / source.width
                thumb = source.convert("RGB").resize(
                    (thumb_width, int(source.height * ratio)), Image.Resampling.LANCZOS
                )
            thumbnails.append((path, thumb))

        thumb_height = max(image.height for _, image in thumbnails)
        canvas = Image.new(
            "RGB",
            (
                margin * 2 + thumb_width * 2 + gap,
                margin * 2 + (thumb_height + label_height) * 2 + gap,
            ),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        page_numbers: list[int] = []
        for index, (path, image) in enumerate(thumbnails):
            row, column = divmod(index, 2)
            x = margin + column * (thumb_width + gap)
            y = margin + row * (thumb_height + label_height + gap)
            page_number = int(path.stem.rsplit("-", 1)[1])
            page_numbers.append(page_number)
            draw.text((x, y), f"Page {page_number}", fill="black", font=font)
            canvas.paste(image, (x, y + label_height))

        sheet_number = offset // 4 + 1
        output = args.output / f"contact-sheet-{sheet_number:02d}.jpg"
        canvas.save(output, quality=92, subsampling=0)
        sheets.append(
            {
                "sheet": sheet_number,
                "pages": page_numbers,
                "path": str(output.resolve()),
                "bytes": output.stat().st_size,
            }
        )

    manifest = {
        "schema": "CAFD2600733.T30.contact-sheets.v1",
        "page_count": len(page_paths),
        "page_files": [str(path.resolve()) for path in page_paths],
        "sheet_count": len(sheets),
        "sheets": sheets,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"page_count": len(page_paths), "sheet_count": len(sheets)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
