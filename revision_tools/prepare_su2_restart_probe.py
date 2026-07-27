#!/usr/bin/env python3
"""Create a one-iteration SU2 config that writes an ASCII restart probe."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


REPLACEMENTS = {
    "ITER": "1",
    "OUTPUT_FILES": "(RESTART_ASCII)",
    "OUTPUT_WRT_FREQ": "1",
    "RESTART_FILENAME": "restart_probe",
    "CONV_FILENAME": "history_probe",
    "VOLUME_FILENAME": "flow_probe",
    "SURFACE_FILENAME": "surface_probe",
    "SCREEN_WRT_FREQ_INNER": "1",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-cfg", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-cfg", type=Path, required=True)
    args = parser.parse_args()

    text = args.base_cfg.read_text(encoding="utf-8")
    replacements = {**REPLACEMENTS, "MESH_FILENAME": str(args.mesh.resolve())}
    seen: set[str] = set()
    output_lines = []
    pattern = re.compile(r"^(\s*)([A-Z][A-Z0-9_]*)\s*=.*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if match and match.group(2) in replacements:
            key = match.group(2)
            output_lines.append(f"{key}= {replacements[key]}")
            seen.add(key)
        else:
            output_lines.append(line)
    missing = sorted(set(replacements) - seen)
    if missing:
        output_lines.extend(f"{key}= {replacements[key]}" for key in missing)
    args.output_cfg.parent.mkdir(parents=True, exist_ok=True)
    args.output_cfg.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
