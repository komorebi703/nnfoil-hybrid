#!/usr/bin/env python3
"""Create an SU2 config that starts from a generated NN ASCII restart."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-cfg", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output-cfg", type=Path, required=True)
    args = parser.parse_args()

    solution = args.solution.resolve()
    if solution.suffix.lower() != ".csv":
        raise ValueError("ASCII SU2 solution must use .csv extension")
    replacements = {
        "MESH_FILENAME": str(args.mesh.resolve()),
        "RESTART_SOL": "YES",
        "READ_BINARY_RESTART": "NO",
        # SU2 8.5 still contains fixed-size filename buffers in parts of the
        # ASCII-restart path.  Keep the solution in the run directory and use
        # a short relative basename to avoid overflowing those buffers.
        "SOLUTION_FILENAME": solution.with_suffix("").name,
        "ITER": str(args.iterations),
        "OUTPUT_FILES": "(RESTART_ASCII, SURFACE_CSV)",
        "OUTPUT_WRT_FREQ": str(args.iterations),
        "RESTART_FILENAME": "restart_nn_refined",
        "CONV_FILENAME": "history_nn_restart",
        "SURFACE_FILENAME": "surface_nn_restart",
        "SCREEN_WRT_FREQ_INNER": "1",
    }
    text = args.base_cfg.read_text(encoding="utf-8")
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
