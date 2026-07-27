#!/usr/bin/env python3
"""Trace submitted timing claims to the archived Pareto JSON files."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def summarize(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "raw": values,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def route_segments(
    route: list[dict[str, Any]],
    *,
    warmup_end: int | None,
) -> list[dict[str, Any]]:
    segments = []
    previous_k = 0
    previous_time = 0.0
    for point in route:
        k = int(point["K"])
        elapsed = float(point["wall_time_s"])
        if k == 0:
            previous_time = 0.0
            continue
        steps = k - previous_k
        segment_time = elapsed - previous_time
        if warmup_end is None:
            mode = "second_order"
        elif k <= warmup_end:
            mode = "first_order"
        elif previous_k >= warmup_end:
            mode = "second_order"
        else:
            mode = "mixed_crossing_warmup"
        segments.append(
            {
                "K_start": previous_k,
                "K_end": k,
                "steps": steps,
                "segment_seconds": segment_time,
                "seconds_per_step": segment_time / steps,
                "mode": mode,
            }
        )
        previous_k = k
        previous_time = elapsed
    return segments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    sources = {
        "wassing": root / "paper_data" / "wassing_pareto.json",
        "ood": root / "paper_data" / "ood_pareto.json",
    }
    loaded = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in sources.items()
    }

    inference_times = []
    segment_records = []
    for dataset_name, data in loaded.items():
        config = data["config"]
        warmup_end = (
            int(config["warmup_iter"]) if config.get("two_stage") else None
        )
        for case in data["results"]:
            if "nn_init" not in case or "freestream_init" not in case:
                continue
            nn_route = case["nn_init"]
            if nn_route and int(nn_route[0]["K"]) == 0:
                inference_times.append(
                    {
                        "dataset": dataset_name,
                        "case_id": case["case_id"],
                        "seconds": float(nn_route[0]["wall_time_s"]),
                    }
                )
            for route_name in ("nn_init", "freestream_init"):
                route = case[route_name]
                route_warmup = warmup_end if route_name == "freestream_init" else None
                for segment in route_segments(route, warmup_end=route_warmup):
                    segment_records.append(
                        {
                            "dataset": dataset_name,
                            "case_id": case["case_id"],
                            "route": route_name,
                            **segment,
                        }
                    )

    groups: dict[str, list[float]] = {}
    for record in segment_records:
        key = (
            f"{record['dataset']}:{record['route']}:{record['mode']}"
        )
        groups.setdefault(key, []).append(record["seconds_per_step"])

    inference_values = [record["seconds"] for record in inference_times]
    report = {
        "sources": {
            name: {
                "path": str(path),
                "config": loaded[name]["config"],
            }
            for name, path in sources.items()
        },
        "submitted_manuscript_claims": {
            "body_first_order_ms": 6.0,
            "body_second_order_ms": 12.0,
            "body_nn_plus_transform_ms": 100.0,
            "table_caption_first_order_ms": 19.0,
            "table_caption_second_order_ms": 21.0,
            "table_nn_total_seconds": 42.8,
            "table_fs_total_seconds": 210.4,
            "table_nn_overhead": "<0.01 s",
            "text_nn_overhead": "~1 ms",
            "su2_single_cpu_seconds": "~40 s",
        },
        "legacy_nn_inference": {
            "all": summarize(inference_values),
            "first_case_each_batch": [
                record
                for index, record in enumerate(inference_times)
                if index in (0, 4)
            ],
            "warm_after_first_case_seconds": summarize(
                [
                    record["seconds"]
                    for index, record in enumerate(inference_times)
                    if index not in (0, 4)
                ]
            ),
            "interpretation": (
                "The ~100 ms values occur on the first timed inference of each "
                "batch without an explicit warm-up or CUDA synchronization; "
                "later cases are near 1 ms."
            ),
        },
        "legacy_segment_seconds_per_step": {
            key: summarize(values) for key, values in sorted(groups.items())
        },
        "segment_records": segment_records,
        "trace_conclusion": {
            "six_and_twelve_ms": (
                "No supporting segment in the archived Pareto JSON; replace "
                "with fixed-protocol remeasurement."
            ),
            "nineteen_and_twenty_one_ms": (
                "Consistent with the Wassing archived segment timings and "
                "with the submitted table totals."
            ),
            "nn_overhead_conflict": (
                "Explained by unsynchronised cold first-call timing (~100 ms) "
                "versus warmed later calls (~1 ms)."
            ),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
