#!/usr/bin/env python3
"""Audit headline manuscript numbers against frozen T28/T29 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(text: str) -> str:
    return " ".join(text.split())


def canonical_prose(text: str) -> str:
    replacements = {
        r"\%": "%",
        r"\pm": "±",
        r"\&": "&",
        "~": " ",
        "–": "-",
        "—": "-",
        "−": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace("--", "-")
    text = re.sub(r"\\(?:textit|textbf|emph)\{([^{}]*)\}", r"\1", text)
    text = text.replace("$", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", "", text)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--t28", type=Path, required=True)
    parser.add_argument("--t29", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tex = args.tex.resolve()
    response = args.response.resolve()
    t28_path = args.t28.resolve()
    t29_path = args.t29.resolve()
    source = tex.read_text(encoding="utf-8")
    response_text = response.read_text(encoding="utf-8")
    t28 = json.loads(t28_path.read_text(encoding="utf-8"))
    t29 = json.loads(t29_path.read_text(encoding="utf-8"))
    source_compact = compact(source)

    checks: dict[str, bool] = {}
    evidence: dict[str, object] = {}

    checks["t28_status_complete"] = t28.get("status") == "complete"
    checks["t29_status_complete"] = t29.get("status") == "complete"

    fixed = t28["table_contract"]["controlled_axes"]["fixed_point_claim"]
    fixed_expectations = {
        "matched_initial_mean": f"{fixed['nn_only_rmse_seed_mean'] * 1e3:.4f}",
        "matched_initial_sd": f"{fixed['nn_only_rmse_seed_sample_sd'] * 1e3:.4f}",
        "matched_final_mean": f"{fixed['best_refined_rmse_seed_mean'] * 1e3:.4f}",
        "matched_final_sd": f"{fixed['best_refined_rmse_seed_sample_sd'] * 1e3:.4f}",
        "matched_reduction_percent": f"{fixed['aggregate_reduction_percent']:.2f}",
        "matched_pairs": (
            f"{fixed['improved_seed_case_pairs']}/{fixed['total_seed_case_pairs']}"
        ),
    }
    for name, token in fixed_expectations.items():
        checks[f"main_{name}"] = token in source

    wall = t28["table_contract"]["wall_clock"]["values"]
    wall_expectations = {
        "nn_total_seconds": f"{wall['nn_route']['total_seconds']:.4f}",
        "fs_total_seconds": f"{wall['fs_route']['total_seconds']:.4f}",
        "su2_median_seconds": f"{wall['su2_single_core_median_seconds']:.3f}",
        "same_gpu_ratio": f"{wall['same_gpu_ratio_fs_over_nn']:.2f}",
    }
    for name, token in wall_expectations.items():
        checks[f"main_{name}"] = token in source

    admissibility = t29["admissibility"]
    t29_expectations = {
        "case_count": str(admissibility["case_count"]),
        "route_count": str(admissibility["route_count"]),
        "segment_count": str(admissibility["segment_count"]),
        "iteration_count": f"{admissibility['completed_iterations']:,}",
        "minimum_rho": f"{admissibility['minimum_rho_pre_floor']:.6f}",
        "minimum_p": f"{admissibility['minimum_p_pre_floor']:.6f}",
    }
    for name, token in t29_expectations.items():
        checks[f"main_t29_{name}"] = token in source

    headline_tokens = {
        "multiseed_best_reduction": "59.86",
        "multiseed_sample_sd": "0.52",
        "fixed_budget_coverage": "26/30",
        "area_weighted_coverage": "34/34",
        "uniform_node_coverage": "20/34",
        "shock_foot_coverage": "15/34",
        "pressure_drag_coverage": "9/34",
        "projection_wassing_percent": "26.66",
        "projection_highmach_percent": "6.79",
    }
    for name, token in headline_tokens.items():
        checks[f"main_{name}"] = token in source

    response_tokens = {
        "matched_reduction_percent": "82.56%",
        "matched_pairs": "12/12",
        "multiseed_best_reduction": "59.86%",
        "multiseed_sample_sd": "0.52%",
        "fixed_budget_coverage": "26/30",
    }
    for name, token in response_tokens.items():
        checks[f"response_{name}"] = token in response_text

    abstract_match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, flags=re.DOTALL
    )
    response_abstract_match = re.search(
        r"(?m)^>\s*(Neural surrogates reduce.*definitions differ\.)\s*$",
        response_text,
    )
    abstract_equal = bool(abstract_match and response_abstract_match)
    if abstract_equal:
        abstract_equal = canonical_prose(abstract_match.group(1)) == canonical_prose(
            response_abstract_match.group(1)
        )
    checks["response_quoted_abstract_matches_main"] = abstract_equal

    evidence.update(
        {
            "fixed_point_expectations": fixed_expectations,
            "wall_clock_expectations": wall_expectations,
            "t29_expectations": t29_expectations,
            "headline_tokens": headline_tokens,
            "response_tokens": response_tokens,
        }
    )
    payload = {
        "schema": "CAFD2600733.T30.numeric-claim-audit.v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "evidence": evidence,
        "inputs": {
            str(path): sha256(path)
            for path in (tex, response, t28_path, t29_path)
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
