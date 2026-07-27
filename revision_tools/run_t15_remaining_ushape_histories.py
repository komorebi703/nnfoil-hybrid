#!/usr/bin/env python3
"""T15 full-budget history completion for highM3 and highA3.

The numerical path is the audited T13 NN-direct second-order route.  This
wrapper supplies a summary function that is valid for a single-route matrix;
the archived T13 summary assumes five routes and therefore cannot be reused
unchanged.
"""

from __future__ import annotations

from typing import Any

import run_t13_protocol_control as t13


t13.SCHEMA_VERSION = "T15-remaining-ushape-history-v1"
t13.PROTOCOL_NAME = "T15_remaining_ushape_history_protocol.json"
t13.SUMMARY_NAME = "T15_remaining_ushape_history_summary.json"
t13.EXPECTED_OOD_JSON_SHA256 = (
    "3a19708ea4c062ce513a2a8396a101e5fbce0446636a3fc507fdf5ece4265624"
)
t13.WASSING_CASES = []
t13.OOD_U_SHAPE_CASES = ["ood_highM_3", "ood_highA_3"]
t13.ALL_CASES = list(t13.OOD_U_SHAPE_CASES)
t13.K_BY_PROFILE = {
    "ood_u_shape": [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
}
t13.ROUTES = {
    "nn_direct_cfl030": {
        "initialization": "nn",
        "schedule": "direct",
        "cfl_second_order": 0.3,
        "fatal_on_diagnostic": True,
    }
}


def summarize_single_route(results: dict[str, Any]) -> dict[str, Any]:
    """Create a complete summary without assuming the T13 five-route matrix."""
    cases: dict[str, Any] = {}
    for case_id, case_result in results.items():
        route_result = case_result["routes"]["nn_direct_cfl030"]
        accepted = [point for point in route_result["points"] if point["accepted"]]
        best = min(accepted, key=lambda point: point["rmse_total"])
        last = max(accepted, key=lambda point: point["K"])
        cases[case_id] = {
            "profile": case_result["profile"],
            "routes": {
                "nn_direct_cfl030": {
                    "status": route_result["status"],
                    "best_K": int(best["K"]),
                    "best_rmse_total": float(best["rmse_total"]),
                    "best_modeled_wall_time_seconds": float(
                        best["modeled_wall_time_seconds"]
                    ),
                    "last_accepted_K": int(last["K"]),
                    "last_accepted_rmse_total": float(last["rmse_total"]),
                }
            },
        }
    return {
        "schema_version": t13.SCHEMA_VERSION,
        "status": "complete",
        "timing_protocol_ms": t13.TIMING_MS,
        "definitions": {
            "scope": (
                "Single NN-direct route retained only to complete full-budget "
                "reference-free stopping histories for T15."
            )
        },
        "cases": cases,
    }


t13.summarize = summarize_single_route


if __name__ == "__main__":
    raise SystemExit(t13.main())
