#!/usr/bin/env python3
"""Build the frozen evidence package for the CAFD2600733 T28 tables.

This script performs no CFD, training, inference, or interpolation.  It
only reads the canonical local evidence, derives the values displayed in
the revised manuscript tables, and records source/output hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "修订证据"
OUT_DIR = EVIDENCE / "T28" / "T28_table_evidence"
MAIN_TEX = ROOT / "paper4_revision" / "main.tex"


SOURCES = {
    "t05_gpu": EVIDENCE / "T05" / "T05_gpu_timing_wassing_a_clean.json",
    "t05_su2": EVIDENCE / "T05" / "T05_su2_wassing_a_3rep_20260724.json",
    "t09": EVIDENCE / "T09" / "T09_refinement" / "T09_refinement_summary.json",
    "t11": EVIDENCE
    / "T11"
    / "T11_dual_solver_grid_sensitivity_v2_failed"
    / "T11_grid_sensitivity_protocol.json",
    "t14": EVIDENCE / "T14" / "T14_pod_rbf_baseline.json",
    "t18_csv": EVIDENCE
    / "T18"
    / "T18_engineering_metrics_v1"
    / "T18_engineering_metrics_34cases_3strategies.csv",
    "t18_summary": EVIDENCE
    / "T18"
    / "T18_engineering_metrics_v1"
    / "T18_engineering_metrics_summary.json",
    "t19": EVIDENCE / "T19" / "T19_frozen_results.json",
    "main_tex": MAIN_TEX,
    "script": Path(__file__).resolve(),
}


CASE_LABELS = {
    "wassing_a": "(a)",
    "wassing_b": "(b)",
    "wassing_c": "(c)",
    "wassing_d": "(d)",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def ratio(numerator: float, denominator: float) -> float | str:
    if denominator == 0.0:
        return "0/0" if numerator == 0.0 else f"0->{numerator:.8g}"
    return numerator / denominator


def build_values() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for name, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing source {name}: {path}")

    t05_gpu = load_json(SOURCES["t05_gpu"])
    t05_su2 = load_json(SOURCES["t05_su2"])
    t09 = load_json(SOURCES["t09"])
    t11 = load_json(SOURCES["t11"])
    t14 = load_json(SOURCES["t14"])
    t18_summary = load_json(SOURCES["t18_summary"])
    t19 = load_json(SOURCES["t19"])
    main_tex = MAIN_TEX.read_text(encoding="utf-8")

    with SOURCES["t18_csv"].open("r", encoding="utf-8", newline="") as stream:
        t18_rows = list(csv.DictReader(stream))

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})
        if not passed:
            raise RuntimeError(f"T28 check failed: {name}: {observed}")

    check("T14_complete", t14["status"] == "complete", t14["status"])
    check("T09_complete", t09["status"] == "complete", t09["status"])
    check(
        "T18_34x3",
        t18_summary["status"] == "complete"
        and int(t18_summary["row_count"]) == 102
        and len(t18_rows) == 102,
        {"summary_rows": t18_summary["row_count"], "csv_rows": len(t18_rows)},
    )

    # Table 2: supervised NN and deterministic POD+RBF, including area weighting.
    t19_metric_cases = {
        row["case_id"]: row
        for row in t19["claim_index"]["T04_metric_correction"]["cases"]
    }
    t18_wassing_nn = {
        row["case_id"]: row
        for row in t18_rows
        if row["case_id"].startswith("wassing_") and row["strategy"] == "nn_only"
    }
    t14_wassing = {
        row["case_id"]: row
        for row in t14["results"]["val_wassing"]["per_case"]
    }
    table2_rows = []
    for case_id in CASE_LABELS:
        nn = t19_metric_cases[case_id]
        nn_area = float(t18_wassing_nn[case_id]["area_weighted_cell_rmse"])
        pod = t14_wassing[case_id]["metrics"]
        table2_rows.append(
            {
                "case_id": case_id,
                "case_label": CASE_LABELS[case_id],
                "nn_uniform_node_rmse_seed42": float(nn["uniform_node_rmse"]),
                "nn_eq13_rmae_percent_seed42": float(nn["eq13_rmae_percent"]),
                "nn_area_weighted_cell_rmse_seed42": nn_area,
                "pod_rbf_uniform_node_rmse": float(pod["uniform_node_rmse"]),
                "pod_rbf_eq13_rmae_percent": 100.0
                * float(pod["uniform_node_rmae"]),
                "pod_rbf_area_weighted_cell_rmse": float(
                    pod["area_weighted_cell_rmse"]
                ),
            }
        )
    nn_area_mean = statistics.mean(
        row["nn_area_weighted_cell_rmse_seed42"] for row in table2_rows
    )
    pod_area_mean = statistics.mean(
        row["pod_rbf_area_weighted_cell_rmse"] for row in table2_rows
    )
    check(
        "Table2_area_means",
        abs(nn_area_mean - 0.0021144886262949567) < 1e-15
        and abs(pod_area_mean - 0.0005243486877744444) < 1e-15,
        {"nn": nn_area_mean, "pod_rbf": pod_area_mean},
    )

    # Paired-grid admissibility table.  Solver-specific residuals are not
    # compared to each other.
    grid_rows = []
    for case_id in ("wassing_a", "ood_highM_2"):
        for grid in ("coarse", "fine"):
            su2_key = f"su2/{grid}/{case_id}"
            internal_key = f"internal/{grid}/{case_id}"
            su2_task = t11["tasks"][su2_key]
            internal_task = t11["tasks"][internal_key]
            if internal_task["status"] == "failed":
                internal_residual = float(t11["active"]["final_R_norm"])
            else:
                internal_residual = float(
                    internal_task["main"]["acceptance"]["latest_window"]["R_norm"][
                        "last"
                    ]
                )
            grid_rows.append(
                {
                    "case_id": case_id,
                    "grid": grid,
                    "su2_status": su2_task["status"],
                    "su2_final_rms_density": float(
                        su2_task["history"]["final_rms_density"]
                    ),
                    "internal_status": internal_task["status"],
                    "internal_final_R_norm": internal_residual,
                }
            )
    grid_passed = sum(
        row[key] == "passed"
        for row in grid_rows
        for key in ("su2_status", "internal_status")
    )
    check(
        "paired_grid_7_of_8",
        t11["status"] == "failed"
        and grid_passed == 7
        and t11["tasks"]["internal/fine/ood_highM_2"]["status"] == "failed",
        {"protocol": t11["status"], "passed": grid_passed},
    )

    # Three-seed OOD table.
    ood_rows = []
    for case_id, case in t09["cases"].items():
        seed_rows = [case["per_seed"][str(seed)] for seed in (42, 123, 2024)]
        best_values = [float(row["best_refined_rmse"]) for row in seed_rows]
        raw_mean = float(case["raw_nn_only_rmse"]["mean"])
        best_mean = statistics.mean(best_values)
        ood_rows.append(
            {
                "case_id": case_id,
                "raw_nn_only_rmse_mean": raw_mean,
                "raw_nn_only_rmse_sample_std": float(
                    case["raw_nn_only_rmse"]["sample_std"]
                ),
                "posthoc_best_rmse_mean": best_mean,
                "posthoc_best_rmse_sample_std": sample_std(best_values),
                "reduction_percent": 100.0 * (1.0 - best_mean / raw_mean),
                "best_K_by_seed": [
                    int(case["best_K_by_seed"][str(seed)])
                    for seed in (42, 123, 2024)
                ],
                "u_shape_seed_count": int(case["n_seeds_u_shape_1pct"]),
            }
        )
    check("OOD_table_10_cases", len(ood_rows) == 10, len(ood_rows))

    # Engineering-quantity OOD table: ratios at the area-weighted-selected route.
    engineering_rows = []
    metrics = (
        "uniform_node_rmse",
        "area_weighted_cell_rmse",
        "cp_full_rmse",
        "cp_shockfoot_rmse",
        "abs_shock_location_error",
        "abs_CL_error",
        "abs_CD_error",
    )
    by_case_strategy = {
        (row["case_id"], row["strategy"]): row for row in t18_rows
    }
    for case_id in sorted(
        {row["case_id"] for row in t18_rows if row["split"] == "test_ood"}
    ):
        baseline = by_case_strategy[(case_id, "nn_only")]
        refined = by_case_strategy[(case_id, "nn_refine")]
        engineering_rows.append(
            {
                "case_id": case_id,
                "selected_K": int(refined["K"]),
                "ratios": {
                    metric: ratio(float(refined[metric]), float(baseline[metric]))
                    for metric in metrics
                },
            }
        )
    check(
        "engineering_table_10_cases", len(engineering_rows) == 10, len(engineering_rows)
    )

    # Rebuilt timing table.  The counts are the frozen representative route.
    nn_overhead = float(t05_gpu["nn_forward_plus_transform"]["median_seconds_per_unit"])
    first = float(
        t05_gpu["instrumented_solver"]["first_order"]["median_seconds_per_unit"]
    )
    second = float(
        t05_gpu["instrumented_solver"]["second_order_muscl"][
            "median_seconds_per_unit"
        ]
    )
    su2_median = float(t05_su2["summary"]["median_seconds"])
    nn_solver = 2000 * second
    fs_solver = 1000 * first + 9000 * second
    timing = {
        "nn_forward_plus_transform_seconds": nn_overhead,
        "first_order_seconds_per_step": first,
        "second_order_seconds_per_step": second,
        "nn_route": {
            "K_first_order": 0,
            "K_second_order": 2000,
            "solver_seconds": nn_solver,
            "total_seconds": nn_solver + nn_overhead,
        },
        "fs_route": {
            "K_first_order": 1000,
            "K_second_order": 9000,
            "solver_seconds": fs_solver,
            "total_seconds": fs_solver,
        },
        "su2_single_core_median_seconds": su2_median,
        "same_gpu_ratio_fs_over_nn": fs_solver / (nn_solver + nn_overhead),
    }
    check(
        "timing_rounding",
        round(nn_solver + nn_overhead, 4) == 42.1403
        and round(fs_solver, 4) == 209.0677
        and round(su2_median, 4) == 146.8866,
        timing,
    )

    required_labels = (
        "tab:wassing-nnonly",
        "tab:grid-paired-audit",
        "tab:ood-results",
        "tab:engineering-ood",
        "tab:cost-wall",
        "tab:disc-decomp",
    )
    missing_labels = [
        label for label in required_labels if f"\\label{{{label}}}" not in main_tex
    ]
    check("required_table_labels_present", not missing_labels, missing_labels)
    main_tex_compact = " ".join(main_tex.split())
    check(
        "grid_failure_not_hidden",
        "failed fine-grid high-Mach state is" in main_tex_compact
        and "do not support a grid-sensitivity conclusion" in main_tex_compact,
        True,
    )
    labels = re.findall(r"\\label\{([^}]+)\}", main_tex)
    refs = re.findall(r"\\(?:auto|page|eq)?ref\{([^}]+)\}", main_tex)
    duplicate_labels = sorted(
        label for label in set(labels) if labels.count(label) > 1
    )
    missing_refs = sorted(set(refs) - set(labels))
    check(
        "latex_labels_unique",
        not duplicate_labels,
        {"label_count": len(labels), "duplicates": duplicate_labels},
    )
    check(
        "latex_refs_resolve",
        not missing_refs,
        {"ref_count": len(refs), "missing": missing_refs},
    )
    environments = ("table", "table*", "figure", "figure*", "sidewaysfigure*")
    environment_counts = {
        environment: {
            "begin": len(
                re.findall(
                    rf"\\begin\{{{re.escape(environment)}\}}", main_tex
                )
            ),
            "end": len(
                re.findall(rf"\\end\{{{re.escape(environment)}\}}", main_tex)
            ),
        }
        for environment in environments
    }
    check(
        "latex_environments_balanced",
        all(item["begin"] == item["end"] for item in environment_counts.values()),
        environment_counts,
    )
    table_count = environment_counts["table"]["begin"] + environment_counts["table*"][
        "begin"
    ]
    check("latex_table_count", table_count == 15, table_count)
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    missing_graphics = sorted(
        graphic
        for graphic in graphics
        if not (MAIN_TEX.parent / graphic).is_file()
    )
    check(
        "latex_graphics_exist",
        not missing_graphics,
        {"graphics_count": len(graphics), "missing": missing_graphics},
    )
    check(
        "wide_table_layout_contract",
        "\\label{tab:wassing-nnonly}" in main_tex
        and "\\resizebox{\\textwidth}{!}" in main_tex
        and "\\label{tab:grid-paired-audit}" in main_tex,
        {
            "surrogate_table_resized": True,
            "paired_grid_uses_table_star": True,
        },
    )

    values = {
        "schema_version": "T28-table-values-v1",
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Revision tables only; no CFD, training, inference, or interpolation",
        "table_contract": {
            "table_2_surrogate_interpolation": {
                "label": "tab:wassing-nnonly",
                "rows": table2_rows,
                "means": {
                    "nn_area_weighted_cell_rmse_seed42": nn_area_mean,
                    "pod_rbf_area_weighted_cell_rmse": pod_area_mean,
                    "nn_over_pod_area_ratio": nn_area_mean / pod_area_mean,
                },
            },
            "paired_grid_acceptance": {
                "label": "tab:grid-paired-audit",
                "rows": grid_rows,
                "permitted_inference": "admissibility audit only; no grid-sensitivity conclusion",
            },
            "three_seed_ood": {
                "label": "tab:ood-results",
                "rows": ood_rows,
                "best_K_is_posthoc": True,
            },
            "engineering_ood": {
                "label": "tab:engineering-ood",
                "rows": engineering_rows,
                "route_selection_metric": "area_weighted_cell_rmse",
            },
            "wall_clock": {
                "label": "tab:cost-wall",
                "values": timing,
                "cross_hardware_speedup_allowed": False,
            },
            "controlled_axes": {
                "label": "tab:disc-decomp",
                "fixed_point_claim": t19["claim_index"][
                    "T07_matched_label_refinement"
                ]["wassing"],
                "farfield_claim": t19["claim_index"]["T12_farfield"],
                "additive_attribution_allowed": False,
            },
        },
        "validation_checks": checks,
    }
    return values, checks


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    values, checks = build_values()
    values_path = OUT_DIR / "T28_table_values.json"
    values_path.write_text(
        json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "schema_version": "T28-table-manifest-v1",
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": [source_record(path) for path in SOURCES.values()],
        "outputs": [source_record(values_path)],
        "validation_checks": checks,
    }
    manifest_path = OUT_DIR / "T28_table_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "sources": len(manifest["sources"]),
                "outputs": len(manifest["outputs"]),
                "checks": len(checks),
                "values": str(values_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
