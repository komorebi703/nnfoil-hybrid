#!/usr/bin/env python3
"""Build the T19 evidence freeze and cross-document consistency audit.

The script is intentionally read-only with respect to T04--T18 evidence.
It writes only the three T19 JSON products under ``修订证据/T19``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


WORKSPACE = Path(__file__).resolve().parents[3]
EVIDENCE = WORKSPACE / "修订证据"
OUTPUT = EVIDENCE / "T19"


CANONICAL_SOURCES = [
    ("T04", "T04/T04_seed42_unified_metrics.json", "unified metric and engineering baseline"),
    ("T05", "T05/T05_gpu_timing_wassing_a_clean.json", "GPU timing protocol"),
    ("T05", "T05/T05_legacy_timing_audit.json", "legacy timing provenance audit"),
    ("T05", "T05/T05_su2_wassing_a_3rep_20260724.json", "independent single-core SU2 timing"),
    ("T06", "T06/T06_full_manifest_latest.json", "114-case matched-label manifest"),
    ("T06", "T06/T06_plot3d_grid_audit.json", "coarse-grid geometry audit"),
    ("T07", "T07/T07_training_protocol.json", "matched-label three-seed training protocol"),
    ("T07", "T07/T07_pareto/T07_pareto_protocol.json", "matched-label Pareto protocol"),
    ("T07", "T07/T07_matched_pareto_3seed_summary.json", "matched-label three-seed summary"),
    ("T08", "T08/T08_restart_feasibility_audit.json", "SU2 restart conversion audit"),
    ("T08", "T08/T08_four_case_summary.json", "four-case SU2 restart summary"),
    ("T09", "T09/T09_refinement/T09_refinement_protocol.json", "original-label OOD protocol"),
    ("T09", "T09/T09_refinement/T09_refinement_summary.json", "original-label OOD three-seed summary"),
    ("T10", "T10/training/T10_training_ablation_protocol.json", "N=25/50 training protocol"),
    ("T10", "T10/T10_nn_only_training_size_3seed_summary.json", "N=25/50/100 NN-only summary"),
    ("T10", "T10/T10_pareto/T10_pareto_ablation_protocol.json", "N=25/50 Pareto protocol"),
    ("T10", "T10/T10_training_size_pareto_3N_summary.json", "N=25/50/100 Pareto summary"),
    ("T11", "T11/T11_grid_resume/T11_grid_resume_manifest.json", "converged 800x400 grid manifest"),
    (
        "T11",
        "T11/T11_dual_solver_grid_sensitivity_v2_failed/T11_grid_sensitivity_protocol.json",
        "paired-grid attempt; expected failed boundary",
    ),
    ("T11", "T11/T11_cfl_probe_v2_terminal/T11_cfl_probe_manifest.json", "fine-grid CFL probe"),
    ("T12", "T12/T12_characteristic_R30/T12_farfield_protocol.json", "characteristic-farfield control"),
    ("T13", "T13/T13_protocol_control/T13_preflight_audit.json", "protocol-control preflight"),
    ("T13", "T13/T13_protocol_control/T13_protocol_control.json", "protocol-control protocol"),
    ("T13", "T13/T13_protocol_control/T13_protocol_control_results.json", "40-route results"),
    ("T13", "T13/T13_protocol_control/T13_protocol_control_summary.json", "equal-wall-time summary"),
    ("T14", "T14/T14_pod_rbf_baseline.json", "POD+RBF baseline"),
    ("T15", "T15/T15_reference_free_stopping_audit.json", "reference-free stopping audit"),
    ("T16", "T16/T16_nn_only_val_lhs_3seed.json", "20-case val_lhs NN-only baseline"),
    (
        "T16",
        "T16/T16_sampled_strategy_map/T16_sampled_strategy_preflight_audit.json",
        "sampled-map preflight",
    ),
    ("T16", "T16/T16_sampled_strategy_map/T16_sampled_strategy_protocol.json", "sampled-map protocol"),
    ("T16", "T16/T16_sampled_strategy_map/T16_sampled_strategy_results.json", "sampled-map results"),
    ("T16", "T16/T16_sampled_strategy_map/T16_sampled_strategy_summary.json", "sampled-map summary"),
    (
        "T16",
        "T16/T16_sampled_strategy_map/figure_postprocess_v3/T16_sampled_strategy_map_figure_manifest.json",
        "visually accepted sampled-map figure manifest",
    ),
    (
        "T17",
        "T17/T17_node_cell_smoothing_v2/T17_node_cell_smoothing_protocol.json",
        "node-cell projection v2 protocol",
    ),
    (
        "T17",
        "T17/T17_node_cell_smoothing_v2/T17_node_cell_smoothing_results.json",
        "node-cell projection v2 results",
    ),
    (
        "T18",
        "T18/T18_engineering_metrics_v1/T18_preflight_audit.json",
        "engineering-metric preflight",
    ),
    (
        "T18",
        "T18/T18_engineering_metrics_v1/T18_engineering_metrics_protocol.json",
        "engineering-metric protocol",
    ),
    (
        "T18",
        "T18/T18_engineering_metrics_v1/T18_engineering_metrics_results.json",
        "34-case x 3-strategy results",
    ),
    (
        "T18",
        "T18/T18_engineering_metrics_v1/T18_engineering_metrics_summary.json",
        "engineering-metric summary",
    ),
]


EXCLUDED_SOURCES = [
    {
        "path": "T06/T06_full_manifest_snapshot_1000.json",
        "reason": "intermediate snapshot; superseded by T06_full_manifest_latest.json",
    },
    {
        "path": "T06/T06_full_manifest_snapshot_1016.json",
        "reason": "intermediate snapshot; superseded by T06_full_manifest_latest.json",
    },
    {
        "path": "T06/T06_full_manifest_snapshot_1330.json",
        "reason": "intermediate snapshot; superseded by T06_full_manifest_latest.json",
    },
    {
        "path": "T07/T07_pareto_protocol_latest.json",
        "reason": "download alias; nested T07_pareto_protocol.json is authoritative",
    },
    {
        "path": "T10/T10_pareto/T10_pareto_ablation_protocol_latest.json",
        "reason": "stale running snapshot; authoritative protocol is complete",
    },
    {
        "path": "T10/training/T10_training_ablation_protocol_latest.json",
        "reason": "download alias; authoritative non-latest protocol is frozen",
    },
    {
        "path": "T11/T11_v1_protocol_terminated.json",
        "reason": "terminated v1 attempt; superseded by v2 evidence boundary",
    },
    {
        "path": "T11/T11_grid_failed/T11_grid_manifest.json",
        "reason": "pre-resume grid attempt; superseded by converged resume manifest",
    },
    {
        "path": "T16/T16_sampled_strategy_map/T16_sampled_strategy_preflight_audit_stdout.json",
        "reason": "console transcript with .json suffix; not valid JSON",
    },
    {
        "path": "T16/T16_sampled_strategy_map/figure_postprocess/T16_sampled_strategy_map_figure_manifest.json",
        "reason": "superseded figure postprocess",
    },
    {
        "path": "T16/T16_sampled_strategy_map/figure_postprocess_v2/T16_sampled_strategy_map_figure_manifest.json",
        "reason": "superseded by visually accepted v3",
    },
    {
        "path": "T17/T17_node_cell_smoothing/T17_node_cell_smoothing_results.json",
        "reason": "v1 superseded by corrected v2",
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(relative: str) -> Any:
    path = EVIDENCE / relative
    return json.loads(path.read_text(encoding="utf-8-sig"))


def status_of(payload: Any) -> str | None:
    return payload.get("status") if isinstance(payload, dict) else None


def sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def build_manifest() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    loaded: dict[str, Any] = {}
    for task, relative, role in CANONICAL_SOURCES:
        path = EVIDENCE / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = load_json(relative)
        loaded[relative] = payload
        entries.append(
            {
                "task": task,
                "path": f"修订证据/{relative}",
                "role": role,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "top_level_status": status_of(payload),
            }
        )
    return entries, loaded


def build_claim_index(data: dict[str, Any]) -> dict[str, Any]:
    t04 = data["T04/T04_seed42_unified_metrics.json"]
    case_ids = ["wassing_a", "wassing_b", "wassing_c", "wassing_d"]
    t04_rows = []
    for case_id in case_ids:
        case = t04["cases"][case_id]
        t04_rows.append(
            {
                "case_id": case_id,
                "uniform_node_rmse": case["field_metrics"]["uniform_node"]["rmse"],
                "eq13_rmae_percent": case["submitted_table2_audit"]["eq13_rmae_percent"],
                "submitted_mislabeled_value_percent": case["submitted_table2_audit"]["submitted_value"],
            }
        )

    t05_gpu = data["T05/T05_gpu_timing_wassing_a_clean.json"]
    t05_su2 = data["T05/T05_su2_wassing_a_3rep_20260724.json"]
    t06 = data["T06/T06_full_manifest_latest.json"]
    t07 = data["T07/T07_matched_pareto_3seed_summary.json"]
    t09 = data["T09/T09_refinement/T09_refinement_summary.json"]
    t14 = data["T14/T14_pod_rbf_baseline.json"]
    t15 = data["T15/T15_reference_free_stopping_audit.json"]
    t16 = data["T16/T16_sampled_strategy_map/T16_sampled_strategy_summary.json"]
    t18 = data["T18/T18_engineering_metrics_v1/T18_engineering_metrics_summary.json"]

    t09_raw: list[float] = []
    t09_best: list[float] = []
    t09_k2000_improved = 0
    t09_ushape = 0
    t09_best_k: Counter[int] = Counter()
    seed_means_raw: dict[str, list[float]] = {"42": [], "123": [], "2024": []}
    seed_means_best: dict[str, list[float]] = {"42": [], "123": [], "2024": []}
    for case in t09["cases"].values():
        t09_ushape += int(case["n_seeds_u_shape_1pct"])
        for seed, row in case["per_seed"].items():
            raw = float(row["raw_nn_only_rmse"])
            best = float(row["best_refined_rmse"])
            t09_raw.append(raw)
            t09_best.append(best)
            seed_means_raw[seed].append(raw)
            seed_means_best[seed].append(best)
            t09_best_k[int(row["best_refined_K"])] += 1
            if float(row["points"]["2000"]["rmse_total"]) < raw:
                t09_k2000_improved += 1
    raw_seed_means = [sum(rows) / len(rows) for rows in seed_means_raw.values()]
    best_seed_means = [sum(rows) / len(rows) for rows in seed_means_best.values()]
    t09_raw_mean = sum(t09_raw) / len(t09_raw)
    t09_best_mean = sum(t09_best) / len(t09_best)

    return {
        "T04_metric_correction": {
            "status": t04["status"],
            "cases": t04_rows,
            "eq13_rmae_percent_mean_seed42": sum(r["eq13_rmae_percent"] for r in t04_rows) / 4,
            "submitted_values_equal_100x_rmse": t04["submitted_table2_metric_audit"][
                "all_four_values_exact_after_rounding"
            ],
            "direct_pinn_ratio_allowed": False,
            "reason": (
                "Published PINN uses per-variable MAE/range for Cp and local Mach at "
                "uniform physical points; present Eq.13 uses rho,u,v,p on O-grid nodes."
            ),
        },
        "T05_timing": {
            "nn_forward_median_seconds": t05_gpu["nn_forward"]["median_seconds_per_unit"],
            "nn_forward_plus_transform_median_seconds": t05_gpu["nn_forward_plus_transform"][
                "median_seconds_per_unit"
            ],
            "instrumented_first_order_median_seconds_per_step": t05_gpu["instrumented_solver"][
                "first_order"
            ]["median_seconds_per_unit"],
            "instrumented_second_order_median_seconds_per_step": t05_gpu["instrumented_solver"][
                "second_order_muscl"
            ]["median_seconds_per_unit"],
            "su2_wassing_a_single_core_median_seconds": t05_su2["summary"]["median_seconds"],
            "cross_hardware_speedup_allowed": False,
        },
        "T06_matched_labels": {
            "status": t06["status"],
            "case_count": len(t06["cases"]),
            "case_status_counts": dict(Counter(row["status"] for row in t06["cases"].values())),
        },
        "T07_matched_label_refinement": {
            "status": t07["status"],
            "wassing": t07["wassing"]["three_seed"],
            "ood": t07["ood"]["three_seed_posthoc_best"],
            "boundary": t07["scientific_boundary"],
        },
        "T09_original_label_ood": {
            "status": t09["status"],
            "seed_case_pairs": len(t09_raw),
            "raw_nn_only_rmse_mean": t09_raw_mean,
            "raw_nn_only_seed_mean_sample_sd": sample_sd(raw_seed_means),
            "posthoc_best_rmse_mean": t09_best_mean,
            "posthoc_best_seed_mean_sample_sd": sample_sd(best_seed_means),
            "aggregate_reduction_percent": 100.0 * (1.0 - t09_best_mean / t09_raw_mean),
            "u_shape_seed_case_pairs": t09_ushape,
            "best_k_distribution": {str(k): v for k, v in sorted(t09_best_k.items())},
            "k2000_improved_seed_case_pairs": t09_k2000_improved,
        },
        "T10_training_budget": data["T10/T10_training_size_pareto_3N_summary.json"]["conclusion"],
        "T11_grid_sensitivity": {
            "grid_status": data["T11/T11_grid_resume/T11_grid_resume_manifest.json"]["status"],
            "paired_solver_status": data[
                "T11/T11_dual_solver_grid_sensitivity_v2_failed/T11_grid_sensitivity_protocol.json"
            ]["status"],
            "paired_solver_passed_tasks": 7,
            "paired_solver_total_tasks": 8,
            "conclusion_allowed": False,
            "required_wording": "selected discrete reference/grid/solver pairing",
        },
        "T12_farfield": {
            "status": data["T12/T12_characteristic_R30/T12_farfield_protocol.json"]["status"],
            "dirichlet_rmse": 0.003394160,
            "characteristic_rmse": 0.003404440,
            "characteristic_over_dirichlet": 1.0030285,
            "causal_conclusion": "farfield change does not explain the same-protocol discrepancy",
        },
        "T13_protocol_control": {
            "status": data["T13/T13_protocol_control/T13_protocol_control_summary.json"]["status"],
            "cases": len(data["T13/T13_protocol_control/T13_protocol_control_summary.json"]["cases"]),
            "routes_per_case": 5,
            "expected_routes": 40,
        },
        "T14_pod_rbf": {
            "status": t14["status"],
            "wassing_uniform_node_rmse_mean": t14["results"]["val_wassing"]["summary"][
                "uniform_node_rmse"
            ]["mean"],
            "wassing_eq13_rmae_percent_mean": 100.0
            * t14["results"]["val_wassing"]["summary"]["uniform_node_rmae"]["mean"],
            "ood_uniform_node_rmse_mean": t14["results"]["test_ood"]["summary"][
                "uniform_node_rmse"
            ]["mean"],
        },
        "T15_reference_free_stopping": {
            "status": t15["status"],
            "case_count": len(t15["rows"]),
            "interpretation": t15["interpretation_rule"],
        },
        "T16_sampled_strategy_map": {
            "status": t16["status"],
            "case_count": t16["case_count"],
            "strategy_counts": t16["strategy_counts"],
            "domain_counts": t16["domain_counts"],
            "interpolation_used": False,
        },
        "T17_node_cell_projection": {
            "status": data[
                "T17/T17_node_cell_smoothing_v2/T17_node_cell_smoothing_results.json"
            ]["status"],
            "authoritative_version": "v2",
            "scope": ["wassing_a", "ood_highM_2"],
        },
        "T18_engineering_metrics": {
            "status": t18["status"],
            "case_count": t18["case_count"],
            "strategy_count": t18["strategy_count"],
            "row_count": t18["row_count"],
            "comparisons": t18["comparisons"],
            "key_cases": t18["key_cases"],
        },
    }


def audit_documents() -> dict[str, Any]:
    targets = {
        "manuscript": WORKSPACE / "paper4_revision/main.tex",
        "response": WORKSPACE / "CAFD2600733_回复信骨架.md",
        "plan": WORKSPACE / "CAFD2600733_修订计划.md",
        "T14_report": WORKSPACE / "CAFD2600733_T14_POD_RBF插值基线.md",
        "T18_report": WORKSPACE / "CAFD2600733_T18_工程量全量冻结结论.md",
        "README": WORKSPACE / "nnfoil-hybrid-main/nnfoil-hybrid-main/README.md",
    }
    texts = {name: path.read_text(encoding="utf-8") for name, path in targets.items()}
    forbidden_active_claims = {
        "old_abstract_direct_ratio": r"mean relative mean absolute\s+error.*0\.38.*1\.11",
        "same_metric_5p2_claim": r"under the same metric.{0,80}5\.2",
        "retain_5p2_claim": r"retain the 5\.2-fold number",
        "matched_rmae_ranking": r"Under the matched \\rmae\{\} metric",
    }
    hits = []
    for name, text in texts.items():
        for check_id, pattern in forbidden_active_claims.items():
            for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL):
                line = text.count("\n", 0, match.start()) + 1
                hits.append({"document": name, "check_id": check_id, "line": line})

    contradictions = [
        {
            "id": "C01_TABLE2_METRIC_MISLABEL",
            "severity": "critical",
            "status": "resolved_in_T19",
            "finding": "Submitted 0.32/0.31/0.32/0.58 values were 100xRMSE, not Eq.13 RMAE.",
            "impact": "Invalidated the matched-RMAE and 5.2x supervised-versus-PINN claim.",
            "remediation": "Correct Table 2 to 0.79/0.83/1.09/1.02%, disclose audit, delete direct ratio.",
        },
        {
            "id": "C02_PINN_METRIC_NONCOMMENSURATE",
            "severity": "critical",
            "status": "resolved_in_T19",
            "finding": "PINN and present study differ in variables, normalisation, sampling, references, and supervision.",
            "impact": "No numerical accuracy ranking or ratio is supportable.",
            "remediation": "Retain PINN only as a qualitative calibration point.",
        },
        {
            "id": "C03_SU2_VERSION_PROVENANCE",
            "severity": "high",
            "status": "open_author_confirmation",
            "finding": "Manuscript says v7.5, README says 8.0.1, revision environment used 8.5.0.",
            "impact": "Original training-data provenance and reproducibility version are ambiguous.",
            "remediation": "Distinguish archived data-generation version from revision recomputation version after author confirms original provenance.",
        },
        {
            "id": "C04_DATA_GENERATION_TIME",
            "severity": "high",
            "status": "open_author_confirmation",
            "finding": "Reviewer/manuscript 70-min estimate conflicts with README ~8 h and ~4 min/case; T05 times only one audited case.",
            "impact": "Aggregate label-generation cost is not currently reproducible.",
            "remediation": "Do not present 70 min as independently verified; recover original batch logs or report only audited per-case timing.",
        },
        {
            "id": "C05_README_OOD_SUMMARY",
            "severity": "medium",
            "status": "open_T30_repository_update",
            "finding": "README 1.5x-3.4x statement predates T09 three-seed frozen results.",
            "impact": "Repository summary and revised manuscript would describe different evidence generations.",
            "remediation": "Update README from the T19 claim index during repository consistency stage.",
        },
        {
            "id": "C06_T11_INCOMPLETE_GRID_STUDY",
            "severity": "high",
            "status": "controlled_limitation",
            "finding": "Paired grid study is 7/8; fine high-Mach in-house run failed the frozen gate.",
            "impact": "No grid-convergence conclusion may be reported.",
            "remediation": "Use selected-reference/grid/solver wording and disclose the failed boundary.",
        },
        {
            "id": "C07_LEGACY_VS_REAUDITED_FLOOR",
            "severity": "medium",
            "status": "controlled_dual_protocol",
            "finding": "Legacy 8.34e-3 and T12 re-audited 3.39416e-3 are from different protocols.",
            "impact": "They cannot be combined additively or used as one universal floor.",
            "remediation": "Label legacy and re-audited values explicitly; base causal farfield claim only on same-protocol comparison.",
        },
        {
            "id": "C08_STALE_OR_MALFORMED_ARTIFACTS",
            "severity": "medium",
            "status": "resolved_by_exclusion_registry",
            "finding": "T10 has a stale running snapshot; T16 has a non-JSON stdout file; T17 v1 is superseded.",
            "impact": "Naive file discovery can select incorrect evidence.",
            "remediation": "Use only the canonical source registry and explicit exclusion list.",
        },
    ]
    return {
        "documents": {
            name: {
                "path": str(path.relative_to(WORKSPACE)).replace("\\", "/"),
                "sha256": sha256(path),
            }
            for name, path in targets.items()
        },
        "forbidden_active_claim_hits": hits,
        "contradictions": contradictions,
        "submission_ready": False,
        "blocking_open_items": ["C03_SU2_VERSION_PROVENANCE", "C04_DATA_GENERATION_TIME"],
        "nonblocking_scheduled_items": ["C05_README_OOD_SUMMARY"],
    }


def validate(claims: dict[str, Any], document_audit: dict[str, Any]) -> list[dict[str, Any]]:
    checks = [
        (
            "canonical_source_count",
            len(CANONICAL_SOURCES) == 39,
            len(CANONICAL_SOURCES),
        ),
        (
            "T04_mislabel_reproduced",
            claims["T04_metric_correction"]["submitted_values_equal_100x_rmse"] is True,
            claims["T04_metric_correction"]["submitted_values_equal_100x_rmse"],
        ),
        (
            "T06_114_of_114_passed",
            claims["T06_matched_labels"]["case_count"] == 114
            and claims["T06_matched_labels"]["case_status_counts"] == {"passed": 114},
            claims["T06_matched_labels"],
        ),
        (
            "T09_30_seed_case_pairs",
            claims["T09_original_label_ood"]["seed_case_pairs"] == 30,
            claims["T09_original_label_ood"]["seed_case_pairs"],
        ),
        (
            "T11_failure_preserved_not_hidden",
            claims["T11_grid_sensitivity"]["paired_solver_status"] == "failed",
            claims["T11_grid_sensitivity"]["paired_solver_status"],
        ),
        (
            "T13_40_routes",
            claims["T13_protocol_control"]["cases"] * claims["T13_protocol_control"]["routes_per_case"]
            == 40,
            claims["T13_protocol_control"],
        ),
        (
            "T16_30_cases",
            claims["T16_sampled_strategy_map"]["case_count"] == 30,
            claims["T16_sampled_strategy_map"]["case_count"],
        ),
        (
            "T18_34x3_equals_102",
            claims["T18_engineering_metrics"]["case_count"] == 34
            and claims["T18_engineering_metrics"]["strategy_count"] == 3
            and claims["T18_engineering_metrics"]["row_count"] == 102,
            claims["T18_engineering_metrics"],
        ),
        (
            "no_forbidden_active_claims",
            not document_audit["forbidden_active_claim_hits"],
            document_audit["forbidden_active_claim_hits"],
        ),
    ]
    return [
        {"check": check, "passed": bool(passed), "observed": observed}
        for check, passed, observed in checks
    ]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_entries, loaded = build_manifest()
    claims = build_claim_index(loaded)
    document_audit = audit_documents()
    checks = validate(claims, document_audit)
    status = "passed_with_open_provenance_items" if all(c["passed"] for c in checks) else "failed"
    generated_at = datetime.now(timezone.utc).isoformat()

    manifest = {
        "schema_version": "T19-source-manifest-v1",
        "status": "passed",
        "generated_at_utc": generated_at,
        "source_count": len(source_entries),
        "sources": source_entries,
        "excluded_sources": EXCLUDED_SOURCES,
    }
    frozen = {
        "schema_version": "T19-frozen-results-v1",
        "status": status,
        "generated_at_utc": generated_at,
        "usage_contract": (
            "All revised manuscript numbers must be sourced from this claim index or "
            "from a canonical file in T19_source_hash_manifest.json. Excluded files "
            "must not be cited."
        ),
        "claim_index": claims,
        "validation_checks": checks,
    }
    audit = {
        "schema_version": "T19-contradiction-audit-v1",
        "status": status,
        "generated_at_utc": generated_at,
        **document_audit,
    }

    outputs = {
        "T19_source_hash_manifest.json": manifest,
        "T19_frozen_results.json": frozen,
        "T19_contradiction_audit.json": audit,
    }
    for filename, payload in outputs.items():
        (OUTPUT / filename).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    for filename in outputs:
        path = OUTPUT / filename
        print(f"{filename}\t{path.stat().st_size}\t{sha256(path)}")
    print(f"status\t{status}")


if __name__ == "__main__":
    main()
