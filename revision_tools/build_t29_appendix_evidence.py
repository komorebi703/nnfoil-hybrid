#!/usr/bin/env python3
"""Build the frozen evidence and figure used by the T29 appendices.

This is a post-processing-only task.  It reads the already completed T16,
T17, and T18 evidence, verifies every route/history hash, summarizes
admissibility diagnostics for all 34 cases x 2 solver routes, and draws the
representative residual/CL histories used in Appendix A.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "修订证据"
T16_ROOT = EVIDENCE / "T16" / "T16_sampled_strategy_map"
T17_RESULTS = (
    EVIDENCE
    / "T17"
    / "T17_node_cell_smoothing_v2"
    / "T17_node_cell_smoothing_results.json"
)
T18_ROOT = EVIDENCE / "T18" / "T18_engineering_metrics_v1"
OUT_DIR = EVIDENCE / "T29" / "T29_appendix_evidence"
FIGURE_DIR = ROOT / "paper4_revision" / "figures_t29"
TABLE_DIR = ROOT / "paper4_revision" / "tables_t29"
MAIN_TEX = ROOT / "paper4_revision" / "main.tex"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def split_for(case_id: str) -> str:
    if case_id.startswith("wassing_"):
        return "val_wassing"
    if case_id.startswith("val_lhs_"):
        return "val_lhs"
    if case_id.startswith("ood_"):
        return "test_ood"
    raise ValueError(f"unknown case id: {case_id}")


def route_label(route: str) -> str:
    return {"nn_refine": "NN-init", "fs_cfd": "FS-init"}[route]


def history_path(route_result_path: Path, segment: dict[str, Any]) -> Path:
    return route_result_path.parent / Path(segment["history_path"]).name


def summarize_route(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    segments = payload["segments"]
    if payload["status"] != "passed" or not segments:
        raise RuntimeError(f"route is not a completed pass: {path}")

    for segment in segments:
        local_history = history_path(path, segment)
        if not local_history.is_file():
            raise FileNotFoundError(local_history)
        if sha256(local_history) != segment["history_sha256"]:
            raise RuntimeError(f"history hash mismatch: {local_history}")
        if not segment["completed_requested_iterations"]:
            raise RuntimeError(f"incomplete segment: {local_history}")

    return {
        "case_id": payload["case_id"],
        "split": split_for(payload["case_id"]),
        "route": payload["route"],
        "status": payload["status"],
        "segment_count": len(segments),
        "iterations": sum(int(item["iterations"]) for item in segments),
        "min_rho_pre_floor": min(
            float(item["min_rho_pre_floor"]) for item in segments
        ),
        "min_p_pre_floor": min(
            float(item["min_p_pre_floor"]) for item in segments
        ),
        "rho_floor_activations": sum(
            int(item["rho_floor_activations"]) for item in segments
        ),
        "p_floor_activations": sum(
            int(item["p_floor_activations"]) for item in segments
        ),
        "nonfinite_values": sum(int(item["nonfinite_values"]) for item in segments),
        "terminal_R_norm": float(segments[-1]["final_R_norm"]),
        "terminal_CL": float(segments[-1]["final_CL"]),
        "route_result_path": str(path),
        "route_result_sha256": sha256(path),
    }


def load_curve(route_result_path: Path) -> dict[str, list[float]]:
    route = load_json(route_result_path)
    iteration: list[float] = []
    residual: list[float] = []
    cl: list[float] = []
    for segment in route["segments"]:
        local_history = history_path(route_result_path, segment)
        with gzip.open(local_history, "rt", encoding="utf-8") as stream:
            history = json.load(stream)
        if sha256(local_history) != segment["history_sha256"]:
            raise RuntimeError(f"history hash mismatch: {local_history}")
        start_k = int(segment["start_K"])
        iteration.extend(start_k + int(value) + 1 for value in history["iter"])
        residual.extend(float(value) for value in history["R_norm"])
        cl.extend(float(value) for value in history["CL"])
    return {"iteration": iteration, "R_norm": residual, "CL": cl}


def write_table_rows(case_rows: list[dict[str, Any]], path: Path) -> None:
    lines = []
    for row in case_rows:
        case_tex = row["case_id"].replace("_", r"\_")
        split_tex = row["split"].replace("_", r"\_")
        lines.append(
            f"\\texttt{{{case_tex}}} & \\texttt{{{split_tex}}} & "
            f"{row['nn_min_rho']:.6f} & {row['nn_min_p']:.6f} & "
            f"{row['fs_min_rho']:.6f} & {row['fs_min_p']:.6f} \\\\"
        )
    lines.append(r"\bottomrule")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_histories(route_paths: dict[tuple[str, str], Path]) -> list[Path]:
    palette = {"nn_refine": "#1f5a91", "fs_cfd": "#d47a1f"}
    styles = {"nn_refine": "-", "fs_cfd": "--"}
    cases = [
        ("wassing_a", "Wassing (a)"),
        ("ood_highM_2", "High-Mach OOD: ood_highM_2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8))

    for row_index, (case_id, case_title) in enumerate(cases):
        ax_res = axes[row_index, 0]
        ax_cl = axes[row_index, 1]
        for route in ("nn_refine", "fs_cfd"):
            curve = load_curve(route_paths[(case_id, route)])
            label = route_label(route)
            ax_res.plot(
                curve["iteration"],
                curve["R_norm"],
                color=palette[route],
                linestyle=styles[route],
                linewidth=1.35,
                label=label,
            )
            ax_cl.plot(
                curve["iteration"],
                curve["CL"],
                color=palette[route],
                linestyle=styles[route],
                linewidth=1.35,
                label=label,
            )

        ax_res.axhline(
            1.0e-3,
            color="#555555",
            linestyle=":",
            linewidth=1.0,
            label=r"$R_{\mathrm{norm}}=10^{-3}$",
        )
        ax_res.set_yscale("log")
        ax_res.set_title(f"{case_title}: residual history", fontsize=10)
        ax_cl.set_title(f"{case_title}: lift history", fontsize=10)
        ax_res.set_ylabel(r"$R_{\mathrm{norm}}$")
        ax_cl.set_ylabel(r"$C_L$")
        for axis in (ax_res, ax_cl):
            axis.set_xlabel("cumulative solver iterations")
            axis.grid(True, color="#d9d9d9", linewidth=0.55, alpha=0.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), h_pad=2.2, w_pad=1.8)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURE_DIR / "figA1_solver_histories_t29.pdf"
    png_path = FIGURE_DIR / "figA1_solver_histories_t29.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> None:
    t16_paths = sorted(T16_ROOT.glob("*/nn_refine/route_result.json")) + sorted(
        T16_ROOT.glob("*/fs_cfd/route_result.json")
    )
    t18_paths = sorted(T18_ROOT.glob("wassing_*/nn_refine/route_result.json")) + sorted(
        T18_ROOT.glob("wassing_*/fs_cfd/route_result.json")
    )
    route_paths = t16_paths + t18_paths
    if len(t16_paths) != 60 or len(t18_paths) != 8:
        raise RuntimeError(
            f"unexpected route counts: T16={len(t16_paths)}, T18={len(t18_paths)}"
        )

    summaries = sorted(
        (summarize_route(path) for path in route_paths),
        key=lambda row: (row["case_id"], row["route"]),
    )
    cases = sorted({row["case_id"] for row in summaries})
    if len(cases) != 34:
        raise RuntimeError(f"expected 34 cases, found {len(cases)}")

    by_key = {(row["case_id"], row["route"]): row for row in summaries}
    case_rows = []
    for case_id in cases:
        nn = by_key[(case_id, "nn_refine")]
        fs = by_key[(case_id, "fs_cfd")]
        case_rows.append(
            {
                "case_id": case_id,
                "split": split_for(case_id),
                "nn_min_rho": nn["min_rho_pre_floor"],
                "nn_min_p": nn["min_p_pre_floor"],
                "fs_min_rho": fs["min_rho_pre_floor"],
                "fs_min_p": fs["min_p_pre_floor"],
            }
        )

    total_rho_hits = sum(row["rho_floor_activations"] for row in summaries)
    total_p_hits = sum(row["p_floor_activations"] for row in summaries)
    total_nonfinite = sum(row["nonfinite_values"] for row in summaries)
    min_rho = min(row["min_rho_pre_floor"] for row in summaries)
    min_p = min(row["min_p_pre_floor"] for row in summaries)
    if min_rho <= 1.0e-6 or min_p <= 1.0e-6:
        raise RuntimeError(f"positivity margin violated: rho={min_rho}, p={min_p}")
    if total_rho_hits or total_p_hits or total_nonfinite:
        raise RuntimeError(
            "unexpected safety activation: "
            f"rho={total_rho_hits}, p={total_p_hits}, nonfinite={total_nonfinite}"
        )

    selected_route_paths = {
        ("wassing_a", route): T18_ROOT
        / "wassing_a"
        / route
        / "route_result.json"
        for route in ("nn_refine", "fs_cfd")
    }
    selected_route_paths.update(
        {
            ("ood_highM_2", route): T16_ROOT
            / "ood_highM_2"
            / route
            / "route_result.json"
            for route in ("nn_refine", "fs_cfd")
        }
    )
    figure_paths = draw_histories(selected_route_paths)

    t17 = load_json(T17_RESULTS)
    projection = {}
    for case_id in ("wassing_a", "ood_highM_2"):
        case = t17["cases"][case_id]
        projection[case_id] = {
            "node_rmse": case["nn_vs_su2_field_metrics"]["uniform_node"]["rmse"],
            "cell_rmse": case["nn_vs_su2_field_metrics"]["uniform_cell"]["rmse"],
            "rmse_reduction_percent": -case["nn_vs_su2_field_metrics"][
                "projection_effect_percent"
            ]["rmse"],
            "shock_projection_effect_percent": case["su2_reference_shock"][
                "projection_effect_percent"
            ],
            "window_sensitivity": case["su2_reference_shock"][
                "window_sensitivity"
            ],
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "T29_route_admissibility_68.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows_path = TABLE_DIR / "tabA1_admissibility_rows_t29.tex"
    write_table_rows(case_rows, rows_path)

    summary = {
        "schema_version": "T29-appendix-evidence-v1",
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "post-processing only; no CFD, training, inference, or interpolation",
        "admissibility": {
            "case_count": len(cases),
            "route_count": len(summaries),
            "segment_count": sum(row["segment_count"] for row in summaries),
            "completed_iterations": sum(row["iterations"] for row in summaries),
            "minimum_rho_pre_floor": min_rho,
            "minimum_p_pre_floor": min_p,
            "rho_floor_activations": total_rho_hits,
            "p_floor_activations": total_p_hits,
            "nonfinite_values": total_nonfinite,
            "positivity_floor": 1.0e-6,
            "case_rows": case_rows,
        },
        "representative_histories": {
            "cases": ["wassing_a", "ood_highM_2"],
            "routes": ["nn_refine", "fs_cfd"],
            "selection": "pre-declared in-distribution and strong-shock OOD cases",
        },
        "projection_audit": projection,
    }
    summary_path = OUT_DIR / "T29_appendix_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    main_tex = MAIN_TEX.read_text(encoding="utf-8")
    required_labels = {
        "app:solver-credibility",
        "fig:appendix-solver-histories",
        "tab:appendix-admissibility",
        "app:metrics-projection",
        "tab:appendix-projection",
    }
    labels = re.findall(r"\\label\{([^}]+)\}", main_tex)
    refs = re.findall(r"\\(?:auto|page|eq)?ref\{([^}]+)\}", main_tex)
    duplicate_labels = sorted(
        label for label in set(labels) if labels.count(label) > 1
    )
    missing_refs = sorted(set(refs) - set(labels))
    missing_required_labels = sorted(required_labels - set(labels))
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    missing_graphics = sorted(
        graphic
        for graphic in graphics
        if not (MAIN_TEX.parent / graphic).is_file()
    )
    environments = (
        "table",
        "table*",
        "longtable",
        "figure",
        "figure*",
        "sidewaysfigure*",
    )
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
    latex_checks = {
        "required_appendix_labels_present": not missing_required_labels,
        "labels_unique": not duplicate_labels,
        "references_resolve": not missing_refs,
        "environments_balanced": all(
            item["begin"] == item["end"] for item in environment_counts.values()
        ),
        "graphics_exist": not missing_graphics,
        "longtable_input_present": (
            "\\input{tables_t29/tabA1_admissibility_rows_t29.tex}" in main_tex
            and rows_path.is_file()
        ),
        "numeric_contract_present": all(
            text in main_tex
            for text in (
                "68 routes",
                "238 registered history segments",
                "340,000 completed solver",
                "\\rho_{\\min}=0.411697",
                "p_{\\min}=0.337205",
            )
        ),
    }
    if not all(latex_checks.values()):
        raise RuntimeError(
            "T29 LaTeX audit failed: "
            + json.dumps(
                {
                    "checks": latex_checks,
                    "missing_required_labels": missing_required_labels,
                    "duplicate_labels": duplicate_labels,
                    "missing_refs": missing_refs,
                    "missing_graphics": missing_graphics,
                    "environment_counts": environment_counts,
                },
                ensure_ascii=False,
            )
        )

    source_paths = route_paths + [
        T17_RESULTS,
        MAIN_TEX,
        Path(__file__).resolve(),
    ]
    output_paths = [summary_path, csv_path, rows_path] + figure_paths
    manifest = {
        "schema_version": "T29-appendix-manifest-v1",
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": [record(path) for path in source_paths],
        "outputs": [record(path) for path in output_paths],
        "checks": {
            "t16_routes": len(t16_paths),
            "t18_routes": len(t18_paths),
            "cases": len(cases),
            "all_routes_passed": all(row["status"] == "passed" for row in summaries),
            "all_histories_hash_verified": True,
            "all_requested_segments_complete": True,
            "minimums_above_floor": min_rho > 1.0e-6 and min_p > 1.0e-6,
            "zero_floor_activations": total_rho_hits == 0 and total_p_hits == 0,
            "zero_nonfinite_values": total_nonfinite == 0,
            "latex": latex_checks,
        },
    }
    manifest_path = OUT_DIR / "T29_appendix_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "cases": len(cases),
                "routes": len(summaries),
                "min_rho": min_rho,
                "min_p": min_p,
                "outputs": [str(path) for path in output_paths],
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
