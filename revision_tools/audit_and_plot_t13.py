#!/usr/bin/env python3
"""Audit downloaded T13 evidence and create manuscript-ready static figures."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


CASES = [
    "wassing_a",
    "wassing_b",
    "wassing_c",
    "wassing_d",
    "ood_highM_3",
    "ood_highA_1",
    "ood_highA_3",
    "ood_lowM_1",
]
ROUTES = [
    "nn_direct_cfl030",
    "nn_warmup1000",
    "fs_warmup1000",
    "fs_direct_cfl015",
    "fs_direct_cfl010",
]
K_BY_PROFILE = {
    "wassing": [0, 100, 1000, 5000, 10000],
    "ood_u_shape": [0, 50, 100, 200, 500, 1000, 2000],
}
ROUTE_LABELS = {
    "nn_direct_cfl030": "NN direct, CFL 0.30",
    "nn_warmup1000": "NN + 1000-step warm-up",
    "fs_warmup1000": "FS + 1000-step warm-up",
    "fs_direct_cfl015": "FS direct, CFL 0.15",
    "fs_direct_cfl010": "FS direct, CFL 0.10",
}
ROUTE_STYLE = {
    "nn_direct_cfl030": {
        "color": "#1f4e79",
        "marker": "o",
        "linestyle": "-",
        "markerfacecolor": "#1f4e79",
    },
    "nn_warmup1000": {
        "color": "#1f4e79",
        "marker": "o",
        "linestyle": "--",
        "markerfacecolor": "white",
    },
    "fs_warmup1000": {
        "color": "#c55a11",
        "marker": "s",
        "linestyle": "-",
        "markerfacecolor": "#c55a11",
    },
    "fs_direct_cfl015": {
        "color": "#c55a11",
        "marker": "^",
        "linestyle": "--",
        "markerfacecolor": "white",
    },
    "fs_direct_cfl010": {
        "color": "#8f4e13",
        "marker": "D",
        "linestyle": ":",
        "markerfacecolor": "white",
    },
}
CASE_TITLES = {
    "wassing_a": "Wassing (a)",
    "wassing_b": "Wassing (b)",
    "wassing_c": "Wassing (c)",
    "wassing_d": "Wassing (d)",
    "ood_highM_3": "OOD high-M 3",
    "ood_highA_1": "OOD high-α 1",
    "ood_highA_3": "OOD high-α 3",
    "ood_lowM_1": "OOD low-M 1",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def local_artifact_path(root: Path, remote_path: str) -> Path:
    marker = "/T13_protocol_control/"
    if marker not in remote_path:
        raise ValueError(f"artifact outside T13 root: {remote_path}")
    relative = remote_path.split(marker, 1)[1]
    return root / Path(relative)


def audit_artifacts(root: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for artifact in protocol["artifacts"]:
        local = local_artifact_path(root, artifact["path"])
        record: dict[str, Any] = {
            "remote_path": artifact["path"],
            "local_path": str(local),
        }
        if not local.is_file():
            record["error"] = "missing"
            mismatches.append(record)
            continue
        checked += 1
        size = local.stat().st_size
        digest = sha256_file(local)
        if size != int(artifact["size_bytes"]) or digest != artifact["sha256"]:
            record.update(
                {
                    "error": "size_or_hash_mismatch",
                    "expected_size": int(artifact["size_bytes"]),
                    "actual_size": size,
                    "expected_sha256": artifact["sha256"],
                    "actual_sha256": digest,
                }
            )
            mismatches.append(record)
    return {
        "registered_artifacts": len(protocol["artifacts"]),
        "checked_artifacts": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def route_index(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        case_id: case_result["routes"]
        for case_id, case_result in results["results"].items()
    }


def audit_matrix(
    results: dict[str, Any], protocol: dict[str, Any], root: Path
) -> dict[str, Any]:
    indexed = route_index(results)
    failures: list[str] = []
    histories = 0
    history_failures: list[dict[str, Any]] = []
    floor_activations = 0
    nonfinite_values = 0

    for case_id in CASES:
        profile = results["results"][case_id]["profile"]
        expected_k = K_BY_PROFILE[profile]
        for route in ROUTES:
            if case_id not in indexed or route not in indexed[case_id]:
                failures.append(f"missing route {case_id}/{route}")
                continue
            payload = indexed[case_id][route]
            if payload["status"] != "passed":
                failures.append(
                    f"{case_id}/{route}: status={payload['status']}"
                )
            accepted_k = [
                int(point["K"])
                for point in payload["points"]
                if point["accepted"]
            ]
            if accepted_k != expected_k:
                failures.append(
                    f"{case_id}/{route}: accepted_K={accepted_k}, "
                    f"expected={expected_k}"
                )
            protocol_route = protocol["runs"][case_id]["routes"][route]
            if protocol_route["status"] != "passed":
                failures.append(
                    f"protocol {case_id}/{route}: "
                    f"status={protocol_route['status']}"
                )
            if protocol_route["accepted_K"] != expected_k:
                failures.append(
                    f"protocol {case_id}/{route}: "
                    f"accepted_K={protocol_route['accepted_K']}"
                )
            for segment in payload["segments"]:
                floor_activations += int(segment["rho_floor_activations"])
                floor_activations += int(segment["p_floor_activations"])
                nonfinite_values += int(segment["nonfinite_values"])
                history = local_artifact_path(root, segment["history_path"])
                histories += 1
                if not history.is_file():
                    history_failures.append(
                        {"path": str(history), "error": "missing"}
                    )
                    continue
                if sha256_file(history) != segment["history_sha256"]:
                    history_failures.append(
                        {"path": str(history), "error": "hash_mismatch"}
                    )
                    continue
                try:
                    with gzip.open(history, "rt", encoding="utf-8") as stream:
                        history_payload = json.load(stream)
                    expected_iterations = int(segment["iterations"])
                    if len(history_payload["iter"]) != expected_iterations:
                        history_failures.append(
                            {
                                "path": str(history),
                                "error": "iteration_count_mismatch",
                                "expected": expected_iterations,
                                "actual": len(history_payload["iter"]),
                            }
                        )
                except Exception as exc:  # pragma: no cover - evidence guard
                    history_failures.append(
                        {
                            "path": str(history),
                            "error": type(exc).__name__,
                            "message": str(exc),
                        }
                    )

    return {
        "expected_routes": len(CASES) * len(ROUTES),
        "matrix_failure_count": len(failures),
        "matrix_failures": failures,
        "compressed_histories": histories,
        "history_failure_count": len(history_failures),
        "history_failures": history_failures,
        "total_floor_activations": floor_activations,
        "total_nonfinite_values": nonfinite_values,
    }


def accepted_points(
    route: dict[str, Any],
) -> list[dict[str, Any]]:
    return [point for point in route["points"] if point["accepted"]]


def best_point(route: dict[str, Any]) -> dict[str, Any]:
    return min(accepted_points(route), key=lambda point: point["rmse_total"])


def budget_best(
    route: dict[str, Any], budget_seconds: float
) -> dict[str, Any] | None:
    eligible = [
        point
        for point in accepted_points(route)
        if float(point["modeled_wall_time_seconds"]) <= budget_seconds + 1e-12
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda point: point["rmse_total"])


def summarize_controls(results: dict[str, Any]) -> dict[str, Any]:
    indexed = route_index(results)
    cases: dict[str, Any] = {}
    same_schedule_ratios: list[float] = []
    schedule_ratios: list[float] = []
    fs015_ratios: list[float] = []
    fs010_ratios: list[float] = []

    for case_id in CASES:
        routes = indexed[case_id]
        best = {name: best_point(routes[name]) for name in ROUTES}
        same_schedule_ratio = (
            best["nn_warmup1000"]["rmse_total"]
            / best["fs_warmup1000"]["rmse_total"]
        )
        schedule_ratio = (
            best["nn_warmup1000"]["rmse_total"]
            / best["nn_direct_cfl030"]["rmse_total"]
        )
        fs015_ratio = (
            best["fs_direct_cfl015"]["rmse_total"]
            / best["fs_warmup1000"]["rmse_total"]
        )
        fs010_ratio = (
            best["fs_direct_cfl010"]["rmse_total"]
            / best["fs_warmup1000"]["rmse_total"]
        )
        same_schedule_ratios.append(same_schedule_ratio)
        schedule_ratios.append(schedule_ratio)
        fs015_ratios.append(fs015_ratio)
        fs010_ratios.append(fs010_ratio)

        common_budget = min(
            max(
                float(point["modeled_wall_time_seconds"])
                for point in accepted_points(routes["nn_warmup1000"])
            ),
            max(
                float(point["modeled_wall_time_seconds"])
                for point in accepted_points(routes["fs_warmup1000"])
            ),
        )
        nn_budget = budget_best(routes["nn_warmup1000"], common_budget)
        fs_budget = budget_best(routes["fs_warmup1000"], common_budget)
        cases[case_id] = {
            "profile": results["results"][case_id]["profile"],
            "same_schedule_best_ratio_nn_to_fs": same_schedule_ratio,
            "same_schedule_best_reduction_percent": 100.0
            * (1.0 - same_schedule_ratio),
            "nn_warmup_to_direct_best_ratio": schedule_ratio,
            "nn_warmup_change_vs_direct_percent": 100.0
            * (schedule_ratio - 1.0),
            "fs_direct_cfl015_to_warmup_best_ratio": fs015_ratio,
            "fs_direct_cfl010_to_warmup_best_ratio": fs010_ratio,
            "common_modeled_budget_seconds": common_budget,
            "same_schedule_budget_ratio_nn_to_fs": (
                nn_budget["rmse_total"] / fs_budget["rmse_total"]
            ),
            "best_points": {
                route: {
                    "K": int(point["K"]),
                    "rmse_total": float(point["rmse_total"]),
                    "modeled_wall_time_seconds": float(
                        point["modeled_wall_time_seconds"]
                    ),
                }
                for route, point in best.items()
            },
        }

    def range_payload(values: list[float]) -> dict[str, float]:
        return {
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / len(values),
        }

    return {
        "cases": cases,
        "aggregate": {
            "same_schedule_ratio_nn_to_fs": range_payload(
                same_schedule_ratios
            ),
            "same_schedule_reduction_percent": range_payload(
                [100.0 * (1.0 - value) for value in same_schedule_ratios]
            ),
            "nn_warmup_change_vs_direct_percent": range_payload(
                [100.0 * (value - 1.0) for value in schedule_ratios]
            ),
            "fs_direct_cfl015_to_warmup_ratio": range_payload(fs015_ratios),
            "fs_direct_cfl010_to_warmup_ratio": range_payload(fs010_ratios),
            "cases_nn_same_schedule_advantage": sum(
                value < 1.0 for value in same_schedule_ratios
            ),
            "case_count": len(CASES),
        },
    }


def write_plot_data_csv(path: Path, results: dict[str, Any]) -> None:
    indexed = route_index(results)
    fields = [
        "case_id",
        "profile",
        "route",
        "K",
        "rmse_total",
        "rmse_p_h",
        "mach_rmse",
        "cp_rmse",
        "cp_wall_rmse",
        "modeled_wall_time_seconds",
        "measured_cumulative_seconds",
        "accepted",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case_id in CASES:
            profile = results["results"][case_id]["profile"]
            for route in ROUTES:
                for point in indexed[case_id][route]["points"]:
                    writer.writerow(
                        {
                            "case_id": case_id,
                            "profile": profile,
                            "route": route,
                            **{
                                field: point[field]
                                for field in fields
                                if field
                                not in ("case_id", "profile", "route")
                            },
                        }
                    )


def create_equal_time_figure(
    root: Path, results: dict[str, Any]
) -> dict[str, Any]:
    indexed = route_index(results)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.55,
            "lines.markersize": 4.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.7), constrained_layout=False)
    handles = []
    labels = []
    for index, case_id in enumerate(CASES):
        ax = axes.flat[index]
        for route in ROUTES:
            points = accepted_points(indexed[case_id][route])
            times = [
                float(point["modeled_wall_time_seconds"]) for point in points
            ]
            errors = [float(point["rmse_total"]) for point in points]
            style = ROUTE_STYLE[route]
            (line,) = ax.plot(
                times,
                errors,
                label=ROUTE_LABELS[route],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style["color"],
                markeredgewidth=0.9,
                zorder=3,
            )
            if index == 0:
                handles.append(line)
                labels.append(ROUTE_LABELS[route])
        ax.set_title(CASE_TITLES[case_id], pad=5)
        ax.set_yscale("log")
        ax.grid(axis="y", color="#d9dde2", linewidth=0.65, alpha=0.9)
        ax.grid(axis="x", color="#edf0f2", linewidth=0.45, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#4a4f55")
        ax.spines["bottom"].set_color("#4a4f55")
        ax.tick_params(colors="#3e4348", length=3)
        if index % 4 == 0:
            ax.set_ylabel("Four-channel RMSE")
        if index >= 4:
            ax.set_xlabel("Modeled wall time (s)")
        if index < 4:
            ax.set_xlim(-4.0, 217.0)
            ax.set_xticks([0, 50, 100, 150, 200])
        else:
            ax.set_xlim(-0.8, 44.0)
            ax.set_xticks([0, 10, 20, 30, 40])

    fig.suptitle(
        "Error versus modeled wall time under controlled initialization schedules",
        x=0.5,
        y=0.985,
        fontsize=12.0,
        color="#22262a",
    )
    fig.text(
        0.5,
        0.945,
        (
            "Seed 42; T05 fixed timing model. "
            "Top: Wassing reference cases. Bottom: pre-registered OOD U-shape cases."
        ),
        ha="center",
        va="top",
        fontsize=9.0,
        color="#555b61",
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=5,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.35,
    )
    fig.subplots_adjust(
        left=0.07, right=0.99, bottom=0.09, top=0.82, wspace=0.27, hspace=0.34
    )
    png = root / "T13_equal_wall_time_pareto.png"
    pdf = root / "T13_equal_wall_time_pareto.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return {
        "png": {
            "path": str(png),
            "size_bytes": png.stat().st_size,
            "sha256": sha256_file(png),
        },
        "pdf": {
            "path": str(pdf),
            "size_bytes": pdf.stat().st_size,
            "sha256": sha256_file(pdf),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence_root.expanduser().resolve()

    protocol_path = root / "T13_protocol_control.json"
    results_path = root / "T13_protocol_control_results.json"
    summary_path = root / "T13_protocol_control_summary.json"
    protocol = load_json(protocol_path)
    results = load_json(results_path)
    if protocol["status"] != "complete" or results["status"] != "complete":
        raise RuntimeError("T13 evidence is not complete")
    if sha256_file(results_path) != protocol["results_sha256"]:
        raise RuntimeError("results SHA-256 differs from protocol")
    if sha256_file(summary_path) != protocol["summary_sha256"]:
        raise RuntimeError("summary SHA-256 differs from protocol")

    artifact_audit = audit_artifacts(root, protocol)
    matrix_audit = audit_matrix(results, protocol, root)
    control_summary = summarize_controls(results)
    if (
        artifact_audit["mismatch_count"]
        or matrix_audit["matrix_failure_count"]
        or matrix_audit["history_failure_count"]
        or matrix_audit["total_floor_activations"]
        or matrix_audit["total_nonfinite_values"]
    ):
        raise RuntimeError(
            "T13 evidence audit failed; inspect generated diagnostics"
        )

    csv_path = root / "T13_plot_data.csv"
    write_plot_data_csv(csv_path, results)
    figure = create_equal_time_figure(root, results)
    audit = {
        "schema_version": "T13-local-evidence-audit-v1",
        "status": "passed",
        "protocol": {
            "path": str(protocol_path),
            "sha256": sha256_file(protocol_path),
            "elapsed_seconds": protocol["elapsed_seconds"],
        },
        "results": {
            "path": str(results_path),
            "sha256": sha256_file(results_path),
        },
        "summary": {
            "path": str(summary_path),
            "sha256": sha256_file(summary_path),
        },
        "artifact_audit": artifact_audit,
        "matrix_audit": matrix_audit,
        "control_summary": control_summary,
        "plot_data": {
            "path": str(csv_path),
            "rows": sum(1 for _ in csv_path.open(encoding="utf-8")) - 1,
            "sha256": sha256_file(csv_path),
        },
        "figure": figure,
    }
    audit_path = root / "T13_local_evidence_audit.json"
    write_json(audit_path, audit)
    print(
        json.dumps(
            {
                "status": audit["status"],
                "audit_path": str(audit_path),
                "artifact_count": artifact_audit["registered_artifacts"],
                "history_count": matrix_audit["compressed_histories"],
                "plot_rows": audit["plot_data"]["rows"],
                "aggregate": control_summary["aggregate"],
                "figure": figure,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
