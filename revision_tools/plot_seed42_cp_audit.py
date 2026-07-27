#!/usr/bin/env python3
"""Render the four seed-42 wall-Cp curves for manual shock-detector QA."""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from revision_metrics import detect_shock_position, suction_side


def find_project_root() -> Path:
    script_path = Path(__file__).resolve()
    candidates = [
        Path(os.environ["NNFOIL_PROJECT_ROOT"]).resolve()
        if os.environ.get("NNFOIL_PROJECT_ROOT")
        else None,
        script_path.parents[1],
        script_path.parents[2],
    ]
    root = next(
        (
            path
            for path in candidates
            if path is not None and (path / "data" / "processed").is_dir()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError("set NNFOIL_PROJECT_ROOT to the project root")
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = find_project_root()
    device = torch.device(args.device)
    code_root = (
        root / "data_generation"
        if (root / "data_generation" / "dataset.py").is_file()
        else root
    )
    sys.path.insert(0, str(code_root))
    from dataset import ParametricFlowDataset
    from model import ParametricFlowNet

    with contextlib.redirect_stdout(io.StringIO()):
        dataset = ParametricFlowDataset(
            root / "data" / "processed",
            split="val_wassing",
            device=device,
            normalize_params=True,
            preload_to_device=True,
        )
    checkpoint_path = next(
        path
        for path in (
            root / "run01" / "best_model.pt",
            root / "data_generation" / "run01" / "best_model.pt",
        )
        if path.is_file()
    )
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    cfg = checkpoint.get("config", {})
    model = ParametricFlowNet(
        hidden_dim=cfg.get("hidden_dim", 128),
        n_layers=cfg.get("n_layers", 5),
        fourier_features=cfg.get("fourier_features", 128),
        fourier_sigma=cfg.get("fourier_sigma", 1.0),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharex=True)
    colors = {"SU2": "#334155", "NN": "#2563EB"}
    with torch.no_grad():
        for axis, index in zip(axes.flat, range(len(dataset)), strict=True):
            sample = dataset[index]
            prediction = model(
                sample["params"].unsqueeze(0),
                sample["coords"],
                params_raw=sample["params_raw"].unsqueeze(0),
            )[0]
            ma = float(sample["params_raw"][0])
            alpha = float(sample["params_raw"][1])
            x = sample["coords"][:, 0, 0].detach().cpu().numpy()
            y = sample["coords"][:, 0, 1].detach().cpu().numpy()
            cp_ref = sample["cp"][:, 0].detach().cpu().numpy()
            cp_pred = (
                (prediction[:, 0, 3] - 1.0) / (0.5 * 1.4 * ma**2)
            ).detach().cpu().numpy()

            ref_branch = suction_side(cp_ref, x, y, alpha)
            pred_branch = suction_side(cp_pred, x, y, alpha)
            ref_shock = detect_shock_position(cp_ref, x, y, alpha)
            pred_shock = detect_shock_position(cp_pred, x, y, alpha)
            axis.plot(
                ref_branch.x_over_c,
                ref_branch.cp,
                color=colors["SU2"],
                linewidth=1.8,
                label="SU2",
            )
            axis.plot(
                pred_branch.x_over_c,
                pred_branch.cp,
                color=colors["NN"],
                linewidth=1.6,
                linestyle="--",
                label="NN",
            )
            axis.axvline(
                ref_shock["x_shock_over_c"],
                color=colors["SU2"],
                linewidth=1.2,
                alpha=0.85,
            )
            axis.axvline(
                pred_shock["x_shock_over_c"],
                color=colors["NN"],
                linewidth=1.2,
                linestyle=":",
                alpha=0.95,
            )
            axis.set_title(
                f"{dataset.case_ids[index]}  "
                f"(M={ma:.2f}, alpha={alpha:.1f} deg)",
                fontsize=10.5,
            )
            axis.text(
                0.98,
                0.04,
                (
                    f"x_s SU2={ref_shock['x_shock_over_c']:.4f}\n"
                    f"x_s NN={pred_shock['x_shock_over_c']:.4f}"
                ),
                transform=axis.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color="#0F172A",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "#CBD5E1",
                    "alpha": 0.88,
                    "pad": 3,
                },
            )
            axis.invert_yaxis()
            axis.grid(color="#E2E8F0", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(0.0, 1.0)

    axes[0, 0].legend(frameon=False, ncol=2, loc="upper right")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$C_p$")
    for axis in axes[-1, :]:
        axis.set_xlabel(r"$x/c$")
    fig.suptitle("Seed-42 suction-side wall-Cp and detected shock positions", y=0.99)
    fig.text(
        0.5,
        0.012,
        "Vertical lines use the same max |dCp/d(x/c)| detector for SU2 and NN; "
        "search window 0.15-0.95, five-point smoothing.",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
