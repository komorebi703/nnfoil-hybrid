#!/usr/bin/env python3
"""Convert one seed-42 NNFoil prediction to an SU2 ASCII restart file."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


P_INF = 101325.0
T_INF = 288.15
R_GAS = 287.058
RHO_INF = P_INF / (R_GAS * T_INF)
V_SCALE = float(np.sqrt(P_INF / RHO_INF))
GAMMA = 1.4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_su2_points(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    coordinates: list[tuple[float, float]] = []
    point_ids: list[int] = []
    with mesh_path.open("r", encoding="utf-8") as stream:
        iterator = iter(stream)
        for line in iterator:
            if line.strip().startswith("NPOIN"):
                count = int(line.split("=", 1)[1].split()[0])
                for _ in range(count):
                    fields = next(iterator).split()
                    coordinates.append((float(fields[0]), float(fields[1])))
                    point_ids.append(int(fields[2]) if len(fields) > 2 else len(point_ids))
                break
        else:
            raise ValueError(f"NPOIN not found in {mesh_path}")
    return np.asarray(coordinates), np.asarray(point_ids)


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
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--split", default="val_wassing")
    parser.add_argument("--source", choices=("nn", "reference"), default="nn")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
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
            split=args.split,
            device=device,
            normalize_params=True,
            preload_to_device=True,
        )
    try:
        case_index = dataset.case_ids.index(args.case_id)
    except ValueError as exc:
        raise KeyError(f"{args.case_id} not found in split {args.split}") from exc
    sample = dataset[case_index]

    checkpoint_metadata = None
    if args.source == "nn":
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
        with torch.no_grad():
            prediction = model(
                sample["params"].unsqueeze(0),
                sample["coords"],
                params_raw=sample["params_raw"].unsqueeze(0),
            )[0].detach().cpu().numpy().astype(np.float64)
        checkpoint_metadata = {
            "path": str(checkpoint_path),
            "sha256": sha256(checkpoint_path),
        }
    else:
        prediction = (
            sample["primitives"].detach().cpu().numpy().astype(np.float64)
        )

    grid = torch.load(
        root / "data" / "processed" / "grid_info.pt",
        map_location="cpu",
        weights_only=False,
    )
    idx_map = grid["idx_map"].detach().cpu().numpy()
    coords = grid["x_coords"].detach().cpu().numpy().astype(np.float64)
    mesh_xy, point_ids = parse_su2_points(args.mesh)
    if not np.array_equal(np.sort(idx_map.reshape(-1)), point_ids):
        raise ValueError("idx_map does not cover every SU2 PointID exactly once")
    coords_by_id = np.empty_like(mesh_xy)
    coords_by_id[idx_map.reshape(-1)] = coords.reshape(-1, 2)
    coordinate_error = np.abs(coords_by_id - mesh_xy)
    if coordinate_error.max() > 2.0e-6:
        raise ValueError(
            f"processed-to-SU2 coordinate mismatch {coordinate_error.max():.3e}"
        )

    rho = prediction[..., 0] * RHO_INF
    u = prediction[..., 1] * V_SCALE
    v = prediction[..., 2] * V_SCALE
    pressure = prediction[..., 3] * P_INF
    if np.min(rho) <= 0.0 or np.min(pressure) <= 0.0:
        raise ValueError(
            f"non-positive prediction: min rho={rho.min()}, min p={pressure.min()}"
        )
    conservative = np.stack(
        [
            rho,
            rho * u,
            rho * v,
            pressure / (GAMMA - 1.0)
            + 0.5 * rho * (u**2 + v**2),
        ],
        axis=-1,
    )
    conservative_by_id = np.empty((mesh_xy.shape[0], 4), dtype=np.float64)
    conservative_by_id[idx_map.reshape(-1)] = conservative.reshape(-1, 4)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "PointID",
                "x",
                "y",
                "Density",
                "Momentum_x",
                "Momentum_y",
                "Energy",
            ]
        )
        for point_id, (x, y), values in zip(
            point_ids, mesh_xy, conservative_by_id, strict=True
        ):
            writer.writerow(
                [
                    int(point_id),
                    f"{x:.15e}",
                    f"{y:.15e}",
                    *(f"{value:.15e}" for value in values),
                ]
            )

    metadata = {
        "status": "passed",
        "case_id": args.case_id,
        "split": args.split,
        "source": args.source,
        "M_inf": float(sample["params_raw"][0]),
        "alpha_deg": float(sample["params_raw"][1]),
        "device": str(device),
        "checkpoint": checkpoint_metadata,
        "mesh": {
            "path": str(args.mesh),
            "point_count": int(mesh_xy.shape[0]),
            "point_ids_sequential_zero_based": bool(
                np.array_equal(point_ids, np.arange(point_ids.size))
            ),
        },
        "mapping": {
            "method": "grid_info.idx_map",
            "max_abs_coordinate_error": float(coordinate_error.max()),
            "mean_abs_coordinate_error": float(coordinate_error.mean()),
        },
        "dimensionalization": {
            "P_inf": P_INF,
            "T_inf": T_INF,
            "R_gas": R_GAS,
            "rho_inf": RHO_INF,
            "velocity_scale": V_SCALE,
            "gamma": GAMMA,
        },
        "primitive_ranges_dimensional": {
            "rho": [float(rho.min()), float(rho.max())],
            "u": [float(u.min()), float(u.max())],
            "v": [float(v.min()), float(v.max())],
            "p": [float(pressure.min()), float(pressure.max())],
        },
        "output": {
            "path": str(args.output),
            "sha256": sha256(args.output),
            "rows_including_header": int(mesh_xy.shape[0] + 1),
        },
    }
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
