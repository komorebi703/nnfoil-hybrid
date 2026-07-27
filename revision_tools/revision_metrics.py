#!/usr/bin/env python3
"""Unified reviewer-revision metrics for NNFoil.

The module keeps the manuscript's stated uniform RMSE/RMAE definitions and
adds explicitly named node-, cell-, and area-weighted variants.  It also
provides one shared implementation for wall-Cp error, suction-side shock
location, and pressure-integrated lift/drag.

Audit note: the submitted Table 2 values labelled ``RMAE (%)`` are the
uniform-node RMSE multiplied by 100 and rounded to two decimals.  They are not
the RMAE defined by Eq. (13).  To prevent that historical label mismatch from
propagating, outputs expose both ``rmae_channel_mean`` (Eq. 13) and
``rmse_percent``; the shorter ``rmae`` key remains an exact compatibility alias
for ``rmae_channel_mean``.

Definitions for a four-channel primitive field q=(rho,u,v,p):

    RMSE = sqrt(sum((q_pred-q_ref)^2) / (4*N))

    RMAE = (1/4) * sum_k [
        sum_i |q_pred[i,k]-q_ref[i,k]| / sum_i |q_ref[i,k]|
    ]

    area_RMSE = sqrt(
        sum_i A_i * sum_k error[i,k]^2 / (4*sum_i A_i)
    )

    area_RMAE = (1/4) * sum_k [
        sum_i A_i*|error[i,k]| / sum_i A_i*|q_ref[i,k]|
    ]

The area-weighted quantities are evaluated on cells.  Nodal fields are mapped
to cells with the same periodic four-neighbour average used by the hybrid
pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


CHANNELS = ("rho", "u", "v", "p")


def as_numpy(value: Any, *, dtype: np.dtype = np.float64) -> np.ndarray:
    """Convert NumPy/Torch/array-like input to a detached CPU NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def nodes_to_cells(nodes: Any) -> np.ndarray:
    """Periodic four-neighbour node-to-cell average.

    Input shape is ``(M, N, C)`` and output shape is ``(M, N-1, C)``.
    The circumferential ``M`` direction is periodic; the radial ``N`` direction
    is not.
    """

    q = as_numpy(nodes)
    if q.ndim != 3:
        raise ValueError(f"expected nodes with shape (M,N,C), got {q.shape}")
    q_ip1 = np.roll(q, shift=-1, axis=0)
    return 0.25 * (
        q[:, :-1, :] + q_ip1[:, :-1, :] + q[:, 1:, :] + q_ip1[:, 1:, :]
    )


def cells_to_nodes(cells: Any) -> np.ndarray:
    """Map periodic cell values to nodes using surrounding-cell averages."""

    q = as_numpy(cells)
    if q.ndim != 3:
        raise ValueError(f"expected cells with shape (M,N,C), got {q.shape}")
    q_im1 = np.roll(q, shift=1, axis=0)
    nodes = np.empty((q.shape[0], q.shape[1] + 1, q.shape[2]), dtype=q.dtype)
    nodes[:, 1:-1, :] = 0.25 * (
        q_im1[:, :-1, :]
        + q[:, :-1, :]
        + q_im1[:, 1:, :]
        + q[:, 1:, :]
    )
    nodes[:, 0, :] = 0.5 * (q_im1[:, 0, :] + q[:, 0, :])
    nodes[:, -1, :] = 0.5 * (q_im1[:, -1, :] + q[:, -1, :])
    return nodes


def cell_areas_from_coordinates(coords: Any) -> np.ndarray:
    """Compute positive quadrilateral cell areas from periodic node coordinates.

    ``coords`` has shape ``(M,N,2)`` and the returned area has shape
    ``(M,N-1)``.  The four corners follow the same topology as
    :func:`nodes_to_cells`.
    """

    xy = as_numpy(coords)
    if xy.ndim != 3 or xy.shape[-1] != 2:
        raise ValueError(f"expected coordinates with shape (M,N,2), got {xy.shape}")
    xy_ip1 = np.roll(xy, shift=-1, axis=0)
    x0, y0 = xy[:, :-1, 0], xy[:, :-1, 1]
    x1, y1 = xy_ip1[:, :-1, 0], xy_ip1[:, :-1, 1]
    x2, y2 = xy_ip1[:, 1:, 0], xy_ip1[:, 1:, 1]
    x3, y3 = xy[:, 1:, 0], xy[:, 1:, 1]
    twice_signed_area = (
        x0 * y1
        - x1 * y0
        + x1 * y2
        - x2 * y1
        + x2 * y3
        - x3 * y2
        + x3 * y0
        - x0 * y3
    )
    area = 0.5 * np.abs(twice_signed_area)
    if np.any(area <= 0.0):
        raise ValueError("mesh contains zero or inverted/degenerate cell areas")
    return area


def _validate_field_pair(pred: Any, ref: Any) -> tuple[np.ndarray, np.ndarray]:
    pred_np = as_numpy(pred)
    ref_np = as_numpy(ref)
    if pred_np.shape != ref_np.shape:
        raise ValueError(f"field shape mismatch: {pred_np.shape} vs {ref_np.shape}")
    if pred_np.ndim < 2:
        raise ValueError("field must include a point/cell axis and a channel axis")
    if not np.all(np.isfinite(pred_np)) or not np.all(np.isfinite(ref_np)):
        raise ValueError("fields contain NaN or infinite values")
    return pred_np, ref_np


def uniform_field_metrics(
    pred: Any,
    ref: Any,
    *,
    channel_names: Sequence[str] = CHANNELS,
    eps: float = 1.0e-30,
) -> dict[str, Any]:
    """Compute the manuscript's original uniform RMSE and RMAE."""

    pred_np, ref_np = _validate_field_pair(pred, ref)
    if pred_np.shape[-1] != len(channel_names):
        raise ValueError("channel_names length does not match field channels")
    err = pred_np - ref_np
    flat_err = err.reshape(-1, err.shape[-1])
    flat_ref = ref_np.reshape(-1, ref_np.shape[-1])
    rmse_by_channel = np.sqrt(np.mean(flat_err**2, axis=0))
    mae_by_channel = np.mean(np.abs(flat_err), axis=0)
    rmae_by_channel = np.sum(np.abs(flat_err), axis=0) / np.maximum(
        np.sum(np.abs(flat_ref), axis=0), eps
    )
    rmse = float(np.sqrt(np.mean(flat_err**2)))
    rmae_channel_mean = float(np.mean(rmae_by_channel))
    global_l1_relative_mae = float(
        np.sum(np.abs(flat_err)) / max(float(np.sum(np.abs(flat_ref))), eps)
    )
    return {
        "rmse": rmse,
        "rmse_percent": 100.0 * rmse,
        "rmae": rmae_channel_mean,
        "rmae_channel_mean": rmae_channel_mean,
        "global_l1_relative_mae": global_l1_relative_mae,
        "mae": float(np.mean(np.abs(flat_err))),
        "rmse_by_channel": {
            name: float(value)
            for name, value in zip(channel_names, rmse_by_channel, strict=True)
        },
        "mae_by_channel": {
            name: float(value)
            for name, value in zip(channel_names, mae_by_channel, strict=True)
        },
        "rmae_by_channel": {
            name: float(value)
            for name, value in zip(channel_names, rmae_by_channel, strict=True)
        },
    }


def area_weighted_field_metrics(
    pred_cells: Any,
    ref_cells: Any,
    cell_area: Any,
    *,
    channel_names: Sequence[str] = CHANNELS,
    eps: float = 1.0e-30,
) -> dict[str, Any]:
    """Compute cell-area-weighted RMSE, MAE, and RMAE."""

    pred_np, ref_np = _validate_field_pair(pred_cells, ref_cells)
    area = as_numpy(cell_area)
    if area.shape != pred_np.shape[:-1]:
        raise ValueError(
            f"cell-area shape {area.shape} does not match field {pred_np.shape[:-1]}"
        )
    if np.any(area <= 0.0) or not np.all(np.isfinite(area)):
        raise ValueError("cell areas must be finite and strictly positive")
    if pred_np.shape[-1] != len(channel_names):
        raise ValueError("channel_names length does not match field channels")

    err = pred_np - ref_np
    w = area.reshape(-1, 1)
    flat_err = err.reshape(-1, err.shape[-1])
    flat_ref = ref_np.reshape(-1, ref_np.shape[-1])
    area_sum = float(np.sum(w))
    mse_by_channel = np.sum(w * flat_err**2, axis=0) / area_sum
    mae_by_channel = np.sum(w * np.abs(flat_err), axis=0) / area_sum
    rmae_by_channel = np.sum(w * np.abs(flat_err), axis=0) / np.maximum(
        np.sum(w * np.abs(flat_ref), axis=0), eps
    )
    rmse = float(np.sqrt(np.mean(mse_by_channel)))
    rmae_channel_mean = float(np.mean(rmae_by_channel))
    global_l1_relative_mae = float(
        np.sum(w * np.abs(flat_err))
        / max(float(np.sum(w * np.abs(flat_ref))), eps)
    )
    return {
        "rmse": rmse,
        "rmse_percent": 100.0 * rmse,
        "rmae": rmae_channel_mean,
        "rmae_channel_mean": rmae_channel_mean,
        "global_l1_relative_mae": global_l1_relative_mae,
        "mae": float(np.mean(mae_by_channel)),
        "rmse_by_channel": {
            name: float(value)
            for name, value in zip(
                channel_names, np.sqrt(mse_by_channel), strict=True
            )
        },
        "mae_by_channel": {
            name: float(value)
            for name, value in zip(channel_names, mae_by_channel, strict=True)
        },
        "rmae_by_channel": {
            name: float(value)
            for name, value in zip(channel_names, rmae_by_channel, strict=True)
        },
        "area_sum": area_sum,
        "area_min": float(np.min(area)),
        "area_max": float(np.max(area)),
        "area_dynamic_range": float(np.max(area) / np.min(area)),
    }


def dual_grid_metrics(
    pred_nodes: Any,
    ref_nodes: Any,
    cell_area: Any,
    *,
    channel_names: Sequence[str] = CHANNELS,
) -> dict[str, Any]:
    """Report node-uniform, cell-uniform, and cell-area-weighted metrics."""

    pred_np, ref_np = _validate_field_pair(pred_nodes, ref_nodes)
    pred_cells = nodes_to_cells(pred_np)
    ref_cells = nodes_to_cells(ref_np)
    return {
        "uniform_node": uniform_field_metrics(
            pred_np, ref_np, channel_names=channel_names
        ),
        "uniform_cell": uniform_field_metrics(
            pred_cells, ref_cells, channel_names=channel_names
        ),
        "area_weighted_cell": area_weighted_field_metrics(
            pred_cells, ref_cells, cell_area, channel_names=channel_names
        ),
    }


def pressure_force_coefficients(
    cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
) -> dict[str, float]:
    """Integrate pressure coefficients around a closed wall contour."""

    cp = as_numpy(cp_wall).reshape(-1)
    x = as_numpy(x_wall).reshape(-1)
    y = as_numpy(y_wall).reshape(-1)
    if not (cp.size == x.size == y.size):
        raise ValueError("cp_wall, x_wall and y_wall must have equal length")
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cp_mid = 0.5 * (cp + np.roll(cp, -1))
    dx = x_next - x
    dy = y_next - y
    signed_area = 0.5 * np.sum(x * y_next - x_next * y)
    orientation = 1.0 if signed_area > 0.0 else -1.0
    nx_ds = orientation * dy
    ny_ds = -orientation * dx
    cfx = -float(np.sum(cp_mid * nx_ds))
    cfy = -float(np.sum(cp_mid * ny_ds))
    alpha = math.radians(float(alpha_deg))
    cd = cfx * math.cos(alpha) + cfy * math.sin(alpha)
    cl = -cfx * math.sin(alpha) + cfy * math.cos(alpha)
    return {
        "CL": cl,
        "CD": cd,
        "CFx": cfx,
        "CFy": cfy,
        "signed_area": float(signed_area),
    }


@dataclass(frozen=True)
class SurfaceBranch:
    indices: np.ndarray
    x_over_c: np.ndarray
    cp: np.ndarray


def suction_side(
    cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
    *,
    tolerance: float = 1.0e-10,
) -> SurfaceBranch:
    """Extract and sort the suction-side wall points by x/c.

    For the symmetric NACA 0012 geometry, positive/zero incidence selects the
    upper branch and negative incidence selects the lower branch.  The branch
    is determined relative to the straight line joining the leading and
    trailing edges, so the method is invariant to coordinate translation.
    """

    cp = as_numpy(cp_wall).reshape(-1)
    x = as_numpy(x_wall).reshape(-1)
    y = as_numpy(y_wall).reshape(-1)
    if not (cp.size == x.size == y.size):
        raise ValueError("cp_wall, x_wall and y_wall must have equal length")
    x_le = float(np.min(x))
    x_te = float(np.max(x))
    chord = x_te - x_le
    if chord <= 0.0:
        raise ValueError("wall coordinates have zero chord")

    le_y = float(np.mean(y[np.isclose(x, x_le, atol=tolerance * chord)]))
    te_y = float(np.mean(y[np.isclose(x, x_te, atol=tolerance * chord)]))
    chord_y = le_y + (te_y - le_y) * (x - x_le) / chord
    side_height = y - chord_y
    if alpha_deg >= 0.0:
        mask = side_height >= -tolerance * chord
    else:
        mask = side_height <= tolerance * chord
    indices = np.flatnonzero(mask)
    x_over_c = (x[indices] - x_le) / chord
    order = np.argsort(x_over_c, kind="stable")
    return SurfaceBranch(indices[order], x_over_c[order], cp[indices][order])


def _moving_average(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return values.copy()
    if width % 2 == 0:
        raise ValueError("smoothing width must be odd")
    pad = width // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def detect_shock_position(
    cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
    *,
    x_window: tuple[float, float] = (0.15, 0.95),
    smoothing_width: int = 5,
) -> dict[str, float | int]:
    """Locate the suction-side shock by maximum |dCp/d(x/c)|.

    The same deterministic detector must be applied to SU2, NN-only, and
    refined fields.  ``gradient_prominence`` is diagnostic only: it is the
    strongest in-window gradient divided by the median absolute in-window
    gradient and is not used to move the detected location.
    """

    branch = suction_side(cp_wall, x_wall, y_wall, alpha_deg)
    x = branch.x_over_c
    cp = branch.cp
    unique_x, inverse = np.unique(x, return_inverse=True)
    if unique_x.size != x.size:
        cp_sum = np.zeros_like(unique_x)
        cp_count = np.zeros_like(unique_x)
        np.add.at(cp_sum, inverse, cp)
        np.add.at(cp_count, inverse, 1.0)
        x = unique_x
        cp = cp_sum / cp_count
    cp_smooth = _moving_average(cp, smoothing_width)
    gradient = np.gradient(cp_smooth, x, edge_order=2)
    mask = (x >= x_window[0]) & (x <= x_window[1])
    if np.count_nonzero(mask) < 3:
        raise ValueError("shock-search window contains fewer than three points")
    candidate_indices = np.flatnonzero(mask)
    local = np.abs(gradient[candidate_indices])
    local_max_index = int(np.argmax(local))
    index = int(candidate_indices[local_max_index])
    median = float(np.median(local))
    prominence = float(local[local_max_index] / max(median, 1.0e-30))
    return {
        "x_shock_over_c": float(x[index]),
        "cp_at_detector": float(cp[index]),
        "abs_dcp_dx": float(abs(gradient[index])),
        "gradient_prominence": prominence,
        "suction_points": int(x.size),
        "search_points": int(candidate_indices.size),
    }


def wall_cp_errors(
    pred_cp_wall: Any,
    ref_cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
    *,
    shock_half_width: float = 0.05,
    shock_x_window: tuple[float, float] = (0.15, 0.95),
    smoothing_width: int = 5,
) -> dict[str, Any]:
    """Compute full-wall and reference-anchored shock-foot Cp errors."""

    pred = as_numpy(pred_cp_wall).reshape(-1)
    ref = as_numpy(ref_cp_wall).reshape(-1)
    if pred.shape != ref.shape:
        raise ValueError("predicted and reference wall Cp shapes differ")
    ref_shock = detect_shock_position(
        ref,
        x_wall,
        y_wall,
        alpha_deg,
        x_window=shock_x_window,
        smoothing_width=smoothing_width,
    )
    pred_shock = detect_shock_position(
        pred,
        x_wall,
        y_wall,
        alpha_deg,
        x_window=shock_x_window,
        smoothing_width=smoothing_width,
    )
    ref_branch = suction_side(ref, x_wall, y_wall, alpha_deg)
    pred_branch = suction_side(pred, x_wall, y_wall, alpha_deg)
    if not np.array_equal(ref_branch.indices, pred_branch.indices):
        raise RuntimeError("predicted/reference suction-side indexing differs")
    shock_center = float(ref_shock["x_shock_over_c"])
    shock_mask = np.abs(ref_branch.x_over_c - shock_center) <= shock_half_width
    if not np.any(shock_mask):
        raise ValueError("shock-foot window contains no wall points")
    full_error = pred - ref
    shock_error = pred_branch.cp[shock_mask] - ref_branch.cp[shock_mask]
    return {
        "cp_full_rmse": float(np.sqrt(np.mean(full_error**2))),
        "cp_full_mae": float(np.mean(np.abs(full_error))),
        "cp_shockfoot_rmse": float(np.sqrt(np.mean(shock_error**2))),
        "cp_shockfoot_mae": float(np.mean(np.abs(shock_error))),
        "shockfoot_window": [
            float(max(0.0, shock_center - shock_half_width)),
            float(min(1.0, shock_center + shock_half_width)),
        ],
        "shockfoot_points": int(np.count_nonzero(shock_mask)),
        "reference_shock": ref_shock,
        "predicted_shock": pred_shock,
        "abs_shock_location_error": float(
            abs(
                float(pred_shock["x_shock_over_c"])
                - float(ref_shock["x_shock_over_c"])
            )
        ),
    }


def engineering_metrics(
    pred_cp_wall: Any,
    ref_cp_wall: Any,
    x_wall: Any,
    y_wall: Any,
    alpha_deg: float,
    **cp_error_options: Any,
) -> dict[str, Any]:
    """Return shock/Cp/CL/CD quantities for one prediction-reference pair."""

    cp_metrics = wall_cp_errors(
        pred_cp_wall,
        ref_cp_wall,
        x_wall,
        y_wall,
        alpha_deg,
        **cp_error_options,
    )
    pred_force = pressure_force_coefficients(
        pred_cp_wall, x_wall, y_wall, alpha_deg
    )
    ref_force = pressure_force_coefficients(ref_cp_wall, x_wall, y_wall, alpha_deg)
    return {
        **cp_metrics,
        "predicted_force": pred_force,
        "reference_force": ref_force,
        "abs_CL_error": abs(pred_force["CL"] - ref_force["CL"]),
        "abs_CD_error": abs(pred_force["CD"] - ref_force["CD"]),
    }


def _self_test() -> Mapping[str, Any]:
    rng = np.random.default_rng(20260724)
    nodes = rng.normal(size=(8, 6, 4))
    area = np.linspace(0.1, 2.0, 8 * 5).reshape(8, 5)
    identical = dual_grid_metrics(nodes, nodes, area)
    assert identical["uniform_node"]["rmse"] == 0.0
    assert identical["uniform_cell"]["rmae"] == 0.0
    assert identical["area_weighted_cell"]["rmse"] == 0.0

    ref = np.ones((3, 2, 4))
    pred = ref + 0.25
    uniform = uniform_field_metrics(pred, ref)
    weighted = area_weighted_field_metrics(pred, ref, np.ones((3, 2)))
    assert math.isclose(uniform["rmse"], 0.25)
    assert math.isclose(uniform["rmae"], 0.25)
    assert math.isclose(weighted["rmse"], 0.25)
    assert math.isclose(weighted["rmae"], 0.25)

    theta = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    x = 0.5 * np.cos(theta)
    y = 0.1 * np.sin(theta)
    constant_cp_force = pressure_force_coefficients(
        np.ones_like(theta), x, y, alpha_deg=3.0
    )
    assert abs(constant_cp_force["CL"]) < 1.0e-14
    assert abs(constant_cp_force["CD"]) < 1.0e-14
    radii = np.linspace(1.0, 2.0, 6)
    annulus_coords = np.stack(
        [
            np.cos(theta[:8, None]) * radii[None, :],
            np.sin(theta[:8, None]) * radii[None, :],
        ],
        axis=-1,
    )
    annulus_area = cell_areas_from_coordinates(annulus_coords)
    assert annulus_area.shape == (8, 5)
    assert np.all(annulus_area > 0.0)
    return {
        "status": "passed",
        "checks": [
            "identity metrics",
            "known uniform offset",
            "constant-pressure closed-contour force",
            "periodic quadrilateral cell areas",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-test", action="store_true", help="run deterministic unit checks"
    )
    args = parser.parse_args()
    if not args.self_test:
        parser.error("no action requested; use --self-test")
    print(json.dumps(_self_test(), indent=2))


if __name__ == "__main__":
    main()
