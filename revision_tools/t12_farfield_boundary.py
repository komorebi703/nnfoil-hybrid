#!/usr/bin/env python3
"""Characteristic far-field boundary operator for the T12 control.

This module is deliberately isolated from ``solver_core.py``.  The baseline
Dirichlet implementation therefore remains byte-for-byte unchanged, while the
T12 driver can replace only the residual function imported by the frozen
instrumented RK4 runner.

The outer ghost state follows a one-dimensional Riemann-invariant treatment in
the local outward-normal direction:

* the outgoing acoustic invariant is taken from the interior state;
* the incoming acoustic invariant is taken from the prescribed freestream;
* entropy and tangential velocity are taken from the freestream for inflow and
  from the interior for outflow;
* supersonic inflow uses the complete freestream state, while supersonic
  outflow extrapolates the complete interior state.

No positivity clamp is applied here.  Invalid boundary states raise an error so
that the solver's physical-state audit cannot silently hide a boundary failure.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from solver_core import (
    hllc_flux_torch,
    muscl_reconstruct_edge_with_limiter,
)


def freestream_state(
    Ma: float,
    alpha_deg: float,
    *,
    gamma: float = 1.4,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the solver-nondimensional primitive freestream state."""

    if not math.isfinite(Ma) or Ma <= 0.0:
        raise ValueError(f"Ma must be positive and finite, got {Ma!r}")
    if not math.isfinite(alpha_deg):
        raise ValueError(f"alpha_deg must be finite, got {alpha_deg!r}")
    if not math.isfinite(gamma) or gamma <= 1.0:
        raise ValueError(f"gamma must be greater than one, got {gamma!r}")
    alpha = math.radians(alpha_deg)
    return torch.tensor(
        [
            1.0,
            math.cos(alpha),
            math.sin(alpha),
            1.0 / (gamma * Ma * Ma),
        ],
        device=device,
        dtype=dtype,
    )


def characteristic_farfield_ghost(
    interior: torch.Tensor,
    normal_x: torch.Tensor,
    normal_y: torch.Tensor,
    *,
    Ma: float,
    alpha_deg: float,
    gamma: float = 1.4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Construct characteristic outer ghost states.

    Parameters
    ----------
    interior:
        Primitive state ``(rho, u, v, p)`` adjacent to the far-field boundary,
        shaped ``(..., 4)``.
    normal_x, normal_y:
        Outward unit-normal components, broadcastable to ``interior[..., 0]``.
    """

    if interior.shape[-1] != 4:
        raise ValueError(f"interior must end in four primitives: {interior.shape}")
    nx = normal_x.to(device=interior.device, dtype=interior.dtype)
    ny = normal_y.to(device=interior.device, dtype=interior.dtype)
    norm = torch.sqrt(nx * nx + ny * ny)
    if bool(torch.any(~torch.isfinite(norm)).item()) or bool(
        torch.any(norm <= 0.0).item()
    ):
        raise FloatingPointError("far-field normals must be finite and nonzero")
    nx = nx / norm
    ny = ny / norm

    rho_i = interior[..., 0]
    u_i = interior[..., 1]
    v_i = interior[..., 2]
    p_i = interior[..., 3]
    if bool(torch.any(~torch.isfinite(interior)).item()):
        raise FloatingPointError("non-finite interior state at far field")
    if bool(torch.any(rho_i <= 0.0).item()) or bool(torch.any(p_i <= 0.0).item()):
        raise FloatingPointError("non-positive interior state at far field")

    far = freestream_state(
        Ma,
        alpha_deg,
        gamma=gamma,
        device=interior.device,
        dtype=interior.dtype,
    )
    rho_inf, u_inf, v_inf, p_inf = far.unbind()
    c_i = torch.sqrt(gamma * p_i / rho_i)
    c_inf = torch.sqrt(gamma * p_inf / rho_inf)
    qn_i = u_i * nx + v_i * ny
    qt_i = -u_i * ny + v_i * nx
    qn_inf = u_inf * nx + v_inf * ny
    qt_inf = -u_inf * ny + v_inf * nx

    supersonic_outflow = qn_i >= c_i
    supersonic_inflow = qn_i <= -c_i
    subsonic = ~(supersonic_outflow | supersonic_inflow)

    r_plus = qn_i + 2.0 * c_i / (gamma - 1.0)
    r_minus = qn_inf - 2.0 * c_inf / (gamma - 1.0)
    qn_b = 0.5 * (r_plus + r_minus)
    c_b = 0.25 * (gamma - 1.0) * (r_plus - r_minus)
    if bool(torch.any(c_b[subsonic] <= 0.0).item()):
        raise FloatingPointError("characteristic reconstruction produced c <= 0")

    subsonic_inflow = subsonic & (qn_b < 0.0)
    entropy_i = p_i / torch.pow(rho_i, gamma)
    entropy_inf = p_inf / torch.pow(rho_inf, gamma)
    entropy_b = torch.where(subsonic_inflow, entropy_inf, entropy_i)
    qt_b = torch.where(subsonic_inflow, qt_inf, qt_i)
    rho_b = torch.pow(c_b * c_b / (gamma * entropy_b), 1.0 / (gamma - 1.0))
    p_b = entropy_b * torch.pow(rho_b, gamma)
    u_b = qn_b * nx - qt_b * ny
    v_b = qn_b * ny + qt_b * nx
    characteristic = torch.stack([rho_b, u_b, v_b, p_b], dim=-1)

    far_expanded = far.expand_as(interior)
    ghost = torch.where(
        supersonic_outflow[..., None],
        interior,
        torch.where(supersonic_inflow[..., None], far_expanded, characteristic),
    )
    # Preserve an exactly represented uniform freestream exactly.  Evaluating
    # the invariant algebra in float32 otherwise introduces O(1e-7) state
    # roundoff, which is then amplified by the smallest cells.  This branch is
    # an identity condition, not a tolerance-based modification of disturbed
    # flow.
    exact_freestream = torch.all(interior == far_expanded, dim=-1)
    ghost = torch.where(exact_freestream[..., None], far_expanded, ghost)
    if bool(torch.any(~torch.isfinite(ghost)).item()):
        raise FloatingPointError("non-finite characteristic far-field ghost")
    if bool(torch.any(ghost[..., 0] <= 0.0).item()) or bool(
        torch.any(ghost[..., 3] <= 0.0).item()
    ):
        raise FloatingPointError("non-positive characteristic far-field ghost")

    diagnostics = {
        "subsonic_inflow_faces": int(subsonic_inflow.sum().item()),
        "subsonic_outflow_faces": int((subsonic & ~subsonic_inflow).sum().item()),
        "supersonic_inflow_faces": int(supersonic_inflow.sum().item()),
        "supersonic_outflow_faces": int(supersonic_outflow.sum().item()),
        "minimum_ghost_density": float(ghost[..., 0].min().item()),
        "minimum_ghost_pressure": float(ghost[..., 3].min().item()),
        "minimum_boundary_sound_speed": float(c_b[subsonic].min().item())
        if bool(subsonic.any().item())
        else None,
    }
    return ghost, diagnostics


def compute_residual_characteristic(
    W_cell: torch.Tensor,
    geom: dict[str, Any],
    Ma: float = 0.7,
    alpha_deg: float = 4.0,
    gamma: float = 1.4,
    use_muscl: bool = True,
    limiter_fn: Any = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute the baseline FV residual with only the outer ghost changed."""

    Mc, Nc = geom["Mc"], geom["Nc"]

    n_wall_x = geom["nx"][:, 0, 0]
    n_wall_y = geom["ny"][:, 0, 0]
    W_j0 = W_cell[:, 0]
    qn = W_j0[:, 1:2] * n_wall_x[:, None] + W_j0[:, 2:3] * n_wall_y[:, None]
    u_refl = W_j0[:, 1:2] - 2.0 * qn * n_wall_x[:, None]
    v_refl = W_j0[:, 2:3] - 2.0 * qn * n_wall_y[:, None]
    W_jm1 = torch.cat(
        [W_j0[:, 0:1], u_refl, v_refl, W_j0[:, 3:4]], dim=-1
    )

    W_jp1, boundary_diagnostics = characteristic_farfield_ghost(
        W_cell[:, -1],
        geom["nx"][:, -1, 2],
        geom["ny"][:, -1, 2],
        Ma=Ma,
        alpha_deg=alpha_deg,
        gamma=gamma,
    )
    W_j_padded = torch.cat(
        [W_jm1.unsqueeze(1), W_cell, W_jp1.unsqueeze(1)], dim=1
    )
    W_padded = torch.cat(
        [W_j_padded[-1:, :, :], W_j_padded, W_j_padded[0:1, :, :]], dim=0
    )

    if use_muscl:
        W_L_i, W_R_i = muscl_reconstruct_edge_with_limiter(
            W_padded, axis=0, limiter_fn=limiter_fn
        )
        W_L_j, W_R_j = muscl_reconstruct_edge_with_limiter(
            W_padded, axis=1, limiter_fn=limiter_fn
        )
    else:
        W_L_i = W_padded[:-1]
        W_R_i = W_padded[1:]
        W_L_j = W_padded[:, :-1]
        W_R_j = W_padded[:, 1:]

    edge_data = {
        0: (W_R_j[1 : Mc + 1, 0:Nc], W_L_j[1 : Mc + 1, 0:Nc]),
        1: (W_L_i[1 : Mc + 1, 1 : Nc + 1], W_R_i[1 : Mc + 1, 1 : Nc + 1]),
        2: (W_L_j[1 : Mc + 1, 1 : Nc + 1], W_R_j[1 : Mc + 1, 1 : Nc + 1]),
        3: (W_R_i[0:Mc, 1 : Nc + 1], W_L_i[0:Mc, 1 : Nc + 1]),
    }
    F_total = torch.zeros_like(W_cell)
    for edge in range(4):
        left, right = edge_data[edge]
        flux = hllc_flux_torch(
            left,
            right,
            geom["nx"][..., edge : edge + 1],
            geom["ny"][..., edge : edge + 1],
            gamma=gamma,
        )
        F_total = F_total + flux * geom["L"][..., edge : edge + 1]
    residual = -F_total
    return residual, {
        "R_max": residual.abs().max().item(),
        "R_mean": residual.abs().mean().item(),
        "F_max": F_total.abs().max().item(),
        "farfield": boundary_diagnostics,
    }


def self_test() -> dict[str, Any]:
    """Run deterministic ghost-state tests independent of a mesh."""

    dtype = torch.float64
    angles = torch.linspace(0.0, 2.0 * math.pi, 128, dtype=dtype)[:-1]
    nx, ny = torch.cos(angles), torch.sin(angles)
    far = freestream_state(0.7, 4.0, dtype=dtype)
    uniform = far.expand(nx.shape[0], 4).clone()
    ghost, uniform_diag = characteristic_farfield_ghost(
        uniform, nx, ny, Ma=0.7, alpha_deg=4.0
    )
    uniform_error = float(torch.max(torch.abs(ghost - uniform)).item())
    if uniform_error > 1.0e-12:
        raise AssertionError(f"uniform-flow ghost mismatch: {uniform_error}")

    perturbed = uniform.clone()
    perturbed[:, 0] *= 1.0 + 0.04 * torch.sin(2.0 * angles)
    perturbed[:, 1] += 0.03 * torch.cos(3.0 * angles)
    perturbed[:, 2] += 0.02 * torch.sin(3.0 * angles)
    perturbed[:, 3] *= 1.0 + 0.05 * torch.cos(2.0 * angles)
    perturbed_ghost, perturbed_diag = characteristic_farfield_ghost(
        perturbed, nx, ny, Ma=0.7, alpha_deg=4.0
    )
    if not bool(torch.isfinite(perturbed_ghost).all().item()):
        raise AssertionError("perturbation test produced non-finite values")
    if not bool((perturbed_ghost[..., (0, 3)] > 0.0).all().item()):
        raise AssertionError("perturbation test produced non-positive state")

    supersonic_out = torch.tensor([[1.0, 3.0, 0.0, 1.0]], dtype=dtype)
    out_ghost, _ = characteristic_farfield_ghost(
        supersonic_out,
        torch.ones(1, dtype=dtype),
        torch.zeros(1, dtype=dtype),
        Ma=0.7,
        alpha_deg=4.0,
    )
    if not torch.equal(out_ghost, supersonic_out):
        raise AssertionError("supersonic outflow must extrapolate interior state")

    supersonic_in = torch.tensor([[1.0, -3.0, 0.0, 1.0]], dtype=dtype)
    in_ghost, _ = characteristic_farfield_ghost(
        supersonic_in,
        torch.ones(1, dtype=dtype),
        torch.zeros(1, dtype=dtype),
        Ma=0.7,
        alpha_deg=4.0,
    )
    expected_far = freestream_state(0.7, 4.0, dtype=dtype)[None, :]
    if not torch.equal(in_ghost, expected_far):
        raise AssertionError("supersonic inflow must impose freestream state")

    return {
        "status": "passed",
        "uniform_max_abs_error": uniform_error,
        "uniform_regimes": uniform_diag,
        "perturbation_regimes": perturbed_diag,
        "checks": [
            "uniform-flow preservation",
            "finite positive perturbed subsonic reconstruction",
            "supersonic outflow extrapolation",
            "supersonic inflow freestream imposition",
        ],
    }


if __name__ == "__main__":
    import json

    print(json.dumps(self_test(), indent=2, sort_keys=True))
