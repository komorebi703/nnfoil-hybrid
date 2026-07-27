"""Minimal finite-volume kernel used by :mod:`solver_core`.

This module deliberately contains only the three dependency-free functions
required by the public hybrid solver.  They were extracted from the archived
``test_step5_phase3_v5.py`` implementation so importing the runtime no longer
depends on the unpublished Phase-2 training script.
"""

from __future__ import annotations

import numpy as np
import torch


def hllc_flux_torch(WL, WR, nx, ny, gamma=1.4, eps=1e-12):
    """Return the vectorized HLLC numerical flux for primitive states."""
    rhoL, uL, vL, pL = (WL[..., i : i + 1] for i in range(4))
    rhoR, uR, vR, pR = (WR[..., i : i + 1] for i in range(4))

    qnL = uL * nx + vL * ny
    qnR = uR * nx + vR * ny
    cL = torch.sqrt(gamma * pL / (rhoL + eps) + eps)
    cR = torch.sqrt(gamma * pR / (rhoR + eps) + eps)
    SL = torch.minimum(qnL - cL, qnR - cR)
    SR = torch.maximum(qnL + cL, qnR + cR)

    numerator = (
        pR
        - pL
        + rhoL * qnL * (SL - qnL)
        - rhoR * qnR * (SR - qnR)
    )
    denominator = rhoL * (SL - qnL) - rhoR * (SR - qnR)
    Sstar = numerator / (
        denominator + eps * torch.sign(denominator + eps)
    )

    def flux_normal(W):
        rho, u, v, p = (W[..., i : i + 1] for i in range(4))
        rhoE = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        qn = u * nx + v * ny
        return torch.cat(
            [
                rho * qn,
                rho * u * qn + p * nx,
                rho * v * qn + p * ny,
                (rhoE + p) * qn,
            ],
            dim=-1,
        )

    def to_conservative(W):
        rho, u, v, p = (W[..., i : i + 1] for i in range(4))
        rhoE = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
        return torch.cat([rho, rho * u, rho * v, rhoE], dim=-1)

    def star_state(W, U, qn, wave_speed):
        rho, u, v, p = (W[..., i : i + 1] for i in range(4))
        E = U[..., 3:4] / (rho + eps)
        coefficient = rho * (wave_speed - qn) / (
            wave_speed
            - Sstar
            + eps * torch.sign(wave_speed - Sstar + eps)
        )
        return torch.cat(
            [
                coefficient,
                coefficient * (u + (Sstar - qn) * nx),
                coefficient * (v + (Sstar - qn) * ny),
                coefficient
                * (
                    E
                    + (Sstar - qn)
                    * (
                        Sstar
                        + p
                        / (
                            rho * (wave_speed - qn)
                            + eps
                        )
                    )
                ),
            ],
            dim=-1,
        )

    FL = flux_normal(WL)
    FR = flux_normal(WR)
    UL = to_conservative(WL)
    UR = to_conservative(WR)
    UstarL = star_state(WL, UL, qnL, SL)
    UstarR = star_state(WR, UR, qnR, SR)
    FstarL = FL + SL * (UstarL - UL)
    FstarR = FR + SR * (UstarR - UR)

    mask_L = (SL >= 0).to(WL.dtype)
    mask_starL = ((SL < 0) & (Sstar >= 0)).to(WL.dtype)
    mask_starR = ((Sstar < 0) & (SR >= 0)).to(WL.dtype)
    mask_R = (SR < 0).to(WL.dtype)
    return (
        mask_L * FL
        + mask_starL * FstarL
        + mask_starR * FstarR
        + mask_R * FR
    )


def compute_cell_geometry_torch(xx_np, yy_np, device="cuda"):
    """Build vectorized quadrilateral-cell geometry from node coordinates."""
    xx_np = np.asarray(xx_np)
    yy_np = np.asarray(yy_np)
    if xx_np.shape != yy_np.shape or xx_np.ndim != 2:
        raise ValueError("xx_np and yy_np must be equally shaped 2-D arrays")

    M, N = xx_np.shape
    Mc, Nc = M - 1, N - 1
    es_x = np.zeros((Mc, Nc, 4))
    es_y = np.zeros((Mc, Nc, 4))
    ee_x = np.zeros((Mc, Nc, 4))
    ee_y = np.zeros((Mc, Nc, 4))

    es_x[:, :, 0], es_y[:, :, 0] = xx_np[:-1, :-1], yy_np[:-1, :-1]
    ee_x[:, :, 0], ee_y[:, :, 0] = xx_np[1:, :-1], yy_np[1:, :-1]
    es_x[:, :, 1], es_y[:, :, 1] = xx_np[1:, :-1], yy_np[1:, :-1]
    ee_x[:, :, 1], ee_y[:, :, 1] = xx_np[1:, 1:], yy_np[1:, 1:]
    es_x[:, :, 2], es_y[:, :, 2] = xx_np[1:, 1:], yy_np[1:, 1:]
    ee_x[:, :, 2], ee_y[:, :, 2] = xx_np[:-1, 1:], yy_np[:-1, 1:]
    es_x[:, :, 3], es_y[:, :, 3] = xx_np[:-1, 1:], yy_np[:-1, 1:]
    ee_x[:, :, 3], ee_y[:, :, 3] = xx_np[:-1, :-1], yy_np[:-1, :-1]

    tx = ee_x - es_x
    ty = ee_y - es_y
    length = np.sqrt(tx**2 + ty**2)
    nx_arr = -ty / (length + 1e-12)
    ny_arr = tx / (length + 1e-12)

    x0, y0 = xx_np[:-1, :-1], yy_np[:-1, :-1]
    x1, y1 = xx_np[1:, :-1], yy_np[1:, :-1]
    x2, y2 = xx_np[1:, 1:], yy_np[1:, 1:]
    x3, y3 = xx_np[:-1, 1:], yy_np[:-1, 1:]
    signed_twice_area = (
        (x0 * y1 - x1 * y0)
        + (x1 * y2 - x2 * y1)
        + (x2 * y3 - x3 * y2)
        + (x3 * y0 - x0 * y3)
    )
    area = 0.5 * np.abs(signed_twice_area)
    cx = 0.25 * (x0 + x1 + x2 + x3)
    cy = 0.25 * (y0 + y1 + y2 + y3)

    tensor = lambda value: torch.as_tensor(
        value, dtype=torch.float32, device=device
    )
    return {
        "L": tensor(length),
        "nx": tensor(nx_arr),
        "ny": tensor(ny_arr),
        "area": tensor(area),
        "cx": tensor(cx),
        "cy": tensor(cy),
        "x_node": tensor(xx_np),
        "y_node": tensor(yy_np),
        "M": M,
        "N": N,
        "Mc": Mc,
        "Nc": Nc,
    }


def van_albada_limiter(a, b, eps=1e-6):
    """Return the symmetric differentiable van-Albada limited slope."""
    numerator = (a * a + eps) * b + (b * b + eps) * a
    denominator = a * a + b * b + 2 * eps
    return numerator / denominator


__all__ = [
    "hllc_flux_torch",
    "compute_cell_geometry_torch",
    "van_albada_limiter",
]
