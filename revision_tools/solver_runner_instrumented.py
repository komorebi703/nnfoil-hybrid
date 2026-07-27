# -*- coding: utf-8 -*-
"""
solver_runner.py
================

显式 RK4 + 局部时间步长 FV 求解器主循环。

物理：
    dU/dt = R(W) / A
    其中 R = -Σ F_e·L_e (来自 solver_core.compute_residual)
    A = cell area

RK4 + local dt:
    每个 cell 用自己的 dt = CFL · sqrt(A) / (|q| + c)
    每个 RK 子步前更新 dt（dt 随流场变化）

收敛监控：
    R_norm = sqrt(mean((R/A)^2))
    每 N 步打印 + 记录历史

健壮性：
    每步检查 rho > 0, p > 0；非物理立即报错

提供的函数：
    run_solver(W_init, geom, ...) → (W_final, history)
"""

import os
import sys
import time
import csv
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver_core import (
    compute_residual,
    compute_local_dt,
    primitive_to_conservative,
    conservative_to_primitive,
)


def apply_positivity_floors(W, floor=1e-6):
    """Clamp primitive density and pressure and report pre-clamp diagnostics."""
    rho = W[..., 0]
    p = W[..., 3]
    diagnostics = {
        'rho_min_pre_floor': rho.min().item(),
        'p_min_pre_floor': p.min().item(),
        'rho_floor_activations': int((rho < floor).sum().item()),
        'p_floor_activations': int((p < floor).sum().item()),
        'nonfinite_values': int((~torch.isfinite(W)).sum().item()),
    }
    if diagnostics['rho_floor_activations'] or diagnostics['p_floor_activations']:
        W = W.clone()
        W[..., 0].clamp_(min=floor)
        W[..., 3].clamp_(min=floor)
    return W, diagnostics


def wall_pressure_force_coefficients(W, geom, Ma, alpha_deg, gamma=1.4):
    """Pressure-only force coefficients from wall-adjacent cell pressures."""
    p_inf = 1.0 / (gamma * Ma * Ma)
    cp_segment = (W[:, 0, 3] - p_inf) / 0.5

    if 'x_node' in geom and 'y_node' in geom:
        x_node = geom['x_node'][:, 0]
        y_node = geom['y_node'][:, 0]
        if x_node.shape[0] == cp_segment.shape[0] + 1:
            x0, x1 = x_node[:-1], x_node[1:]
            y0, y1 = y_node[:-1], y_node[1:]
        else:
            x0, x1 = x_node, torch.roll(x_node, shifts=-1, dims=0)
            y0, y1 = y_node, torch.roll(y_node, shifts=-1, dims=0)

        signed_area = 0.5 * torch.sum(x0 * y1 - x1 * y0)
        orientation = 1.0 if signed_area.item() > 0.0 else -1.0
        nx_ds = orientation * (y1 - y0)
        ny_ds = -orientation * (x1 - x0)
        cfx = -torch.sum(cp_segment * nx_ds)
        cfy = -torch.sum(cp_segment * ny_ds)
    else:
        # The solver's south-edge normal points out of the fluid and into the
        # body, so +Cp*n_fluid is the pressure force on the body.
        wall_length = geom['L'][:, 0, 0]
        cfx = torch.sum(cp_segment * geom['nx'][:, 0, 0] * wall_length)
        cfy = torch.sum(cp_segment * geom['ny'][:, 0, 0] * wall_length)
    alpha = alpha_deg * np.pi / 180.0
    cd = cfx * np.cos(alpha) + cfy * np.sin(alpha)
    cl = -cfx * np.sin(alpha) + cfy * np.cos(alpha)
    return cl.item(), cd.item()


def save_solver_history(history, output_prefix):
    """Save a complete history as JSON plus a row-oriented CSV."""
    prefix = os.fspath(output_prefix)
    parent = os.path.dirname(os.path.abspath(prefix))
    os.makedirs(parent, exist_ok=True)
    json_path = prefix + '.json'
    csv_path = prefix + '.csv'
    with open(json_path, 'w', encoding='utf-8') as stream:
        json.dump(history, stream, indent=2, sort_keys=True)

    series_keys = [
        'iter',
        'R_norm',
        'R_max',
        'rho_min',
        'p_min',
        'rho_min_rk_pre_floor',
        'p_min_rk_pre_floor',
        'rho_floor_activations',
        'p_floor_activations',
        'nonfinite_values',
        'CL',
        'CD',
        'wall_time',
    ]
    lengths = {key: len(history[key]) for key in series_keys}
    if len(set(lengths.values())) != 1:
        raise ValueError(f'inconsistent solver-history series lengths: {lengths}')
    with open(csv_path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=series_keys)
        writer.writeheader()
        for row_index in range(lengths['iter']):
            writer.writerow(
                {key: history[key][row_index] for key in series_keys}
            )
    return {'json': json_path, 'csv': csv_path}


# ============================================================================
# 主求解器
# ============================================================================

def run_solver(W_init, geom,
               Ma=0.7, alpha_deg=4.0, gamma=1.4,
               CFL=0.5,
               max_iter=20000,
               tol=1e-6,
               use_muscl=True,
               limiter_fn=None,
               log_every=100,
               check_physical=True,
               positivity_floor=1e-6,
               apply_floors=True,
               verbose=True):
    """
    运行 RK4 时间推进 FV 求解器到稳态。
    
    Args:
        W_init:       (Mc, Nc, 4) 初始原始变量场
        geom:         compute_cell_geometry_torch 返回的 dict
        Ma:           远场 Mach
        alpha_deg:    攻角
        gamma:        比热比
        CFL:          Courant 数（局部 dt 用）
        max_iter:     最多迭代步数
        tol:          收敛阈值（R_norm < tol）
        use_muscl:    True = 二阶 MUSCL，False = 一阶
        limiter_fn:   自定义限制器（神经传感器嵌入时用）
        log_every:    每多少步打印一次
        check_physical: 每步检查 rho>0, p>0
        verbose:      是否打印
    
    Returns:
        W_final: (Mc, Nc, 4) 收敛后的原始变量场
        history: dict with 'iter', 'R_norm', 'R_max', 'time', 'converged', 'reason'
    """
    device = W_init.device
    dtype  = W_init.dtype
    A = geom['area']    # (Mc, Nc)
    A_expand = A[..., None]   # (Mc, Nc, 1)
    
    W = W_init.clone()
    W_initial_raw = W
    W, initial_floor_diag = apply_positivity_floors(W, positivity_floor)
    if not apply_floors:
        W = W_initial_raw
    
    history = {
        'iter':      [],
        'R_norm':    [],
        'R_max':     [],
        'rho_min':   [],
        'p_min':     [],
        'rho_min_rk_pre_floor': [],
        'p_min_rk_pre_floor': [],
        'rho_floor_activations': [],
        'p_floor_activations': [],
        'nonfinite_values': [],
        'CL':         [],
        'CD':         [],
        'wall_time': [],
        'positivity_floor': float(positivity_floor),
        'apply_floors': bool(apply_floors),
        'initial_floor_diagnostics': initial_floor_diag,
    }
    
    t_start = time.time()
    
    # 初始残差
    R_init, _ = compute_residual(W, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=use_muscl,
                                  limiter_fn=limiter_fn)
    R_init_norm = torch.sqrt(((R_init / A_expand) ** 2).mean()).item()
    
    if verbose:
        print(f"[Solver] starting RK4 with CFL={CFL}, max_iter={max_iter}, tol={tol}")
        print(f"  Mc x Nc = {geom['Mc']} x {geom['Nc']}, total cells = {geom['Mc']*geom['Nc']}")
        print(f"  initial R_norm = {R_init_norm:.6e}")
        print(f"  initial R_max  = {R_init.abs().max().item():.6e}")
    
    converged = False
    reason = "max_iter_reached"
    
    for it in range(max_iter):
        # ---- 用当前 W 计算 local dt ----
        dt = compute_local_dt(W, geom, CFL=CFL, gamma=gamma)
        dt_expand = dt[..., None]   # (Mc, Nc, 1)
        
        # ---- RK4 ----
        # 在守恒变量上推进
        U = primitive_to_conservative(W, gamma=gamma)
        
        # k1
        R1, _ = compute_residual(W, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=use_muscl,
                                  limiter_fn=limiter_fn)
        U1 = U + 0.5 * dt_expand * R1 / A_expand
        W1 = conservative_to_primitive(U1, gamma=gamma)
        W1_raw = W1
        W1, floor_diag_1 = apply_positivity_floors(W1, positivity_floor)
        if not apply_floors:
            W1 = W1_raw
        
        # k2
        R2, _ = compute_residual(W1, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=use_muscl,
                                  limiter_fn=limiter_fn)
        U2 = U + 0.5 * dt_expand * R2 / A_expand
        W2 = conservative_to_primitive(U2, gamma=gamma)
        W2_raw = W2
        W2, floor_diag_2 = apply_positivity_floors(W2, positivity_floor)
        if not apply_floors:
            W2 = W2_raw
        
        # k3
        R3, _ = compute_residual(W2, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=use_muscl,
                                  limiter_fn=limiter_fn)
        U3 = U + dt_expand * R3 / A_expand
        W3 = conservative_to_primitive(U3, gamma=gamma)
        W3_raw = W3
        W3, floor_diag_3 = apply_positivity_floors(W3, positivity_floor)
        if not apply_floors:
            W3 = W3_raw
        
        # k4
        R4, _ = compute_residual(W3, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=use_muscl,
                                  limiter_fn=limiter_fn)
        
        # 更新
        R_avg = (R1 + 2*R2 + 2*R3 + R4) / 6.0
        U_new = U + dt_expand * R_avg / A_expand
        W_new = conservative_to_primitive(U_new, gamma=gamma)
        W_new_raw = W_new
        W_new, floor_diag_4 = apply_positivity_floors(W_new, positivity_floor)
        if not apply_floors:
            W_new = W_new_raw

        floor_diags = (floor_diag_1, floor_diag_2, floor_diag_3, floor_diag_4)
        rho_min_rk_pre_floor = min(
            diag['rho_min_pre_floor'] for diag in floor_diags
        )
        p_min_rk_pre_floor = min(
            diag['p_min_pre_floor'] for diag in floor_diags
        )
        rho_floor_activations = sum(
            diag['rho_floor_activations'] for diag in floor_diags
        )
        p_floor_activations = sum(
            diag['p_floor_activations'] for diag in floor_diags
        )
        nonfinite_values = sum(diag['nonfinite_values'] for diag in floor_diags)
        
        # ---- 健壮性检查 ----
        rho_min = W_new[..., 0].min().item()
        p_min   = W_new[..., 3].min().item()
        
        if check_physical:
            floor_violation_without_clamp = (
                not apply_floors
                and (
                    rho_min_rk_pre_floor < positivity_floor
                    or p_min_rk_pre_floor < positivity_floor
                )
            )
            if nonfinite_values > 0 or floor_violation_without_clamp:
                reason = (
                    f"non-physical at iter {it}: "
                    f"rho_min_pre={rho_min_rk_pre_floor:.4e}, "
                    f"p_min_pre={p_min_rk_pre_floor:.4e}, "
                    f"nonfinite={nonfinite_values}"
                )
                if verbose:
                    print(f"  [STOP] {reason}")
                # Keep the last accepted state by rejecting this RK step.
                break
        
        W = W_new
        
        # ---- 残差范数 ----
        R_norm = torch.sqrt(((R_avg / A_expand) ** 2).mean()).item()
        R_max  = R_avg.abs().max().item()
        cl, cd = wall_pressure_force_coefficients(
            W, geom, Ma=Ma, alpha_deg=alpha_deg, gamma=gamma
        )
        
        # 记录
        history['iter'].append(it)
        history['R_norm'].append(R_norm)
        history['R_max'].append(R_max)
        history['rho_min'].append(rho_min)
        history['p_min'].append(p_min)
        history['rho_min_rk_pre_floor'].append(rho_min_rk_pre_floor)
        history['p_min_rk_pre_floor'].append(p_min_rk_pre_floor)
        history['rho_floor_activations'].append(rho_floor_activations)
        history['p_floor_activations'].append(p_floor_activations)
        history['nonfinite_values'].append(nonfinite_values)
        history['CL'].append(cl)
        history['CD'].append(cd)
        history['wall_time'].append(time.time() - t_start)
        
        # 打印
        if verbose and (it % log_every == 0 or it == max_iter - 1):
            elapsed = time.time() - t_start
            print(f"  iter {it:>6d}  R_norm={R_norm:.4e}  R_max={R_max:.4e}  "
                  f"CL={cl:+.5f}  CD={cd:+.5f}  "
                  f"rho_min={rho_min:.3f}  p_min={p_min:.3f}  "
                  f"floor_hits={rho_floor_activations + p_floor_activations}  "
                  f"t={elapsed:.1f}s")
        
        # 收敛检查
        if R_norm < tol:
            converged = True
            reason = "converged"
            if verbose:
                print(f"  [OK] converged at iter {it}: R_norm={R_norm:.4e} < tol={tol:.4e}")
            break
        
        # 安全检查：残差爆炸
        if R_norm > 1e3 * R_init_norm:
            reason = f"diverged at iter {it}: R_norm={R_norm:.4e} > 1000x initial"
            if verbose:
                print(f"  [STOP] {reason}")
            break
    
    history['total_rho_floor_activations'] = (
        initial_floor_diag['rho_floor_activations']
        + sum(history['rho_floor_activations'])
    )
    history['total_p_floor_activations'] = (
        initial_floor_diag['p_floor_activations']
        + sum(history['p_floor_activations'])
    )
    history['total_nonfinite_values'] = (
        initial_floor_diag['nonfinite_values']
        + sum(history['nonfinite_values'])
    )
    history['min_rho_pre_floor'] = min(
        [initial_floor_diag['rho_min_pre_floor']]
        + history['rho_min_rk_pre_floor']
    )
    history['min_p_pre_floor'] = min(
        [initial_floor_diag['p_min_pre_floor']]
        + history['p_min_rk_pre_floor']
    )
    history['final_CL'] = history['CL'][-1] if history['CL'] else float('nan')
    history['final_CD'] = history['CD'][-1] if history['CD'] else float('nan')
    history['converged'] = converged
    history['reason']    = reason
    history['final_R_norm'] = R_norm if 'R_norm' in dir() else float('inf')
    history['total_time'] = time.time() - t_start
    
    if verbose:
        print(f"[Solver] finished after {len(history['iter'])} iters, "
              f"reason: {reason}, total {history['total_time']:.1f}s")
    
    return W, history


def make_freestream_init(geom, Ma=0.7, alpha_deg=4.0, gamma=1.4):
    """生成 freestream 初值"""
    Mc, Nc = geom['Mc'], geom['Nc']
    device = geom['nx'].device
    dtype  = geom['nx'].dtype
    
    alpha_rad = alpha_deg * np.pi / 180.0
    rho_inf = 1.0
    u_inf   = float(np.cos(alpha_rad))
    v_inf   = float(np.sin(alpha_rad))
    p_inf   = 1.0 / (gamma * Ma * Ma)
    
    W = torch.zeros(Mc, Nc, 4, device=device, dtype=dtype)
    W[..., 0] = rho_inf
    W[..., 1] = u_inf
    W[..., 2] = v_inf
    W[..., 3] = p_inf
    return W


# ============================================================================
# self-test：纯 van Albada 跑收敛
# ============================================================================

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    
    print("=" * 60)
    print("solver_runner self-test (pure van Albada, no neural sensor)")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载网格
    mesh_path = os.environ.get('NNFOIL_MESH_X',
                               os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            'mesh', 'NACA0012_400_200.x'))
    if not os.path.exists(mesh_path):
        raise FileNotFoundError(
            f"PLOT3D mesh not found at {mesh_path}. Place "
            "NACA0012_400_200.x under ./mesh/ or set NNFOIL_MESH_X."
        )
    
    xxyy = np.loadtxt(mesh_path, skiprows=1)
    xx = xxyy[0:round(xxyy.shape[0]/2)].T
    yy = xxyy[round(xxyy.shape[0]/2):].T
    xx = np.r_[xx, xx[0:1]]
    yy = np.r_[yy, yy[0:1]]
    
    from solver_core import compute_cell_geometry_torch
    geom = compute_cell_geometry_torch(xx, yy, device=device)
    Mc, Nc = geom['Mc'], geom['Nc']
    
    # 物理参数
    Ma = 0.7
    alpha_deg = 4.0
    gamma = 1.4
    
    # ------- 阶段 1: 一阶收敛（最稳）-------
    print("\n[Stage 1] First-order solver (use_muscl=False)")
    W_init = make_freestream_init(geom, Ma=Ma, alpha_deg=alpha_deg, gamma=gamma)
    W_1st, hist_1st = run_solver(
        W_init, geom,
        Ma=Ma, alpha_deg=alpha_deg, gamma=gamma,
        CFL=0.5, max_iter=5000, tol=1e-6,
        use_muscl=False,
        log_every=200,
    )
    
    # ------- 阶段 2: MUSCL + van Albada 从一阶解 restart -------
    # 二阶激波问题不能从 freestream 启动（容易在前几步发散），
    # 标准做法是先用一阶让它"暖机"，然后切到二阶
    print("\n[Stage 2] MUSCL + van Albada (warm start from 1st-order solution)")
    if hist_1st['converged'] or hist_1st['final_R_norm'] < 1e-2:
        W_2nd, hist_2nd = run_solver(
            W_1st, geom,
            Ma=Ma, alpha_deg=alpha_deg, gamma=gamma,
            CFL=0.3, max_iter=10000, tol=1e-6,   # CFL 略保守，激波区敏感
            use_muscl=True,
            log_every=200,
        )
    else:
        print("  Stage 1 did not converge enough; skipping Stage 2")
        W_2nd, hist_2nd = W_1st, hist_1st
    
    # ------- 评估 -------
    print("\n" + "=" * 60)
    print("Final evaluation")
    print("=" * 60)
    
    W_final = W_2nd
    
    # 计算 Mach 数
    rho = W_final[..., 0]
    u   = W_final[..., 1]
    v   = W_final[..., 2]
    p   = W_final[..., 3]
    M_loc = (torch.sqrt(u**2+v**2) / torch.sqrt(gamma*p/rho.clamp(min=1e-8))).cpu().numpy()
    
    print(f"  Mach range: [0, {M_loc.max():.4f}]")
    print(f"  supersonic cells: {(M_loc > 1.0).sum()}")
    
    # 简单的 Cl 估算（在 j=0 物面上对 -p·n 积分）
    # 注意 geom 是 cell-centered，物面 cell 的"南"边对应 j=-1 的反射 ghost
    # 简化：用 cell j=0 的压力近似物面压力
    p_wall = p[:, 0].cpu().numpy()       # (Mc,)
    nx_wall = geom['nx'][:, 0, 0].cpu().numpy()  # 物面外法向 x（这是 cell 的 south edge 法向）
    ny_wall = geom['ny'][:, 0, 0].cpu().numpy()
    L_wall = geom['L'][:, 0, 0].cpu().numpy()
    
    # Cl: 升力 = -∫ p·ny ds，无量纲 q_inf = 0.5 * rho_inf * V_inf^2 = 0.5
    cl_est = -np.sum(p_wall * ny_wall * L_wall) / 0.5
    cd_est = -np.sum(p_wall * nx_wall * L_wall) / 0.5
    
    print(f"  Cl (rough estimate): {cl_est:.4f}")
    print(f"  Cd (rough estimate): {cd_est:.4f}")
    print(f"  (baseline PINN: Cl=0.573, Cd unknown)")
    
    # 收敛诊断
    converged = hist_2nd['converged']
    if len(hist_2nd['R_norm']) > 0:
        R_init  = hist_2nd['R_norm'][0]
        R_final = hist_2nd['R_norm'][-1]
        decay = R_init / max(R_final, 1e-15)
        print(f"\n  Stage 2 R_norm: init={R_init:.4e}  final={R_final:.4e}  decay={decay:.1e}x")
    
    # ------- 可视化 -------
    OUT_DIR = './results_solver_runner'
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # 收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].semilogy(hist_1st['iter'], hist_1st['R_norm'], 'b-', label='Stage 1: 1st-order')
    if hist_2nd is not hist_1st:
        offset = len(hist_1st['iter'])
        x2 = [i + offset for i in hist_2nd['iter']]
        axes[0].semilogy(x2, hist_2nd['R_norm'], 'r-', label='Stage 2: MUSCL+vanAlbada')
    axes[0].set_xlabel('iter')
    axes[0].set_ylabel('R_norm')
    axes[0].set_title('Residual convergence')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Mach 全场
    xx_c = 0.25*(geom['x_node'][:-1, :-1] + geom['x_node'][1:, :-1] +
                 geom['x_node'][:-1, 1:]  + geom['x_node'][1:, 1:]).cpu().numpy()
    yy_c = 0.25*(geom['y_node'][:-1, :-1] + geom['y_node'][1:, :-1] +
                 geom['y_node'][:-1, 1:]  + geom['y_node'][1:, 1:]).cpu().numpy()
    cf = axes[1].pcolormesh(xx_c, yy_c, M_loc, cmap='RdYlBu_r', vmin=0, vmax=1.4, shading='auto')
    cs = axes[1].contour(xx_c, yy_c, M_loc, levels=[1.0], colors='black', linewidths=1.5)
    axes[1].plot(xx[:, 0], yy[:, 0], 'k-', lw=1.0)
    axes[1].set_aspect('equal')
    axes[1].set_xlim(-1.0, 1.0)
    axes[1].set_ylim(-0.6, 0.6)
    axes[1].set_title(f'Mach (final), max={M_loc.max():.3f}')
    plt.colorbar(cf, ax=axes[1])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '01_convergence_and_mach.png'), dpi=120)
    plt.close()
    print(f"  saved {OUT_DIR}/01_convergence_and_mach.png")
    
    # Cp 沿翼面（如果有 baseline 可以叠加，这里先单独画）
    cp_wall = (p_wall - 1.0/(gamma*Ma*Ma)) / 0.5    # Cp = (p - p_inf) / (0.5*rho_inf*V^2)
    x_wall = xx_c[:, 0]
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(x_wall[:Mc//2], cp_wall[:Mc//2], 'r-', label='upper')
    ax.plot(x_wall[Mc//2:], cp_wall[Mc//2:], 'b-', label='lower')
    ax.invert_yaxis()
    ax.set_xlabel('x')
    ax.set_ylabel('Cp')
    ax.set_title(f'Cp distribution (pure van Albada solver)')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '02_cp_wall.png'), dpi=120)
    plt.close()
    print(f"  saved {OUT_DIR}/02_cp_wall.png")
    
    # 保存最终流场以便后续 5c 用
    save_path = os.path.join(OUT_DIR, 'W_solver_baseline.pt')
    torch.save({
        'W_final': W_final.cpu(),
        'M_loc':   torch.tensor(M_loc),
        'Cl':      cl_est,
        'Cd':      cd_est,
        'history': {
            'stage1': hist_1st,
            'stage2': hist_2nd,
        },
        'config': {
            'Ma': Ma, 'alpha_deg': alpha_deg, 'gamma': gamma,
        },
    }, save_path)
    print(f"  saved {save_path}")
    
    # ------- 通过/失败判定 -------
    print("\n" + "=" * 60)
    
    # 标准
    crit_no_div  = (hist_2nd['reason'] in ['converged', 'max_iter_reached'] and
                    not hist_2nd['reason'].startswith('non-physical') and
                    not hist_2nd['reason'].startswith('diverged'))
    
    if len(hist_2nd['R_norm']) > 0:
        R_init  = hist_2nd['R_norm'][0]
        R_final = hist_2nd['R_norm'][-1]
        crit_decay = (R_init / max(R_final, 1e-15)) > 1e2  # 至少下降 100x
    else:
        crit_decay = False
    
    crit_supersonic = M_loc.max() > 1.05    # 跨音速 case 应该有超音速区
    
    print(f"  [SC1] no divergence/non-physical:    {'[OK]' if crit_no_div else '[FAIL]'}")
    print(f"  [SC2] residual decay > 100x:         {'[OK]' if crit_decay else '[FAIL]'}")
    print(f"  [SC3] supersonic region exists:      {'[OK]' if crit_supersonic else '[FAIL]'} (max_M={M_loc.max():.3f})")
    
    all_ok = crit_no_div and crit_decay and crit_supersonic
    if all_ok:
        print("\n[OK] solver_runner self-test passed.")
        print("    Pure van Albada solver works as a baseline.")
        print("    Next step: solver_with_sensor.py (embed neural sensor)")
    else:
        print("\n[FAIL] solver_runner self-test failed.")
        print("    Send results_solver_runner/01_convergence_and_mach.png and console output.")
    print("=" * 60)
