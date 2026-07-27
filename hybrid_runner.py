"""
hybrid_runner.py
================
Week 2 Day 1: Hybrid 框架核心 - NN 初值 + 求解器精修。

核心组件：
1. nn_to_solver_W()    - NN (Mn, Nn, 4) primitives → solver (Mc, Nc, 4) cell W
2. solver_to_nn_W()    - 反向（用于诊断对比）
3. run_hybrid()        - 运行 hybrid: NN 推断 + 求解器 K 步精修
4. measure_pareto()    - 扫描 K 测量 (steps, RMSE, time) Pareto 曲线

无量纲化换算（基于推导验证）：
    NN nondim (Wassing P_inf-based):
        rho_h = rho/rho_inf,  u_h = u/sqrt(P_inf/rho_inf),  p_h = p/P_inf
    Solver nondim (V_inf-based):
        rho_s = rho/rho_inf,  u_s = u/V_inf,  p_s = p/(rho_inf * V_inf^2)
    
    转换：
        rho_solver = rho_h
        u_solver = u_h / (M * sqrt(gamma))
        v_solver = v_h / (M * sqrt(gamma))
        p_solver = p_h / (gamma * M^2)

节点 → cell 平均：
    cell[i, j] = 0.25 * (node[i, j] + node[i+1, j] + node[i, j+1] + node[i+1, j+1])
    NN 网格 (Mn=400, Nn=200) → cell (Mc=400, Nc=199)
    注意：i 方向 NN 节点未闭合（400 节点），但求解器需要 401 节点（带闭合）的几何
          → 节点 i=Mn-1 的下一个邻居是 i=0（周期）

使用：
    python hybrid_runner.py \\
        --case_id wassing_a \\
        --nn_ckpt checkpoints/run_seed42/best_model.pt \\
        --K 100 200 500 1000 \\
        --output ./out_hybrid_day1
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

# Make sibling modules importable.
sys.path.insert(0, str(Path(__file__).parent))

from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from visualize import plot_prediction_vs_truth

# solver imports — solver_core.py / solver_runner.py live in the same
# directory as this file in the open-source release.
from solver_runner import (
    apply_positivity_floors,
    make_freestream_init,
    run_solver,
)
from solver_core import compute_cell_geometry_torch


# ============================================================================
# 1. 网格加载（求解器用，与 W1 Day 2 完全一致的方式）
# ============================================================================

def load_solver_geom(xfile_path: str, device: str = 'cuda') -> dict:
    """按 solver_runner.py 标准方式加载网格"""
    xxyy = np.loadtxt(xfile_path, skiprows=1)
    half = round(xxyy.shape[0] / 2)
    xx = xxyy[0:half].T   # (Mn=400, Nn=200)
    yy = xxyy[half:].T

    # 闭合（求解器需要）
    xx = np.r_[xx, xx[0:1]]   # (M=401, N=200)
    yy = np.r_[yy, yy[0:1]]

    geom = compute_cell_geometry_torch(xx, yy, device=device)
    return geom


# ============================================================================
# 2. 无量纲化换算
# ============================================================================

def nn_nondim_to_solver(prim_nn: torch.Tensor, M_inf: float,
                        gamma: float = 1.4) -> torch.Tensor:
    """
    NN Wassing-style nondim → Solver V_inf-based nondim.
    
    Args:
        prim_nn: (..., 4) - (rho_h, u_h, v_h, p_h)
        M_inf: 自由流 Mach
    
    Returns:
        prim_solver: (..., 4) - (rho_s, u_s, v_s, p_s)
    """
    sqrt_gamma_M = M_inf * math.sqrt(gamma)
    gamma_M2 = gamma * M_inf ** 2
    out = torch.empty_like(prim_nn)
    out[..., 0] = prim_nn[..., 0]                 # rho 不变
    out[..., 1] = prim_nn[..., 1] / sqrt_gamma_M  # u
    out[..., 2] = prim_nn[..., 2] / sqrt_gamma_M  # v
    out[..., 3] = prim_nn[..., 3] / gamma_M2      # p
    return out


def solver_nondim_to_nn(prim_solver: torch.Tensor, M_inf: float,
                        gamma: float = 1.4) -> torch.Tensor:
    """反向换算：Solver → NN nondim（用于把求解器结果与 NN 真值对照）"""
    sqrt_gamma_M = M_inf * math.sqrt(gamma)
    gamma_M2 = gamma * M_inf ** 2
    out = torch.empty_like(prim_solver)
    out[..., 0] = prim_solver[..., 0]
    out[..., 1] = prim_solver[..., 1] * sqrt_gamma_M
    out[..., 2] = prim_solver[..., 2] * sqrt_gamma_M
    out[..., 3] = prim_solver[..., 3] * gamma_M2
    return out


# ============================================================================
# 3. 网格点 → cell 中心平均
# ============================================================================

def nodes_to_cells(prim_nodes: torch.Tensor) -> torch.Tensor:
    """
    NN 节点级 (Mn=400, Nn=200, 4) → 求解器 cell 级 (Mc=400, Nc=199, 4)
    
    注意 i 方向是周期闭合的：i=Mn-1 的"右邻"是 i=0。
    所以 i 方向 cell 数 Mc = Mn = 400（不少 1）。
    j 方向 cell 数 Nc = Nn - 1 = 199（少 1）。
    
    Cell (i, j) 的 4 个角是节点 (i, j), (i+1 mod Mn, j), (i, j+1), (i+1 mod Mn, j+1)。
    """
    Mn, Nn, C = prim_nodes.shape
    # 周期 roll：i+1 → 通过沿 dim=0 滚动 -1 得到
    p_ip1 = torch.roll(prim_nodes, shifts=-1, dims=0)  # (Mn, Nn, 4)
    
    # 4 个角节点
    n_ij    = prim_nodes[:, :-1, :]    # (Mn, Nn-1, 4)
    n_i1j   = p_ip1[:, :-1, :]
    n_ij1   = prim_nodes[:, 1:, :]
    n_i1j1  = p_ip1[:, 1:, :]
    
    # 4 邻平均
    cells = 0.25 * (n_ij + n_i1j + n_ij1 + n_i1j1)  # (Mn, Nn-1, 4) = (Mc, Nc, 4)
    return cells


def cells_to_nodes(prim_cells: torch.Tensor) -> torch.Tensor:
    """
    Solver cell (Mc=400, Nc=199, 4) → 节点 (Mn=400, Nn=200, 4)
    
    用于把求解器输出转回 NN 形状以便用 visualize.py 画图。
    
    简单平均（不严格反演 nodes_to_cells，但视觉上够用）：
        node[i, j] = average of surrounding cells
    边界（j=0 物面、j=Nn-1 远场）做单边平均。
    """
    Mc, Nc, C = prim_cells.shape
    Mn = Mc                  # 周期闭合后 i 方向相同
    Nn = Nc + 1
    
    # 4 个 cell 邻居（用周期 roll 处理 i 方向）
    c_im1 = torch.roll(prim_cells, shifts=1, dims=0)   # (i-1, j) cell
    c_ij  = prim_cells                                  # (i, j)
    
    nodes = torch.zeros(Mn, Nn, C, device=prim_cells.device, dtype=prim_cells.dtype)
    
    # 内部节点 (i, j), j ∈ [1, Nn-2]: 4 cell 平均
    # node[i, j] = ((cell[i-1, j-1] + cell[i, j-1] + cell[i-1, j] + cell[i, j]) / 4
    nodes[:, 1:-1, :] = 0.25 * (
        c_im1[:, :-1, :] + c_ij[:, :-1, :] +
        c_im1[:, 1:, :]  + c_ij[:, 1:, :]
    )
    # 物面 j=0：取 j=0 相邻两 cell 平均
    nodes[:, 0, :] = 0.5 * (c_im1[:, 0, :] + c_ij[:, 0, :])
    # 远场 j=Nn-1：取 j=Nc-1 相邻两 cell 平均
    nodes[:, -1, :] = 0.5 * (c_im1[:, -1, :] + c_ij[:, -1, :])
    
    return nodes


# ============================================================================
# 4. NN → 求解器初值的端到端封装
# ============================================================================

def nn_to_solver_W(prim_nodes_nn: torch.Tensor, M_inf: float,
                   gamma: float = 1.4, positivity_floor: float = 1e-6,
                   return_diagnostics: bool = False):
    """
    完整 pipeline：NN 输出 (Mn, Nn, 4) NN-nondim 节点级 primitives
    → 求解器初值 (Mc, Nc, 4) Solver-nondim cell 级 primitives
    
    验证：对自由流输入 (1, M√γ·cosα, M√γ·sinα, 1) 应输出 (1, cosα, sinα, 1/(γM²))
    """
    # 先无量纲换算（在节点级做，与 cell 平均交换）
    prim_nodes_solver = nn_nondim_to_solver(prim_nodes_nn, M_inf, gamma)
    # 节点 → cell
    W_cells = nodes_to_cells(prim_nodes_solver)
    W_cells, floor_diagnostics = apply_positivity_floors(
        W_cells, positivity_floor
    )
    if return_diagnostics:
        return W_cells, floor_diagnostics
    return W_cells


def solver_to_nn_grid(W_cells: torch.Tensor, M_inf: float,
                      gamma: float = 1.4) -> torch.Tensor:
    """求解器输出 → NN 节点级（用于与 SU2 真值对比）"""
    prim_nodes_solver = cells_to_nodes(W_cells)
    prim_nodes_nn = solver_nondim_to_nn(prim_nodes_solver, M_inf, gamma)
    return prim_nodes_nn


# ============================================================================
# 5. 评估指标：与 SU2 真值的 RMSE
# ============================================================================

def compute_metrics_vs_truth(W_solver: torch.Tensor, truth_nn: torch.Tensor,
                              truth_mach: torch.Tensor, truth_cp: torch.Tensor,
                              M_inf: float, gamma: float = 1.4) -> dict:
    """
    把求解器结果换算回 NN 域，与 SU2 真值（NN 域）对比。
    
    Args:
        W_solver:   (Mc, Nc, 4) 求解器输出
        truth_nn:   (Mn, Nn, 4) SU2 真值 NN-nondim primitives
        truth_mach: (Mn, Nn) 真值 Mach
        truth_cp:   (Mn, Nn) 真值 Cp
        M_inf:      Mach 数
    
    Returns:
        dict with rmse_total, rmse_p_h, mach_rmse, cp_wall_rmse, ...
    """
    # 求解器输出 → NN 节点
    pred_nn = solver_to_nn_grid(W_solver, M_inf, gamma)  # (Mn, Nn, 4)
    
    # primitives RMSE
    diff = pred_nn - truth_nn
    rmse_total = torch.sqrt((diff ** 2).mean()).item()
    rmse_p_h = torch.sqrt((diff[..., 3] ** 2).mean()).item()
    
    # Mach 和 Cp（NN 域）
    rho_h = pred_nn[..., 0].clamp(min=1e-6)
    u_h = pred_nn[..., 1]
    v_h = pred_nn[..., 2]
    p_h = pred_nn[..., 3].clamp(min=1e-6)
    pred_mach = torch.sqrt(u_h**2 + v_h**2) / torch.sqrt(gamma * p_h / rho_h)
    pred_cp = (p_h - 1.0) / (0.5 * gamma * M_inf**2)
    
    mach_rmse = torch.sqrt(((pred_mach - truth_mach) ** 2).mean()).item()
    cp_rmse = torch.sqrt(((pred_cp - truth_cp) ** 2).mean()).item()
    cp_wall_rmse = torch.sqrt(((pred_cp[:, 0] - truth_cp[:, 0]) ** 2).mean()).item()
    
    return {
        'rmse_total': rmse_total,
        'rmse_p_h': rmse_p_h,
        'mach_rmse': mach_rmse,
        'cp_rmse': cp_rmse,
        'cp_wall_rmse': cp_wall_rmse,
        'pred_nn': pred_nn,        # 返回方便后续画图
        'pred_mach': pred_mach,
        'pred_cp': pred_cp,
    }


# ============================================================================
# 6. 主函数：运行 hybrid 推断 + Pareto 扫描
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str,
                        default='./run01/best_model.pt')
    parser.add_argument('--case_id', type=str, default='wassing_a',
                        help='评估的 case')
    parser.add_argument('--K_steps', type=int, nargs='+',
                        default=[0, 50, 100, 200, 500, 1000],
                        help='精修步数列表（0 = 仅 NN，无精修）')
    parser.add_argument('--CFL', type=float, default=0.5,
                        help='精修阶段 CFL（用一阶 use_muscl=False 时可放宽到 0.5）')
    parser.add_argument('--use_muscl', action='store_true', default=False,
                        help='精修阶段使用二阶 MUSCL（默认 False，第一次跑用一阶最稳）')
    parser.add_argument('--output', type=str, default='./hybrid_day1')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Week 2 Day 1: Hybrid Runner")
    print("=" * 70)

    # ---- 1. 加载数据集 ----
    print(f"\n[1/5] 加载 case={args.case_id}")
    # 先从 meta.json 找 split
    with open(Path(args.processed_root) / 'meta.json') as f:
        meta = json.load(f)
    target_split = None
    for c in meta['cases']:
        if c['case_id'] == args.case_id:
            target_split = c['split']
            break
    if target_split is None:
        raise ValueError(f"找不到 case_id={args.case_id}")

    ds = ParametricFlowDataset(args.processed_root, split=target_split,
                                device=args.device)
    target_idx = ds.case_ids.index(args.case_id)
    sample = ds[target_idx]
    M_inf = sample['params_raw'][0].item()
    alpha_deg = sample['params_raw'][1].item()
    truth_nn = sample['primitives']         # (Mn, Nn, 4)
    truth_mach = sample['mach']
    truth_cp = sample['cp']
    coords_nn = sample['coords']            # (Mn, Nn, 2)
    print(f"  M_inf = {M_inf:.4f}, α = {alpha_deg:.4f}°")
    print(f"  truth shape: {tuple(truth_nn.shape)}")
    print(f"  truth Mach max = {truth_mach.max().item():.4f}")

    # ---- 2. 加载求解器网格 ----
    print(f"\n[2/5] 加载求解器网格")
    geom = load_solver_geom(args.xfile, device=args.device)
    Mc, Nc = geom['Mc'], geom['Nc']
    print(f"  cells: {Mc} x {Nc} = {Mc*Nc}")

    # ---- 3. 验证换算（用 freestream 测试） ----
    print(f"\n[3/5] 验证换算（freestream test）")
    # 构造一个全自由流的 NN 输出
    sqrt_gamma = math.sqrt(1.4)
    u_h_inf = M_inf * sqrt_gamma * math.cos(alpha_deg * math.pi / 180)
    v_h_inf = M_inf * sqrt_gamma * math.sin(alpha_deg * math.pi / 180)
    free_nn = torch.zeros(400, 200, 4, device=args.device)
    free_nn[..., 0] = 1.0
    free_nn[..., 1] = u_h_inf
    free_nn[..., 2] = v_h_inf
    free_nn[..., 3] = 1.0
    
    # 转到求解器域
    W_free_via_nn = nn_to_solver_W(free_nn, M_inf=M_inf)
    # 求解器自带的自由流
    W_free_native = make_freestream_init(geom, Ma=M_inf, alpha_deg=alpha_deg)
    
    diff = (W_free_via_nn - W_free_native).abs().max().item()
    print(f"  NN-derived freestream vs solver native: max diff = {diff:.6e}")
    if diff > 1e-5:
        print(f"  ⚠ WARNING: 换算有偏差！")
    else:
        print(f"  ✓ 换算公式正确")

    # ---- 4. 加载 NN 模型并产生 NN 初值 ----
    print(f"\n[4/5] 加载 NN 模型并产生初值")
    ckpt = torch.load(args.nn_ckpt, weights_only=False)
    # 从 best_model.pt 加载
    if 'config' in ckpt:
        cfg = ckpt['config']
    else:
        # best_model.pt 可能没有 config，从默认值
        cfg = {
            'hidden_dim': 128, 'n_layers': 5,
            'fourier_features': 128, 'fourier_sigma': 1.0,
        }
    
    model = ParametricFlowNet(
        hidden_dim=cfg.get('hidden_dim', 128),
        n_layers=cfg.get('n_layers', 5),
        fourier_features=cfg.get('fourier_features', 128),
        fourier_sigma=cfg.get('fourier_sigma', 1.0),
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(args.device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    
    # NN 推断
    t0 = time.time()
    with torch.no_grad():
        pred_nn = model(sample['params'].unsqueeze(0),
                        sample['coords'],
                        params_raw=sample['params_raw'].unsqueeze(0))[0]  # (Mn, Nn, 4)
    nn_inference_time = time.time() - t0
    print(f"  NN inference time: {nn_inference_time*1000:.1f} ms")
    print(f"  NN output shape: {tuple(pred_nn.shape)}")
    print(f"  NN output ranges: rho_h=[{pred_nn[...,0].min():.3f}, {pred_nn[...,0].max():.3f}], "
          f"p_h=[{pred_nn[...,3].min():.3f}, {pred_nn[...,3].max():.3f}]")
    
    # NN 误差（直接评估，不经求解器）
    nn_metrics = {
        'rmse_total': torch.sqrt(((pred_nn - truth_nn)**2).mean()).item(),
        'rmse_p_h': torch.sqrt(((pred_nn[..., 3] - truth_nn[..., 3])**2).mean()).item(),
    }
    print(f"  NN-only RMSE_total: {nn_metrics['rmse_total']:.4e}")

    # 转换为求解器初值
    W_init_nn = nn_to_solver_W(pred_nn, M_inf=M_inf)
    print(f"  NN → solver W shape: {tuple(W_init_nn.shape)}")
    print(f"  W_init ranges: rho=[{W_init_nn[...,0].min():.3f}, {W_init_nn[...,0].max():.3f}], "
          f"p=[{W_init_nn[...,3].min():.3f}, {W_init_nn[...,3].max():.3f}]")

    # ---- 5. Pareto 扫描 ----
    print(f"\n[5/5] Pareto 扫描: K = {args.K_steps}")
    print(f"  use_muscl = {args.use_muscl}, CFL = {args.CFL}")
    
    pareto_results = []
    
    # ---- 5a. 仅 NN（K=0 baseline）----
    metrics_K0 = compute_metrics_vs_truth(
        W_init_nn, truth_nn, truth_mach, truth_cp, M_inf
    )
    pareto_results.append({
        'init': 'NN',
        'K': 0,
        'rmse_total': metrics_K0['rmse_total'],
        'rmse_p_h': metrics_K0['rmse_p_h'],
        'cp_wall_rmse': metrics_K0['cp_wall_rmse'],
        'mach_rmse': metrics_K0['mach_rmse'],
        'wall_time_s': nn_inference_time,
    })
    print(f"\n  [K=0] NN-only:")
    print(f"    RMSE_total = {metrics_K0['rmse_total']:.4e}")
    print(f"    Cp_wall RMSE = {metrics_K0['cp_wall_rmse']:.4e}")
    print(f"    time = {nn_inference_time*1000:.1f} ms")

    # ---- 5b. 各种 K 步精修 ----
    # 缓存：从同一个 W_init 出发跑不同 K 是浪费，
    # 改成连续跑：跑 K1 步 → 评估 → 接着跑 K2-K1 步 → 评估 ...
    K_sorted = sorted([k for k in args.K_steps if k > 0])
    
    if len(K_sorted) > 0:
        W_current = W_init_nn.clone()
        steps_done = 0
        cumulative_time = nn_inference_time
        
        for K_target in K_sorted:
            n_steps = K_target - steps_done
            if n_steps <= 0:
                continue
            
            print(f"\n  [K={K_target}] running {n_steps} additional steps...")
            t0 = time.time()
            W_current, hist = run_solver(
                W_current, geom,
                Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                CFL=args.CFL,
                max_iter=n_steps,
                tol=1e-15,  # 不让 tol 提前停
                use_muscl=args.use_muscl,
                log_every=max(50, n_steps//4),
                verbose=False,
                check_physical=True,
            )
            elapsed = time.time() - t0
            cumulative_time += elapsed
            steps_done = K_target
            
            # 评估
            metrics = compute_metrics_vs_truth(
                W_current, truth_nn, truth_mach, truth_cp, M_inf
            )
            R_norm_final = hist['R_norm'][-1] if len(hist['R_norm']) > 0 else float('nan')
            
            pareto_results.append({
                'init': 'NN',
                'K': K_target,
                'rmse_total': metrics['rmse_total'],
                'rmse_p_h': metrics['rmse_p_h'],
                'cp_wall_rmse': metrics['cp_wall_rmse'],
                'mach_rmse': metrics['mach_rmse'],
                'wall_time_s': cumulative_time,
                'R_norm': R_norm_final,
                'reason': hist['reason'],
            })
            
            print(f"    +{n_steps} steps in {elapsed:.1f}s | "
                  f"R_norm={R_norm_final:.4e} | "
                  f"RMSE={metrics['rmse_total']:.4e}, "
                  f"Cp_wall={metrics['cp_wall_rmse']:.4e}, "
                  f"reason={hist['reason']}")

    # ---- 6. 同样的 K 但从 freestream 出发（baseline）----
    print(f"\n[6] Baseline: 从 freestream 出发跑 K 步")
    
    # 仅做最大 K 的 baseline，用 incremental 累加
    if len(K_sorted) > 0:
        W_fs = make_freestream_init(geom, Ma=M_inf, alpha_deg=alpha_deg)
        steps_done = 0
        cumulative_time = 0
        
        for K_target in K_sorted:
            n_steps = K_target - steps_done
            if n_steps <= 0:
                continue
            
            print(f"\n  [Freestream, K={K_target}] running {n_steps} steps...")
            t0 = time.time()
            W_fs, hist_fs = run_solver(
                W_fs, geom,
                Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                CFL=args.CFL,
                max_iter=n_steps,
                tol=1e-15,
                use_muscl=args.use_muscl,
                log_every=max(50, n_steps//4),
                verbose=False,
                check_physical=True,
            )
            elapsed = time.time() - t0
            cumulative_time += elapsed
            steps_done = K_target
            
            metrics_fs = compute_metrics_vs_truth(
                W_fs, truth_nn, truth_mach, truth_cp, M_inf
            )
            R_norm_final = hist_fs['R_norm'][-1] if len(hist_fs['R_norm']) > 0 else float('nan')
            
            pareto_results.append({
                'init': 'freestream',
                'K': K_target,
                'rmse_total': metrics_fs['rmse_total'],
                'rmse_p_h': metrics_fs['rmse_p_h'],
                'cp_wall_rmse': metrics_fs['cp_wall_rmse'],
                'mach_rmse': metrics_fs['mach_rmse'],
                'wall_time_s': cumulative_time,
                'R_norm': R_norm_final,
                'reason': hist_fs['reason'],
            })
            
            print(f"    +{n_steps} steps in {elapsed:.1f}s | "
                  f"R_norm={R_norm_final:.4e} | "
                  f"RMSE={metrics_fs['rmse_total']:.4e}, "
                  f"Cp_wall={metrics_fs['cp_wall_rmse']:.4e}")

    # ---- 7. 保存结果 + 画图 ----
    print(f"\n[7] 保存结果")
    
    # 保存 JSON
    with open(out_dir / 'pareto_results.json', 'w') as f:
        json.dump({
            'case_id': args.case_id,
            'M_inf': M_inf,
            'alpha_deg': alpha_deg,
            'use_muscl': args.use_muscl,
            'CFL': args.CFL,
            'nn_only_rmse': nn_metrics['rmse_total'],
            'pareto': pareto_results,
        }, f, indent=2)
    print(f"  saved {out_dir/'pareto_results.json'}")
    
    # Pareto 图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    nn_data = [r for r in pareto_results if r['init'] == 'NN']
    fs_data = [r for r in pareto_results if r['init'] == 'freestream']
    
    if nn_data:
        K_nn = [r['K'] for r in nn_data]
        rmse_nn = [r['rmse_total'] for r in nn_data]
        time_nn = [r['wall_time_s'] for r in nn_data]
        axes[0].semilogy(K_nn, rmse_nn, 'r-o', label='NN init + refine', lw=2, ms=8)
        axes[1].semilogy(time_nn, rmse_nn, 'r-o', label='NN init + refine', lw=2, ms=8)
    
    if fs_data:
        K_fs = [r['K'] for r in fs_data]
        rmse_fs = [r['rmse_total'] for r in fs_data]
        time_fs = [r['wall_time_s'] for r in fs_data]
        axes[0].semilogy(K_fs, rmse_fs, 'b-s', label='freestream + refine', lw=2, ms=8)
        axes[1].semilogy(time_fs, rmse_fs, 'b-s', label='freestream + refine', lw=2, ms=8)
    
    # 标记 Wassing baseline
    for ax in axes:
        ax.axhline(y=4.2e-3, color='orange', ls=':', label='Wassing PINN 4.2e-3', alpha=0.7)
    
    axes[0].set_xlabel('Refinement steps K')
    axes[0].set_ylabel('RMSE_total vs SU2')
    axes[0].set_title(f'Convergence vs K  ({args.case_id})')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    
    axes[1].set_xlabel('Wall time (seconds)')
    axes[1].set_ylabel('RMSE_total vs SU2')
    axes[1].set_title(f'Speed-Accuracy Pareto  ({args.case_id})')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'pareto_curve.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  saved {out_dir/'pareto_curve.png'}")

    # ---- 8. 最终预测对比图（用最大 K 的 hybrid 结果）----
    if nn_data:
        # 取最后一个 (NN init, max K)
        # 重新评估一次拿 pred fields
        final_metrics = compute_metrics_vs_truth(
            W_current, truth_nn, truth_mach, truth_cp, M_inf
        )
        coords_np = coords_nn.detach().cpu().numpy()
        plot_prediction_vs_truth(
            coords_np,
            pred={'mach': final_metrics['pred_mach'],
                  'cp': final_metrics['pred_cp']},
            truth={'mach': truth_mach, 'cp': truth_cp},
            save_path=out_dir / f'hybrid_pred_K{K_sorted[-1]}.png',
            title=f"{args.case_id} HYBRID K={K_sorted[-1]}: M={M_inf:.3f} α={alpha_deg:.2f}° "
                  f"| RMSE={final_metrics['rmse_total']:.3e}",
        )
        print(f"  saved {out_dir}/hybrid_pred_K{K_sorted[-1]}.png")

    print(f"\n{'='*70}")
    print(f"Week 2 Day 1 完成！全部结果在 {out_dir}")
    print(f"{'='*70}")
    print(f"\n核心收获：")
    print(f"  NN-only RMSE: {nn_metrics['rmse_total']:.4e}")
    if nn_data and len(nn_data) > 1:
        max_K_idx = max(range(len(nn_data)), key=lambda i: nn_data[i]['K'])
        print(f"  Hybrid (K={nn_data[max_K_idx]['K']}) RMSE: "
              f"{nn_data[max_K_idx]['rmse_total']:.4e}")
    if fs_data:
        max_K_fs_idx = max(range(len(fs_data)), key=lambda i: fs_data[i]['K'])
        print(f"  Pure FV (K={fs_data[max_K_fs_idx]['K']}) RMSE: "
              f"{fs_data[max_K_fs_idx]['rmse_total']:.4e}")


if __name__ == '__main__':
    main()
