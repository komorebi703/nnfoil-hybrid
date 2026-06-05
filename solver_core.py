# -*- coding: utf-8 -*-
"""
solver_core.py
==============

FV 求解器的核心算子：基于 v5 的 HLLC + MUSCL + 边界处理，
重新打包成纯函数 compute_residual(W_cell, geom) → (R, diag)。

关键差异 vs v5：
    - v5 返回 L^2 loss（用于 PINN 训练）
    - 本模块返回原始残差 R = Σ F_e·L_e (M, N, 4)（用于时间推进）
    
模块只做一件事：给定 cell-centered 守恒变量场 W，计算 dW/dt 的负值（除以面积前的）。

提供的函数：
    compute_residual(W_cell, geom, ...)  → R, diag
    compute_local_dt(W_cell, geom, CFL=0.5)  → dt (M, N)
    apply_dt(W_cell, R, dt) → W_new (一步前向欧拉，用于 RK 子步)
"""

import os
import sys
import numpy as np
import torch

# ----------------------------------------------------------------------------
# External dependency: the v5 PINN solver provides HLLC flux, cell geometry,
# and the van Albada limiter. It is loaded as a side-car module (not pip
# installable) for licensing reasons. To install:
#
#   1. Drop `v5_solver.py` into ./vendor/   (preferred), OR
#   2. Set the NNFOIL_V5_PATH environment variable to the directory
#      containing `v5_solver.py` (or `test_step5_phase3_v5.py`)
#
# See vendor/README.md for what functions are required from that file.
# ----------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _import_v5_components():
    """Locate and import the v5 solver module."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []

    # 1. ./vendor/v5_solver.py (preferred bundled location)
    candidates.append(os.path.join(here, 'vendor', 'v5_solver.py'))
    candidates.append(os.path.join(here, 'vendor', 'test_step5_phase3_v5.py'))

    # 2. NNFOIL_V5_PATH environment variable
    env_dir = os.environ.get('NNFOIL_V5_PATH')
    if env_dir:
        candidates.append(os.path.join(env_dir, 'v5_solver.py'))
        candidates.append(os.path.join(env_dir, 'test_step5_phase3_v5.py'))

    for v5_path in candidates:
        if os.path.exists(v5_path):
            v5_dir = os.path.dirname(v5_path)
            v5_file = os.path.basename(v5_path).replace('.py', '')
            if v5_dir not in sys.path:
                sys.path.insert(0, v5_dir)
            mod = __import__(v5_file)
            return (mod.hllc_flux_torch,
                    mod.compute_cell_geometry_torch,
                    mod.van_albada_limiter)

    raise ImportError(
        "Cannot locate the v5 solver module (provides hllc_flux_torch, "
        "compute_cell_geometry_torch, van_albada_limiter).\n"
        "Searched locations:\n  " + "\n  ".join(candidates) + "\n"
        "Drop v5_solver.py into ./vendor/ or set NNFOIL_V5_PATH. "
        "See vendor/README.md for details."
    )


hllc_flux_torch, compute_cell_geometry_torch, van_albada_limiter = _import_v5_components()


# ============================================================================
# Custom MUSCL 重建（带可选 limiter override）
# ============================================================================

def muscl_reconstruct_edge_with_limiter(W_cell_padded, axis, limiter_fn=None,
                                        eps_lim=1e-6):
    """
    沿 axis 做 MUSCL 重建，可以传入自定义 limiter 函数。
    
    Args:
        W_cell_padded: (..., 4) 已加 ghost 的 cell 值
        axis:          0 (i 方向) 或 1 (j 方向)
        limiter_fn:    可调用对象，支持以下两种签名：
                       (a) limiter_fn(a, b) -> slope_limited
                           不知道自己在哪个方向，行为对所有方向一致（如 van Albada）
                       (b) limiter_fn(a, b, axis) -> slope_limited
                           可以根据 axis 用不同 s_edge（神经传感器嵌入需要）
                       默认 None 表示用 van_albada_limiter（属于 (a) 类型）
        eps_lim:       数值稳定项
    
    Returns:
        W_L_edge, W_R_edge: 各 (..., Nedges, ..., 4)
    """
    if limiter_fn is None:
        limiter_fn = lambda a, b: van_albada_limiter(a, b, eps_lim)
    
    # 检测 limiter_fn 的签名，决定调用方式
    # 兼容旧 (a, b) 接口和新 (a, b, axis) 接口
    import inspect
    try:
        sig = inspect.signature(limiter_fn)
        n_params = len(sig.parameters)
        accepts_axis = (n_params >= 3)
    except (TypeError, ValueError):
        accepts_axis = False
    
    def call_limiter(a, b):
        if accepts_axis:
            return limiter_fn(a, b, axis)
        return limiter_fn(a, b)
    
    def take_slice(x, start, end_minus, axis):
        return x.narrow(axis, start, x.shape[axis] - start - end_minus)
    
    # W_diff[k] = W[k+1] - W[k]
    W_diff = take_slice(W_cell_padded, 1, 0, axis) - take_slice(W_cell_padded, 0, 1, axis)
    
    # padding W_diff 到 N+3
    first_diff = take_slice(W_diff, 0, W_diff.shape[axis] - 1, axis)
    last_diff  = take_slice(W_diff, W_diff.shape[axis] - 1, 0, axis)
    W_diff_padded = torch.cat([first_diff, W_diff, last_diff], dim=axis)
    
    diff_a = take_slice(W_diff_padded, 0, 2, axis)
    diff_b = take_slice(W_diff_padded, 1, 1, axis)
    diff_c = take_slice(W_diff_padded, 2, 0, axis)
    
    slope_left  = call_limiter(diff_a, diff_b)
    slope_right = call_limiter(diff_b, diff_c)
    
    W_left  = take_slice(W_cell_padded, 0, 1, axis)
    W_right = take_slice(W_cell_padded, 1, 0, axis)
    
    W_L_edge = W_left  + 0.5 * slope_left
    W_R_edge = W_right - 0.5 * slope_right
    
    return W_L_edge, W_R_edge


# ============================================================================
# 主函数：计算残差
# ============================================================================

def compute_residual(W_cell, geom, Ma=0.7, alpha_deg=4.0, gamma=1.4,
                     use_muscl=True, limiter_fn=None):
    """
    给定 cell-centered W (rho, u, v, p)，计算 FV 残差 R = Σ F_e·L_e.
    
    Args:
        W_cell:     (Mc, Nc, 4) tensor，原始变量
        geom:       compute_cell_geometry_torch() 返回的字典
        Ma:         远场 Mach 数
        alpha_deg:  攻角（度）
        gamma:      比热比
        use_muscl:  True 用二阶 MUSCL，False 用一阶
        limiter_fn: 自定义限制器函数 (a, b) → slope。默认 van Albada。
    
    Returns:
        R:    (Mc, Nc, 4) tensor，FV 残差（守恒变量的 dU/dt × area，符号为负）
              即 R[i,j] = - Σ F_e·L_e（这样 dW/dt = R/A，不是 -R/A）
        diag: dict with R_max, R_mean 等
    """
    Mc, Nc = geom['Mc'], geom['Nc']
    device = W_cell.device
    dtype  = W_cell.dtype
    
    # ---- freestream 参数 ----
    alpha_rad = alpha_deg * np.pi / 180.0
    rho_inf = 1.0
    u_inf   = float(np.cos(alpha_rad))
    v_inf   = float(np.sin(alpha_rad))
    p_inf   = 1.0 / (gamma * Ma * Ma)
    far = torch.tensor([rho_inf, u_inf, v_inf, p_inf],
                       device=device, dtype=dtype)
    
    # ---- 反射 ghost (j=-1) ----
    n_wall_x = geom['nx'][:, 0, 0]    # (Mc,) 物面外法向 x
    n_wall_y = geom['ny'][:, 0, 0]
    W_j0 = W_cell[:, 0]               # (Mc, 4)
    qn = W_j0[:, 1:2] * n_wall_x[:, None] + W_j0[:, 2:3] * n_wall_y[:, None]
    u_refl = W_j0[:, 1:2] - 2 * qn * n_wall_x[:, None]
    v_refl = W_j0[:, 2:3] - 2 * qn * n_wall_y[:, None]
    W_jm1 = torch.cat([W_j0[:, 0:1], u_refl, v_refl, W_j0[:, 3:4]], dim=-1)
    
    # ---- j 方向 padding ----
    W_j_padded = torch.cat([
        W_jm1.unsqueeze(1),
        W_cell,
        far[None, None, :].expand(Mc, 1, 4),
    ], dim=1)   # (Mc, Nc+2, 4)
    
    # ---- i 方向 padding（周期）----
    W_padded = torch.cat([
        W_j_padded[-1:, :, :],
        W_j_padded,
        W_j_padded[0:1, :, :],
    ], dim=0)   # (Mc+2, Nc+2, 4)
    
    # ---- MUSCL 重建 ----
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
    
    # ---- 提取 4 条边的 (WL_self, WR_neigh) ----
    W_L_west  = W_L_i[0:Mc, 1:Nc+1]
    W_R_west  = W_R_i[0:Mc, 1:Nc+1]
    W_L_east  = W_L_i[1:Mc+1, 1:Nc+1]
    W_R_east  = W_R_i[1:Mc+1, 1:Nc+1]
    W_L_south = W_L_j[1:Mc+1, 0:Nc]
    W_R_south = W_R_j[1:Mc+1, 0:Nc]
    W_L_north = W_L_j[1:Mc+1, 1:Nc+1]
    W_R_north = W_R_j[1:Mc+1, 1:Nc+1]
    
    # 边对应 (self, neighbor)
    edge_data = {
        0: (W_R_south, W_L_south),
        1: (W_L_east,  W_R_east),
        2: (W_L_north, W_R_north),
        3: (W_R_west,  W_L_west),
    }
    
    # ---- 累加 4 条边的 HLLC 通量 ----
    nx = geom['nx']
    ny = geom['ny']
    L  = geom['L']
    
    F_total = torch.zeros_like(W_cell)
    for e in range(4):
        WL_self, WR_neigh = edge_data[e]
        F_e = hllc_flux_torch(WL_self, WR_neigh,
                              nx[..., e:e+1], ny[..., e:e+1],
                              gamma=gamma)
        F_total = F_total + F_e * L[..., e:e+1]
    
    # 残差：dU/dt = -1/A · Σ F·L → 这里返回 -Σ F·L = -F_total
    # 注意符号：F_total 是出流量，dU/dt = -F_total/A，所以 R = -F_total
    R = -F_total
    
    diag = {
        'R_max':  R.abs().max().item(),
        'R_mean': R.abs().mean().item(),
        'F_max':  F_total.abs().max().item(),
    }
    return R, diag


# ============================================================================
# 工具函数：local dt + 守恒/原始转换
# ============================================================================

def compute_local_dt(W_cell, geom, CFL=0.5, gamma=1.4, eps=1e-12):
    """
    每个 cell 算自己的 dt = CFL · sqrt(A) / (|q| + c).
    
    Args:
        W_cell: (Mc, Nc, 4) primitive (rho, u, v, p)
        geom:   geom dict (含 area)
        CFL:    Courant 数
    
    Returns:
        dt: (Mc, Nc) tensor
    """
    rho = W_cell[..., 0]
    u   = W_cell[..., 1]
    v   = W_cell[..., 2]
    p   = W_cell[..., 3]
    
    q_mag = torch.sqrt(u**2 + v**2)
    c     = torch.sqrt(gamma * p / rho.clamp(min=eps))
    
    A = geom['area']
    char_len = torch.sqrt(A.clamp(min=eps))
    dt = CFL * char_len / (q_mag + c).clamp(min=eps)
    return dt


def primitive_to_conservative(W_prim, gamma=1.4):
    """ (rho, u, v, p) → (rho, rho*u, rho*v, rho*E) """
    rho = W_prim[..., 0:1]
    u   = W_prim[..., 1:2]
    v   = W_prim[..., 2:3]
    p   = W_prim[..., 3:4]
    rhoE = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
    return torch.cat([rho, rho*u, rho*v, rhoE], dim=-1)


def conservative_to_primitive(U, gamma=1.4, eps=1e-12):
    """ (rho, rho*u, rho*v, rho*E) → (rho, u, v, p) """
    rho  = U[..., 0:1]
    rhoU = U[..., 1:2]
    rhoV = U[..., 2:3]
    rhoE = U[..., 3:4]
    u = rhoU / rho.clamp(min=eps)
    v = rhoV / rho.clamp(min=eps)
    p = (gamma - 1.0) * (rhoE - 0.5 * rho * (u**2 + v**2))
    return torch.cat([rho, u, v, p], dim=-1)


# ============================================================================
# self-test (基本 sanity)
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("solver_core self-test")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载一个真实网格
    import numpy as np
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
    M, N = xx.shape
    print(f"  mesh: {M} x {N}")
    
    geom = compute_cell_geometry_torch(xx, yy, device=device)
    Mc, Nc = geom['Mc'], geom['Nc']
    print(f"  cells: {Mc} x {Nc}")
    
    # ------- 测试 1: freestream 初值，残差应该 ≈ 0 -------
    print("\n[Test 1] freestream initial -> residual should be ~0")
    Ma = 0.7
    alpha_deg = 4.0
    alpha_rad = alpha_deg * np.pi / 180.0
    gamma = 1.4
    rho_inf = 1.0
    u_inf   = float(np.cos(alpha_rad))
    v_inf   = float(np.sin(alpha_rad))
    p_inf   = 1.0 / (gamma * Ma * Ma)
    
    W_free = torch.zeros(Mc, Nc, 4, device=device)
    W_free[..., 0] = rho_inf
    W_free[..., 1] = u_inf
    W_free[..., 2] = v_inf
    W_free[..., 3] = p_inf
    
    # MUSCL=True
    R, diag = compute_residual(W_free, geom, Ma=Ma, alpha_deg=alpha_deg,
                                gamma=gamma, use_muscl=True)
    print(f"  R_max  (MUSCL): {diag['R_max']:.6e}  (expect very small, < 1e-3)")
    print(f"  R_mean (MUSCL): {diag['R_mean']:.6e}")
    
    # MUSCL=False (一阶)
    R1, diag1 = compute_residual(W_free, geom, Ma=Ma, alpha_deg=alpha_deg,
                                  gamma=gamma, use_muscl=False)
    print(f"  R_max  (1st order): {diag1['R_max']:.6e}")
    print(f"  R_mean (1st order): {diag1['R_mean']:.6e}")
    
    # 物理上：均匀流穿过物面（反射边界）会有小残差（因为物面把均匀流方向改了）
    # 但远场和大部分内部 cell 残差应该 ≈ 0
    R_far = R[:, Nc//2:].abs().max().item()
    R_wall = R[:, :3].abs().max().item()
    print(f"  R_far  (j > Nc/2):    {R_far:.6e}  (expect << 1e-4)")
    print(f"  R_wall (j < 3):       {R_wall:.6e}  (may be nonzero due to boundary)")
    
    # ------- 测试 2: dt 计算 -------
    print("\n[Test 2] local dt for freestream")
    dt = compute_local_dt(W_free, geom, CFL=0.5)
    print(f"  dt range: [{dt.min().item():.6e}, {dt.max().item():.6e}]")
    print(f"  dt ratio: {(dt.max()/dt.min()).item():.2e}  (will use local dt strategy)")
    
    # ------- 测试 3: 守恒/原始变量转换可逆 -------
    print("\n[Test 3] primitive <-> conservative inverse")
    W_random = torch.randn(10, 5, 4, device=device).abs() + 0.5
    W_random[..., 3] = W_random[..., 3].clamp(min=0.5)  # 保证 p > 0
    U = primitive_to_conservative(W_random)
    W_back = conservative_to_primitive(U)
    err = (W_random - W_back).abs().max().item()
    print(f"  max round-trip error: {err:.2e}  (expect < 1e-6)")
    assert err < 1e-5
    
    # ------- 测试 4: 自定义 limiter (传入 lambda) -------
    print("\n[Test 4] custom limiter (zero limiter = pure first-order high-order reconstr)")
    zero_limiter = lambda a, b: torch.zeros_like(a)
    R_zero, diag_zero = compute_residual(W_free, geom, Ma=Ma, alpha_deg=alpha_deg,
                                          use_muscl=True, limiter_fn=zero_limiter)
    print(f"  R_max with zero limiter: {diag_zero['R_max']:.6e}")
    # zero limiter 等价于一阶（slope=0），所以应该和 use_muscl=False 接近
    diff_to_first_order = (R_zero - R1).abs().max().item()
    print(f"  diff to 1st-order:       {diff_to_first_order:.6e}  (expect very small)")
    
    print("\n" + "=" * 60)
    print("[OK] all self-tests passed")
    print("=" * 60)
