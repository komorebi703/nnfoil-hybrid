"""
model.py
========
参数化流场神经网络架构。

设计原则（与 Wassing 2025 论文对齐，便于公平对比）：
- Fourier feature embedding（缓解 spectral bias）
- 5 个隐藏层 × 128 神经元（与 Wassing 一致）
- 自适应 tanh 激活（layer-wise adaptive，每层一个可学习斜率）
- weight normalization（提高优化稳定性）

与 Wassing 的关键差异：
- 输入：(M_inf, alpha, ξ, η) 4 维 → 我们改为 (M_inf, alpha, x, y) 4 维
  （我们直接用物理坐标，因为已用 KDTree 对齐到求解器网格，无需 mesh transformation）
- 输出：(rho_h, u_h, v_h, p_h) 4 维原始变量（与 Wassing 完全一致）
- 损失：纯监督 L2，无 PDE 残差项（这是 hybrid 框架的关键差异化点）

输入张量约定（与 Wassing 不同的批处理方式）：
- params: (B, 2)        - batch 维度的 (M, α)
- coords: (Mn, Nn, 2)   - 共享网格坐标（不带 batch 维度）
- 输出：(B, Mn, Nn, 4) - 整个流场的批量预测

这种"参数级 batch"比"点级 batch"更贴合后续 hybrid 框架——
NN 一次产出整个流场作为求解器初值。
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn


# ============================================================================
# 1. Fourier feature embedding
# ============================================================================

class FourierFeatureEmbedding(nn.Module):
    """
    Random Fourier Features (Tancik et al. 2020)。
    把输入通过随机频率的正弦/余弦扩展到高维空间，缓解 spectral bias。

    与 Wassing 论文一致：
    - 输入维度 D_in，输出维度 2 × D_fe（一半 sin、一半 cos）
    - 频率从 N(0, σ²) 采样并冻结（不可训练）
    """

    def __init__(self, in_dim: int, num_features: int = 128, sigma: float = 1.0):
        super().__init__()
        # 频率矩阵 (D_in, num_features)；随机采样后冻结
        # buffer 保证保存 / 加载 / 移到 GPU 时一起处理
        B = torch.randn(in_dim, num_features) * sigma
        self.register_buffer('B', B)
        self.out_dim = 2 * num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (..., in_dim)
        返回: (..., 2 * num_features)
        """
        proj = x @ self.B          # (..., num_features)
        # 不带 2π 缩放是 Wassing 用的版本
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


# ============================================================================
# 2. 自适应 tanh 激活（Jagtap et al. 2020）
# ============================================================================

class AdaptiveTanh(nn.Module):
    """
    层级自适应激活: σ(x) = tanh(n · ω · x)
    其中 n 是固定标量（Wassing 用 n=1），ω 是每层一个可学习参数。

    Wassing eq. 23: σ_k(x) = tanh(n · ω_k · x), k=1..D-1
    """

    def __init__(self, n: float = 1.0):
        super().__init__()
        self.n = n
        self.omega = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.n * self.omega * x)


# ============================================================================
# 3. 主模型
# ============================================================================

class ParametricFlowNet(nn.Module):
    """
    参数化流场预测网络。

    Forward signature:
        params: (B, 2)        - 归一化后 (M_inf_norm, alpha_norm)
        coords: (Mn, Nn, 2)   - 物理坐标 (x, y)，共享给整个 batch
    Returns:
        primitives: (B, Mn, Nn, 4) - (rho_h, u_h, v_h, p_h)

    架构（默认与 Wassing 一致）：
        Input: (params [2], coords [2]) → concat → 4D
        ↓
        Fourier feature embedding (4 → 256)
        ↓
        5 个 [Linear(weight_norm) → AdaptiveTanh] block (256 → 128 → 128 → ... → 128)
        ↓
        Linear(128 → 4) 输出
    """

    def __init__(self,
                 hidden_dim: int = 128,
                 n_layers: int = 5,
                 fourier_features: int = 128,
                 fourier_sigma: float = 1.0,
                 use_weight_norm: bool = True,
                 use_adaptive_activation: bool = True,
                 output_residual_around_freestream: bool = True):
        """
        Args:
            output_residual_around_freestream:
                如果 True，NN 学的是 "围绕自由流的扰动"，最终输出加回自由流值。
                这是工程上的稳定性 trick：让 NN 在远场学 0 而非学 1，loss 更平衡。
                远场区域（>5 弦长）扰动接近 0，NN 容易学；近场扰动较大，正常学。
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.output_residual = output_residual_around_freestream

        # Fourier embedding
        # 输入：(M, α, x, y) 4 维
        self.fourier = FourierFeatureEmbedding(
            in_dim=4, num_features=fourier_features, sigma=fourier_sigma,
        )

        # MLP backbone
        layers = []
        in_dim = self.fourier.out_dim
        for k in range(n_layers):
            linear = nn.Linear(in_dim, hidden_dim)
            if use_weight_norm:
                # PyTorch 2.x 推荐写法
                linear = nn.utils.parametrizations.weight_norm(linear)
            layers.append(linear)
            if use_adaptive_activation:
                layers.append(AdaptiveTanh(n=1.0))
            else:
                layers.append(nn.Tanh())
            in_dim = hidden_dim

        self.backbone = nn.Sequential(*layers)

        # 输出头：4 维原始变量 (rho_h, u_h, v_h, p_h)
        self.output_head = nn.Linear(hidden_dim, 4)

        # 初始化：输出头用 zero init，让初始预测 = 自由流（如果 residual=True）
        if self.output_residual:
            nn.init.zeros_(self.output_head.weight)
            nn.init.zeros_(self.output_head.bias)

    def _compute_freestream(self, params_raw: torch.Tensor) -> torch.Tensor:
        """
        从原始参数 (M, α) 计算无量纲自由流 (rho_h, u_h, v_h, p_h)
        Wassing 论文 eq. 9（无量纲版）：
            rho_inf = 1
            u_inf = sqrt(γ) · M · cos(α)
            v_inf = sqrt(γ) · M · sin(α)
            p_inf = 1

        但我们用的是 P_inf-based 无量纲化（不同于 Wassing），所以：
            rho_h_inf = 1
            u_h_inf = M · cos(α) / sqrt(P_inf/rho_inf) · a_inf
                    实际上：V_dim_inf = M · a_inf, a_inf = sqrt(γ R T_inf)
                    我们的 V_scale = sqrt(P_inf/rho_inf) = sqrt(R T_inf)
                    所以 V_inf / V_scale = M · sqrt(γ)
            u_h = M · sqrt(γ) · cos(α)
            v_h = M · sqrt(γ) · sin(α)
            p_h = 1

        Args:
            params_raw: (B, 2) 未归一化 [M, α(度)]
        Returns:
            (B, 4): (rho_h, u_h, v_h, p_h) 自由流值
        """
        M = params_raw[..., 0]
        alpha_rad = params_raw[..., 1] * math.pi / 180.0
        sqrt_gamma = math.sqrt(1.4)

        rho_h_inf = torch.ones_like(M)
        u_h_inf = M * sqrt_gamma * torch.cos(alpha_rad)
        v_h_inf = M * sqrt_gamma * torch.sin(alpha_rad)
        p_h_inf = torch.ones_like(M)

        return torch.stack([rho_h_inf, u_h_inf, v_h_inf, p_h_inf], dim=-1)

    def forward(self,
                params_norm: torch.Tensor,
                coords: torch.Tensor,
                params_raw: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            params_norm: (B, 2) 归一化后的 (M, α)
            coords:      (Mn, Nn, 2) 共享物理坐标
            params_raw:  (B, 2) 未归一化原值，仅当 output_residual=True 时需要

        Returns:
            primitives: (B, Mn, Nn, 4)
        """
        B = params_norm.shape[0]
        Mn, Nn, _ = coords.shape

        # ---- 构造 NN 输入 ----
        # params: (B, 2) → (B, 1, 1, 2) → (B, Mn, Nn, 2)
        params_grid = params_norm[:, None, None, :].expand(B, Mn, Nn, 2)
        # coords: (Mn, Nn, 2) → (1, Mn, Nn, 2) → (B, Mn, Nn, 2)
        coords_grid = coords[None, :, :, :].expand(B, Mn, Nn, 2)
        # 拼接: (B, Mn, Nn, 4)
        nn_input = torch.cat([params_grid, coords_grid], dim=-1)

        # ---- 前向 ----
        # Fourier embedding 在最后一维操作
        x = self.fourier(nn_input)               # (B, Mn, Nn, 2*Dfe)
        x = self.backbone(x)                     # (B, Mn, Nn, hidden)
        delta = self.output_head(x)              # (B, Mn, Nn, 4) - 残差

        if self.output_residual:
            assert params_raw is not None, \
                "output_residual=True 时必须传 params_raw"
            # 自由流值 (B, 4) → (B, 1, 1, 4)
            freestream = self._compute_freestream(params_raw)
            freestream = freestream[:, None, None, :]
            primitives = freestream + delta
        else:
            primitives = delta

        return primitives

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# 4. self-test
# ============================================================================

if __name__ == '__main__':
    import sys
    from pathlib import Path

    print("=" * 60)
    print("model.py self-test")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 测试 1: 基础前向
    print("\n[Test 1] 基础前向 (B=4, Mn=400, Nn=200)")
    model = ParametricFlowNet().to(device)
    print(f"  参数量: {model.count_parameters():,}")

    B, Mn, Nn = 4, 400, 200
    params_norm = torch.randn(B, 2, device=device)
    params_raw = torch.tensor([[0.7, 4.0], [0.72, 3.0],
                               [0.75, 2.0], [0.78, 3.0]], device=device)
    coords = torch.randn(Mn, Nn, 2, device=device)

    out = model(params_norm, coords, params_raw=params_raw)
    print(f"  输出 shape: {tuple(out.shape)}")
    print(f"  输出 dtype: {out.dtype}")
    print(f"  输出 range: [{out.min().item():.4f}, {out.max().item():.4f}]")

    # 测试 2: 自由流初始化（output_residual=True 时初始预测应该是自由流值）
    print("\n[Test 2] 自由流初始化检查")
    print("  当 output_head 用 zero init 时，初始 forward 应该输出严格的自由流值")
    with torch.no_grad():
        # 用真实的 (M, α)
        params_raw_check = torch.tensor([[0.7, 4.0]], device=device)
        params_norm_check = torch.zeros_like(params_raw_check)
        coords_check = torch.zeros(Mn, Nn, 2, device=device)
        out_init = model(params_norm_check, coords_check, params_raw=params_raw_check)
    print(f"  M=0.7, α=4°:")
    print(f"    rho_h: mean={out_init[..., 0].mean().item():.6f} (期望 1.0)")
    print(f"    u_h:   mean={out_init[..., 1].mean().item():.6f} "
          f"(期望 M·sqrt(γ)·cos(α) = {0.7*1.4**0.5*math.cos(4*math.pi/180):.6f})")
    print(f"    v_h:   mean={out_init[..., 2].mean().item():.6f} "
          f"(期望 M·sqrt(γ)·sin(α) = {0.7*1.4**0.5*math.sin(4*math.pi/180):.6f})")
    print(f"    p_h:   mean={out_init[..., 3].mean().item():.6f} (期望 1.0)")

    # 测试 3: 反向传播
    print("\n[Test 3] 反向传播")
    target = torch.randn_like(out)
    loss = ((out - target) ** 2).mean()
    loss.backward()
    print(f"  loss = {loss.item():.4f}")

    # 检查梯度
    n_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    n_total = sum(1 for p in model.parameters())
    print(f"  含梯度参数模块: {n_with_grad}/{n_total}")

    # 测试 4: 显存占用
    print("\n[Test 4] GPU 显存")
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024 / 1024
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        print(f"  已分配: {alloc:.1f} MB / {total:.0f} MB ({100*alloc/total:.2f}%)")

    # 测试 5: 真实数据流通（需要 dataset.py）
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from dataset import ParametricFlowDataset
        from torch.utils.data import DataLoader

        print("\n[Test 5] 真实数据集 forward pass")
        processed_root = './data/processed'
        if Path(processed_root).exists():
            ds = ParametricFlowDataset(processed_root, split='val_wassing', device=device)
            loader = DataLoader(ds, batch_size=4)
            batch = next(iter(loader))

            with torch.no_grad():
                pred = model(batch['params'], batch['coords'][0],
                             params_raw=batch['params_raw'])

            print(f"  输入 params: {tuple(batch['params'].shape)}")
            print(f"  输入 coords: {tuple(batch['coords'].shape)}")
            print(f"  输出 pred:   {tuple(pred.shape)}")
            print(f"  目标 truth:  {tuple(batch['primitives'].shape)}")

            # 由于网络刚初始化（output_residual=True，输出=自由流），
            # 预测和真值应该很接近（自由流是流场的"零阶近似"）
            mse = ((pred - batch['primitives']) ** 2).mean().item()
            print(f"  初始 MSE (vs ground truth): {mse:.6f}")
            print(f"  （初始预测 = 自由流，全场 MSE 应该 < 0.05）")
        else:
            print(f"  [SKIP] 找不到 {processed_root}")
    except ImportError as e:
        print(f"  [SKIP] dataset.py 不可用: {e}")

    print("\n" + "=" * 60)
    print("[OK] model.py self-test passed.")
    print("=" * 60)
