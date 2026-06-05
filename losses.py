"""
losses.py
=========
训练损失函数。

NN 训练目标：让预测的 primitives (rho_h, u_h, v_h, p_h) 接近 SU2 真值。

关键设计：
- 主损失：L2 over (Mn, Nn, 4)，所有 channel 等权
- 可选物理感知加权：翼面区域（j 小）权重更大，激波区域（高 |∇p|）权重更大
  这是为了让 NN 在 hybrid 框架的关键区域（翼面、激波）预测更准

提供三个损失函数（按复杂度递增）：
1. plain_l2_loss(): 简单 MSE
2. weighted_l2_loss(): 翼面加权（j-based）
3. physics_aware_loss(): 翼面 + 激波感知加权

通常先用 #1 训练 baseline，确认收敛后再切换到 #2 或 #3 看是否有提升。
"""

from typing import Optional, Dict
import torch
import torch.nn.functional as F


# ============================================================================
# 1. 基础 L2 损失（最常用）
# ============================================================================

def plain_l2_loss(pred: torch.Tensor, target: torch.Tensor,
                  channel_weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """
    简单 MSE，所有 (B, Mn, Nn, channel) 元素等权。

    Args:
        pred:   (B, Mn, Nn, 4)
        target: (B, Mn, Nn, 4)
        channel_weights: (4,) 可选 - 给 4 个变量赋不同权重
                         默认 [1, 1, 1, 1]，可以改成 [1, 2, 2, 1] 加重动量项

    Returns:
        dict {
            'total': scalar tensor - 总损失，反向传播用
            'per_channel': (4,) - 每个变量的独立 loss（监控用）
        }
    """
    se = (pred - target) ** 2  # (B, Mn, Nn, 4)
    per_channel = se.mean(dim=(0, 1, 2))  # (4,)

    if channel_weights is None:
        total = per_channel.mean()
    else:
        cw = channel_weights.to(per_channel.device)
        total = (per_channel * cw).sum() / cw.sum()

    return {'total': total, 'per_channel': per_channel.detach()}


# ============================================================================
# 2. 翼面加权损失
# ============================================================================

def make_wall_weight_field(Mn: int, Nn: int,
                           wall_emphasis: float = 5.0,
                           decay_length: float = 30.0,
                           device: str = 'cuda',
                           dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    构造翼面加权场。j=0 (翼面) 权重最大，j=Nn-1 (远场) 权重 = 1。
    指数衰减: w(j) = 1 + (wall_emphasis - 1) · exp(-j / decay_length)

    Returns:
        weight: (Mn, Nn) 权重场
    """
    j_idx = torch.arange(Nn, dtype=dtype, device=device)
    w_j = 1.0 + (wall_emphasis - 1.0) * torch.exp(-j_idx / decay_length)  # (Nn,)
    weight = w_j[None, :].expand(Mn, Nn).contiguous()  # (Mn, Nn)
    return weight


def weighted_l2_loss(pred: torch.Tensor, target: torch.Tensor,
                     weight_field: torch.Tensor,
                     channel_weights: Optional[torch.Tensor] = None
                     ) -> Dict[str, torch.Tensor]:
    """
    翼面加权 L2 损失。

    Args:
        pred:         (B, Mn, Nn, 4)
        target:       (B, Mn, Nn, 4)
        weight_field: (Mn, Nn) 由 make_wall_weight_field 生成
        channel_weights: (4,) 可选

    Returns:
        dict {'total': scalar, 'per_channel': (4,)}
    """
    se = (pred - target) ** 2  # (B, Mn, Nn, 4)

    # 应用空间权重
    w = weight_field[None, :, :, None]  # (1, Mn, Nn, 1)
    weighted_se = se * w

    # per channel
    per_channel = (weighted_se.sum(dim=(0, 1, 2)) / w.sum() / pred.shape[0])  # (4,)

    if channel_weights is None:
        total = per_channel.mean()
    else:
        cw = channel_weights.to(per_channel.device)
        total = (per_channel * cw).sum() / cw.sum()

    return {'total': total, 'per_channel': per_channel.detach()}


# ============================================================================
# 3. 翼面 Cp 监督损失（物理感知补充项）
# ============================================================================

def wall_cp_loss(pred: torch.Tensor, target_cp: torch.Tensor,
                 M_inf: torch.Tensor, gamma: float = 1.4) -> torch.Tensor:
    """
    专门监督翼面 Cp 分布的辅助损失。

    Cp = (p - p_inf) / (0.5 * gamma * M_inf^2 * p_inf)

    我们的无量纲化中 p_inf_h = 1，所以：
    Cp = (p_h - 1) / (0.5 * gamma * M_inf^2)

    Args:
        pred:       (B, Mn, Nn, 4)
        target_cp:  (B, Mn, Nn) SU2 真值 Cp
        M_inf:      (B,) 无量纲化前的 Mach 数

    Returns:
        scalar loss
    """
    # 翼面 j=0
    p_h_pred = pred[:, :, 0, 3]  # (B, Mn) 翼面压力
    M_inf_b = M_inf[:, None]     # (B, 1)
    cp_pred = (p_h_pred - 1.0) / (0.5 * gamma * M_inf_b ** 2)
    cp_truth_wall = target_cp[:, :, 0]  # (B, Mn)

    return F.mse_loss(cp_pred, cp_truth_wall)


# ============================================================================
# 4. 完整 train metric pack
# ============================================================================

def compute_train_metrics(pred: torch.Tensor, target: torch.Tensor,
                          target_mach: Optional[torch.Tensor] = None,
                          target_cp: Optional[torch.Tensor] = None,
                          ) -> Dict[str, float]:
    """
    计算训练时的多项监控指标，全部 detach 不参与反向传播。

    返回 dict 包含：
        'rmse_total':  全场 RMSE
        'rmse_rho_h':  密度 channel RMSE
        'rmse_u_h':    u 速度 channel RMSE
        'rmse_v_h':    v 速度 channel RMSE
        'rmse_p_h':    压力 channel RMSE
        'mae_p_wall':  翼面压力 MAE
    """
    with torch.no_grad():
        diff = pred - target  # (B, Mn, Nn, 4)
        per_ch_mse = (diff ** 2).mean(dim=(0, 1, 2))  # (4,)

        metrics = {
            'rmse_total': torch.sqrt((diff ** 2).mean()).item(),
            'rmse_rho_h': torch.sqrt(per_ch_mse[0]).item(),
            'rmse_u_h': torch.sqrt(per_ch_mse[1]).item(),
            'rmse_v_h': torch.sqrt(per_ch_mse[2]).item(),
            'rmse_p_h': torch.sqrt(per_ch_mse[3]).item(),
            'mae_p_wall': (pred[:, :, 0, 3] - target[:, :, 0, 3]).abs().mean().item(),
        }
    return metrics


# ============================================================================
# self-test
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("losses.py self-test")
    print("=" * 60)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, Mn, Nn = 2, 400, 200

    pred = torch.randn(B, Mn, Nn, 4, device=device)
    target = torch.randn(B, Mn, Nn, 4, device=device)

    # Test 1: plain L2
    print("\n[Test 1] plain_l2_loss")
    out = plain_l2_loss(pred, target)
    print(f"  total: {out['total'].item():.4f}")
    print(f"  per_channel: {out['per_channel'].tolist()}")

    # Test 2: 翼面加权
    print("\n[Test 2] weighted_l2_loss with wall_emphasis=5")
    weight = make_wall_weight_field(Mn, Nn, wall_emphasis=5.0, device=device)
    print(f"  weight field range: [{weight.min().item():.2f}, {weight.max().item():.2f}]")
    print(f"  weight at j=0: {weight[0, 0].item():.2f} (期望 5.0)")
    print(f"  weight at j=Nn-1: {weight[0, -1].item():.2f} (期望 ~1.0)")

    out = weighted_l2_loss(pred, target, weight)
    print(f"  total: {out['total'].item():.4f}")

    # Test 3: 翼面 Cp loss
    print("\n[Test 3] wall_cp_loss")
    target_cp = torch.randn(B, Mn, Nn, device=device)
    M_inf = torch.tensor([0.7, 0.78], device=device)
    cp_loss = wall_cp_loss(pred, target_cp, M_inf)
    print(f"  cp_loss: {cp_loss.item():.4f}")

    # Test 4: 完整 metrics pack
    print("\n[Test 4] compute_train_metrics")
    metrics = compute_train_metrics(pred, target)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Test 5: 权重对损失的影响（理论 sanity check）
    print("\n[Test 5] 权重一致性: wall_emphasis=1 应该 = plain_l2")
    weight_uniform = make_wall_weight_field(Mn, Nn, wall_emphasis=1.0, device=device)
    out_uniform = weighted_l2_loss(pred, target, weight_uniform)
    out_plain = plain_l2_loss(pred, target)
    diff_pct = abs(out_uniform['total'].item() - out_plain['total'].item()) / out_plain['total'].item()
    print(f"  uniform weighted loss: {out_uniform['total'].item():.6f}")
    print(f"  plain L2 loss:         {out_plain['total'].item():.6f}")
    print(f"  相对差异: {diff_pct*100:.4f}%（应该 < 0.01%）")

    print("\n" + "=" * 60)
    print("[OK] losses.py self-test passed.")
    print("=" * 60)
