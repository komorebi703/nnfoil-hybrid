"""
visualize.py
============
流场可视化工具，用于 W1 数据质量检查 + 后续 NN 训练阶段调试预测对比。

提供四类绘图：
1. plot_field()         - 单 case 单字段云图（Mach / Cp / 全场压力等）
2. plot_wall_cp()       - 翼面 Cp 分布（NN 预测 vs SU2 真值的核心对比图）
3. plot_full_overview() - 4 子图汇总：Mach 云图 + Cp 云图 + 翼面 Cp + Mach 等高线
4. plot_prediction_vs_truth() - NN 预测 vs SU2 真值的差异分析（5 子图）

设计原则：
- 全部接收 numpy 或 torch tensor（自动 to('cpu').numpy()）
- 全部接收原 (Mn, Nn) 形状（不假设 reshape 顺序）
- 默认单图保存，但支持传入 ax 用于子图嵌入

使用：
    from visualize import plot_full_overview

    # 在数据集上
    sample = train_ds[0]
    plot_full_overview(sample, save_path='train_001_overview.png')

    # 批量做 sanity check
    from visualize import batch_visualize_dataset
    batch_visualize_dataset(processed_root, output_dir='qc_plots/')
"""

import json
from pathlib import Path
from typing import Union, Optional, Dict, List
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# 默认配色
mpl.rcParams['figure.dpi'] = 100
mpl.rcParams['savefig.dpi'] = 120
mpl.rcParams['font.size'] = 9


def _to_np(x):
    """tensor → numpy"""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_sample(sample_or_pt: Union[Dict, str, Path]) -> Dict:
    """
    把多种输入格式统一为 dict。支持：
    - DataLoader sample dict
    - .pt 文件路径（直接 torch.load）
    """
    if isinstance(sample_or_pt, (str, Path)):
        import torch
        return torch.load(sample_or_pt, weights_only=False)
    return sample_or_pt


# ============================================================================
# 1. 单字段云图
# ============================================================================

def plot_field(coords: np.ndarray,
               field: np.ndarray,
               title: str = '',
               cmap: str = 'RdYlBu_r',
               vmin: Optional[float] = None,
               vmax: Optional[float] = None,
               xlim: tuple = (-1.5, 1.5),
               ylim: tuple = (-1.0, 1.0),
               ax: Optional[plt.Axes] = None,
               airfoil: bool = True,
               contour_levels: Optional[List[float]] = None,
               cbar_label: str = '') -> plt.Axes:
    """
    绘制单个标量场云图（如 Mach、Cp、Pressure）。

    Args:
        coords: (Mn, Nn, 2) 节点坐标
        field:  (Mn, Nn) 标量场
        ...
    """
    coords = _to_np(coords)
    field = _to_np(field)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    x = coords[..., 0]
    y = coords[..., 1]

    cf = ax.pcolormesh(x, y, field, cmap=cmap,
                       vmin=vmin, vmax=vmax, shading='auto')

    if contour_levels is not None:
        ax.contour(x, y, field, levels=contour_levels,
                   colors='black', linewidths=0.8, alpha=0.7)

    if airfoil:
        # 翼面在 j=0
        ax.plot(x[:, 0], y[:, 0], 'k-', lw=1.0)

    ax.set_aspect('equal')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    plt.colorbar(cf, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
    return ax


# ============================================================================
# 2. 翼面 Cp 分布
# ============================================================================

def plot_wall_cp(coords: np.ndarray,
                 cp: np.ndarray,
                 ax: Optional[plt.Axes] = None,
                 title: str = '',
                 label: str = 'Cp',
                 color: str = 'k',
                 linestyle: str = '-',
                 linewidth: float = 1.5) -> plt.Axes:
    """
    绘制翼面 Cp 分布（标准的 Cp vs x/c 图，Y 轴反向）。

    .x 网格 i 排列：尾缘 (i=0) → 上翼面 → 前缘 (i≈Mn/2) → 下翼面 → 尾缘 (i=Mn-1)
    """
    coords = _to_np(coords)
    cp = _to_np(cp)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # 翼面 = j=0
    x_wall = coords[:, 0, 0]    # (Mn,)
    cp_wall = cp[:, 0]          # (Mn,)

    Mn = len(x_wall)
    half = Mn // 2

    # 上翼面 (i=0 ~ Mn/2)：从尾缘走到前缘，倒序画更直观
    upper_x = x_wall[:half]
    upper_cp = cp_wall[:half]
    # 下翼面 (i=Mn/2 ~ Mn-1)
    lower_x = x_wall[half:]
    lower_cp = cp_wall[half:]

    ax.plot(upper_x, upper_cp, linestyle, color=color, lw=linewidth,
            label=f'{label} (upper)')
    ax.plot(lower_x, lower_cp, linestyle, color=color, lw=linewidth,
            label=f'{label} (lower)', alpha=0.6)

    ax.invert_yaxis()
    ax.set_xlabel('x/c')
    ax.set_ylabel('Cp')
    ax.set_title(title)
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.3)
    return ax


# ============================================================================
# 3. 综合概览图
# ============================================================================

def plot_full_overview(sample: Union[Dict, str, Path],
                       save_path: Optional[Union[str, Path]] = None,
                       coords: Optional[np.ndarray] = None,
                       show: bool = False,
                       title_suffix: str = '') -> plt.Figure:
    """
    单 case 4 子图综合视图：
        (a) Mach 云图 + 等高线 M=1.0
        (b) Cp 云图
        (c) 翼面 Cp 分布
        (d) 全场 Mach 等高线（细节图）

    Args:
        sample: dict from Dataset 或 .pt 文件路径
        coords: (Mn, Nn, 2) 网格坐标。如果 sample 已含 'coords' 可省略
                （加载 .pt 时通常需要单独传 grid_info 里的）

    Returns:
        matplotlib Figure
    """
    s = _extract_sample(sample)

    M_inf = s.get('M_inf', s.get('params_raw', [None, None])[0])
    alpha = s.get('alpha_deg', s.get('params_raw', [None, None])[1])
    case_id = s.get('case_id', '?')

    if hasattr(M_inf, 'item'): M_inf = M_inf.item()
    if hasattr(alpha, 'item'): alpha = alpha.item()

    # 取 coords
    if coords is None:
        coords = s.get('coords')
    if coords is None:
        raise ValueError("没有提供 coords。从 .pt 加载时需要单独传 grid_info['x_coords']")

    coords = _to_np(coords)
    mach = _to_np(s['mach'])
    cp = _to_np(s['cp'])

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    title = f"{case_id}: M_inf={M_inf:.3f}, α={alpha:.2f}°"
    if title_suffix:
        title += " " + title_suffix
    fig.suptitle(title, fontsize=13, y=0.995)

    # (a) Mach 云图（带 M=1 等高线）
    plot_field(coords, mach, title='(a) Mach number',
               cmap='RdYlBu_r', vmin=0, vmax=max(1.5, mach.max()),
               contour_levels=[1.0], cbar_label='M', ax=axes[0, 0])

    # (b) Cp 云图
    cp_max_abs = max(abs(cp.min()), abs(cp.max()))
    plot_field(coords, cp, title='(b) Pressure coefficient',
               cmap='RdBu_r', vmin=-cp_max_abs, vmax=cp_max_abs,
               cbar_label='Cp', ax=axes[0, 1])

    # (c) 翼面 Cp
    plot_wall_cp(coords, cp, ax=axes[1, 0],
                 title='(c) Wall Cp distribution',
                 label='SU2', color='k')

    # (d) Mach 等高线（细节图，0.5 - max 之间多条）
    ax = axes[1, 1]
    x = coords[..., 0]
    y = coords[..., 1]
    cs = ax.contourf(x, y, mach, levels=20, cmap='RdYlBu_r')
    ax.contour(x, y, mach, levels=[1.0], colors='black', linewidths=1.5)
    ax.contour(x, y, mach, levels=np.linspace(0.5, mach.max(), 10),
               colors='black', linewidths=0.3, alpha=0.5)
    ax.plot(x[:, 0], y[:, 0], 'k-', lw=1.0)
    ax.set_aspect('equal')
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'(d) Mach contours (max={mach.max():.3f})')
    plt.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"  [saved] {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ============================================================================
# 4. NN 预测 vs SU2 真值对比图（Week 2 训练时用，先实现好备用）
# ============================================================================

def plot_prediction_vs_truth(coords: np.ndarray,
                             pred: dict, truth: dict,
                             save_path: Optional[Union[str, Path]] = None,
                             title: str = '',
                             show: bool = False) -> plt.Figure:
    """
    NN 预测 vs SU2 真值的 5 子图对比（Week 2 训练评估核心工具）。

    Args:
        coords: (Mn, Nn, 2)
        pred:   dict {'mach': (Mn,Nn), 'cp': (Mn,Nn)} - NN 预测
        truth:  dict {'mach': (Mn,Nn), 'cp': (Mn,Nn)} - SU2 真值

    布局:
        [pred Mach] [truth Mach] [|diff| Mach]
        [pred Cp]   [truth Cp]   [diff Cp + wall Cp 对比]
    """
    coords = _to_np(coords)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    if title:
        fig.suptitle(title, fontsize=13)

    # 第一行 Mach
    mach_p = _to_np(pred['mach'])
    mach_t = _to_np(truth['mach'])
    mach_diff = mach_p - mach_t
    vmax_m = max(mach_p.max(), mach_t.max())

    plot_field(coords, mach_p, 'Predicted Mach',
               cmap='RdYlBu_r', vmin=0, vmax=vmax_m,
               contour_levels=[1.0], cbar_label='M', ax=axes[0, 0])
    plot_field(coords, mach_t, 'SU2 Mach',
               cmap='RdYlBu_r', vmin=0, vmax=vmax_m,
               contour_levels=[1.0], cbar_label='M', ax=axes[0, 1])
    diff_max = max(abs(mach_diff.min()), abs(mach_diff.max()))
    plot_field(coords, mach_diff, f'Mach error (max abs={diff_max:.4f})',
               cmap='RdBu_r', vmin=-diff_max, vmax=diff_max,
               cbar_label='ΔM', ax=axes[0, 2])

    # 第二行 Cp
    cp_p = _to_np(pred['cp'])
    cp_t = _to_np(truth['cp'])
    cp_diff = cp_p - cp_t
    vmax_cp = max(abs(cp_t.min()), abs(cp_t.max()))

    plot_field(coords, cp_p, 'Predicted Cp',
               cmap='RdBu_r', vmin=-vmax_cp, vmax=vmax_cp,
               cbar_label='Cp', ax=axes[1, 0])
    plot_field(coords, cp_t, 'SU2 Cp',
               cmap='RdBu_r', vmin=-vmax_cp, vmax=vmax_cp,
               cbar_label='Cp', ax=axes[1, 1])

    # 翼面 Cp 对比（叠加 pred + truth）
    ax = axes[1, 2]
    plot_wall_cp(coords, cp_t, ax=ax, label='SU2', color='k', linewidth=1.5)
    plot_wall_cp(coords, cp_p, ax=ax, label='Pred', color='r',
                 linestyle='--', linewidth=1.2)
    ax.set_title(f'Wall Cp comparison')
    ax.legend(loc='best')

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"  [saved] {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ============================================================================
# 5. 批量数据质量检查
# ============================================================================

def batch_visualize_dataset(processed_root: Union[str, Path],
                            output_dir: Union[str, Path],
                            cases: Optional[List[str]] = None,
                            splits: List[str] = ['val_wassing'],
                            sample_per_split: Optional[int] = None):
    """
    批量给数据集生成 overview 图（用于数据质量人工检查）。

    Args:
        processed_root: data/processed
        output_dir:     输出目录
        cases:          指定 case_id 列表（优先）
        splits:         如果 cases=None，遍历这些 split
        sample_per_split: 每个 split 抽样数（None=全部）
    """
    import torch
    processed_root = Path(processed_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载共享网格
    grid_info = torch.load(processed_root / 'grid_info.pt', weights_only=False)
    coords = _to_np(grid_info['x_coords'])

    # 加载 meta 找 case
    with open(processed_root / 'meta.json') as f:
        meta = json.load(f)
    all_cases = meta['cases']

    # 选择要画的 case
    if cases is not None:
        targets = [c for c in all_cases if c['case_id'] in cases]
    else:
        targets = []
        for sp in splits:
            split_cases = [c for c in all_cases if c['split'] == sp]
            if sample_per_split is not None and len(split_cases) > sample_per_split:
                # 均匀采样
                idx = np.linspace(0, len(split_cases) - 1, sample_per_split, dtype=int)
                split_cases = [split_cases[i] for i in idx]
            targets.extend(split_cases)

    print(f"[batch_visualize] 准备生成 {len(targets)} 个 overview 图")
    print(f"  输出: {output_dir}")

    for i, c in enumerate(targets):
        pt_path = processed_root / c['pt_path']
        d = torch.load(pt_path, weights_only=False)
        save_path = output_dir / f"{c['split']}_{c['case_id']}.png"
        plot_full_overview(d, save_path=save_path, coords=coords, show=False)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(targets)} 完成")

    print(f"[OK] 批量可视化完成。输出目录: {output_dir}")


# ============================================================================
# self-test
# ============================================================================

if __name__ == '__main__':
    import sys
    import torch

    processed_root = Path(sys.argv[1] if len(sys.argv) > 1
                          else './data/processed')
    output_dir = Path('./qc_plots')

    print("=" * 60)
    print("visualize.py self-test")
    print("=" * 60)

    # 加载共享网格
    grid_info = torch.load(processed_root / 'grid_info.pt', weights_only=False)
    coords = _to_np(grid_info['x_coords'])

    # Test 1: 画 4 个 wassing case
    print("\n[Test 1] 画 4 个 Wassing test case")
    batch_visualize_dataset(
        processed_root=processed_root,
        output_dir=output_dir / 'wassing',
        splits=['val_wassing'],
    )

    # Test 2: 抽样 train + val_lhs + ood
    print("\n[Test 2] 抽样 train (5) + val_lhs (5) + test_ood (10)")
    batch_visualize_dataset(
        processed_root=processed_root,
        output_dir=output_dir / 'samples',
        splits=['train', 'val_lhs', 'test_ood'],
        sample_per_split=5,
    )

    print("\n" + "=" * 60)
    print("[OK] visualize.py self-test passed.")
    print(f"     输出图片在: {output_dir.resolve()}")
    print("=" * 60)
