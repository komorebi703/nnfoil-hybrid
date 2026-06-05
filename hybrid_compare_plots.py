"""
hybrid_compare_plots.py
=======================
Week 2 Day 4: 论文 Figure 8 候选 — 关键 case 的三联预测对比图。

每个 case 一张大图，三行：
- 第 1 行: NN-only 预测 (Mach + Cp + 翼面 Cp)
- 第 2 行: Hybrid (NN init + K 步二阶 MUSCL) 预测
- 第 3 行: SU2 真值
对每行加一个 误差列（与 SU2 的差）

使用：
    python hybrid_compare_plots.py \\
        --cases wassing_a wassing_d ood_highM_2 ood_highM_3 \\
        --K 1000 \\
        --use_muscl \\
        --output ./hybrid_day4_compare
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from hybrid_runner import (
    load_solver_geom, nn_to_solver_W, compute_metrics_vs_truth,
)
from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from solver_runner import run_solver


def primitives_to_mach_cp(prim, M_inf, gamma=1.4):
    rho_h = prim[..., 0].clamp(min=1e-6)
    u_h = prim[..., 1]
    v_h = prim[..., 2]
    p_h = prim[..., 3].clamp(min=1e-6)
    mach = torch.sqrt(u_h**2 + v_h**2) / torch.sqrt(gamma * p_h / rho_h)
    cp = (p_h - 1.0) / (0.5 * gamma * M_inf**2)
    return mach, cp


def make_three_panel_figure(coords_np, case_id, M_inf, alpha_deg,
                              nn_pred, hybrid_pred, K, truth,
                              nn_rmse, hybrid_rmse, save_path):
    """
    三联预测对比图。
    
    Args:
        coords_np: (Mn, Nn, 2) 节点坐标
        nn_pred:    dict {'mach': (Mn, Nn) tensor, 'cp': (Mn, Nn)}
        hybrid_pred: dict {'mach', 'cp'}
        truth:      dict {'mach', 'cp'}
    """
    x = coords_np[..., 0]
    y = coords_np[..., 1]
    
    # 提取数据
    nn_mach = nn_pred['mach'].cpu().numpy()
    nn_cp = nn_pred['cp'].cpu().numpy()
    hyb_mach = hybrid_pred['mach'].cpu().numpy()
    hyb_cp = hybrid_pred['cp'].cpu().numpy()
    su2_mach = truth['mach'].cpu().numpy()
    su2_cp = truth['cp'].cpu().numpy()
    
    # 误差
    nn_mach_err = nn_mach - su2_mach
    hyb_mach_err = hyb_mach - su2_mach
    
    # 共同 colorbar 范围
    mach_min = min(nn_mach.min(), hyb_mach.min(), su2_mach.min())
    mach_max = max(nn_mach.max(), hyb_mach.max(), su2_mach.max())
    err_lim = max(abs(nn_mach_err).max(), abs(hyb_mach_err).max())
    cp_min = min(nn_cp.min(), hyb_cp.min(), su2_cp.min())
    cp_max = max(nn_cp.max(), hyb_cp.max(), su2_cp.max())
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 13))
    
    rows = [
        ('NN-only', nn_mach, nn_cp, nn_mach_err, nn_rmse),
        (f'Hybrid (K={K})', hyb_mach, hyb_cp, hyb_mach_err, hybrid_rmse),
        ('SU2 (truth)', su2_mach, su2_cp, np.zeros_like(su2_mach), 0.0),
    ]
    
    for r_idx, (label, mach, cp, mach_err, rmse) in enumerate(rows):
        # Col 0: Mach
        ax = axes[r_idx, 0]
        cf = ax.pcolormesh(x, y, mach, cmap='RdBu_r', vmin=mach_min, vmax=mach_max,
                           shading='auto')
        ax.contour(x, y, mach, levels=[1.0], colors='black', linewidths=0.5)
        ax.set_title(f'{label} - Mach')
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect('equal')
        plt.colorbar(cf, ax=ax)
        
        # Col 1: Mach error (只在 NN 和 Hybrid 行显示有意义)
        ax = axes[r_idx, 1]
        if r_idx < 2:
            cf = ax.pcolormesh(x, y, mach_err, cmap='RdBu_r',
                               vmin=-err_lim, vmax=err_lim, shading='auto')
            ax.set_title(f'{label} ΔMach (max abs={abs(mach_err).max():.3f})\n'
                         f'RMSE={rmse:.3e}')
            plt.colorbar(cf, ax=ax)
        else:
            ax.text(0.5, 0.5, 'SU2 truth\n(reference)', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14)
            ax.set_title('')
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect('equal')
        
        # Col 2: Cp 场
        ax = axes[r_idx, 2]
        cf = ax.pcolormesh(x, y, cp, cmap='RdBu_r', vmin=cp_min, vmax=cp_max,
                           shading='auto')
        ax.set_title(f'{label} - Cp')
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.0, 1.0)
        ax.set_aspect('equal')
        plt.colorbar(cf, ax=ax)
        
        # Col 3: 翼面 Cp（j=0）—— 只在 NN/Hybrid 行画对比
        ax = axes[r_idx, 3]
        Mn = cp.shape[0]
        # 上下表面分割（O 网格）
        x_wall = x[:, 0]
        cp_wall_pred = cp[:, 0]
        cp_wall_su2 = su2_cp[:, 0]
        
        # 区分上下表面：取 |y| 计算或按 i 索引分两半
        # O 网格：i=0..Mn/2-1 是下表面（沿翼下沿）, Mn/2..Mn-1 是上表面
        # 用 x 坐标排序 + 上下分类（粗略）
        upper_mask = y[:, 0] >= 0  # NACA0012 节点 y 坐标
        # 注意 NACA0012 在 y=0 完全对称且节点 i=0 对应后缘
        # 简单方案：直接画原序列
        ax.plot(x_wall, cp_wall_su2, 'k-', label='SU2', lw=1.5)
        ax.plot(x_wall, cp_wall_pred, 'r--', label=label, lw=1.2, alpha=0.8)
        ax.set_xlabel('x/c')
        ax.set_ylabel('Cp')
        ax.set_title(f'{label} - Wall Cp')
        ax.legend(fontsize=9)
        ax.invert_yaxis()  # Cp 习惯倒置
        ax.grid(alpha=0.3)
    
    fig.suptitle(f"{case_id}: M={M_inf:.3f}, α={alpha_deg:.2f}°", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str, default='./run01/best_model.pt')
    parser.add_argument('--cases', type=str, nargs='+',
                        default=['wassing_a', 'wassing_d', 'ood_highM_2', 'ood_highM_3'])
    parser.add_argument('--K', type=int, default=1000,
                        help='Hybrid 精修步数')
    parser.add_argument('--CFL', type=float, default=0.3)
    parser.add_argument('--use_muscl', action='store_true', default=True)
    parser.add_argument('--output', type=str, default='./hybrid_day4_compare')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Day 4: Triple-panel comparison (NN-only / Hybrid K={args.K} / SU2)")

    # 加载数据集和模型
    ds_dict = {}
    for split_name in ['train', 'val_wassing', 'val_lhs', 'test_ood']:
        try:
            ds_dict[split_name] = ParametricFlowDataset(
                args.processed_root, split=split_name, device=args.device,
            )
        except Exception:
            pass

    geom = load_solver_geom(args.xfile, device=args.device)
    ckpt = torch.load(args.nn_ckpt, weights_only=False)
    cfg = ckpt.get('config', {
        'hidden_dim': 128, 'n_layers': 5,
        'fourier_features': 128, 'fourier_sigma': 1.0,
    })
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

    for case_id in args.cases:
        # 找 case
        sample = None
        for split_name, ds in ds_dict.items():
            if case_id in ds.case_ids:
                sample = ds[ds.case_ids.index(case_id)]
                break
        if sample is None:
            print(f"  {case_id}: not found, skip")
            continue

        M_inf = sample['params_raw'][0].item()
        alpha_deg = sample['params_raw'][1].item()
        truth_nn = sample['primitives']
        truth_mach = sample['mach']
        truth_cp = sample['cp']
        coords_nn = sample['coords']
        coords_np = coords_nn.detach().cpu().numpy()

        print(f"\nProcessing {case_id} (M={M_inf:.3f}, α={alpha_deg:.2f}°)")

        # NN 预测
        with torch.no_grad():
            pred_nn = model(sample['params'].unsqueeze(0),
                            sample['coords'],
                            params_raw=sample['params_raw'].unsqueeze(0))[0]
        nn_mach, nn_cp = primitives_to_mach_cp(pred_nn, M_inf)
        nn_rmse = torch.sqrt(((pred_nn - truth_nn) ** 2).mean()).item()

        # Hybrid 推断
        W_init = nn_to_solver_W(pred_nn, M_inf=M_inf)
        W_final, hist = run_solver(
            W_init, geom,
            Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
            CFL=args.CFL, max_iter=args.K, tol=1e-15,
            use_muscl=args.use_muscl,
            log_every=args.K, verbose=False, check_physical=True,
        )
        hybrid_metrics = compute_metrics_vs_truth(
            W_final, truth_nn, truth_mach, truth_cp, M_inf,
        )
        hyb_mach = hybrid_metrics['pred_mach']
        hyb_cp = hybrid_metrics['pred_cp']
        hyb_rmse = hybrid_metrics['rmse_total']

        print(f"  NN-only RMSE: {nn_rmse:.4e}, "
              f"Hybrid RMSE: {hyb_rmse:.4e}")

        # 画图
        make_three_panel_figure(
            coords_np, case_id, M_inf, alpha_deg,
            nn_pred={'mach': nn_mach, 'cp': nn_cp},
            hybrid_pred={'mach': hyb_mach, 'cp': hyb_cp},
            K=args.K,
            truth={'mach': truth_mach, 'cp': truth_cp},
            nn_rmse=nn_rmse, hybrid_rmse=hyb_rmse,
            save_path=out_dir / f'compare_{case_id}.png',
        )


if __name__ == '__main__':
    main()
