"""
hybrid_pareto_batch.py
======================
Week 2 Day 2: 批量 Pareto 扫描。

目标：在多个 case (wassing 4 + OOD 10) 上跑相同的 K 扫描，
     输出汇总表 + 关键 case 的 Pareto 图。

核心论文图：
    Figure: NN init vs freestream init speedup on 4 wassing + 10 OOD cases
            横轴：K（refinement steps）
            纵轴：RMSE_total vs SU2
            每个 case 一对曲线（红 NN init / 蓝 freestream）
            
关键指标：
    Speedup_at_RMSE = K_freestream(target_RMSE) / K_NN(target_RMSE)
    例如：达到 RMSE=1e-2 时 freestream 需要 5000 步而 NN 只需 100 步 → 50x speedup

使用：
    python hybrid_pareto_batch.py \\
        --nn_ckpt ./run01/best_model.pt \\
        --case_ids wassing_a wassing_b wassing_c wassing_d \\
        --K_steps 0 50 100 200 500 1000 2000 5000 \\
        --output ./hybrid_day2_wassing
    
    # 或 OOD：
    python hybrid_pareto_batch.py \\
        --case_ids ood_highM_1 ood_highM_2 ood_highA_1 ood_lowM_1 \\
        --output ./hybrid_day2_ood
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

sys.path.insert(0, str(Path(__file__).parent))

# 复用 hybrid_runner 的核心函数
from hybrid_runner import (
    load_solver_geom,
    nn_to_solver_W,
    compute_metrics_vs_truth,
)
from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from solver_runner import run_solver, make_freestream_init


def run_single_case_pareto(case_id: str, ds_dict: dict, model, geom,
                           K_steps: list, use_muscl: bool, CFL: float,
                           device: str = 'cuda') -> dict:
    """
    在单个 case 上做 Pareto 扫描（NN init vs freestream init）。
    
    Returns:
        dict {
            'case_id', 'M_inf', 'alpha_deg', 'split',
            'nn_only_rmse',
            'nn_init': [{K, rmse, cp_wall_rmse, time}, ...],
            'freestream_init': [{K, rmse, cp_wall_rmse, time}, ...],
        }
    """
    # 找到 case 在哪个 split
    sample = None
    target_split = None
    for split_name, ds in ds_dict.items():
        if case_id in ds.case_ids:
            target_idx = ds.case_ids.index(case_id)
            sample = ds[target_idx]
            target_split = split_name
            break
    if sample is None:
        return {'case_id': case_id, 'error': 'not found'}

    M_inf = sample['params_raw'][0].item()
    alpha_deg = sample['params_raw'][1].item()
    truth_nn = sample['primitives']
    truth_mach = sample['mach']
    truth_cp = sample['cp']

    print(f"\n{'='*60}")
    print(f"Case: {case_id} | split={target_split} | M={M_inf:.4f} α={alpha_deg:.2f}°")
    print(f"{'='*60}")

    result = {
        'case_id': case_id,
        'split': target_split,
        'M_inf': M_inf,
        'alpha_deg': alpha_deg,
        'nn_init': [],
        'freestream_init': [],
    }

    # ---- NN 推断 ----
    t0 = time.time()
    with torch.no_grad():
        pred_nn = model(sample['params'].unsqueeze(0),
                        sample['coords'],
                        params_raw=sample['params_raw'].unsqueeze(0))[0]
    nn_inf_time = time.time() - t0
    
    # NN-only metrics
    nn_only_rmse = torch.sqrt(((pred_nn - truth_nn) ** 2).mean()).item()
    result['nn_only_rmse'] = nn_only_rmse
    print(f"  NN-only RMSE: {nn_only_rmse:.4e} (NN inference time: {nn_inf_time*1000:.0f} ms)")

    # 转求解器初值
    W_init_nn = nn_to_solver_W(pred_nn, M_inf=M_inf)

    # ---- K=0 NN baseline ----
    metrics_K0 = compute_metrics_vs_truth(W_init_nn, truth_nn, truth_mach,
                                          truth_cp, M_inf)
    result['nn_init'].append({
        'K': 0,
        'rmse_total': metrics_K0['rmse_total'],
        'cp_wall_rmse': metrics_K0['cp_wall_rmse'],
        'mach_rmse': metrics_K0['mach_rmse'],
        'wall_time_s': nn_inf_time,
    })

    # ---- NN init 增量精修 ----
    K_sorted = sorted([k for k in K_steps if k > 0])
    if len(K_sorted) > 0:
        W_current = W_init_nn.clone()
        steps_done = 0
        cum_time = nn_inf_time
        for K_target in K_sorted:
            n_steps = K_target - steps_done
            if n_steps <= 0:
                continue
            t0 = time.time()
            try:
                W_current, hist = run_solver(
                    W_current, geom,
                    Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                    CFL=CFL, max_iter=n_steps, tol=1e-15,
                    use_muscl=use_muscl,
                    log_every=max(50, n_steps),
                    verbose=False, check_physical=True,
                )
                elapsed = time.time() - t0
                cum_time += elapsed
                steps_done = K_target
                m = compute_metrics_vs_truth(W_current, truth_nn, truth_mach,
                                              truth_cp, M_inf)
                result['nn_init'].append({
                    'K': K_target,
                    'rmse_total': m['rmse_total'],
                    'cp_wall_rmse': m['cp_wall_rmse'],
                    'mach_rmse': m['mach_rmse'],
                    'wall_time_s': cum_time,
                    'reason': hist['reason'],
                })
                print(f"  [NN K={K_target:5d}] +{n_steps:5d} steps in {elapsed:5.1f}s | "
                      f"RMSE={m['rmse_total']:.4e}, Cp_wall={m['cp_wall_rmse']:.4e}")
            except Exception as e:
                print(f"  [NN K={K_target}] FAILED: {e}")
                break

    # ---- Freestream init 增量精修 ----
    if len(K_sorted) > 0:
        W_fs = make_freestream_init(geom, Ma=M_inf, alpha_deg=alpha_deg)
        steps_done = 0
        cum_time = 0
        for K_target in K_sorted:
            n_steps = K_target - steps_done
            if n_steps <= 0:
                continue
            t0 = time.time()
            try:
                W_fs, hist_fs = run_solver(
                    W_fs, geom,
                    Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                    CFL=CFL, max_iter=n_steps, tol=1e-15,
                    use_muscl=use_muscl,
                    log_every=max(50, n_steps),
                    verbose=False, check_physical=True,
                )
                elapsed = time.time() - t0
                cum_time += elapsed
                steps_done = K_target
                m_fs = compute_metrics_vs_truth(W_fs, truth_nn, truth_mach,
                                                 truth_cp, M_inf)
                result['freestream_init'].append({
                    'K': K_target,
                    'rmse_total': m_fs['rmse_total'],
                    'cp_wall_rmse': m_fs['cp_wall_rmse'],
                    'mach_rmse': m_fs['mach_rmse'],
                    'wall_time_s': cum_time,
                    'reason': hist_fs['reason'],
                })
                print(f"  [FS K={K_target:5d}] +{n_steps:5d} steps in {elapsed:5.1f}s | "
                      f"RMSE={m_fs['rmse_total']:.4e}, Cp_wall={m_fs['cp_wall_rmse']:.4e}")
            except Exception as e:
                print(f"  [FS K={K_target}] FAILED: {e}")
                break

    return result


def plot_pareto_grid(results: list, K_steps: list, save_path: Path,
                     title_prefix: str = ''):
    """画多 case Pareto 网格"""
    n_cases = len(results)
    n_cols = min(4, n_cases)
    n_rows = (n_cases + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5*n_cols, 4.5*n_rows),
                              squeeze=False)
    
    for idx, r in enumerate(results):
        ax = axes[idx // n_cols, idx % n_cols]
        if 'error' in r:
            ax.text(0.5, 0.5, f"FAIL: {r['case_id']}", transform=ax.transAxes,
                    ha='center', va='center')
            continue
        
        nn_data = r.get('nn_init', [])
        fs_data = r.get('freestream_init', [])
        
        if nn_data:
            K = [d['K'] for d in nn_data]
            rmse = [d['rmse_total'] for d in nn_data]
            ax.semilogy(K, rmse, 'r-o', label='NN init', lw=2, ms=6)
        if fs_data:
            K = [d['K'] for d in fs_data]
            rmse = [d['rmse_total'] for d in fs_data]
            ax.semilogy(K, rmse, 'b-s', label='Freestream', lw=2, ms=6)
        
        # Wassing PINN 基线
        ax.axhline(y=4.2e-3, color='orange', ls=':', alpha=0.6,
                   label='Wassing PINN', lw=1)
        
        ax.set_xlabel('K (refine steps)')
        ax.set_ylabel('RMSE vs SU2')
        ax.set_title(f"{r['case_id']}: M={r['M_inf']:.3f}, α={r['alpha_deg']:.2f}°"
                     f"\n(NN-only: {r['nn_only_rmse']:.3e})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    
    # 隐藏多余 subplot
    for idx in range(n_cases, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis('off')
    
    if title_prefix:
        fig.suptitle(title_prefix, fontsize=14, y=1.005)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def compute_speedup_table(results: list, target_rmse_list: list) -> dict:
    """
    对每个 case 算 speedup = K_freestream(target) / K_NN(target).
    用线性插值找达到 target_rmse 的 K。
    """
    summary = {}
    for r in results:
        if 'error' in r:
            continue
        cid = r['case_id']
        speedups = {}
        for target in target_rmse_list:
            K_nn = _interp_K_at_rmse(r['nn_init'], target)
            K_fs = _interp_K_at_rmse(r['freestream_init'], target)
            if K_nn is None or K_fs is None:
                speedups[f'{target:.0e}'] = {'K_nn': K_nn, 'K_fs': K_fs,
                                              'speedup': None}
            else:
                speedup = K_fs / max(K_nn, 1)  # 防 K_nn=0
                speedups[f'{target:.0e}'] = {'K_nn': K_nn, 'K_fs': K_fs,
                                              'speedup': speedup}
        summary[cid] = {
            'split': r.get('split', '?'),
            'M_inf': r.get('M_inf', None),
            'alpha_deg': r.get('alpha_deg', None),
            'nn_only_rmse': r.get('nn_only_rmse', None),
            'speedups': speedups,
        }
    return summary


def _interp_K_at_rmse(data: list, target_rmse: float) -> float:
    """从 (K, rmse) 序列中线性插值找达到 target_rmse 的 K"""
    if len(data) == 0:
        return None
    Ks = [d['K'] for d in data]
    rmses = [d['rmse_total'] for d in data]
    
    # 单调？通常 freestream 单调下降，NN 可能上升
    # 找第一个 rmse <= target 的 K
    for i, r in enumerate(rmses):
        if r <= target_rmse:
            if i == 0:
                return Ks[0]
            # 在 (K[i-1], K[i]) 之间线性插值
            r_prev = rmses[i-1]
            K_prev = Ks[i-1]
            if r_prev == r:
                return Ks[i]
            frac = (r_prev - target_rmse) / (r_prev - r)
            return K_prev + frac * (Ks[i] - K_prev)
    return None  # 没达到


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str,
                        default='./run01/best_model.pt')
    parser.add_argument('--case_ids', type=str, nargs='+',
                        default=['wassing_a', 'wassing_b', 'wassing_c', 'wassing_d'])
    parser.add_argument('--K_steps', type=int, nargs='+',
                        default=[0, 50, 100, 200, 500, 1000, 2000, 5000])
    parser.add_argument('--CFL', type=float, default=0.5)
    parser.add_argument('--use_muscl', action='store_true', default=False,
                        help='默认一阶（鲁棒），加 --use_muscl 开二阶')
    parser.add_argument('--output', type=str, default='./hybrid_day2')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"Week 2 Day 2: Batch Pareto Scan")
    print(f"  Cases: {args.case_ids}")
    print(f"  K steps: {args.K_steps}")
    print(f"  use_muscl: {args.use_muscl}, CFL: {args.CFL}")
    print(f"  Output: {out_dir}")
    print("=" * 70)

    # ---- 1. 加载所有数据集 ----
    ds_dict = {}
    for split_name in ['train', 'val_wassing', 'val_lhs', 'test_ood']:
        try:
            ds_dict[split_name] = ParametricFlowDataset(
                args.processed_root, split=split_name, device=args.device,
            )
        except Exception as e:
            print(f"  跳过 {split_name}: {e}")

    # ---- 2. 加载求解器网格 + NN 模型 ----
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

    # ---- 3. 跑每个 case ----
    results = []
    t_global = time.time()
    for cid in args.case_ids:
        result = run_single_case_pareto(
            cid, ds_dict, model, geom,
            args.K_steps, args.use_muscl, args.CFL, args.device,
        )
        results.append(result)
    
    total_time = time.time() - t_global

    # ---- 4. 保存 + 画图 ----
    print(f"\n{'='*70}")
    print(f"Batch 完成 ({total_time/60:.1f} min)，保存结果")
    
    with open(out_dir / 'pareto_batch.json', 'w') as f:
        json.dump({
            'config': vars(args),
            'results': results,
        }, f, indent=2, default=str)
    print(f"  saved {out_dir/'pareto_batch.json'}")

    plot_pareto_grid(results, args.K_steps,
                     out_dir / 'pareto_grid.png',
                     title_prefix=f"Hybrid Pareto: NN init + FV refine "
                                  f"({'MUSCL 2nd' if args.use_muscl else '1st-order'})")
    print(f"  saved {out_dir/'pareto_grid.png'}")

    # ---- 5. Speedup 表 ----
    target_rmses = [5e-3, 1e-2, 2e-2]
    speedup = compute_speedup_table(results, target_rmses)
    
    with open(out_dir / 'speedup_table.json', 'w') as f:
        json.dump(speedup, f, indent=2, default=str)
    
    # 打印漂亮的 speedup 表
    print(f"\n{'='*70}")
    print(f"Speedup table (K_freestream / K_NN at target RMSE)")
    print(f"{'='*70}")
    headers = ['case_id', 'split', 'NN-only'] + [f'K@{t:.0e}' for t in target_rmses for _ in [0,1]]
    print(f"{'case_id':<14} {'split':<12} {'NN-only':>10}", end='')
    for t in target_rmses:
        print(f"  {f'NN K@{t:.0e}':>9} {f'FS K@{t:.0e}':>9} {'speedup':>9}", end='')
    print()
    print('-' * (14+12+10 + len(target_rmses)*30))
    
    for cid, info in speedup.items():
        print(f"{cid:<14} {info['split']:<12} {info['nn_only_rmse']:>10.3e}", end='')
        for t in target_rmses:
            sp = info['speedups'][f'{t:.0e}']
            K_nn = sp['K_nn']
            K_fs = sp['K_fs']
            ratio = sp['speedup']
            K_nn_str = f"{int(K_nn)}" if K_nn is not None else "—"
            K_fs_str = f"{int(K_fs)}" if K_fs is not None else "—"
            ratio_str = f"{ratio:.1f}x" if ratio is not None else "—"
            print(f"  {K_nn_str:>9} {K_fs_str:>9} {ratio_str:>9}", end='')
        print()
    
    print(f"\n  saved {out_dir/'speedup_table.json'}")
    print(f"\n全部结果在 {out_dir}")


if __name__ == '__main__':
    main()
