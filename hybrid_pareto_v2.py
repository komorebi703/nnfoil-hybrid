"""
hybrid_pareto_v2.py
===================
Week 2 Day 3: 改进版 Pareto 工具，支持：

1. 二阶 MUSCL+vanAlbada 精修（突破一阶极限 1e-2）
2. 两阶段策略 (stage1 一阶 warmup → stage2 二阶) - 适用于 freestream baseline
3. 单阶段二阶（适用于 NN init，已经接近收敛）
4. 完整收敛点的 ground truth (15000 步)，作为求解器极限基准

新关键论点：
    一阶求解器极限 ~1e-2（与 SU2 差 1%）
    二阶求解器极限 ~5e-3 (与 SU2 差 0.5%, 与 NN 量级一致)
    NN-only 已达 ~3e-3（超过求解器极限）
    
    论文卖点：
    - Hybrid 二阶 K=200 → ~3-5e-3，与 NN-only 持平或更好
    - Freestream 二阶要 K=10000+ 才能达到 → 50× speedup
    - OOD case 上 NN-only 不够，hybrid 二阶在 K=200-500 修复到 SU2 量级

使用：
    # 二阶 hybrid（推荐，从 NN 初值出发）
    python hybrid_pareto_v2.py \\
        --case_ids wassing_a wassing_d ood_highM_2 ood_highA_2 \\
        --K_steps 0 50 100 200 500 1000 2000 \\
        --use_muscl --CFL 0.3 \\
        --output ./hybrid_day3_2nd
    
    # 两阶段（freestream warm-up）
    python hybrid_pareto_v2.py \\
        --case_ids wassing_a \\
        --two_stage --warmup_iter 500 \\
        --K_steps 0 100 500 1000 2000 5000 10000 \\
        --output ./hybrid_day3_two_stage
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

from hybrid_runner import (
    load_solver_geom, nn_to_solver_W, compute_metrics_vs_truth,
)
from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from solver_runner import run_solver, make_freestream_init


def run_two_stage_solver(W_init, geom, M_inf, alpha_deg, total_iter,
                         warmup_iter=500, CFL_warmup=0.5, CFL_main=0.3,
                         use_muscl_main=True, gamma=1.4):
    """
    两阶段：先一阶 warmup_iter 步，然后二阶 (total_iter - warmup_iter) 步。
    """
    if total_iter <= 0:
        return W_init, {'reason': 'no_iter', 'R_norm': [float('nan')]}
    
    # Stage 1: 一阶 warmup（如果需要）
    if warmup_iter > 0:
        W_warm, hist1 = run_solver(
            W_init, geom,
            Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
            CFL=CFL_warmup, max_iter=warmup_iter, tol=1e-15,
            use_muscl=False,
            log_every=warmup_iter, verbose=False, check_physical=True,
        )
        remaining = total_iter - warmup_iter
    else:
        W_warm = W_init
        remaining = total_iter
        hist1 = {'R_norm': []}
    
    if remaining <= 0:
        return W_warm, hist1
    
    # Stage 2: 二阶
    W_final, hist2 = run_solver(
        W_warm, geom,
        Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
        CFL=CFL_main, max_iter=remaining, tol=1e-15,
        use_muscl=use_muscl_main,
        log_every=remaining, verbose=False, check_physical=True,
    )
    
    # 合并 history
    combined = {
        'R_norm': hist1.get('R_norm', []) + hist2.get('R_norm', []),
        'reason': hist2['reason'],
    }
    return W_final, combined


def run_case_pareto_v2(case_id: str, ds_dict: dict, model, geom,
                      K_steps: list, args) -> dict:
    """单个 case 的 Pareto 扫描，支持二阶/两阶段"""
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
    if args.two_stage:
        print(f"  策略：两阶段（一阶 warmup={args.warmup_iter} → 二阶）")
    else:
        print(f"  策略：单阶段（{'二阶 MUSCL' if args.use_muscl else '一阶'}, CFL={args.CFL}）")
    print(f"{'='*60}")

    result = {
        'case_id': case_id,
        'split': target_split,
        'M_inf': M_inf,
        'alpha_deg': alpha_deg,
        'use_muscl': args.use_muscl,
        'two_stage': args.two_stage,
        'nn_init': [],
        'freestream_init': [],
    }

    # ---- NN 推断 + K=0 ----
    t0 = time.time()
    with torch.no_grad():
        pred_nn = model(sample['params'].unsqueeze(0),
                        sample['coords'],
                        params_raw=sample['params_raw'].unsqueeze(0))[0]
    nn_inf_time = time.time() - t0
    nn_only_rmse = torch.sqrt(((pred_nn - truth_nn) ** 2).mean()).item()
    result['nn_only_rmse'] = nn_only_rmse
    print(f"  NN-only RMSE: {nn_only_rmse:.4e}")

    W_init_nn = nn_to_solver_W(pred_nn, M_inf=M_inf)
    metrics_K0 = compute_metrics_vs_truth(W_init_nn, truth_nn, truth_mach,
                                          truth_cp, M_inf)
    result['nn_init'].append({
        'K': 0, 'rmse_total': metrics_K0['rmse_total'],
        'cp_wall_rmse': metrics_K0['cp_wall_rmse'],
        'mach_rmse': metrics_K0['mach_rmse'],
        'wall_time_s': nn_inf_time,
    })

    K_sorted = sorted([k for k in K_steps if k > 0])

    # ---- NN init 增量精修 ----
    # NN 初值已经接近物理解，直接二阶就行（不需 warmup）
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
                # NN init 用单阶段（已经接近收敛）
                W_current, hist = run_solver(
                    W_current, geom,
                    Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                    CFL=args.CFL, max_iter=n_steps, tol=1e-15,
                    use_muscl=args.use_muscl,
                    log_every=n_steps, verbose=False, check_physical=True,
                )
                if (hist.get('reason', '').startswith('non-physical')
                        or hist.get('reason', '').startswith('NaN')):
                    print(f"  [NN K={K_target}] {hist['reason']}, stopping")
                    break
                elapsed = time.time() - t0
                cum_time += elapsed
                steps_done = K_target
                m = compute_metrics_vs_truth(W_current, truth_nn, truth_mach,
                                              truth_cp, M_inf)
                seg_floor = hist.get('floor_pct', [])
                seg_max_floor = max(seg_floor) if seg_floor else 0.0
                seg_iters_triggered = sum(1 for value in seg_floor if value > 0)
                result['nn_init'].append({
                    'K': K_target,
                    'rmse_total': m['rmse_total'],
                    'cp_wall_rmse': m['cp_wall_rmse'],
                    'mach_rmse': m['mach_rmse'],
                    'wall_time_s': cum_time,
                    'floor_max_pct_segment': seg_max_floor,
                    'floor_iters_triggered_segment': seg_iters_triggered,
                })
                print(f"  [NN  K={K_target:5d}] +{n_steps:4d} steps in {elapsed:5.1f}s | "
                      f"RMSE={m['rmse_total']:.4e}, Cp_wall={m['cp_wall_rmse']:.4e}, "
                      f"floor_max={seg_max_floor:.3f}%")
            except Exception as e:
                print(f"  [NN K={K_target}] FAILED: {e}")
                break

    # ---- Freestream init ----
    # freestream 二阶通常发散，需要两阶段或纯一阶
    if len(K_sorted) > 0 and not args.skip_freestream:
        W_fs = make_freestream_init(geom, Ma=M_inf, alpha_deg=alpha_deg)
        steps_done = 0
        cum_time = 0
        for K_target in K_sorted:
            n_steps = K_target - steps_done
            if n_steps <= 0:
                continue
            t0 = time.time()
            try:
                if args.two_stage:
                    # 二阶 MUSCL 模式：先 warmup 一阶
                    if steps_done < args.warmup_iter:
                        # 还在 warmup 期
                        warmup_remaining = args.warmup_iter - steps_done
                        warmup_now = min(n_steps, warmup_remaining)
                        W_fs, hist_fs = run_solver(
                            W_fs, geom,
                            Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                            CFL=0.5, max_iter=warmup_now, tol=1e-15,
                            use_muscl=False,
                            log_every=warmup_now, verbose=False, check_physical=True,
                        )
                        if n_steps > warmup_now:
                            # warmup 之后还要继续，切到二阶
                            second_now = n_steps - warmup_now
                            W_fs, hist_fs2 = run_solver(
                                W_fs, geom,
                                Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                                CFL=args.CFL, max_iter=second_now, tol=1e-15,
                                use_muscl=args.use_muscl,
                                log_every=second_now, verbose=False, check_physical=True,
                            )
                            hist_fs['reason'] = hist_fs2['reason']
                    else:
                        # 已经过了 warmup，纯二阶
                        W_fs, hist_fs = run_solver(
                            W_fs, geom,
                            Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                            CFL=args.CFL, max_iter=n_steps, tol=1e-15,
                            use_muscl=args.use_muscl,
                            log_every=n_steps, verbose=False, check_physical=True,
                        )
                else:
                    # 单阶段
                    W_fs, hist_fs = run_solver(
                        W_fs, geom,
                        Ma=M_inf, alpha_deg=alpha_deg, gamma=1.4,
                        CFL=args.CFL, max_iter=n_steps, tol=1e-15,
                        use_muscl=args.use_muscl,
                        log_every=n_steps, verbose=False, check_physical=True,
                    )

                if (hist_fs.get('reason', '').startswith('non-physical')
                        or hist_fs.get('reason', '').startswith('NaN')):
                    print(f"  [FS K={K_target}] {hist_fs['reason']}, stopping")
                    break
                elapsed = time.time() - t0
                cum_time += elapsed
                steps_done = K_target
                m_fs = compute_metrics_vs_truth(W_fs, truth_nn, truth_mach,
                                                 truth_cp, M_inf)
                seg_floor_fs = hist_fs.get('floor_pct', [])
                seg_max_floor_fs = max(seg_floor_fs) if seg_floor_fs else 0.0
                seg_iters_triggered_fs = sum(
                    1 for value in seg_floor_fs if value > 0
                )
                result['freestream_init'].append({
                    'K': K_target,
                    'rmse_total': m_fs['rmse_total'],
                    'cp_wall_rmse': m_fs['cp_wall_rmse'],
                    'mach_rmse': m_fs['mach_rmse'],
                    'wall_time_s': cum_time,
                    'floor_max_pct_segment': seg_max_floor_fs,
                    'floor_iters_triggered_segment': seg_iters_triggered_fs,
                })
                print(f"  [FS  K={K_target:5d}] +{n_steps:4d} steps in {elapsed:5.1f}s | "
                      f"RMSE={m_fs['rmse_total']:.4e}, Cp_wall={m_fs['cp_wall_rmse']:.4e}, "
                      f"floor_max={seg_max_floor_fs:.3f}%")
            except Exception as e:
                print(f"  [FS K={K_target}] FAILED: {e}")
                break

    return result


def plot_pareto_grid_v2(results, args, save_path):
    """画 Pareto 网格"""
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
        
        for data, fmt, label in [
            (r.get('nn_init', []), 'r-o', 'NN init'),
            (r.get('freestream_init', []), 'b-s', 'Freestream'),
        ]:
            if data:
                K = [d['K'] for d in data]
                rmse = [d['rmse_total'] for d in data]
                ax.semilogy(K, rmse, fmt, label=label, lw=2, ms=6)
        
        ax.axhline(y=4.2e-3, color='orange', ls=':', alpha=0.6,
                   label='Wassing PINN', lw=1)
        ax.set_xlabel('K (refine steps)')
        ax.set_ylabel('RMSE vs SU2')
        ax.set_title(f"{r['case_id']}: M={r['M_inf']:.3f}, α={r['alpha_deg']:.2f}°"
                     f"\n(NN-only: {r['nn_only_rmse']:.3e})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    
    for idx in range(n_cases, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis('off')
    
    suptitle = "Hybrid Pareto: "
    if args.use_muscl:
        suptitle += "2nd-order MUSCL"
    else:
        suptitle += "1st-order"
    if args.two_stage:
        suptitle += f" (2-stage: warmup={args.warmup_iter})"
    fig.suptitle(suptitle, fontsize=14, y=1.005)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str, default='./run01/best_model.pt')
    parser.add_argument('--case_ids', type=str, nargs='+',
                        default=['wassing_a', 'wassing_d', 'ood_highM_2', 'ood_highA_2'])
    parser.add_argument('--K_steps', type=int, nargs='+',
                        default=[0, 50, 100, 200, 500, 1000, 2000])
    parser.add_argument('--CFL', type=float, default=0.3)
    parser.add_argument('--use_muscl', action='store_true', default=False)
    parser.add_argument('--two_stage', action='store_true', default=False,
                        help='freestream 用两阶段（先一阶 warmup 再二阶）')
    parser.add_argument('--warmup_iter', type=int, default=500,
                        help='两阶段时的一阶 warmup 步数')
    parser.add_argument('--skip_freestream', action='store_true', default=False,
                        help='只跑NN-init精修；用于多种子重复时避免重复确定性的FS基线')
    parser.add_argument('--output', type=str, default='./hybrid_day3')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"Week 2 Day 3: 二阶 Pareto / 两阶段")
    print(f"  use_muscl: {args.use_muscl}, two_stage: {args.two_stage}, "
          f"CFL: {args.CFL}, skip_freestream: {args.skip_freestream}")
    print(f"  Output: {out_dir}")
    print("=" * 70)

    # 加载数据
    ds_dict = {}
    for split_name in ['train', 'val_wassing', 'val_lhs', 'test_ood']:
        try:
            ds_dict[split_name] = ParametricFlowDataset(
                args.processed_root, split=split_name, device=args.device,
            )
        except Exception:
            pass

    # 网格 + 模型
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

    # 跑每个 case
    results = []
    t_global = time.time()
    for cid in args.case_ids:
        result = run_case_pareto_v2(cid, ds_dict, model, geom, args.K_steps, args)
        results.append(result)
    total_time = time.time() - t_global

    # 保存
    print(f"\n完成，总耗时 {total_time/60:.1f} min")
    with open(out_dir / 'pareto_v2.json', 'w') as f:
        json.dump({'config': vars(args), 'results': results},
                  f, indent=2, default=str)
    print(f"  saved {out_dir/'pareto_v2.json'}")
    
    plot_pareto_grid_v2(results, args, out_dir / 'pareto_grid_v2.png')
    print(f"  saved {out_dir/'pareto_grid_v2.png'}")
    
    # 简单 summary
    print(f"\n{'='*70}")
    print(f"{'Case':<14} {'NN-only':>10} {'NN best (K)':>20} {'FS best (K)':>20}")
    print('-' * 70)
    for r in results:
        if 'error' in r:
            continue
        nn_data = r.get('nn_init', [])
        fs_data = r.get('freestream_init', [])
        nn_best = min(nn_data, key=lambda d: d['rmse_total']) if nn_data else None
        fs_best = min(fs_data, key=lambda d: d['rmse_total']) if fs_data else None
        nn_best_str = f"{nn_best['rmse_total']:.3e} (K={nn_best['K']})" if nn_best else '—'
        fs_best_str = f"{fs_best['rmse_total']:.3e} (K={fs_best['K']})" if fs_best else '—'
        print(f"{r['case_id']:<14} {r['nn_only_rmse']:>10.3e} "
              f"{nn_best_str:>20} {fs_best_str:>20}")


if __name__ == '__main__':
    main()
