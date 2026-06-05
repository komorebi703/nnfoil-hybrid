"""
train_main.py
=============
Week 1 Day 5: 全量训练主脚本。

训练目标：
- 输入：100 train cases (M, alpha) → 流场预测
- 评估：4 个 wassing test case + 20 个 LHS val + 10 个 OOD test
- 验收：val_wassing 平均 RMSE < 5e-3（与 Wassing 论文 4.2e-3 量级一致或更好）

训练策略（Wassing-style 两阶段）：
- Phase 1: Adam 10000 步，batch_size=16，cosine LR 衰减
- Phase 2: L-BFGS 300 outer iter (mini-batch)
- 评估：每 500 步在 val_wassing 上算 RMSE，保存最佳模型

输出（在 --output 指定目录下）：
    eval_summary.json     - 训练完成后所有 split 的 RMSE 汇总
    best_model.pt         - 验证集上最佳模型
    final_model.pt        - 训练结束时的模型
    training_curves.png   - 训练 + 验证曲线
    eval_wassing_X.png    - 4 个 wassing case 的 NN 预测 vs SU2 真值对比图

使用：
    python train_main.py \\
        --processed_root ../data/processed \\
        --output ./run01 \\
        --adam_iter 10000 --lbfgs_iter 300
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from losses import plain_l2_loss, compute_train_metrics
from visualize import plot_prediction_vs_truth


# ============================================================================
# 1. 评估
# ============================================================================

def primitives_to_mach_cp(primitives: torch.Tensor, M_inf: torch.Tensor,
                           gamma: float = 1.4) -> tuple:
    """
    从 NN 预测的 primitives 计算 Mach 和 Cp。

    无量纲化（V_scale = sqrt(P_inf/rho_inf)）下：
        Mach = sqrt(u_h^2 + v_h^2) / sqrt(γ p_h / ρ_h)
        Cp = (p_h - 1) / (0.5 γ M_inf^2)
    """
    rho_h = primitives[..., 0].clamp(min=1e-6)
    u_h = primitives[..., 1]
    v_h = primitives[..., 2]
    p_h = primitives[..., 3].clamp(min=1e-6)

    speed = torch.sqrt(u_h ** 2 + v_h ** 2)
    sound_speed = torch.sqrt(gamma * p_h / rho_h)
    mach = speed / sound_speed

    if torch.is_tensor(M_inf) and M_inf.dim() < p_h.dim():
        for _ in range(p_h.dim() - M_inf.dim()):
            M_inf = M_inf.unsqueeze(-1)
    cp = (p_h - 1.0) / (0.5 * gamma * M_inf ** 2)

    return mach, cp


def evaluate_split(model, dataset, gamma: float = 1.4) -> dict:
    """评估一个 split"""
    model.eval()
    per_case = []

    with torch.no_grad():
        for i in range(len(dataset)):
            sample = dataset[i]
            params = sample['params'].unsqueeze(0)
            params_raw = sample['params_raw'].unsqueeze(0)
            coords = sample['coords']
            target = sample['primitives'].unsqueeze(0)
            target_mach = sample['mach'].unsqueeze(0)
            target_cp = sample['cp'].unsqueeze(0)

            pred = model(params, coords, params_raw=params_raw)
            metrics = compute_train_metrics(pred, target,
                                             target_mach=target_mach,
                                             target_cp=target_cp)

            M_inf_b = params_raw[:, 0]
            pred_mach, pred_cp = primitives_to_mach_cp(pred, M_inf_b, gamma)
            mach_rmse = torch.sqrt(((pred_mach - target_mach) ** 2).mean()).item()
            cp_rmse = torch.sqrt(((pred_cp - target_cp) ** 2).mean()).item()
            cp_wall_rmse = torch.sqrt(((pred_cp[:, :, 0] - target_cp[:, :, 0]) ** 2).mean()).item()

            metrics.update({
                'case_id': sample['case_id'],
                'M_inf': sample['params_raw'][0].item(),
                'alpha_deg': sample['params_raw'][1].item(),
                'mach_rmse': mach_rmse,
                'cp_rmse': cp_rmse,
                'cp_wall_rmse': cp_wall_rmse,
            })
            per_case.append(metrics)

    summary = {
        'n_cases': len(per_case),
        'rmse_total_mean': float(np.mean([m['rmse_total'] for m in per_case])),
        'rmse_total_max': float(np.max([m['rmse_total'] for m in per_case])),
        'rmse_p_h_mean': float(np.mean([m['rmse_p_h'] for m in per_case])),
        'mae_p_wall_mean': float(np.mean([m['mae_p_wall'] for m in per_case])),
        'cp_rmse_mean': float(np.mean([m['cp_rmse'] for m in per_case])),
        'cp_wall_rmse_mean': float(np.mean([m['cp_wall_rmse'] for m in per_case])),
        'mach_rmse_mean': float(np.mean([m['mach_rmse'] for m in per_case])),
    }

    model.train()
    return {'summary': summary, 'per_case': per_case}


# ============================================================================
# 2. 训练曲线绘图
# ============================================================================

def plot_training_curves(history, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) 训练 loss + phase 标记
    axes[0, 0].semilogy(history['train_iter'], history['train_loss'],
                         'b-', alpha=0.6, label='train loss')
    if history.get('phase_switch_iter'):
        axes[0, 0].axvline(x=history['phase_switch_iter'], color='gray',
                            ls='--', alpha=0.5, label='Adam→L-BFGS')
    axes[0, 0].set_xlabel('iter')
    axes[0, 0].set_ylabel('loss')
    axes[0, 0].set_title('Training loss')
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].grid(alpha=0.3)

    # (b) 验证 RMSE 各 split
    if history['val_iter']:
        for sp, color in [('val_wassing', 'r'), ('val_lhs', 'g'),
                           ('test_ood', 'b')]:
            key = f'val_rmse_total_{sp}'
            if key in history and history[key]:
                axes[0, 1].semilogy(history['val_iter'], history[key],
                                     '-', color=color, label=sp, lw=1.2)
        if history.get('phase_switch_iter'):
            axes[0, 1].axvline(x=history['phase_switch_iter'], color='gray',
                                ls='--', alpha=0.5)
        axes[0, 1].axhline(y=4.2e-3, color='orange', ls=':',
                            label='Wassing 4.2e-3', lw=1)
        axes[0, 1].set_xlabel('iter')
        axes[0, 1].set_ylabel('val RMSE_total')
        axes[0, 1].set_title('Validation RMSE per split')
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(alpha=0.3)

    # (c) 学习率
    axes[1, 0].plot(history['train_iter'], history['train_lr'])
    axes[1, 0].set_xlabel('iter')
    axes[1, 0].set_ylabel('learning rate')
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_title('Learning rate schedule')
    axes[1, 0].grid(alpha=0.3)

    # (d) 翼面 Cp RMSE
    if history.get('val_cp_wall_rmse_val_wassing'):
        axes[1, 1].semilogy(history['val_iter'],
                             history['val_cp_wall_rmse_val_wassing'],
                             'r-', label='val_wassing wall Cp RMSE')
    axes[1, 1].set_xlabel('iter')
    axes[1, 1].set_ylabel('wall Cp RMSE')
    axes[1, 1].set_title('Wall Cp RMSE on val_wassing')
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ============================================================================
# 3. 主训练
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--output', type=str, default='./run01')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=5)
    parser.add_argument('--fourier_features', type=int, default=128)
    parser.add_argument('--fourier_sigma', type=float, default=1.0)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--adam_iter', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_min', type=float, default=1e-5)
    parser.add_argument('--lbfgs_iter', type=int, default=300)
    parser.add_argument('--lbfgs_max_iter', type=int, default=20)
    parser.add_argument('--lbfgs_history_size', type=int, default=100)
    parser.add_argument('--lbfgs_batch_size', type=int, default=8)
    parser.add_argument('--eval_every', type=int, default=500)
    parser.add_argument('--log_every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    print("=" * 70)
    print("Week 1 Day 5: 全量训练")
    print("=" * 70)
    print(f"  输出目录:  {out_dir}")
    print(f"  设备:      {args.device}")
    print(f"  Adam:      {args.adam_iter} iter, batch_size={args.batch_size}, "
          f"lr={args.lr} → {args.lr_min}")
    print(f"  L-BFGS:    {args.lbfgs_iter} outer iter, "
          f"batch_size={args.lbfgs_batch_size}")

    # ---- 1. 加载数据 ----
    print(f"\n[1/4] 加载数据集")
    train_ds = ParametricFlowDataset(args.processed_root, split='train',
                                      device=args.device)
    val_wassing_ds = ParametricFlowDataset(args.processed_root, split='val_wassing',
                                            device=args.device)
    val_lhs_ds = ParametricFlowDataset(args.processed_root, split='val_lhs',
                                        device=args.device)
    test_ood_ds = ParametricFlowDataset(args.processed_root, split='test_ood',
                                         device=args.device)
    print(f"  train: {len(train_ds)}, val_wassing: {len(val_wassing_ds)}, "
          f"val_lhs: {len(val_lhs_ds)}, test_ood: {len(test_ood_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    train_iter_obj = iter(train_loader)

    # ---- 2. 模型 ----
    print(f"\n[2/4] 构造模型")
    model = ParametricFlowNet(
        hidden_dim=args.hidden_dim, n_layers=args.n_layers,
        fourier_features=args.fourier_features,
        fourier_sigma=args.fourier_sigma,
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(args.device)
    print(f"  参数量: {model.count_parameters():,}")

    # ---- 3. 训练 ----
    print(f"\n[3/4] 开始训练")
    history = {
        'train_iter': [], 'train_lr': [], 'train_loss': [],
        'val_iter': [],
        'val_rmse_total_val_wassing': [], 'val_rmse_total_val_lhs': [],
        'val_rmse_total_test_ood': [],
        'val_cp_wall_rmse_val_wassing': [],
        'val_summary': [],
        'phase_switch_iter': args.adam_iter,
    }

    best_val_rmse = float('inf')
    best_iter = 0
    t_start = time.time()
    global_iter = 0

    def do_eval(it):
        """评估并更新 history; 返回 val_wassing RMSE"""
        nonlocal best_val_rmse, best_iter
        evals = {sp: evaluate_split(model, ds) for sp, ds in [
            ('val_wassing', val_wassing_ds),
            ('val_lhs', val_lhs_ds),
            ('test_ood', test_ood_ds),
        ]}
        history['val_iter'].append(it)
        for sp in ['val_wassing', 'val_lhs', 'test_ood']:
            history[f'val_rmse_total_{sp}'].append(
                evals[sp]['summary']['rmse_total_mean'])
        history['val_cp_wall_rmse_val_wassing'].append(
            evals['val_wassing']['summary']['cp_wall_rmse_mean'])
        history['val_summary'].append({
            'iter': it, **{sp: evals[sp]['summary'] for sp in evals}
        })

        cur = evals['val_wassing']['summary']['rmse_total_mean']
        cur_max = evals['val_wassing']['summary']['rmse_total_max']
        cur_cp = evals['val_wassing']['summary']['cp_wall_rmse_mean']
        ood = evals['test_ood']['summary']['rmse_total_mean']
        lhs = evals['val_lhs']['summary']['rmse_total_mean']
        print(f"      [eval] val_wassing: mean={cur:.4e} max={cur_max:.4e} cp_wall={cur_cp:.4e} | "
              f"val_lhs={lhs:.4e} | test_ood={ood:.4e}")

        if cur < best_val_rmse:
            best_val_rmse = cur
            best_iter = it
            torch.save({
                'model_state': model.state_dict(),
                'iter': it,
                'val_rmse': cur,
                'eval_summary': {sp: evals[sp]['summary'] for sp in evals},
            }, out_dir / 'best_model.pt')
            print(f"      [save] best_model.pt updated (val_wassing RMSE={cur:.4e})")

    # ===== Phase 1: Adam =====
    print(f"\n  ===== Phase 1: Adam ({args.adam_iter} iter) =====")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.adam_iter, eta_min=args.lr_min,
    )

    for it in range(1, args.adam_iter + 1):
        try:
            batch = next(train_iter_obj)
        except StopIteration:
            train_iter_obj = iter(train_loader)
            batch = next(train_iter_obj)

        params = batch['params']
        params_raw = batch['params_raw']
        coords = batch['coords'][0]
        target = batch['primitives']

        optimizer.zero_grad()
        pred = model(params, coords, params_raw=params_raw)
        loss = plain_l2_loss(pred, target)['total']
        loss.backward()
        optimizer.step()
        scheduler.step()
        global_iter = it

        if it % args.log_every == 0 or it == 1:
            elapsed = time.time() - t_start
            history['train_iter'].append(it)
            history['train_lr'].append(scheduler.get_last_lr()[0])
            history['train_loss'].append(loss.item())
            print(f"  [Adam]   iter {it:6d}/{args.adam_iter} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | "
                  f"loss={loss.item():.4e} | t={elapsed:.0f}s")

        if it % args.eval_every == 0 or it == args.adam_iter:
            do_eval(it)

    # ===== Phase 2: L-BFGS =====
    if args.lbfgs_iter > 0:
        print(f"\n  ===== Phase 2: L-BFGS ({args.lbfgs_iter} outer iter, "
              f"batch_size={args.lbfgs_batch_size}) =====")

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=args.lbfgs_max_iter,
            history_size=args.lbfgs_history_size,
            line_search_fn='strong_wolfe',
            tolerance_grad=1e-9, tolerance_change=1e-12,
        )

        lbfgs_loader = DataLoader(train_ds, batch_size=args.lbfgs_batch_size,
                                   shuffle=True)
        lbfgs_iter_obj = iter(lbfgs_loader)

        for it in range(1, args.lbfgs_iter + 1):
            try:
                batch = next(lbfgs_iter_obj)
            except StopIteration:
                lbfgs_iter_obj = iter(lbfgs_loader)
                batch = next(lbfgs_iter_obj)

            params = batch['params']
            params_raw = batch['params_raw']
            coords = batch['coords'][0]
            target = batch['primitives']

            def closure():
                lbfgs.zero_grad()
                pred = model(params, coords, params_raw=params_raw)
                loss = plain_l2_loss(pred, target)['total']
                loss.backward()
                return loss

            loss_val = lbfgs.step(closure).item()
            global_iter = args.adam_iter + it

            if it % args.log_every == 0 or it == 1:
                elapsed = time.time() - t_start
                history['train_iter'].append(global_iter)
                history['train_lr'].append(0.0)
                history['train_loss'].append(loss_val)
                print(f"  [L-BFGS] iter {it:5d}/{args.lbfgs_iter} | "
                      f"loss={loss_val:.4e} | t={elapsed:.0f}s")

            if it % args.eval_every == 0 or it == args.lbfgs_iter:
                do_eval(global_iter)

    elapsed = time.time() - t_start
    print(f"\n[4/4] 训练完成 (总耗时 {elapsed/60:.1f} 分钟)")
    print(f"  最佳 val_wassing RMSE: {best_val_rmse:.4e} @ iter {best_iter}")

    # 保存 final
    torch.save({
        'model_state': model.state_dict(),
        'iter': global_iter,
        'history': history,
        'config': vars(args),
    }, out_dir / 'final_model.pt')

    # 用最佳模型重新评估全部
    print(f"\n[5] 用最佳模型重新评估所有 split")
    best_ckpt = torch.load(out_dir / 'best_model.pt', weights_only=False)
    model.load_state_dict(best_ckpt['model_state'])

    final_evals = {}
    for sp, ds in [('train', train_ds), ('val_wassing', val_wassing_ds),
                    ('val_lhs', val_lhs_ds), ('test_ood', test_ood_ds)]:
        evals = evaluate_split(model, ds)
        final_evals[sp] = evals
        print(f"  {sp:14s}: mean RMSE={evals['summary']['rmse_total_mean']:.4e}, "
              f"max={evals['summary']['rmse_total_max']:.4e}, "
              f"cp_wall={evals['summary']['cp_wall_rmse_mean']:.4e}")

    summary = {sp: e['summary'] for sp, e in final_evals.items()}
    summary['best_iter'] = best_iter
    summary['best_val_wassing_rmse'] = best_val_rmse
    summary['total_time_min'] = elapsed / 60
    summary['per_case'] = {sp: e['per_case'] for sp, e in final_evals.items()}
    with open(out_dir / 'eval_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    # ---- 6. 4 个 wassing case 的预测对比图 ----
    print(f"\n[6] 可视化 4 个 wassing case")
    coords_np = val_wassing_ds.coords.detach().cpu().numpy()
    with torch.no_grad():
        for i in range(len(val_wassing_ds)):
            sample = val_wassing_ds[i]
            params = sample['params'].unsqueeze(0)
            params_raw = sample['params_raw'].unsqueeze(0)
            coords = sample['coords']

            pred = model(params, coords, params_raw=params_raw)
            M_inf_b = params_raw[:, 0]
            pred_mach, pred_cp = primitives_to_mach_cp(pred, M_inf_b)

            cid = sample['case_id']
            M_inf = sample['params_raw'][0].item()
            alpha = sample['params_raw'][1].item()
            rmse = final_evals['val_wassing']['per_case'][i]['rmse_total']

            plot_prediction_vs_truth(
                coords_np,
                pred={'mach': pred_mach[0], 'cp': pred_cp[0]},
                truth={'mach': sample['mach'], 'cp': sample['cp']},
                save_path=out_dir / f'eval_wassing_{cid}.png',
                title=f"{cid}: M={M_inf:.3f}, α={alpha:.2f}° | RMSE={rmse:.3e}",
            )

    # ---- 7. 训练曲线 ----
    plot_training_curves(history, out_dir / 'training_curves.png')

    print(f"\n  全部输出在 {out_dir}")
    print(f"  - eval_summary.json")
    print(f"  - best_model.pt, final_model.pt")
    print(f"  - training_curves.png")
    print(f"  - eval_wassing_*.png  (4 张)")
    print("=" * 70)


if __name__ == '__main__':
    main()
