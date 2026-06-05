"""
train_overfit.py
================
单 case 过拟合 sanity check（机器学习的"绿灯"测试）。

目的：在一个 case（如 wassing_a）上训练 NN，看它能否过拟合到 RMSE < 1e-3。
- 通过 = 架构容量足够，可以放心进入 Week 2 全量训练
- 失败 = 网络太小、激活函数有问题、或 loss 设计有 bug

预期：单 case 过拟合应该非常容易，loss 应该 1000 步内降到 1e-3 量级。

使用：
    python train_overfit.py \\
        --processed_root ../data/processed \\
        --case_id wassing_a \\
        --max_iter 5000 \\
        --lr 1e-3
"""

import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from losses import plain_l2_loss, compute_train_metrics


def find_case_in_dataset(processed_root: Path, case_id: str):
    """在 4 个 split 中找到 case_id"""
    import json
    with open(processed_root / 'meta.json') as f:
        meta = json.load(f)
    for c in meta['cases']:
        if c['case_id'] == case_id:
            return c['split']
    raise ValueError(f"找不到 case_id={case_id}")


def _maybe_log_and_plot(model, params, coords, params_raw, target,
                        it, loss_val, current_lr,
                        history, t_start, args, out_dir, _is_lbfgs=False):
    """周期性 log + 可视化"""
    if it % args.log_every == 0 or it == 1:
        with torch.no_grad():
            pred = model(params, coords, params_raw=params_raw)
            metrics = compute_train_metrics(pred, target)
        history['iter'].append(it)
        history['lr'].append(current_lr)
        history['loss'].append(loss_val)
        for k in ['rmse_total', 'rmse_rho_h', 'rmse_u_h',
                  'rmse_v_h', 'rmse_p_h', 'mae_p_wall']:
            history[k].append(metrics[k])

        elapsed = time.time() - t_start
        phase = '[L-BFGS]' if _is_lbfgs else '[Adam]  '
        lr_str = '   --   ' if _is_lbfgs else f'{current_lr:.2e}'
        print(f"  {phase} iter {it:5d} | lr={lr_str} | "
              f"loss={loss_val:.4e} | "
              f"RMSE_total={metrics['rmse_total']:.4e} | "
              f"RMSE_p_h={metrics['rmse_p_h']:.4e} | "
              f"t={elapsed:.1f}s")

    # 周期性可视化
    if it % args.plot_every == 0 or it == args.max_iter:
        with torch.no_grad():
            pred = model(params, coords, params_raw=params_raw)
            visualize_prediction(
                pred[0], target[0], coords,
                save_path=out_dir / f'pred_iter_{it:05d}.png',
                title=f"{args.case_id} iter={it} | "
                      f"RMSE_total={history['rmse_total'][-1]:.3e}",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'lbfgs', 'adam_then_lbfgs'],
                        help='优化器：adam（默认）/ lbfgs（Wassing 同款）/ '
                             'adam_then_lbfgs（推荐：先 Adam 暖机再 L-BFGS 精修）')
    parser.add_argument('--lbfgs_max_iter', type=int, default=20,
                        help='L-BFGS 内部 line search 最大 iter')
    parser.add_argument('--lbfgs_history_size', type=int, default=100,
                        help='L-BFGS 历史窗口大小')
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--case_id', type=str, default='wassing_a')
    parser.add_argument('--max_iter', type=int, default=5000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_min', type=float, default=1e-5,
                        help='学习率最小值（cosine 衰减底部）')
    parser.add_argument('--fourier_sigma', type=float, default=1.0,
                        help='Fourier embedding 频率标准差。1.0 不够时调到 3-5')
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--n_layers', type=int, default=5)
    parser.add_argument('--log_every', type=int, default=100)
    parser.add_argument('--plot_every', type=int, default=1000)
    parser.add_argument('--output', type=str, default='./overfit_output')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"单 case 过拟合 sanity check: {args.case_id}")
    print(f"目标: RMSE_total < 1e-3 within {args.max_iter} iter")
    print("=" * 60)

    # ---- 1. 加载目标 case ----
    processed_root = Path(args.processed_root)
    target_split = find_case_in_dataset(processed_root, args.case_id)
    print(f"\n[1] 目标 case 在 split={target_split}")

    ds = ParametricFlowDataset(processed_root, split=target_split, device=args.device)
    target_idx = ds.case_ids.index(args.case_id)
    sample = ds[target_idx]

    # 把单个 sample 包装成 batch_size=1 的 batch
    params = sample['params'].unsqueeze(0)         # (1, 2)
    params_raw = sample['params_raw'].unsqueeze(0) # (1, 2)
    coords = sample['coords']                      # (Mn, Nn, 2)
    target = sample['primitives'].unsqueeze(0)     # (1, Mn, Nn, 4)

    print(f"  M_inf={sample['params_raw'][0].item():.4f}, "
          f"alpha={sample['params_raw'][1].item():.4f}°")
    print(f"  target shape: {tuple(target.shape)}")
    print(f"  target ranges:")
    for i, n in enumerate(['rho_h', 'u_h', 'v_h', 'p_h']):
        v = target[..., i]
        print(f"    {n}: [{v.min().item():.4f}, {v.max().item():.4f}] mean={v.mean().item():.4f}")

    # ---- 2. 构造模型 ----
    print(f"\n[2] 构造模型 (hidden_dim={args.hidden_dim}, n_layers={args.n_layers}, "
          f"fourier_sigma={args.fourier_sigma})")
    model = ParametricFlowNet(
        hidden_dim=args.hidden_dim, n_layers=args.n_layers,
        fourier_features=128, fourier_sigma=args.fourier_sigma,
        use_weight_norm=True,
        use_adaptive_activation=True,
        output_residual_around_freestream=True,
    ).to(args.device)
    print(f"  参数量: {model.count_parameters():,}")

    # ---- 3. 优化器 ----
    # 根据选项决定优化器策略
    if args.optimizer == 'adam':
        n_adam_iter = args.max_iter
        n_lbfgs_iter = 0
    elif args.optimizer == 'lbfgs':
        n_adam_iter = 0
        n_lbfgs_iter = args.max_iter
    else:  # adam_then_lbfgs
        # Adam 占 1/3 步数暖机，L-BFGS 占 2/3 步数精修
        n_adam_iter = args.max_iter // 3
        n_lbfgs_iter = args.max_iter - n_adam_iter

    print(f"\n[3] 训练循环 (max_iter={args.max_iter}, "
          f"optimizer={args.optimizer}, "
          f"adam_iter={n_adam_iter}, lbfgs_iter={n_lbfgs_iter})")
    # ---- 4. 训练循环 ----
    history = {
        'iter': [], 'lr': [], 'loss': [],
        'rmse_total': [], 'rmse_rho_h': [], 'rmse_u_h': [],
        'rmse_v_h': [], 'rmse_p_h': [], 'mae_p_wall': [],
    }

    t_start = time.time()

    # 验证初始预测（应该接近自由流）
    with torch.no_grad():
        pred0 = model(params, coords, params_raw=params_raw)
        m0 = compute_train_metrics(pred0, target)
        print(f"  初始 RMSE_total: {m0['rmse_total']:.4f} "
              f"（自由流预测的基准误差）")

    global_iter = [0]  # 用 list 包装让闭包能修改

    # ---- Phase 1: Adam（如果 n_adam_iter > 0）----
    if n_adam_iter > 0:
        print(f"\n  >>> Phase 1: Adam ({n_adam_iter} iter, lr={args.lr})")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_adam_iter, eta_min=args.lr_min,
        )

        for it in range(1, n_adam_iter + 1):
            optimizer.zero_grad()
            pred = model(params, coords, params_raw=params_raw)
            loss_dict = plain_l2_loss(pred, target)
            loss = loss_dict['total']
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_iter[0] = it
            current_lr = scheduler.get_last_lr()[0]
            _maybe_log_and_plot(model, params, coords, params_raw, target,
                                global_iter[0], loss.item(), current_lr,
                                history, t_start, args, out_dir, _is_lbfgs=False)

    # ---- Phase 2: L-BFGS（如果 n_lbfgs_iter > 0）----
    if n_lbfgs_iter > 0:
        print(f"\n  >>> Phase 2: L-BFGS ({n_lbfgs_iter} outer iter, "
              f"max_iter={args.lbfgs_max_iter} per outer, "
              f"history_size={args.lbfgs_history_size})")
        # L-BFGS: 用比 Adam 大得多的有效步长（line search 自动选择）
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,                                    # L-BFGS 通常 lr=1
            max_iter=args.lbfgs_max_iter,              # 内部 line search 步数
            history_size=args.lbfgs_history_size,      # 历史长度（拟牛顿）
            line_search_fn='strong_wolfe',             # Wassing 同款
            tolerance_grad=1e-9, tolerance_change=1e-12,
        )

        # closure 模式：L-BFGS 需要重新计算 loss 多次
        def closure():
            lbfgs.zero_grad()
            pred = model(params, coords, params_raw=params_raw)
            loss = plain_l2_loss(pred, target)['total']
            loss.backward()
            return loss

        for it in range(1, n_lbfgs_iter + 1):
            loss_val = lbfgs.step(closure).item()
            global_iter[0] = n_adam_iter + it
            _maybe_log_and_plot(model, params, coords, params_raw, target,
                                global_iter[0], loss_val, 0.0,
                                history, t_start, args, out_dir, _is_lbfgs=True)

    elapsed = time.time() - t_start

    # ---- 5. 收敛诊断 ----
    print(f"\n[4] 训练完成（{elapsed:.1f}s, 平均 {elapsed/args.max_iter*1000:.2f} ms/iter）")
    final_rmse = history['rmse_total'][-1]
    print(f"  最终 RMSE_total: {final_rmse:.4e}")
    print(f"  最终 per-channel RMSE:")
    print(f"    rho_h: {history['rmse_rho_h'][-1]:.4e}")
    print(f"    u_h:   {history['rmse_u_h'][-1]:.4e}")
    print(f"    v_h:   {history['rmse_v_h'][-1]:.4e}")
    print(f"    p_h:   {history['rmse_p_h'][-1]:.4e}")
    print(f"  翼面压力 MAE: {history['mae_p_wall'][-1]:.4e}")

    # 通过/失败判断
    target_rmse = 1e-3
    if final_rmse < target_rmse:
        verdict = '[PASS]'
        msg = f"RMSE {final_rmse:.4e} < 目标 {target_rmse:.0e}，架构容量充足"
    elif final_rmse < 5 * target_rmse:
        verdict = '[MARGINAL]'
        msg = f"RMSE {final_rmse:.4e} 在目标的 5x 以内，可能需要更多 iter 或更大 LR"
    else:
        verdict = '[FAIL]'
        msg = f"RMSE {final_rmse:.4e} >> 目标，架构或损失有问题"

    print(f"\n{verdict}: {msg}")

    # ---- 6. 训练曲线 ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].semilogy(history['iter'], history['loss'])
    axes[0, 0].set_xlabel('iter')
    axes[0, 0].set_ylabel('loss')
    axes[0, 0].set_title('Training loss')
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].semilogy(history['iter'], history['rmse_total'], 'k-', lw=1.5, label='total')
    axes[0, 1].semilogy(history['iter'], history['rmse_rho_h'], '-', alpha=0.6, label='rho_h')
    axes[0, 1].semilogy(history['iter'], history['rmse_u_h'], '-', alpha=0.6, label='u_h')
    axes[0, 1].semilogy(history['iter'], history['rmse_v_h'], '-', alpha=0.6, label='v_h')
    axes[0, 1].semilogy(history['iter'], history['rmse_p_h'], '-', alpha=0.6, label='p_h')
    axes[0, 1].axhline(y=1e-3, color='r', ls='--', alpha=0.5, label='target 1e-3')
    axes[0, 1].set_xlabel('iter')
    axes[0, 1].set_ylabel('RMSE')
    axes[0, 1].set_title('Per-channel RMSE')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(history['iter'], history['lr'])
    axes[1, 0].set_xlabel('iter')
    axes[1, 0].set_ylabel('learning rate')
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_title('Learning rate schedule')
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].semilogy(history['iter'], history['mae_p_wall'])
    axes[1, 1].set_xlabel('iter')
    axes[1, 1].set_ylabel('MAE p_h on wall')
    axes[1, 1].set_title('Wall pressure MAE (key metric for Cp)')
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / 'training_curves.png', dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  saved {out_dir/'training_curves.png'}")

    # ---- 7. 保存 checkpoint ----
    ckpt_path = out_dir / f'overfit_{args.case_id}_final.pt'
    torch.save({
        'model_state': model.state_dict(),
        'history': history,
        'args': vars(args),
        'final_rmse': final_rmse,
        'verdict': verdict,
    }, ckpt_path)
    print(f"  saved {ckpt_path}")

    print("\n" + "=" * 60)


def visualize_prediction(pred: torch.Tensor, target: torch.Tensor,
                         coords: torch.Tensor, save_path: Path,
                         title: str = ''):
    """快速可视化：pred vs target 的 4 个 channel + 误差"""
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    coords_np = coords.detach().cpu().numpy()

    x = coords_np[..., 0]
    y = coords_np[..., 1]

    # 主要看 p_h（决定 Cp，最重要的物理量）
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=11)

    p_pred = pred_np[..., 3]
    p_target = target_np[..., 3]
    p_diff = p_pred - p_target

    vmin = min(p_pred.min(), p_target.min())
    vmax = max(p_pred.max(), p_target.max())
    diff_max = max(abs(p_diff.min()), abs(p_diff.max()))

    cf = axes[0].pcolormesh(x, y, p_pred, cmap='RdBu_r', vmin=vmin, vmax=vmax,
                             shading='auto')
    axes[0].plot(x[:, 0], y[:, 0], 'k-', lw=0.8)
    axes[0].set_aspect('equal')
    axes[0].set_xlim(-1.5, 1.5); axes[0].set_ylim(-1.0, 1.0)
    axes[0].set_title(f'NN p_h pred (range [{p_pred.min():.3f}, {p_pred.max():.3f}])')
    plt.colorbar(cf, ax=axes[0], fraction=0.046)

    cf = axes[1].pcolormesh(x, y, p_target, cmap='RdBu_r', vmin=vmin, vmax=vmax,
                             shading='auto')
    axes[1].plot(x[:, 0], y[:, 0], 'k-', lw=0.8)
    axes[1].set_aspect('equal')
    axes[1].set_xlim(-1.5, 1.5); axes[1].set_ylim(-1.0, 1.0)
    axes[1].set_title('SU2 p_h truth')
    plt.colorbar(cf, ax=axes[1], fraction=0.046)

    cf = axes[2].pcolormesh(x, y, p_diff, cmap='RdBu_r',
                             vmin=-diff_max, vmax=diff_max, shading='auto')
    axes[2].plot(x[:, 0], y[:, 0], 'k-', lw=0.8)
    axes[2].set_aspect('equal')
    axes[2].set_xlim(-1.5, 1.5); axes[2].set_ylim(-1.0, 1.0)
    axes[2].set_title(f'pred - truth (max abs={diff_max:.3e})')
    plt.colorbar(cf, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()