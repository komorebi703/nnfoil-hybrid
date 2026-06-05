"""
generate_lhs_samples.py
========================
生成参数空间 (M_inf, alpha) 的采样列表，用于 SU2 批量计算。

输出：samples_list.csv，包含以下分组：
- train:    100 个 LHS 采样点（用于 NN 训练）
- val_wassing: 4 个 Wassing 论文严格对应的 case (a/b/c/d)
- val_lhs:  20 个独立的 LHS 采样（用于 NN 验证，与训练集不重合）
- test_ood: 10 个外推测试点（M > 0.80 或 alpha > 5° 或 M < 0.65）

参数范围（与 PROJECT_STATUS_REPORT.md 一致）：
- M_inf ∈ [0.65, 0.80]
- alpha ∈ [0°, 5°]

使用：
    python generate_lhs_samples.py --output samples_list.csv --seed 42
"""

import argparse
import csv
import os
import sys
import numpy as np


def latin_hypercube_2d(n: int, seed: int) -> np.ndarray:
    """
    自实现的 2D Latin Hypercube 采样，避免 scipy 版本依赖。
    返回形状 (n, 2)，每列是 [0, 1) 区间内的均匀分布。
    """
    rng = np.random.default_rng(seed)
    # 每个维度先分成 n 个等距区间，然后在每个区间内随机取点
    samples = np.zeros((n, 2))
    for d in range(2):
        # 生成等距 + 区间内随机偏移
        cuts = np.linspace(0.0, 1.0, n + 1)
        u = rng.uniform(low=cuts[:-1], high=cuts[1:])
        rng.shuffle(u)
        samples[:, d] = u
    return samples


def scale_to_param_space(unit_samples: np.ndarray,
                         m_range=(0.65, 0.80),
                         alpha_range=(0.0, 5.0)) -> np.ndarray:
    """
    把 [0,1)^2 的 LHS 样本映射到物理参数空间 (M, alpha)。
    """
    out = np.zeros_like(unit_samples)
    out[:, 0] = m_range[0] + unit_samples[:, 0] * (m_range[1] - m_range[0])
    out[:, 1] = alpha_range[0] + unit_samples[:, 1] * (alpha_range[1] - alpha_range[0])
    return out


def get_wassing_cases() -> list:
    """
    Wassing 2025 论文 Table I 中的 4 个 transonic case。
    用作主要验证集（与他们结果直接对比）。
    """
    return [
        # (label, M_inf, alpha_deg)
        ('wassing_a', 0.70, 4.0),
        ('wassing_b', 0.72, 3.0),
        ('wassing_c', 0.75, 2.0),
        ('wassing_d', 0.78, 3.0),
    ]


def get_ood_cases(seed: int) -> list:
    """
    Out-of-distribution 测试集：超出训练参数空间的外推点。
    用于评估 NN 泛化性。
    """
    rng = np.random.default_rng(seed + 1000)
    cases = []

    # 高 Mach 外推（M ∈ [0.80, 0.85]）
    for i in range(4):
        M = rng.uniform(0.80, 0.85)
        a = rng.uniform(0.0, 5.0)
        cases.append((f'ood_highM_{i+1}', round(M, 4), round(a, 3)))

    # 高 alpha 外推（alpha ∈ [5°, 7°]）
    for i in range(4):
        M = rng.uniform(0.65, 0.80)
        a = rng.uniform(5.0, 7.0)
        cases.append((f'ood_highA_{i+1}', round(M, 4), round(a, 3)))

    # 低 Mach 外推（M ∈ [0.55, 0.65]，亚音速主导）
    for i in range(2):
        M = rng.uniform(0.55, 0.65)
        a = rng.uniform(0.0, 5.0)
        cases.append((f'ood_lowM_{i+1}', round(M, 4), round(a, 3)))

    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='samples_list.csv',
                        help='输出 CSV 文件路径')
    parser.add_argument('--n_train', type=int, default=100,
                        help='训练集 LHS 采样数')
    parser.add_argument('--n_val_lhs', type=int, default=20,
                        help='验证集独立 LHS 采样数')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子（保证可复现）')
    parser.add_argument('--m_min', type=float, default=0.65)
    parser.add_argument('--m_max', type=float, default=0.80)
    parser.add_argument('--alpha_min', type=float, default=0.0)
    parser.add_argument('--alpha_max', type=float, default=5.0)
    args = parser.parse_args()

    # ---- 1. 训练集 LHS ----
    train_unit = latin_hypercube_2d(args.n_train, seed=args.seed)
    train_phys = scale_to_param_space(
        train_unit,
        m_range=(args.m_min, args.m_max),
        alpha_range=(args.alpha_min, args.alpha_max),
    )

    # ---- 2. 验证集 LHS（独立种子，不会与训练集重合）----
    val_unit = latin_hypercube_2d(args.n_val_lhs, seed=args.seed + 500)
    val_phys = scale_to_param_space(
        val_unit,
        m_range=(args.m_min, args.m_max),
        alpha_range=(args.alpha_min, args.alpha_max),
    )

    # ---- 3. Wassing 4 个 case ----
    wassing_cases = get_wassing_cases()

    # ---- 4. OOD 外推 ----
    ood_cases = get_ood_cases(seed=args.seed)

    # ---- 写入 CSV ----
    rows = []
    cid = 1

    # train
    for i in range(args.n_train):
        rows.append({
            'case_id': f'train_{cid:03d}',
            'split': 'train',
            'M_inf': round(float(train_phys[i, 0]), 5),
            'alpha_deg': round(float(train_phys[i, 1]), 4),
            'note': '',
        })
        cid += 1

    # val_wassing
    for label, M, a in wassing_cases:
        rows.append({
            'case_id': label,
            'split': 'val_wassing',
            'M_inf': M,
            'alpha_deg': a,
            'note': 'Wassing 2025 Table I',
        })

    # val_lhs
    for i in range(args.n_val_lhs):
        rows.append({
            'case_id': f'val_lhs_{i+1:03d}',
            'split': 'val_lhs',
            'M_inf': round(float(val_phys[i, 0]), 5),
            'alpha_deg': round(float(val_phys[i, 1]), 4),
            'note': '',
        })

    # test_ood
    for label, M, a in ood_cases:
        rows.append({
            'case_id': label,
            'split': 'test_ood',
            'M_inf': M,
            'alpha_deg': a,
            'note': 'out of training range',
        })

    # ---- 输出 ----
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = ['case_id', 'split', 'M_inf', 'alpha_deg', 'note']
    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ---- 统计输出 ----
    print(f"[OK] 写入 {args.output}")
    print(f"     共 {len(rows)} 个 case：")
    splits = {}
    for r in rows:
        splits[r['split']] = splits.get(r['split'], 0) + 1
    for s, n in splits.items():
        print(f"       {s}: {n}")

    # 训练集的覆盖性 sanity check
    print(f"\n[INFO] 训练集 (M, α) 覆盖性:")
    print(f"       M_inf  range: [{train_phys[:,0].min():.4f}, {train_phys[:,0].max():.4f}]")
    print(f"       alpha  range: [{train_phys[:,1].min():.4f}, {train_phys[:,1].max():.4f}]")
    print(f"       M_inf  mean : {train_phys[:,0].mean():.4f}")
    print(f"       alpha  mean : {train_phys[:,1].mean():.4f}")

    # 检查训练集中是否有点离 Wassing case 很近（数据泄漏风险）
    print(f"\n[CHECK] 训练集中离 Wassing test case 最近的距离:")
    for label, M, a in wassing_cases:
        dist = np.sqrt(
            ((train_phys[:, 0] - M) / (args.m_max - args.m_min))**2 +
            ((train_phys[:, 1] - a) / (args.alpha_max - args.alpha_min))**2
        )
        idx = int(np.argmin(dist))
        print(f"       {label} (M={M}, α={a}°): 最近点 train_{idx+1:03d} "
              f"(M={train_phys[idx,0]:.4f}, α={train_phys[idx,1]:.3f}°), "
              f"归一化距离={dist[idx]:.4f}")

    # 提示
    print(f"\n[NEXT] 可视化采样分布:")
    print(f"       python generate_lhs_samples.py --output samples_list.csv && \\")
    print(f"       python -c \"import pandas as pd, matplotlib.pyplot as plt; "
          f"df=pd.read_csv('samples_list.csv'); "
          f"plt.scatter(df['M_inf'], df['alpha_deg'], c=df['split'].astype('category').cat.codes); "
          f"plt.xlabel('M_inf'); plt.ylabel('alpha (deg)'); plt.savefig('samples_distribution.png')\"")


if __name__ == '__main__':
    main()
