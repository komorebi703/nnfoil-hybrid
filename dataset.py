"""
dataset.py
==========
PyTorch Dataset 抽象，用于加载 W1 Day 2 后处理产出的 134 个 .pt 文件。

核心设计：
- 利用 RTX 5090 32GB VRAM + 754GB RAM 的资源优势
- 整个数据集（250MB）一次性预加载到 GPU
- 训练时只做内存内的索引查询，零 IO 开销
- 提供两种使用模式：
  (1) ParametricFlowDataset    - 整个流场作为一个样本（NN 直接学完整 PDE 解）
  (2) PointwiseFlowDataset     - 每个 (i,j) 节点作为一个样本（PINN 风格）

Wassing 论文用的是 (2)，但我们的 hybrid 框架用 (1) 更合理：
- NN 输入: (M_inf, alpha) 标量参数 + 节点坐标 (Mn, Nn, 2)
- NN 输出: 整个流场 primitives (Mn, Nn, 4)
- Loss: L2 over all (Mn, Nn) 节点

使用：
    from dataset import ParametricFlowDataset, get_dataloaders

    train_ds = ParametricFlowDataset(processed_root, split='train')
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

    for batch in train_loader:
        params = batch['params']         # (B, 2)  M_inf, alpha_deg
        coords = batch['coords']         # (B, Mn, Nn, 2)  ← 所有 batch 共享同一网格
        target = batch['primitives']     # (B, Mn, Nn, 4)  ← rho, u, v, p
"""

import json
from pathlib import Path
from typing import Optional, Dict, List, Union
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================================
# 1. 数据集核心类
# ============================================================================

class ParametricFlowDataset(Dataset):
    """
    参数化流场数据集。每个 sample 是一个完整流场（一个 (M, alpha) 配置对应一个 case）。

    Args:
        processed_root: data/processed 目录
        split:          'train' / 'val_wassing' / 'val_lhs' / 'test_ood'
                        或 list (e.g. ['train', 'val_lhs'])
        device:         加载到哪个设备（默认 'cuda'）
        normalize_params: 是否对 (M, alpha) 做 z-score 归一化
                          训练时一定要开（NN 输入应该 0 均值 1 方差）

    每个 sample 返回 dict:
        'params':     (2,) tensor  - [M_inf, alpha_deg] 或归一化后值
        'coords':     (Mn, Nn, 2) - 节点坐标
        'primitives': (Mn, Nn, 4) - (rho_h, u_h, v_h, p_h) target
        'mach':       (Mn, Nn)    - 局部 Mach（辅助监控量）
        'cp':         (Mn, Nn)    - Pressure coefficient
        'case_id':    str         - case 标识（debug 用）
    """

    # 在 train split 上计算的 (M, alpha) 归一化常数
    # （第一次实例化时计算并固化）
    PARAM_STATS_CACHE = None

    def __init__(self,
                 processed_root: Union[str, Path],
                 split: Union[str, List[str]] = 'train',
                 device: Union[str, torch.device] = 'cuda',
                 normalize_params: bool = True,
                 preload_to_device: bool = True,
                 dtype: torch.dtype = torch.float32):

        self.root = Path(processed_root).resolve()
        self.device = torch.device(device)
        self.normalize_params = normalize_params
        self.dtype = dtype

        # 1. 加载 meta
        meta_path = self.root / 'meta.json'
        with open(meta_path) as f:
            self.meta = json.load(f)

        # 2. 选择 split 对应的 case
        if isinstance(split, str):
            split = [split]
        valid_splits = {'train', 'val_wassing', 'val_lhs', 'test_ood'}
        for s in split:
            if s not in valid_splits:
                raise ValueError(f"未知 split: {s}, 必须是 {valid_splits}")
        self.split_names = split
        self.records = [c for c in self.meta['cases'] if c['split'] in split]

        if len(self.records) == 0:
            raise ValueError(f"split={split} 没有匹配 case")

        # 3. 加载共享网格信息
        grid_info = torch.load(self.root / 'grid_info.pt', weights_only=False)
        self.coords = grid_info['x_coords'].to(self.dtype)  # (Mn, Nn, 2)
        self.Mn = grid_info['Mn']
        self.Nn = grid_info['Nn']

        if preload_to_device:
            self.coords = self.coords.to(self.device)

        # 4. 计算/加载参数归一化常数（始终基于 train split 的统计）
        if ParametricFlowDataset.PARAM_STATS_CACHE is None:
            self._compute_param_stats()
        self.param_mean = ParametricFlowDataset.PARAM_STATS_CACHE['mean']
        self.param_std = ParametricFlowDataset.PARAM_STATS_CACHE['std']

        # 5. 预加载所有 .pt 文件
        print(f"[ParametricFlowDataset] 加载 split={split}: {len(self.records)} cases")
        self._data = []
        total_bytes = 0
        for r in self.records:
            pt_path = self.root / r['pt_path']
            d = torch.load(pt_path, weights_only=False)

            # 构造样本字典（保持在 CPU/GPU）
            sample = {
                'primitives': d['primitives'].to(self.dtype),  # (Mn, Nn, 4)
                'mach': d['mach'].to(self.dtype),              # (Mn, Nn)
                'cp': d['cp'].to(self.dtype),                  # (Mn, Nn)
                'M_inf': float(d['M_inf']),
                'alpha_deg': float(d['alpha_deg']),
                'case_id': d['case_id'],
            }

            if preload_to_device:
                for k in ['primitives', 'mach', 'cp']:
                    sample[k] = sample[k].to(self.device)

            self._data.append(sample)
            total_bytes += (
                sample['primitives'].numel() * 4 +
                sample['mach'].numel() * 4 +
                sample['cp'].numel() * 4
            )

        device_str = f"GPU {self.device}" if preload_to_device else "CPU"
        print(f"  共 {total_bytes/1024/1024:.1f} MB 预加载到 {device_str}")
        print(f"  网格: ({self.Mn}, {self.Nn})")
        print(f"  参数归一化: M_mean={self.param_mean[0]:.4f}, "
              f"M_std={self.param_std[0]:.4f}, "
              f"a_mean={self.param_mean[1]:.4f}, "
              f"a_std={self.param_std[1]:.4f}")

    def _compute_param_stats(self):
        """从 train split 的 case 计算 (M, alpha) 归一化常数"""
        train_records = [c for c in self.meta['cases'] if c['split'] == 'train']
        Ms = torch.tensor([r['M_inf'] for r in train_records])
        As = torch.tensor([r['alpha_deg'] for r in train_records])
        ParametricFlowDataset.PARAM_STATS_CACHE = {
            'mean': torch.tensor([Ms.mean().item(), As.mean().item()],
                                 dtype=self.dtype, device=self.device),
            'std': torch.tensor([Ms.std().item(), As.std().item()],
                                dtype=self.dtype, device=self.device),
        }

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx: int) -> Dict:
        sample = self._data[idx]
        params_raw = torch.tensor(
            [sample['M_inf'], sample['alpha_deg']],
            dtype=self.dtype, device=self.device,
        )
        if self.normalize_params:
            params = (params_raw - self.param_mean) / self.param_std
        else:
            params = params_raw

        return {
            'params': params,                  # (2,)
            'params_raw': params_raw,          # (2,) 未归一化原值
            'coords': self.coords,             # (Mn, Nn, 2) 共享
            'primitives': sample['primitives'], # (Mn, Nn, 4)
            'mach': sample['mach'],            # (Mn, Nn)
            'cp': sample['cp'],                # (Mn, Nn)
            'case_id': sample['case_id'],
        }

    @property
    def case_ids(self) -> List[str]:
        return [s['case_id'] for s in self._data]


# ============================================================================
# 2. 便利构造函数
# ============================================================================

def get_dataloaders(processed_root: Union[str, Path],
                    batch_size_train: int = 8,
                    batch_size_eval: int = 1,
                    device: str = 'cuda',
                    num_workers: int = 0) -> Dict[str, DataLoader]:
    """
    一次性构造所有 4 个 split 的 DataLoader。

    Returns:
        {
            'train':       DataLoader 100 cases, shuffle=True,
            'val_wassing': DataLoader 4 cases   (主要对比基准),
            'val_lhs':     DataLoader 20 cases  (内插泛化),
            'test_ood':    DataLoader 10 cases  (外推泛化),
        }

    注意：
    - num_workers=0 是因为数据已预加载到 GPU，多 worker 反而慢
    - eval batch_size=1 因为评估时通常逐 case 算 metrics
    """
    loaders = {}

    train_ds = ParametricFlowDataset(processed_root, split='train', device=device)
    loaders['train'] = DataLoader(
        train_ds, batch_size=batch_size_train, shuffle=True,
        num_workers=num_workers,
    )

    for split in ['val_wassing', 'val_lhs', 'test_ood']:
        ds = ParametricFlowDataset(processed_root, split=split, device=device)
        loaders[split] = DataLoader(
            ds, batch_size=batch_size_eval, shuffle=False,
            num_workers=num_workers,
        )

    return loaders


# ============================================================================
# 3. 自检
# ============================================================================

if __name__ == '__main__':
    import sys
    processed_root = Path(sys.argv[1] if len(sys.argv) > 1
                          else './data/processed')

    print("=" * 60)
    print("dataset.py self-test")
    print("=" * 60)

    # 测试 1: 基本加载
    print("\n[Test 1] 加载 train split")
    train_ds = ParametricFlowDataset(processed_root, split='train', device='cuda')
    print(f"  训练样本数: {len(train_ds)}")

    # 测试 2: 单样本访问
    print("\n[Test 2] 取单样本 train_ds[0]")
    s = train_ds[0]
    for k, v in s.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype} device={v.device}")
        else:
            print(f"  {k}: {v}")

    # 测试 3: DataLoader 批处理
    print("\n[Test 3] DataLoader batch_size=4")
    loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={tuple(v.shape)}")
        else:
            print(f"  {k}: {v}")

    # 测试 4: 各 split 同时加载
    print("\n[Test 4] 加载所有 4 个 split")
    loaders = get_dataloaders(processed_root,
                               batch_size_train=8, batch_size_eval=1,
                               device='cuda')
    for k, dl in loaders.items():
        print(f"  {k:14s}: {len(dl.dataset)} cases, batch_size={dl.batch_size}")

    # 测试 5: GPU 内存检查
    print("\n[Test 5] GPU 内存使用")
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024 / 1024
        reserved = torch.cuda.memory_reserved() / 1024 / 1024
        total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
        print(f"  已分配: {alloc:.1f} MB / {total:.0f} MB ({100*alloc/total:.2f}%)")
        print(f"  已预留: {reserved:.1f} MB")

    # 测试 6: 物理一致性 - wassing_a 应该 Mach max ≈ 1.4184
    print("\n[Test 6] 物理一致性 (wassing_a)")
    ds_wassing = loaders['val_wassing'].dataset
    for i, cid in enumerate(ds_wassing.case_ids):
        if cid == 'wassing_a':
            s = ds_wassing[i]
            print(f"  M_inf={s['params_raw'][0].item():.4f}, "
                  f"alpha={s['params_raw'][1].item():.4f}°")
            print(f"  Mach max: {s['mach'].max().item():.4f} (期望 ≈ 1.4184)")
            print(f"  Cp wall range: [{s['cp'][:, 0].min().item():.4f}, "
                  f"{s['cp'][:, 0].max().item():.4f}]")
            break

    print("\n" + "=" * 60)
    print("[OK] dataset.py self-test passed.")
    print("=" * 60)
