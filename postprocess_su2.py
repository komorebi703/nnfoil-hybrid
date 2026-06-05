"""
postprocess_su2.py
==================
把 134 个 SU2 VTU 文件转换为 PyTorch tensor，对齐到 PyTorch 求解器使用的网格。

工作原理（关键设计）：
- 求解器用 .x 网格文件（PLOT3D），节点排列 (Mn, Nn) = (400, 200)
- SU2 用 .su2 网格 → VTU 输出，80000 个节点的内部顺序未知
- 两个网格的物理坐标完全一致（同一个 NACA0012 几何）
- 用 KDTree 做物理坐标的严格匹配，构建 .x [i, j] → VTU index 的映射

输出节点数据形状 (Mn, Nn, ...) 对齐求解器的 xx, yy 形状 (Mn, Nn)：
- Mn = 400（周向节点数，i 方向，从尾缘 (0.5, 0) 出发逆时针）
- Nn = 200（法向节点数，j 方向，j=0 翼面，j=Nn-1 远场）

输出目录结构：
    data/processed/
    ├── meta.json
    ├── grid_info.pt           # 共享网格信息
    ├── train/
    │   ├── train_001.pt       # primitives (Mn, Nn, 4): (rho_h, u_h, v_h, p_h)
    │   ├── ...
    ├── val_wassing/  val_lhs/  test_ood/

使用：
    python postprocess_su2.py \\
        --data_root ../data \\
        --output ../data/processed \\
        --xfile ./mesh/NACA0012_400_200.x
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import vtk
from vtk.util import numpy_support as ns
from scipy.spatial import cKDTree


# ============ 无量纲化常数（Wassing-style，基于 SI 自由流条件） ============
P_INF = 101325.0
T_INF = 288.15
R_GAS = 287.058
RHO_INF = P_INF / (R_GAS * T_INF)         # ≈ 1.22498 kg/m^3
V_SCALE = float(np.sqrt(P_INF / RHO_INF)) # ≈ 287.5 m/s


def load_x_mesh(xfile_path: Path) -> np.ndarray:
    """
    读 PLOT3D .x 文件（按求解器 solver_runner.py L249-251 方式）。

    根据 .x 文件第 1 行 "400  200"：
        xxyy = np.loadtxt(...)         # shape (400, 400)
        xx = xxyy[0:half].T            # (Mn=400, Nn=200)
        yy = xxyy[half:].T             # (Mn=400, Nn=200)

    Returns:
        coords: (Mn, Nn, 2)  最后一维 (x, y)
    """
    xxyy = np.loadtxt(xfile_path, skiprows=1)
    half = round(xxyy.shape[0] / 2)
    xx = xxyy[0:half].T
    yy = xxyy[half:].T
    assert xx.shape == yy.shape, f"xx.shape={xx.shape} vs yy.shape={yy.shape}"
    return np.stack([xx, yy], axis=-1)


def read_vtu(vtu_path: Path) -> dict:
    """读取 SU2 VTU 文件"""
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(vtu_path))
    reader.Update()
    ugrid = reader.GetOutput()

    coords = ns.vtk_to_numpy(ugrid.GetPoints().GetData())[:, :2]
    pd = ugrid.GetPointData()
    velocity = ns.vtk_to_numpy(pd.GetArray('Velocity'))
    return {
        'coords': coords,
        'rho': ns.vtk_to_numpy(pd.GetArray('Density')),
        'u': velocity[:, 0],
        'v': velocity[:, 1],
        'p': ns.vtk_to_numpy(pd.GetArray('Pressure')),
        'mach': ns.vtk_to_numpy(pd.GetArray('Mach')),
        'cp': ns.vtk_to_numpy(pd.GetArray('Pressure_Coefficient')),
    }


def build_kdtree_mapping(x_coords: np.ndarray,
                         vtu_coords: np.ndarray,
                         tol: float = 1e-6) -> tuple:
    """
    用 KDTree 把 .x [i, j] 节点匹配到 VTU 索引。

    Args:
        x_coords:   (Mn, Nn, 2) 求解器网格节点
        vtu_coords: (N, 2) VTU 节点
        tol:        坐标匹配容忍（米）

    Returns:
        idx_map:    (Mn, Nn) VTU 索引
        max_dist:   最大匹配误差
    """
    Mn, Nn, _ = x_coords.shape
    x_flat = x_coords.reshape(-1, 2)

    print(f"  构建 KDTree（{vtu_coords.shape[0]} 个 VTU 节点）...")
    tree = cKDTree(vtu_coords)

    print(f"  查询 {x_flat.shape[0]} 个 .x 节点的最近邻...")
    distances, vtu_indices = tree.query(x_flat, k=1)

    max_dist = distances.max()
    mean_dist = distances.mean()
    print(f"  匹配误差: max={max_dist:.3e}, mean={mean_dist:.3e}")

    if max_dist > tol:
        print(f"  WARNING: 最大误差 {max_dist:.3e} > tol {tol:.3e}")
        worst = np.argmax(distances)
        i, j = worst // Nn, worst % Nn
        print(f"     最坏匹配: .x[i={i}, j={j}] = ({x_flat[worst, 0]:.6f}, {x_flat[worst, 1]:.6f})")
        print(f"               VTU[{vtu_indices[worst]}] = "
              f"({vtu_coords[vtu_indices[worst], 0]:.6f}, "
              f"{vtu_coords[vtu_indices[worst], 1]:.6f})")
    else:
        print(f"  [OK] 全部节点匹配在 tol={tol:.0e} 内")

    # 验证一一对应
    unique_vtu = np.unique(vtu_indices)
    if len(unique_vtu) != len(vtu_indices):
        print(f"  WARNING: 一对多匹配！{len(vtu_indices)} 查询 → {len(unique_vtu)} 唯一索引")
        # 找重复
        from collections import Counter
        dups = [v for v, c in Counter(vtu_indices).items() if c > 1]
        print(f"     重复 VTU 索引数: {len(dups)}")
    else:
        print(f"  [OK] 一一对应：{len(unique_vtu)} 唯一 VTU 节点")

    idx_map = vtu_indices.reshape(Mn, Nn)
    return idx_map, max_dist


def nondimensionalize(rho, u, v, p):
    return (rho / RHO_INF, u / V_SCALE, v / V_SCALE, p / P_INF)


def process_case(vtu_path: Path, idx_map: np.ndarray) -> dict:
    """单个 case：读 VTU → 用 idx_map 重排 → 无量纲化 → (Mn, Nn, 4)"""
    data = read_vtu(vtu_path)

    rho_2d = data['rho'][idx_map]
    u_2d = data['u'][idx_map]
    v_2d = data['v'][idx_map]
    p_2d = data['p'][idx_map]
    mach_2d = data['mach'][idx_map]
    cp_2d = data['cp'][idx_map]

    rho_h, u_h, v_h, p_h = nondimensionalize(rho_2d, u_2d, v_2d, p_2d)
    primitives = np.stack([rho_h, u_h, v_h, p_h], axis=-1).astype(np.float32)

    return {
        'primitives_nondim': primitives,
        'mach': mach_2d.astype(np.float32),
        'cp': cp_2d.astype(np.float32),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='../data')
    parser.add_argument('--output', type=str, default='../data/processed')
    parser.add_argument('--samples', type=str, default='samples_list.csv')
    parser.add_argument('--xfile', type=str, required=True,
                        help='求解器使用的 .x 网格文件绝对路径')
    parser.add_argument('--reference_case', type=str, default='wassing_a',
                        help='构建网格映射的参考 case')
    parser.add_argument('--tol', type=float, default=1e-6,
                        help='KDTree 坐标匹配容忍（米）')
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.output).resolve()
    xfile_path = Path(args.xfile).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- 1. 加载 .x 网格 ----
    print(f"[1/4] 加载 .x 网格: {xfile_path}")
    if not xfile_path.exists():
        print(f"      [ERROR] 文件不存在")
        sys.exit(1)
    x_coords = load_x_mesh(xfile_path)
    Mn, Nn = x_coords.shape[:2]
    print(f"      网格形状: ({Mn}, {Nn})  共 {Mn*Nn} 节点")
    print(f"      x range: [{x_coords[..., 0].min():.4f}, {x_coords[..., 0].max():.4f}]")
    print(f"      y range: [{x_coords[..., 1].min():.4f}, {x_coords[..., 1].max():.4f}]")

    print(f"\n      翼面 (j=0) 关键节点：")
    for i in [0, Mn // 4, Mn // 2, 3 * Mn // 4, Mn - 1]:
        print(f"         i={i:3d}: ({x_coords[i, 0, 0]:7.4f}, {x_coords[i, 0, 1]:7.4f})")

    # ---- 2. 构建映射 ----
    ref_split_candidates = ['val_wassing', 'train', 'val_lhs', 'test_ood']
    ref_vtu = None
    for split in ref_split_candidates:
        candidate = data_root / split / args.reference_case / f'flow_{args.reference_case}.vtu'
        if candidate.exists():
            ref_vtu = candidate
            break
    if ref_vtu is None:
        print(f"[ERROR] 找不到参考 case: {args.reference_case}")
        sys.exit(1)

    print(f"\n[2/4] 构建网格映射 (reference: {ref_vtu.name})")
    ref_data = read_vtu(ref_vtu)
    vtu_coords = ref_data['coords']
    print(f"      VTU 节点数: {vtu_coords.shape[0]}")

    idx_map, max_dist = build_kdtree_mapping(x_coords, vtu_coords, tol=args.tol)

    # 保存网格信息
    grid_info_path = out_root / 'grid_info.pt'
    torch.save({
        'x_coords': torch.from_numpy(x_coords).float(),
        'idx_map': torch.from_numpy(idx_map).long(),
        'Mn': Mn, 'Nn': Nn,
        'max_match_dist': float(max_dist),
        'note': 'x_coords[i, j] = (x, y); idx_map[i, j] = corresponding VTU index',
    }, grid_info_path)
    print(f"      网格信息保存: {grid_info_path}")

    # ---- 3. 批量处理 ----
    samples_path = Path(args.samples).resolve()
    with open(samples_path) as f:
        samples = list(csv.DictReader(f))

    print(f"\n[3/4] 批量后处理 {len(samples)} 个 case...")
    t_start = time.time()
    meta_records = []
    failed = []

    for i, s in enumerate(samples):
        cid = s['case_id']
        split = s['split']
        vtu_path = data_root / split / cid / f"flow_{cid}.vtu"

        if not vtu_path.exists():
            failed.append((cid, 'missing vtu'))
            continue

        try:
            result = process_case(vtu_path, idx_map)
            split_dir = out_root / split
            split_dir.mkdir(exist_ok=True)
            pt_path = split_dir / f"{cid}.pt"
            torch.save({
                'primitives': torch.from_numpy(result['primitives_nondim']),
                'mach': torch.from_numpy(result['mach']),
                'cp': torch.from_numpy(result['cp']),
                'M_inf': float(s['M_inf']),
                'alpha_deg': float(s['alpha_deg']),
                'case_id': cid,
                'split': split,
            }, pt_path)

            meta_records.append({
                'case_id': cid, 'split': split,
                'M_inf': float(s['M_inf']),
                'alpha_deg': float(s['alpha_deg']),
                'pt_path': str(pt_path.relative_to(out_root)),
                'mach_max': float(result['mach'].max()),
                'mach_min': float(result['mach'].min()),
                'cp_max': float(result['cp'].max()),
                'cp_min': float(result['cp'].min()),
            })

            if (i + 1) % 25 == 0 or i == 0:
                elapsed = time.time() - t_start
                print(f"      {i+1:3d}/{len(samples)} 完成 ({elapsed:.1f}s)")

        except Exception as e:
            failed.append((cid, str(e)))
            print(f"      [FAIL] {cid}: {e}")

    elapsed = time.time() - t_start
    print(f"\n[4/4] 写元数据 (后处理总耗时 {elapsed:.1f}s)")

    meta_path = out_root / 'meta.json'
    meta = {
        'n_cases': len(meta_records),
        'grid': {'Mn': Mn, 'Nn': Nn,
                 'note': 'Mn=circumferential nodes (i), Nn=radial nodes (j); j=0 is airfoil surface'},
        'normalization': {
            'P_inf': P_INF, 'T_inf': T_INF,
            'rho_inf': float(RHO_INF), 'V_scale': float(V_SCALE),
            'note': 'rho_h=rho/rho_inf; u_h, v_h = u, v / sqrt(P_inf/rho_inf); p_h=p/P_inf',
        },
        'kdtree_match': {
            'reference_case': args.reference_case,
            'max_dist': float(max_dist),
            'tol': args.tol,
        },
        'cases': meta_records,
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"      元数据写入: {meta_path}")

    print(f"\n{'='*60}")
    print(f"后处理完成: {len(meta_records)}/{len(samples)} 成功")
    if failed:
        print(f"\n失败 case ({len(failed)}):")
        for cid, reason in failed:
            print(f"  {cid}: {reason}")

    # 验证第一个 .pt
    print(f"\n[VERIFY] 加载第一个 .pt 文件:")
    if meta_records:
        first_path = out_root / meta_records[0]['pt_path']
        d = torch.load(first_path, weights_only=False)
        print(f"  {first_path.name}:")
        print(f"    primitives: {tuple(d['primitives'].shape)} dtype={d['primitives'].dtype}")
        print(f"    mach: {tuple(d['mach'].shape)}")
        print(f"    M_inf={d['M_inf']}, alpha_deg={d['alpha_deg']}")
        print(f"    primitives ranges:")
        for i, name in enumerate(['rho_h', 'u_h', 'v_h', 'p_h']):
            v = d['primitives'][..., i]
            print(f"      {name}: [{v.min().item():.4f}, {v.max().item():.4f}] mean={v.mean().item():.4f}")

    print(f"\n输出目录: {out_root}")


if __name__ == '__main__':
    main()
