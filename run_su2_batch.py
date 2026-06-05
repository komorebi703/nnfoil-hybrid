"""
run_su2_batch.py
================
批量运行 SU2 计算，每个 case 独立目录，支持多进程并行调度。

工作流程：
1. 读取 samples_list.csv
2. 为每个 case 创建独立目录 {data_root}/{split}/{case_id}/
3. 拷贝/链接网格文件 + 填充 cfg 模板
4. 启动 SU2_CFD 子进程
5. 监控收敛性，失败重试 1 次
6. 输出汇总报告

使用：
    # 先 dry run 检查（不实际跑 SU2）
    python run_su2_batch.py --dry_run --samples samples_list.csv

    # 单 case sanity check
    python run_su2_batch.py --samples samples_list.csv --filter wassing_a

    # 批量运行（128 核服务器推荐 32 并行）
    python run_su2_batch.py \\
        --samples samples_list.csv \\
        --mesh /path/to/NACA0012_su2.su2 \\
        --template su2_template.cfg \\
        --data_root ../data \\
        --max_workers 32 \\
        --timeout 600
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def load_samples(csv_path: Path, filter_pattern: str = None) -> list:
    """加载 samples_list.csv"""
    samples = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row['M_inf'] = float(row['M_inf'])
            row['alpha_deg'] = float(row['alpha_deg'])
            samples.append(row)

    if filter_pattern:
        samples = [s for s in samples if filter_pattern in s['case_id']]

    return samples


def render_cfg(template_text: str,
               mach: float,
               aoa: float,
               mesh_file: str,
               case_id: str) -> str:
    """填充 cfg 模板"""
    return template_text.format(
        MACH_NUMBER=f'{mach:.5f}',
        AOA=f'{aoa:.4f}',
        MESH_FILE=mesh_file,
        CASE_ID=case_id,
    )


def setup_case_dir(case: dict,
                   data_root: Path,
                   mesh_path: Path,
                   template_text: str,
                   mesh_mode: str = 'symlink') -> Path:
    """
    为单个 case 创建工作目录并准备所需文件。
    mesh_mode: 'symlink' 用符号链接, 'copy' 拷贝, 'skip' 跳过（dry_run 用）
    返回 case 工作目录路径。
    """
    case_dir = data_root / case['split'] / case['case_id']
    case_dir.mkdir(parents=True, exist_ok=True)

    # 网格文件处理
    if mesh_mode != 'skip':
        mesh_link = case_dir / mesh_path.name
        if mesh_mode == 'symlink':
            # 重新创建链接（防止已存在的指向错位置）
            if mesh_link.exists() or mesh_link.is_symlink():
                mesh_link.unlink()
            mesh_link.symlink_to(mesh_path.resolve())
        elif mesh_mode == 'copy':
            if not mesh_link.exists():
                shutil.copy2(mesh_path, mesh_link)

    # 渲染 cfg
    cfg_text = render_cfg(
        template_text,
        mach=case['M_inf'],
        aoa=case['alpha_deg'],
        mesh_file=mesh_path.name,  # 同目录引用
        case_id=case['case_id'],
    )
    cfg_path = case_dir / f"{case['case_id']}.cfg"
    cfg_path.write_text(cfg_text, encoding='utf-8')

    # 写 metadata（NN 训练时需要查询 M、alpha）
    meta = {
        'case_id': case['case_id'],
        'split': case['split'],
        'M_inf': case['M_inf'],
        'alpha_deg': case['alpha_deg'],
        'note': case.get('note', ''),
    }
    (case_dir / 'meta.json').write_text(
        json.dumps(meta, indent=2), encoding='utf-8'
    )

    return case_dir


def parse_history(case_dir: Path, case_id: str) -> dict:
    """
    解析 SU2 输出的 history_{case_id}.csv（或 .dat）来判断收敛性
    返回末态信息：迭代步数、最终残差、Cl、Cd
    """
    candidates = [
        case_dir / f"history_{case_id}.csv",
        case_dir / f"history_{case_id}.dat",
    ]
    history_file = None
    for c in candidates:
        if c.exists():
            history_file = c
            break
    if history_file is None:
        return {'parsed': False, 'reason': 'history file not found'}

    try:
        # 读最后一行（即末态）
        with open(history_file, 'r', encoding='utf-8') as f:
            lines = [l.strip() for l in f if l.strip()]
        if len(lines) < 2:
            return {'parsed': False, 'reason': 'history empty'}

        header = lines[0].replace('"', '').split(',')
        last = lines[-1].split(',')

        result = {'parsed': True, 'n_iter': len(lines) - 1}
        for key in ['"Inner_Iter"', 'Inner_Iter',
                    '"rms[Rho]"', 'rms[Rho]',
                    '"CL"', 'CL', '"CD"', 'CD']:
            for h_idx, h in enumerate(header):
                if h.strip().strip('"') == key.strip().strip('"'):
                    if h_idx < len(last):
                        try:
                            result[key.strip().strip('"')] = float(last[h_idx])
                        except ValueError:
                            pass
        return result
    except Exception as e:
        return {'parsed': False, 'reason': str(e)}


def run_single_case(args_tuple) -> dict:
    """
    运行单个 case 的 SU2 计算（在子进程中执行）。
    返回结果字典。
    """
    (case, data_root_str, mesh_path_str, template_text,
     su2_cmd, timeout, retry) = args_tuple

    data_root = Path(data_root_str)
    mesh_path = Path(mesh_path_str)
    case_id = case['case_id']
    t0 = time.time()

    try:
        case_dir = setup_case_dir(case, data_root, mesh_path, template_text)
        cfg_name = f"{case_id}.cfg"

        # 调用 SU2_CFD
        # 关键：限制每个 SU2 子进程为单线程，避免 N 并行进程 × M 线程 = N*M 线程爆炸
        # 这是 SU2 conda 包（含 OpenMPI/OMP）在多核机器上的常见坑
        sub_env = os.environ.copy()
        sub_env['OMP_NUM_THREADS'] = '1'
        sub_env['OPENBLAS_NUM_THREADS'] = '1'
        sub_env['MKL_NUM_THREADS'] = '1'

        log_path = case_dir / f"{case_id}.log"
        attempts = 0
        last_returncode = None
        while attempts <= retry:
            attempts += 1
            with open(log_path, 'w') as logf:
                try:
                    proc = subprocess.run(
                        [su2_cmd, cfg_name],
                        cwd=case_dir,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        env=sub_env,
                    )
                    last_returncode = proc.returncode
                    if proc.returncode == 0:
                        break
                except subprocess.TimeoutExpired:
                    last_returncode = -1
                    logf.write(f"\n[TIMEOUT after {timeout}s]\n")

        elapsed = time.time() - t0
        history = parse_history(case_dir, case_id)

        # 检查输出文件
        vtu_files = list(case_dir.glob(f"flow_{case_id}*.vtu"))
        surface_files = list(case_dir.glob(f"surface_{case_id}*.csv"))
        has_output = len(vtu_files) > 0

        ok = (last_returncode == 0) and has_output

        return {
            'case_id': case_id,
            'split': case['split'],
            'M_inf': case['M_inf'],
            'alpha_deg': case['alpha_deg'],
            'success': ok,
            'attempts': attempts,
            'returncode': last_returncode,
            'elapsed_s': round(elapsed, 1),
            'has_vtu': has_output,
            'history': history,
            'case_dir': str(case_dir),
        }
    except Exception as e:
        elapsed = time.time() - t0
        return {
            'case_id': case_id,
            'split': case['split'],
            'M_inf': case['M_inf'],
            'alpha_deg': case['alpha_deg'],
            'success': False,
            'attempts': 0,
            'returncode': None,
            'elapsed_s': round(elapsed, 1),
            'error': str(e),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=str, default='samples_list.csv',
                        help='samples_list.csv 路径')
    parser.add_argument('--mesh', type=str, required=False,
                        default='NACA0012_su2.su2',
                        help='SU2 网格文件绝对路径')
    parser.add_argument('--template', type=str, default='su2_template.cfg',
                        help='cfg 模板路径')
    parser.add_argument('--data_root', type=str, default='../data',
                        help='输出数据根目录')
    parser.add_argument('--su2_cmd', type=str, default='SU2_CFD',
                        help='SU2 可执行命令（默认 SU2_CFD）')
    parser.add_argument('--max_workers', type=int, default=32,
                        help='并行进程数（128 核服务器推荐 32）')
    parser.add_argument('--timeout', type=int, default=600,
                        help='单 case 超时秒数')
    parser.add_argument('--retry', type=int, default=1,
                        help='失败重试次数')
    parser.add_argument('--filter', type=str, default=None,
                        help='只跑 case_id 包含此模式的 case，如 "wassing_a"')
    parser.add_argument('--dry_run', action='store_true',
                        help='只准备目录和 cfg，不实际调用 SU2')
    parser.add_argument('--report', type=str, default='batch_report.csv',
                        help='输出报告 CSV')
    args = parser.parse_args()

    # ---- 路径 ----
    samples_path = Path(args.samples).resolve()
    mesh_path = Path(args.mesh).resolve()
    template_path = Path(args.template).resolve()
    data_root = Path(args.data_root).resolve()

    # ---- 加载 ----
    if not samples_path.exists():
        print(f"[ERROR] samples 文件不存在: {samples_path}")
        sys.exit(1)
    if not template_path.exists():
        print(f"[ERROR] template 文件不存在: {template_path}")
        sys.exit(1)
    if not args.dry_run and not mesh_path.exists():
        print(f"[ERROR] 网格文件不存在: {mesh_path}")
        print(f"        如果 dry_run，可忽略此错误，加 --dry_run")
        sys.exit(1)

    samples = load_samples(samples_path, filter_pattern=args.filter)
    template_text = template_path.read_text(encoding='utf-8')

    print(f"[INFO] 加载 {len(samples)} 个 case")
    print(f"       网格文件: {mesh_path}")
    print(f"       模板:     {template_path}")
    print(f"       输出根目录: {data_root}")
    print(f"       SU2 命令:  {args.su2_cmd}")
    print(f"       并行进程数: {args.max_workers}")
    print(f"       单 case 超时: {args.timeout}s")
    print()

    if args.dry_run:
        # 只准备目录和 cfg，不操作网格文件（mesh_path 可能不存在）
        print("[DRY RUN] 只创建目录和 cfg，不调用 SU2")
        for case in samples:
            case_dir = setup_case_dir(case, data_root, mesh_path, template_text,
                                      mesh_mode='skip')
            print(f"   {case['case_id']:20s} -> {case_dir}")
        print(f"\n[DRY RUN] 完成。检查目录后用真实运行：去掉 --dry_run")
        return

    # ---- 并行执行 ----
    print(f"[INFO] 开始批量计算...")
    t_start = time.time()
    results = []
    n_done = 0
    n_total = len(samples)

    task_args = [
        (case, str(data_root), str(mesh_path), template_text,
         args.su2_cmd, args.timeout, args.retry)
        for case in samples
    ]

    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_case = {
            executor.submit(run_single_case, ta): ta[0]['case_id']
            for ta in task_args
        }
        for fut in as_completed(future_to_case):
            cid = future_to_case[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {'case_id': cid, 'success': False, 'error': str(e)}
            results.append(res)
            n_done += 1
            elapsed = time.time() - t_start
            avg = elapsed / n_done
            eta = avg * (n_total - n_done)
            status = '[OK] ' if res.get('success') else '[FAIL]'
            print(f"  {status} {n_done:3d}/{n_total} {cid:20s} "
                  f"({res.get('elapsed_s', 0):.0f}s) "
                  f"ETA={eta/60:.1f}min")

    total_elapsed = time.time() - t_start
    n_ok = sum(1 for r in results if r.get('success'))
    n_fail = n_total - n_ok

    print()
    print("=" * 70)
    print(f"批量计算完成: {n_ok}/{n_total} 成功，耗时 {total_elapsed/60:.1f} 分钟")
    print("=" * 70)

    # 失败 case 详情
    if n_fail > 0:
        print(f"\n[FAIL] 失败的 {n_fail} 个 case:")
        for r in results:
            if not r.get('success'):
                print(f"  {r['case_id']:20s} M={r.get('M_inf'):.4f} "
                      f"α={r.get('alpha_deg'):.3f}° "
                      f"rc={r.get('returncode')} "
                      f"err={r.get('error', 'N/A')}")

    # 保存报告
    fieldnames = ['case_id', 'split', 'M_inf', 'alpha_deg', 'success',
                  'attempts', 'returncode', 'elapsed_s',
                  'final_rms_rho', 'final_CL', 'final_CD', 'n_iter']
    rows = []
    for r in results:
        h = r.get('history', {}) or {}
        rows.append({
            'case_id': r.get('case_id'),
            'split': r.get('split'),
            'M_inf': r.get('M_inf'),
            'alpha_deg': r.get('alpha_deg'),
            'success': r.get('success'),
            'attempts': r.get('attempts'),
            'returncode': r.get('returncode'),
            'elapsed_s': r.get('elapsed_s'),
            'final_rms_rho': h.get('rms[Rho]'),
            'final_CL': h.get('CL'),
            'final_CD': h.get('CD'),
            'n_iter': h.get('n_iter'),
        })

    with open(args.report, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] 报告写入 {args.report}")


if __name__ == '__main__':
    main()
