"""
rerun_failed.py
================
从 batch_report.csv 中筛出失败的 case，单独重跑。
保留之前成功的 case 不变（不浪费已有的计算）。

使用：
    python rerun_failed.py \\
        --report batch_report.csv \\
        --samples samples_list.csv \\
        --mesh /path/to/NACA0012_su2.su2 \\
        --template su2_template.cfg \\
        --data_root ../data \\
        --max_workers 16 \\
        --timeout 1200 \\
        --su2_cmd $(which SU2_CFD)
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

# 复用 run_su2_batch.py 的核心函数
sys.path.insert(0, str(Path(__file__).parent))
from run_su2_batch import (
    load_samples, render_cfg, setup_case_dir,
    parse_history, run_single_case
)
from concurrent.futures import ProcessPoolExecutor, as_completed
import time


def get_failed_case_ids(report_path: Path) -> set:
    """从 batch_report.csv 提取失败的 case_id"""
    failed = set()
    with open(report_path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row.get('success', '').strip() != 'True':
                failed.add(row['case_id'])
    return failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=str, required=True,
                        help='之前批量运行的 batch_report.csv')
    parser.add_argument('--samples', type=str, default='samples_list.csv')
    parser.add_argument('--mesh', type=str, required=True)
    parser.add_argument('--template', type=str, default='su2_template.cfg')
    parser.add_argument('--data_root', type=str, default='../data')
    parser.add_argument('--su2_cmd', type=str, default='SU2_CFD')
    parser.add_argument('--max_workers', type=int, default=16,
                        help='重跑用的并行数（建议比首次少一半，避免再次震荡）')
    parser.add_argument('--timeout', type=int, default=1200)
    parser.add_argument('--retry', type=int, default=1)
    parser.add_argument('--report_out', type=str, default='rerun_report.csv')
    parser.add_argument('--clean_old', action='store_true',
                        help='重跑前删除失败 case 的旧目录（推荐）')
    args = parser.parse_args()

    report_path = Path(args.report).resolve()
    samples_path = Path(args.samples).resolve()
    mesh_path = Path(args.mesh).resolve()
    template_path = Path(args.template).resolve()
    data_root = Path(args.data_root).resolve()

    # 1. 找出失败 case
    failed_ids = get_failed_case_ids(report_path)
    print(f"[INFO] 从 {report_path.name} 找到 {len(failed_ids)} 个失败 case")

    # 2. 从 samples 加载这些 case 的参数
    all_samples = load_samples(samples_path)
    failed_samples = [s for s in all_samples if s['case_id'] in failed_ids]
    print(f"[INFO] 准备重跑 {len(failed_samples)} 个 case")
    print(f"       参数范围: M ∈ [{min(s['M_inf'] for s in failed_samples):.4f}, "
          f"{max(s['M_inf'] for s in failed_samples):.4f}]")
    print(f"                α ∈ [{min(s['alpha_deg'] for s in failed_samples):.3f}°, "
          f"{max(s['alpha_deg'] for s in failed_samples):.3f}°]")

    template_text = template_path.read_text(encoding='utf-8')

    # 3. 清理旧目录（防止旧的 history/log 文件混淆）
    if args.clean_old:
        print(f"[INFO] 清理失败 case 的旧目录...")
        for case in failed_samples:
            case_dir = data_root / case['split'] / case['case_id']
            if case_dir.exists():
                shutil.rmtree(case_dir)
                print(f"   删除 {case_dir}")

    # 4. 并行重跑
    print(f"\n[INFO] 开始重跑（并行 {args.max_workers} 进程）...")
    t_start = time.time()

    task_args = [
        (case, str(data_root), str(mesh_path), template_text,
         args.su2_cmd, args.timeout, args.retry)
        for case in failed_samples
    ]

    results = []
    n_done = 0
    n_total = len(failed_samples)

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
    print(f"重跑完成: {n_ok}/{n_total} 成功，耗时 {total_elapsed/60:.1f} 分钟")
    print("=" * 70)

    if n_fail > 0:
        print(f"\n[FAIL] 仍然失败的 {n_fail} 个 case:")
        for r in results:
            if not r.get('success'):
                print(f"  {r['case_id']:20s} M={r.get('M_inf'):.4f} "
                      f"α={r.get('alpha_deg'):.3f}° "
                      f"rc={r.get('returncode')}")

    # 写 rerun 报告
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

    with open(args.report_out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[OK] 重跑报告写入 {args.report_out}")

    # 最终汇总
    print(f"\n[SUMMARY] 整体进度:")
    n_first_ok = 134 - len(failed_ids)
    n_total_ok = n_first_ok + n_ok
    print(f"  首次批量成功: {n_first_ok}/134")
    print(f"  重跑成功:     {n_ok}/{len(failed_ids)}")
    print(f"  当前总成功:   {n_total_ok}/134 ({100*n_total_ok/134:.1f}%)")


if __name__ == '__main__':
    main()
