"""
train_multiseed.py
==================
Multi-seed training wrapper. Runs train_main.py 3 times with different seeds
to estimate per-case RMSE variance.

Each run goes to ./run_seed{N}/ instead of overwriting ./run01/.

PREREQUISITE: train_main.py must accept these CLI arguments:
    --seed <int>   : random seed
    --output <path>: output directory (default './run01')

These already exist in the project's train_main.py — no patch needed.

Usage:
    python train_multiseed.py
    # or with explicit seeds:
    python train_multiseed.py --seeds 7 31 1337
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2024])
    parser.add_argument('--train_script', type=str, default='train_main.py')
    parser.add_argument('--force', action='store_true',
                        help='Re-train even if best_model.pt exists')
    args, extra_args = parser.parse_known_args()

    t_total = time.time()
    for seed in args.seeds:
        out_dir = Path(f'./run_seed{seed}')
        ckpt = out_dir / 'best_model.pt'
        if ckpt.exists() and not args.force:
            print(f'[SKIP] seed {seed}: {ckpt} already exists')
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / 'train.log'

        cmd = [sys.executable, args.train_script,
               '--seed', str(seed),
               '--output', str(out_dir)] + extra_args

        print(f'\n{"="*70}\n[SEED {seed}] starting | logging to {log_path}\n{"="*70}')
        print(f'  cmd: {" ".join(cmd)}')
        t0 = time.time()
        with open(log_path, 'w') as f:
            ret = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        if ret.returncode != 0:
            print(f'[FAIL] seed {seed} returned {ret.returncode}; tail of log:')
            tail = log_path.read_text().splitlines()[-30:]
            print('\n'.join(tail))
            sys.exit(1)
        print(f'[OK] seed {seed} in {dt:.1f} min | ckpt={ckpt}')

    print(f'\n=== All seeds trained in {(time.time()-t_total)/60:.1f} min ===')
    print('Next: python eval_multiseed.py')


if __name__ == '__main__':
    main()
