"""
eval_multiseed.py
=================
Evaluates the multi-seed trained models and reports per-case mean ± std.

Evaluation set:
  - val_wassing: wassing_a, wassing_b, wassing_c, wassing_d (4 cases)
  - test_ood representative: ood_highM_2, ood_highA_2, ood_lowM_2 (3 cases)
    (one from each OOD regime: strong-shock, high-α, subsonic)

Outputs:
  - Console table with per-case mean, std, CV%
  - JSON file with all per-seed RMSEs
  - LaTeX-ready table fragment
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dataset import ParametricFlowDataset
from model import ParametricFlowNet


EVAL_CASES = {
    'val_wassing': ['wassing_a', 'wassing_b', 'wassing_c', 'wassing_d'],
    'test_ood':    ['ood_highM_2', 'ood_highA_2', 'ood_lowM_2'],
}


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, weights_only=False, map_location=device)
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
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


def evaluate_one_case(model, sample):
    """Field RMSE + wall Cp L2 error."""
    with torch.no_grad():
        pred = model(sample['params'].unsqueeze(0),
                     sample['coords'],
                     params_raw=sample['params_raw'].unsqueeze(0))[0]
    rmse = torch.sqrt(((pred - sample['primitives'])**2).mean()).item()
    
    # Wall Cp error: extract j=0 row from cp, compare to truth
    M_inf = sample['params_raw'][0].item()
    gamma = 1.4
    p_pred_wall = pred[:, 0, 3]
    cp_pred_wall = (p_pred_wall - 1.0) / (0.5 * gamma * M_inf**2)
    cp_truth_wall = sample['cp'][:, 0]
    cp_wall_err = torch.sqrt(((cp_pred_wall - cp_truth_wall)**2).mean()).item()
    
    return {'rmse_total': rmse, 'cp_wall_L2': cp_wall_err}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2024])
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--include_original', action='store_true',
                        help='Also include ./run01/best_model.pt as one of the seeds')
    parser.add_argument('--output', type=str, default='./multiseed_eval.json')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # ---- discover checkpoints ----
    ckpts = []
    if args.include_original:
        p = Path('./run01/best_model.pt')
        if p.exists():
            ckpts.append(('orig', p))
    for s in args.seeds:
        p = Path(f'./run_seed{s}/best_model.pt')
        if p.exists():
            ckpts.append((f'seed{s}', p))

    if not ckpts:
        print('[ERR] no checkpoints found. Run train_multiseed.py first.')
        sys.exit(1)

    print(f'Found {len(ckpts)} checkpoints:')
    for lbl, p in ckpts:
        print(f'  {lbl}: {p}')

    # ---- load datasets ----
    datasets = {split: ParametricFlowDataset(args.processed_root,
                                              split=split, device=args.device)
                for split in EVAL_CASES}

    # ---- evaluate ----
    # results[case_id][label] = {'rmse_total': ..., 'cp_wall_L2': ...}
    results = {cid: {} for cids in EVAL_CASES.values() for cid in cids}

    for lbl, ckpt_path in ckpts:
        print(f'\n[{lbl}] evaluating...')
        model = load_model(ckpt_path, args.device)
        for split, case_ids in EVAL_CASES.items():
            ds = datasets[split]
            for cid in case_ids:
                idx = ds.case_ids.index(cid)
                sample = ds[idx]
                m = evaluate_one_case(model, sample)
                results[cid][lbl] = m
                print(f'  {cid}: RMSE={m["rmse_total"]:.4e}  '
                      f'Cp_wall_L2={m["cp_wall_L2"]:.4e}')

    # ---- aggregate: mean ± std per case ----
    print(f'\n{"="*88}')
    print(f'{"case":<18} {"mean RMSE":<14} {"std":<12} {"CV %":<8} '
          f'{"mean Cp_w":<14} {"std":<10} {"N":<3}')
    print('-' * 88)

    summary = {}
    for cid, lbl_dict in results.items():
        rmses = np.array([v['rmse_total'] for v in lbl_dict.values()])
        cps   = np.array([v['cp_wall_L2'] for v in lbl_dict.values()])
        m_rmse, s_rmse = rmses.mean(), rmses.std(ddof=1) if len(rmses) > 1 else 0.0
        m_cp, s_cp = cps.mean(), cps.std(ddof=1) if len(cps) > 1 else 0.0
        cv = s_rmse / m_rmse * 100 if m_rmse > 0 else 0
        N = len(rmses)
        summary[cid] = {
            'N': N,
            'rmse_mean': float(m_rmse), 'rmse_std': float(s_rmse), 'rmse_cv_percent': float(cv),
            'cp_wall_mean': float(m_cp), 'cp_wall_std': float(s_cp),
            'per_seed': {k: {kk: float(vv) for kk, vv in v.items()}
                         for k, v in lbl_dict.items()},
        }
        print(f'{cid:<18} {m_rmse:.4e}     {s_rmse:.2e}    {cv:<7.2f} '
              f'{m_cp:.4e}     {s_cp:.2e}  {N:<3}')

    # ---- save JSON ----
    Path(args.output).write_text(json.dumps(summary, indent=2))
    print(f'\nsaved {args.output}')

    # ---- LaTeX fragment ----
    tex_path = Path(args.output).with_suffix('.tex')
    with open(tex_path, 'w') as f:
        f.write('% multi-seed RMSE table (auto-generated by eval_multiseed.py)\n')
        f.write('% format: case & M & alpha & RMSE_mean ± std & Cp_wall_L2 ± std\n')
        f.write('\\begin{tabular}{lccc}\n\\toprule\n')
        f.write('Case & RMSE (mean $\\pm$ std) & $\\Delta C_{p,\\rm wall}$ '
                '(mean $\\pm$ std) & N \\\\\n\\midrule\n')
        for cid, s in summary.items():
            f.write(f'{cid.replace("_", "\\_")} & ')
            f.write(f'${s["rmse_mean"]:.2e} \\pm {s["rmse_std"]:.1e}$ & ')
            f.write(f'${s["cp_wall_mean"]:.2e} \\pm {s["cp_wall_std"]:.1e}$ & ')
            f.write(f'{s["N"]} \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f'saved {tex_path} (LaTeX fragment)')


if __name__ == '__main__':
    main()
