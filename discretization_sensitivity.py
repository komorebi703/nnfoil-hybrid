"""
discretization_sensitivity.py
==============================
Quantifies how much of the "FS-converged solver vs NN-only" RMSE gap is
attributable to specific numerical components (limiter / order of accuracy).

For wassing_a (M=0.7, α=4°), runs FS-init solver to K=10000 under 3 configs:
    1. HLLC + MUSCL + vanAlbada limiter   (baseline; current paper Figure 5 blue line)
    2. HLLC + MUSCL + minmod limiter      (more dissipative limiter)
    3. HLLC + 1st-order (no MUSCL)        (lower-order reference)

Also reports NN-only for context.

NOTE: solver_runner.run_solver already accepts `limiter_fn=<callable>` (see
solver_core.muscl_reconstruct_edge_with_limiter for the call site). We
define minmod_limiter below with the same (a, b) signature as the default
van_albada_limiter, so NO patching of solver_runner.py / solver_core.py
is required — we just inject our own function.

Output:
    - sensitivity_results.json
    - sensitivity_pareto.png   (RMSE vs K for the three solver configs)
    - sensitivity_decomp.txt   (decomposition table for the paper)

Time: ~10 min on RTX 5090 (3 configs × ~3-4 min for K=10000 case)
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from hybrid_runner import load_solver_geom, compute_metrics_vs_truth
from solver_runner import run_solver


CASE_ID = 'wassing_a'
K_CHECKPOINTS = [100, 500, 1000, 2000, 5000, 10000]
K_WARMUP = 1000


# ---------------------------------------------------------------------
# Custom limiter — same signature as solver_core.van_albada_limiter:
#     f(a, b) -> slope_limited
# Both a and b are torch tensors of shape (..., 4) or any broadcastable.
# ---------------------------------------------------------------------

def minmod_limiter(a, b):
    """minmod slope limiter (most dissipative TVD limiter).
    
    Returns the slope with smaller magnitude when both have the same sign,
    zero otherwise. Matches the (a, b) signature expected by
    solver_core.muscl_reconstruct_edge_with_limiter.
    """
    # 0.5 * (sign(a) + sign(b)) is 1 when both positive, -1 both negative, 0 otherwise
    s = 0.5 * (torch.sign(a) + torch.sign(b))
    return s * torch.minimum(torch.abs(a), torch.abs(b))


def superbee_limiter(a, b):
    """superbee (least dissipative TVD limiter). Bonus comparison if needed."""
    s = 0.5 * (torch.sign(a) + torch.sign(b))
    abs_a, abs_b = torch.abs(a), torch.abs(b)
    # superbee = max( min(2|a|, |b|), min(|a|, 2|b|) )  (same sign)
    return s * torch.maximum(
        torch.minimum(2.0 * abs_a, abs_b),
        torch.minimum(abs_a, 2.0 * abs_b),
    )


def make_freestream_W(geom, M_inf, alpha_deg, gamma=1.4, device='cuda'):
    if 'cells_shape' in geom:
        Mc, Nc, _ = geom['cells_shape']
    else:
        Mc = geom.get('Mc', 400)
        Nc = geom.get('Nc', 199)
    a = np.radians(alpha_deg)
    W = torch.zeros((Mc, Nc, 4), device=device, dtype=torch.float32)
    W[..., 0] = 1.0
    W[..., 1] = np.cos(a)
    W[..., 2] = np.sin(a)
    W[..., 3] = 1.0 / (gamma * M_inf**2)
    return W


def run_config(W_init, geom, M_inf, alpha_deg, gamma, CFL,
               use_muscl, limiter_fn, K_total, K_warmup,
               truth_node, truth_mach, truth_cp,
               name='cfg'):
    """
    Run solver in two stages and record RMSE at each K checkpoint.
    
    Args:
        use_muscl:    if True, use 2nd-order MUSCL after the warmup
        limiter_fn:   callable f(a, b) → limited slope, or None for default vanAlbada
        K_warmup:     1st-order warmup iterations (only when use_muscl=True)
    
    Returns: history list of dicts, and final W state.
    """
    history = []
    W = W_init.clone()
    K_done = 0
    print(f'\n  [{name}] muscl={use_muscl} '
          f'limiter={"default-vanAlbada" if limiter_fn is None and use_muscl else (limiter_fn.__name__ if limiter_fn else "n/a")}')

    # Stage 1: 1st-order warmup (only if we'll be using MUSCL in stage 2)
    if use_muscl and K_warmup > 0:
        print(f'    Stage 1 (1st-order warmup): K={K_warmup}')
        t0 = time.time()
        W, _ = run_solver(W, geom,
                          Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
                          CFL=CFL, max_iter=K_warmup, tol=1e-15,
                          use_muscl=False,
                          log_every=K_warmup, verbose=False,
                          check_physical=True)
        K_done = K_warmup
        m = compute_metrics_vs_truth(W, truth_node, truth_mach, truth_cp, M_inf)
        history.append({'K': K_done, 'rmse_total': m['rmse_total'],
                        'time_s': time.time() - t0, 'stage': 'warmup'})
        print(f'      K={K_done}: RMSE={m["rmse_total"]:.4e}')

    # Stage 2: incremental main loop up to K_total
    main_checkpoints = [k for k in K_CHECKPOINTS if k > K_done] + [K_total]
    main_checkpoints = sorted(set(main_checkpoints))

    for K_target in main_checkpoints:
        if K_target > K_total:
            break
        steps = K_target - K_done
        if steps <= 0:
            continue
        t0 = time.time()
        W, _ = run_solver(W, geom,
                          Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
                          CFL=CFL, max_iter=steps, tol=1e-15,
                          use_muscl=use_muscl,
                          limiter_fn=limiter_fn,
                          log_every=steps, verbose=False,
                          check_physical=True)
        K_done = K_target
        m = compute_metrics_vs_truth(W, truth_node, truth_mach, truth_cp, M_inf)
        history.append({'K': K_done,
                        'rmse_total': m['rmse_total'],
                        'time_s': time.time() - t0,
                        'stage': 'main'})
        print(f'      K={K_done}: +{steps} steps in {time.time()-t0:.1f}s, '
              f'RMSE={m["rmse_total"]:.4e}')

    return history, W


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str, default='./run01/best_model.pt')
    parser.add_argument('--K_total', type=int, default=10000)
    parser.add_argument('--CFL', type=float, default=0.3)
    parser.add_argument('--CFL_1st', type=float, default=0.6,
                        help='CFL for 1st-order run (can be larger than MUSCL)')
    parser.add_argument('--case', type=str, default=CASE_ID)
    parser.add_argument('--output', type=str, default='./discretization_sensitivity')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    geom = load_solver_geom(args.xfile, device=args.device)
    ds = ParametricFlowDataset(args.processed_root, split='val_wassing',
                                device=args.device)
    idx = ds.case_ids.index(args.case)
    sample = ds[idx]
    M_inf = sample['params_raw'][0].item()
    alpha_deg = sample['params_raw'][1].item()
    gamma = 1.4
    truth_node = sample['primitives']
    truth_mach = sample['mach']
    truth_cp = sample['cp']

    print(f'{"="*70}')
    print(f'Discretization Sensitivity Study')
    print(f'Case: {args.case}, M={M_inf:.3f}, α={alpha_deg:.2f}°')
    print(f'K_total={args.K_total}, K_warmup={K_WARMUP}, CFL={args.CFL}')
    print(f'{"="*70}')

    # Load NN
    ckpt = torch.load(args.nn_ckpt, weights_only=False)
    cfg = ckpt.get('config', {})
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
    with torch.no_grad():
        nn_pred = model(sample['params'].unsqueeze(0),
                        sample['coords'],
                        params_raw=sample['params_raw'].unsqueeze(0))[0]
    nn_rmse = torch.sqrt(((nn_pred - truth_node)**2).mean()).item()
    print(f'\nNN-only RMSE: {nn_rmse:.4e}')

    # =====================================================================
    # Three solver configurations
    #   (name, use_muscl, limiter_fn, CFL)
    # limiter_fn=None means "use solver_core's default vanAlbada"
    # =====================================================================
    configs = [
        ('vanAlbada (MUSCL)',    True,  None,            args.CFL),
        ('minmod    (MUSCL)',    True,  minmod_limiter,  args.CFL),
        ('1st-order (no MUSCL)', False, None,            args.CFL_1st),
    ]

    all_histories = {}
    final_rmses = {}

    for name, use_muscl, limiter_fn, cfl in configs:
        W_init = make_freestream_W(geom, M_inf, alpha_deg, gamma, args.device)
        history, W_final = run_config(
            W_init, geom, M_inf, alpha_deg, gamma, cfl,
            use_muscl, limiter_fn, args.K_total, K_WARMUP,
            truth_node, truth_mach, truth_cp,
            name=name,
        )
        all_histories[name] = history
        final_rmses[name] = history[-1]['rmse_total']
        print(f'\n  [{name}] FINAL K={history[-1]["K"]}: '
              f'RMSE={history[-1]["rmse_total"]:.4e}')

    # =====================================================================
    # Decomposition analysis
    # =====================================================================
    print(f'\n{"="*70}')
    print('Discretization-error decomposition (wassing_a, FS-init K=10000)')
    print(f'{"="*70}')
    print(f'  NN-only baseline:                       {nn_rmse:.3e}')

    vanalbada_rmse = final_rmses['vanAlbada (MUSCL)']
    minmod_rmse = final_rmses['minmod    (MUSCL)']
    first_order_rmse = final_rmses['1st-order (no MUSCL)']

    gap_total = vanalbada_rmse - nn_rmse
    gap_minmod = minmod_rmse - vanalbada_rmse
    gap_1st = first_order_rmse - vanalbada_rmse

    print(f'\n  FS converged (vanAlbada+MUSCL+HLLC):    {vanalbada_rmse:.3e}')
    print(f'  FS converged (minmod+MUSCL+HLLC):       {minmod_rmse:.3e}')
    print(f'  FS converged (1st-order+HLLC):          {first_order_rmse:.3e}')

    print(f'\n  Gap (vanAlbada → NN-only):              {gap_total:+.3e}')
    print(f'  Shift from vanAlbada → minmod limiter:  {gap_minmod:+.3e} '
          f'({gap_minmod/gap_total*100:+.1f}% of NN-FV gap)')
    print(f'  Shift from MUSCL → 1st-order:           {gap_1st:+.3e} '
          f'({gap_1st/gap_total*100:+.1f}% of NN-FV gap)')

    # Save
    results = {
        'case': args.case, 'M_inf': M_inf, 'alpha_deg': alpha_deg,
        'CFL_2nd': args.CFL, 'CFL_1st': args.CFL_1st,
        'K_total': args.K_total, 'K_warmup': K_WARMUP,
        'nn_only_rmse': nn_rmse,
        'configs': {name: {
            'use_muscl': um,
            'limiter_fn': (lim.__name__ if lim is not None else 'default_vanAlbada'),
            'CFL': c,
            'final_rmse': final_rmses[name],
            'history': all_histories[name],
        } for (name, um, lim, c) in configs},
        'decomposition': {
            'nn_vs_vanalbada_gap': gap_total,
            'shift_to_minmod': gap_minmod,
            'shift_to_1st_order': gap_1st,
            'pct_attributable_to_limiter_choice': float(gap_minmod / gap_total * 100),
            'pct_attributable_to_order_of_accuracy': float(gap_1st / gap_total * 100),
        },
    }
    (out_dir / 'sensitivity_results.json').write_text(json.dumps(results, indent=2))
    print(f'\nsaved: {out_dir / "sensitivity_results.json"}')

    # =====================================================================
    # Pareto plot
    # =====================================================================
    fig, ax = plt.subplots(figsize=(7, 5))
    style = {
        'vanAlbada (MUSCL)':    ('o-', 'C0'),
        'minmod    (MUSCL)':    ('s-', 'C1'),
        '1st-order (no MUSCL)': ('^--', 'C2'),
    }
    for name, hist in all_histories.items():
        Ks = [h['K'] for h in hist]
        rs = [h['rmse_total'] for h in hist]
        marker, color = style[name]
        ax.plot(Ks, rs, marker, color=color, label=name, lw=1.8, markersize=7)

    ax.axhline(nn_rmse, color='k', linestyle=':', lw=1.5,
               label=f'NN-only ({nn_rmse:.2e})')
    ax.set_xlabel('Solver iterations K')
    ax.set_ylabel('RMSE vs SU2')
    ax.set_yscale('log')
    ax.set_title(f'Discretization sensitivity ({args.case}: '
                 f'M={M_inf:.2f}, α={alpha_deg:.1f}°)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    plt.savefig(out_dir / 'sensitivity_pareto.png', dpi=130, bbox_inches='tight')
    plt.savefig(out_dir / 'sensitivity_pareto.pdf', bbox_inches='tight')
    print(f'saved: {out_dir / "sensitivity_pareto.png"}')

    # =====================================================================
    # Text decomposition for paper
    # =====================================================================
    with open(out_dir / 'sensitivity_decomp.txt', 'w') as f:
        f.write(f'Discretization sensitivity study — {args.case}\n')
        f.write(f'M={M_inf:.3f}, α={alpha_deg:.2f}°, K_total={args.K_total}\n')
        f.write('=' * 70 + '\n\n')
        f.write(f'NN-only baseline RMSE:                    {nn_rmse:.4e}\n\n')
        f.write('Solver-converged RMSE (FS-init, K=10000):\n')
        f.write(f'  vanAlbada + MUSCL + HLLC:    {vanalbada_rmse:.4e}'
                f'  (ratio to NN: {vanalbada_rmse/nn_rmse:.2f}x)\n')
        f.write(f'  minmod    + MUSCL + HLLC:    {minmod_rmse:.4e}'
                f'  (ratio to NN: {minmod_rmse/nn_rmse:.2f}x)\n')
        f.write(f'  1st-order + HLLC:            {first_order_rmse:.4e}'
                f'  (ratio to NN: {first_order_rmse/nn_rmse:.2f}x)\n\n')
        f.write(f'Decomposition of the FS-vs-NN gap:\n')
        f.write(f'  Total gap (vanAlbada − NN):              {gap_total:+.4e}\n')
        f.write(f'  Limiter choice shift (minmod − vanAlbada): '
                f'{gap_minmod:+.4e}  ({gap_minmod/gap_total*100:+.1f}%)\n')
        f.write(f'  Order shift (1st-order − vanAlbada):       '
                f'{gap_1st:+.4e}  ({gap_1st/gap_total*100:+.1f}%)\n\n')
        f.write('Interpretation:\n')
        f.write('  - A small |limiter shift / total gap| means the gap is NOT\n')
        f.write('    driven by limiter choice; it persists across reasonable\n')
        f.write('    2nd-order limiters and reflects deeper discretization-\n')
        f.write('    fidelity differences with the SU2 training reference.\n')
        f.write('  - A large positive |order shift / total gap| confirms that\n')
        f.write('    2nd-order MUSCL is meaningfully closer to the SU2 reference\n')
        f.write('    than 1st-order would be; the bulk of the residual FS-vs-NN\n')
        f.write('    gap therefore comes from structural axes other than\n')
        f.write('    reconstruction order (Riemann solver, time integration,\n')
        f.write('    boundary condition treatment).\n')

    print(f'saved: {out_dir / "sensitivity_decomp.txt"}')


if __name__ == '__main__':
    main()
