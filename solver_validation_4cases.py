"""
solver_validation_4cases.py
============================
Extends Section 4.2 case-(a) solver validation to all four Wassing cases.

For each of wassing_a/b/c/d:
  - Loads SU2 ground truth
  - Computes NN-only prediction (single best_model)
  - Re-runs FS-init solver to K=10000 (2-stage: 1k 1st-order warmup + 9k MUSCL)
  - For each method, computes: field RMSE, wall Cp L2, CL, CD, Mach_max
  - Compares against SU2 truth

Output:
  - validation_results.json (raw numbers)
  - validation_table.tex    (LaTeX-ready table)
  - validation_summary.txt  (human-readable table)

Time: ~30 min on RTX 5090 (4 cases × ~7 min each)

For a fast preview (only NN vs SU2, skip solver re-run):
    python solver_validation_4cases.py --skip_solver
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dataset import ParametricFlowDataset
from model import ParametricFlowNet
from hybrid_runner import load_solver_geom, compute_metrics_vs_truth
from solver_runner import run_solver


# =====================================================================
# Helpers: conversions, Mach, force coefficients
# =====================================================================

def primitives_to_mach(prim, gamma=1.4):
    """Mach from Wassing-style primitives (rho, u, v, p)."""
    rho = prim[..., 0].clamp(min=1e-6)
    u, v = prim[..., 1], prim[..., 2]
    p = prim[..., 3].clamp(min=1e-6)
    return torch.sqrt(u**2 + v**2) / torch.sqrt(gamma * p / rho)


def solver_W_to_wassing(W_solver, M_inf, gamma=1.4):
    """Convert solver primitives (rho_s, u_s, v_s, p_s) to Wassing primitives.
    Solver nondim: rho_inf=1, V_inf=1,  p_inf=1/(gamma*M^2)
    Wassing nondim: rho_inf=1, V_inf=M*sqrt(g), p_inf=1
    """
    rho_h = W_solver[..., 0]
    u_h = W_solver[..., 1] * (M_inf * np.sqrt(gamma))
    v_h = W_solver[..., 2] * (M_inf * np.sqrt(gamma))
    p_h = W_solver[..., 3] * (gamma * M_inf**2)
    return torch.stack([rho_h, u_h, v_h, p_h], dim=-1)


def force_coeffs_from_wall_cp(cp_wall, x_wall, y_wall, alpha_deg):
    """
    Integrate wall Cp to get CL and CD.
    
    cp_wall: (M,) Cp values at wall, between consecutive (x, y) points
    x_wall, y_wall: (M,) wall node coordinates (periodic; closes loop)
    alpha_deg: angle of attack (degrees)
    
    Assumes O-grid layout: traversing nodes 0..M-1 walks the airfoil once.
    """
    M = x_wall.shape[0]
    # Segment between node i and node (i+1)%M
    idx_next = (torch.arange(M, device=x_wall.device) + 1) % M
    dx = x_wall[idx_next] - x_wall
    dy = y_wall[idx_next] - y_wall

    # Outward normal × segment length: (dy, -dx) if CCW, (-dy, dx) if CW.
    # We detect orientation by area integral. For NACA0012 with x in [-0.5, 0.5]:
    # If signed area > 0, traversal is CCW and outward normal is (dy, -dx).
    # If < 0, traversal is CW and outward normal is (-dy, dx).
    signed_area = 0.5 * ((x_wall * y_wall[idx_next]) - (x_wall[idx_next] * y_wall)).sum().item()
    sign = 1.0 if signed_area > 0 else -1.0
    nx_dl = sign * dy
    ny_dl = -sign * dx

    # Use midpoint Cp for each segment (average of endpoints)
    cp_mid = 0.5 * (cp_wall + cp_wall[idx_next])

    # Force coefficient = -integral(Cp * n) ds (force ON airfoil, per chord)
    Cfx = -(cp_mid * nx_dl).sum().item()
    Cfy = -(cp_mid * ny_dl).sum().item()

    a = np.radians(alpha_deg)
    CL = -Cfx * np.sin(a) + Cfy * np.cos(a)
    CD =  Cfx * np.cos(a) + Cfy * np.sin(a)
    return {'CL': float(CL), 'CD': float(CD),
            'Cfx': float(Cfx), 'Cfy': float(Cfy),
            'signed_area': float(signed_area)}


def cp_wall_from_primitive_nodes(prim_node, M_inf, gamma=1.4):
    """Extract Cp on wall row (j=0) from primitive field at nodes."""
    p_w = prim_node[:, 0, 3]
    return (p_w - 1.0) / (0.5 * gamma * M_inf**2)


def cp_wall_from_solver_cells(W_solver, M_inf, gamma=1.4):
    """Extract Cp on wall (j=0 cells) from solver state, in Wassing convention."""
    W_wassing = solver_W_to_wassing(W_solver, M_inf, gamma)
    p_w = W_wassing[:, 0, 3]
    return (p_w - 1.0) / (0.5 * gamma * M_inf**2)


def make_freestream_W(geom, M_inf, alpha_deg, gamma=1.4, device='cuda'):
    """Construct uniform freestream W in solver nondim."""
    if 'cells_shape' in geom:
        Mc, Nc, _ = geom['cells_shape']
    else:
        # Fallback: try standard names; please edit if your geom dict differs
        Mc = geom.get('Mc', 400)
        Nc = geom.get('Nc', 199)
    a = np.radians(alpha_deg)
    W = torch.zeros((Mc, Nc, 4), device=device, dtype=torch.float32)
    W[..., 0] = 1.0
    W[..., 1] = np.cos(a)
    W[..., 2] = np.sin(a)
    W[..., 3] = 1.0 / (gamma * M_inf**2)
    return W


# =====================================================================
# Main loop
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed_root', type=str,
                        default='./data/processed')
    parser.add_argument('--xfile', type=str,
                        default='./mesh/NACA0012_400_200.x')
    parser.add_argument('--nn_ckpt', type=str, default='./run01/best_model.pt')
    parser.add_argument('--K_warmup', type=int, default=1000)
    parser.add_argument('--K_main', type=int, default=9000)
    parser.add_argument('--CFL', type=float, default=0.3)
    parser.add_argument('--skip_solver', action='store_true')
    parser.add_argument('--output', type=str, default='./solver_validation_4cases')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    geom = load_solver_geom(args.xfile, device=args.device)
    ds = ParametricFlowDataset(args.processed_root, split='val_wassing',
                                device=args.device)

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

    cases = ['wassing_a', 'wassing_b', 'wassing_c', 'wassing_d']
    results = {}

    for cid in cases:
        idx = ds.case_ids.index(cid)
        sample = ds[idx]
        M_inf = sample['params_raw'][0].item()
        alpha_deg = sample['params_raw'][1].item()
        gamma = 1.4

        print(f'\n{"="*70}\n{cid}: M={M_inf:.4f}, α={alpha_deg:.3f}°\n{"="*70}')

        truth_node = sample['primitives']  # (Mn, Nn, 4)
        truth_mach = sample['mach']
        truth_cp = sample['cp']
        coords = sample['coords']
        x_wall = coords[:, 0, 0]
        y_wall = coords[:, 0, 1]

        # ---- SU2 truth ----
        su2_mach_max = truth_mach.max().item()
        su2_cp_wall = truth_cp[:, 0]   # stored directly at nodes
        su2_force = force_coeffs_from_wall_cp(su2_cp_wall, x_wall, y_wall, alpha_deg)

        # ---- NN-only ----
        with torch.no_grad():
            nn_pred = model(sample['params'].unsqueeze(0),
                            sample['coords'],
                            params_raw=sample['params_raw'].unsqueeze(0))[0]
        nn_rmse = torch.sqrt(((nn_pred - truth_node)**2).mean()).item()
        nn_mach_max = primitives_to_mach(nn_pred).max().item()
        nn_cp_wall = cp_wall_from_primitive_nodes(nn_pred, M_inf, gamma)
        nn_cp_L2 = torch.sqrt(((nn_cp_wall - su2_cp_wall)**2).mean()).item()
        nn_force = force_coeffs_from_wall_cp(nn_cp_wall, x_wall, y_wall, alpha_deg)

        case_res = {
            'M_inf': M_inf, 'alpha_deg': alpha_deg,
            'su2':     {'mach_max': su2_mach_max, **su2_force},
            'nn_only': {'rmse_total': nn_rmse,
                        'mach_max': nn_mach_max,
                        'cp_wall_L2': nn_cp_L2,
                        **nn_force},
        }

        # ---- FS-init solver to K_total ----
        if not args.skip_solver:
            t0 = time.time()
            W_fs = make_freestream_W(geom, M_inf, alpha_deg, gamma, args.device)
            # Stage 1: 1st-order warmup
            print(f'  [Stage 1] 1st-order warmup K={args.K_warmup}...')
            W_warm, _ = run_solver(W_fs, geom,
                                   Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
                                   CFL=args.CFL, max_iter=args.K_warmup, tol=1e-15,
                                   use_muscl=False,
                                   log_every=args.K_warmup, verbose=False,
                                   check_physical=True)
            print(f'  [Stage 2] 2nd-order MUSCL K={args.K_main}...')
            W_final, _ = run_solver(W_warm, geom,
                                    Ma=M_inf, alpha_deg=alpha_deg, gamma=gamma,
                                    CFL=args.CFL, max_iter=args.K_main, tol=1e-15,
                                    use_muscl=True,
                                    log_every=2000, verbose=False,
                                    check_physical=True)

            fs_metrics = compute_metrics_vs_truth(W_final, truth_node,
                                                    truth_mach, truth_cp, M_inf)
            fs_rmse = fs_metrics['rmse_total']
            fs_mach_max = fs_metrics['pred_mach'].max().item()
            fs_cp_wall = cp_wall_from_solver_cells(W_final, M_inf, gamma)
            # Cp_wall is at cells (Mc), but Cp truth is at nodes (Mn = Mc for O-grid).
            # For O-grid Mc = Mn, indices align modulo half-pixel shift.
            if fs_cp_wall.shape[0] == su2_cp_wall.shape[0]:
                fs_cp_L2 = torch.sqrt(((fs_cp_wall - su2_cp_wall)**2).mean()).item()
            else:
                fs_cp_L2 = float('nan')
            fs_force = force_coeffs_from_wall_cp(fs_cp_wall, x_wall, y_wall, alpha_deg)

            dt = (time.time() - t0) / 60
            print(f'  solver re-run done in {dt:.1f} min')
            case_res['fs_K_total'] = args.K_warmup + args.K_main
            case_res['fs_converged'] = {
                'rmse_total': fs_rmse,
                'mach_max': fs_mach_max,
                'cp_wall_L2': fs_cp_L2,
                'ratio_rmse_to_nn': fs_rmse / nn_rmse,
                'ratio_cp_to_nn': fs_cp_L2 / max(nn_cp_L2, 1e-12),
                **fs_force,
            }

        results[cid] = case_res

        # ---- Per-case print ----
        print(f'\n  Method   | RMSE       | Cp_w_L2    | CL      | CD       | Mach_max')
        print(f'  ---------+------------+------------+---------+----------+---------')
        print(f'  SU2 ref  | -          | -          | {su2_force["CL"]:>+.4f} | '
              f'{su2_force["CD"]:>+.5f} | {su2_mach_max:.4f}')
        print(f'  NN-only  | {nn_rmse:.3e}  | {nn_cp_L2:.3e}  | '
              f'{nn_force["CL"]:>+.4f} | {nn_force["CD"]:>+.5f} | {nn_mach_max:.4f}')
        if 'fs_converged' in case_res:
            fc = case_res['fs_converged']
            print(f'  FS K10k  | {fc["rmse_total"]:.3e}  | {fc["cp_wall_L2"]:.3e}  | '
                  f'{fc["CL"]:>+.4f} | {fc["CD"]:>+.5f} | {fc["mach_max"]:.4f}')
            print(f'  ratio FS/NN: RMSE {fc["ratio_rmse_to_nn"]:.2f}x, '
                  f'Cp_w_L2 {fc["ratio_cp_to_nn"]:.2f}x')

    # =====================================================================
    # Final summary
    # =====================================================================
    summary_path = out_dir / 'validation_summary.txt'
    json_path = out_dir / 'validation_results.json'
    tex_path = out_dir / 'validation_table.tex'

    with open(summary_path, 'w') as f:
        def both(s=''):
            print(s); f.write(s + '\n')

        both('=' * 110)
        both('Solver validation: 4 Wassing cases')
        both('=' * 110)
        both(f'{"case":<10} {"M":<6} {"α(°)":<6} '
             f'{"CL_SU2":<8} {"CL_NN":<8} {"CL_FS":<8} '
             f'{"|ΔCL%|_NN":<10} {"|ΔCL%|_FS":<10} '
             f'{"RMSE_NN":<10} {"RMSE_FS":<10} {"FS/NN":<6}')
        both('-' * 110)
        for cid, r in results.items():
            line = f'{cid:<10} {r["M_inf"]:<6.3f} {r["alpha_deg"]:<6.2f}'
            su2_CL = r['su2']['CL']
            nn_CL = r['nn_only']['CL']
            line += f' {su2_CL:<+8.4f} {nn_CL:<+8.4f}'
            d_nn = abs(nn_CL - su2_CL) / max(abs(su2_CL), 1e-9) * 100
            if 'fs_converged' in r:
                fs_CL = r['fs_converged']['CL']
                d_fs = abs(fs_CL - su2_CL) / max(abs(su2_CL), 1e-9) * 100
                line += f' {fs_CL:<+8.4f}'
                line += f' {d_nn:<10.2f} {d_fs:<10.2f}'
                line += f' {r["nn_only"]["rmse_total"]:<10.2e} '
                line += f'{r["fs_converged"]["rmse_total"]:<10.2e} '
                line += f'{r["fs_converged"]["ratio_rmse_to_nn"]:<6.2f}'
            else:
                line += f' {"-":<8} {d_nn:<10.2f} {"-":<10}'
                line += f' {r["nn_only"]["rmse_total"]:<10.2e} {"-":<10} {"-":<6}'
            both(line)
        both('-' * 110)

        # Aggregate
        nn_rmses = np.array([r['nn_only']['rmse_total'] for r in results.values()])
        both(f'\nNN-only mean RMSE:        {nn_rmses.mean():.3e}')
        if all('fs_converged' in r for r in results.values()):
            fs_rmses = np.array([r['fs_converged']['rmse_total']
                                 for r in results.values()])
            ratios = fs_rmses / nn_rmses
            both(f'FS-converged mean RMSE:   {fs_rmses.mean():.3e}')
            both(f'Mean FS/NN ratio:         {ratios.mean():.2f}x '
                 f'(range: {ratios.min():.2f}-{ratios.max():.2f})')

    json_path.write_text(json.dumps(results, indent=2))
    print(f'\nsaved: {summary_path}, {json_path}')

    # LaTeX table
    with open(tex_path, 'w') as f:
        f.write('% Section 4.2 expanded: 4-case solver validation\n')
        f.write('% auto-generated by solver_validation_4cases.py\n')
        f.write('\\begin{tabular}{lccccc}\n\\toprule\n')
        f.write('Case & RMSE$_\\mathrm{NN}$ & RMSE$_\\mathrm{FS,K=10k}$ '
                '& Ratio FS/NN & $|\\Delta C_L|_\\mathrm{NN}$ \\% '
                '& $|\\Delta C_L|_\\mathrm{FS}$ \\% \\\\\n\\midrule\n')
        for cid, r in results.items():
            label = cid.replace('_', '\\_')
            f.write(f'{label} & ${r["nn_only"]["rmse_total"]:.2e}$ ')
            if 'fs_converged' in r:
                fc = r['fs_converged']
                d_nn = abs(r['nn_only']['CL'] - r['su2']['CL']) / max(abs(r['su2']['CL']), 1e-9) * 100
                d_fs = abs(fc['CL'] - r['su2']['CL']) / max(abs(r['su2']['CL']), 1e-9) * 100
                f.write(f'& ${fc["rmse_total"]:.2e}$ ')
                f.write(f'& {fc["ratio_rmse_to_nn"]:.2f} ')
                f.write(f'& {d_nn:.2f} ')
                f.write(f'& {d_fs:.2f} \\\\\n')
            else:
                f.write('& -- & -- & -- & -- \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    print(f'saved: {tex_path}')


if __name__ == '__main__':
    main()
