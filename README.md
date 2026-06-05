# NNFoil-Hybrid

Supervised neural surrogate + HLLC-MUSCL finite-volume hybrid solver for
inviscid transonic flow around the NACA 0012 airfoil.

This is the companion code for the paper:

> *Targeted Out-of-Distribution Recovery in Transonic Airfoil Surrogates via
> Neural-Initialized Finite-Volume Refinement*, submitted to *Computers &
> Fluids*, 2026.

The pipeline pairs a five-layer MLP with Fourier feature embedding
(≈100 k parameters, architecture-matched to the PINN baseline of
Wassing et al. 2025) with an in-house cell-centered second-order
finite-volume Euler solver (HLLC Riemann solver, MUSCL with van Albada
limiter, four-stage explicit RK with local time stepping). The
surrogate provides an initial guess; the FV solver optionally refines it.

The headline finding is that this refinement is **not monotonically
beneficial**: on out-of-distribution high-Mach strong-shock cases it
reduces SU2-relative error by 1.5×–3.4×, but in-distribution it can
slightly *increase* error against the SU2 training reference, because
the in-house solver (HLLC / van Albada / explicit RK4) converges to a
different discrete fixed point than SU2 (Roe / Venkatakrishnan /
implicit Euler). The paper characterises this regime of usefulness and
proposes a reference-free deployment heuristic; this repository
reproduces all of that.

---

## Repository layout

```
nnfoil-hybrid/
├── README.md                       this file
├── LICENSE                         MIT
├── requirements.txt                pinned Python deps
├── environment.yml                 conda alternative
├── .gitignore
│
├── model.py                        NN architecture (ParametricFlowNet)
├── dataset.py                      PyTorch Dataset for the 134-case data
├── losses.py                       training losses
├── visualize.py                    plotting helpers
├── solver_core.py                  FV core operators (residual, dt, RK step)
├── solver_runner.py                explicit RK4 + local-dt main loop
│
├── generate_lhs_samples.py         build samples_list.csv (LHS plan)
├── run_su2_batch.py                parallel SU2 batch runner
├── rerun_failed.py                 retry helper for failed SU2 cases
├── postprocess_su2.py              SU2 VTU → PyTorch .pt (KDTree-aligned)
│
├── train_main.py                   main training entry point
├── train_overfit.py                single-case sanity check
├── train_multiseed.py              N-seed training wrapper (paper Task 1)
│
├── hybrid_runner.py                NN-init + FV solver hybrid core
├── hybrid_pareto_v2.py             K-sweep Pareto scan
├── hybrid_pareto_batch.py          batched Pareto scan over many cases
├── hybrid_compare_plots.py         paper Figure 8 generator
│
├── eval_multiseed.py               multi-seed evaluation (paper Task 1)
├── solver_validation_4cases.py     4-case FS-init verification (paper Task 2)
├── discretization_sensitivity.py   limiter/order decomposition (paper Task 3)
│
├── samples_list.csv                deterministic 134-case sample plan
├── su2_template.cfg                SU2 config template (Roe, Venkatakrishnan,
│                                   MUSCL, implicit Euler, Cauchy stopping)
│
├── mesh/
│   ├── NACA0012_su2.su2            SU2 mesh
│   └── NACA0012_400_200.x          PLOT3D mesh
│
├── vendor/
│   └── v5_solver.py                v5 FV kernel (HLLC, geometry, limiter)
│
├── checkpoints/
│   └── run_seed42/
│       ├── best_model.pt           pretrained model (seed 42)
│       ├── final_model.pt
│       ├── config.json
│       ├── eval_summary.json
│       └── training_curves.png
│
└── paper_data/
    ├── wassing_pareto.json         in-distribution Pareto data (Section 4.4)
    └── ood_pareto.json             OOD Pareto data (Section 4.5)
```

---

## External dependencies

All files needed at runtime are bundled with this repository. The two
files below are loaded via configurable paths so that you can override
them through environment variables if you maintain them in a shared
location:

- **`vendor/v5_solver.py`** — provides the HLLC Riemann solver, cell
  geometry, and van Albada limiter to `solver_core.py`. Override with
  `NNFOIL_V5_PATH=/path/to/directory/containing/v5_solver.py`. See
  `vendor/README.md` for the required function signatures if you want
  to swap in an alternative implementation.
- **`mesh/NACA0012_400_200.x`** — the PLOT3D-format structured mesh
  used by the PyTorch finite-volume solver. Override with
  `NNFOIL_MESH_X=/absolute/path/to/NACA0012_400_200.x`. The matching
  SU2-format mesh `mesh/NACA0012_su2.su2` is used by `run_su2_batch.py`
  during data generation.

To verify the install:

```bash
python solver_runner.py
```

This loads the PLOT3D mesh, runs 100 RK4 steps from a freestream field
at Mach 0.7, α = 4°, and prints the residual history. If this prints
non-trivial residuals, all dependencies are wired correctly.

---

## Installation

Tested on Python 3.10–3.12, PyTorch 2.8.0+cu128, NVIDIA RTX 5090 with
CUDA 13.0. CPU mode works for inference but is impractical for training.

```bash
# Option 1: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option 2: conda
conda env create -f environment.yml
conda activate nnfoil
```

SU2 is required only for data generation (Stage 1 below); the trained
model and the FV solver run independently of it. We tested with
SU2 8.0.1 built with MPI. Install per the
[SU2 documentation](https://su2code.github.io/).

---

## Reproducing the paper

The full pipeline has four stages. Each stage can be skipped if you
download the corresponding artifact from the data release.

### Stage 0 — verify the install

```bash
python solver_runner.py
```

This runs a self-test that loads the PLOT3D mesh, executes 100 RK4
steps from a freestream field at (M, α) = (0.70, 4°), and prints the
residual history. If it terminates normally with a falling residual,
all bundled dependencies are wired correctly.

### Stage 1 — data generation (≈8 h on 32 cores, can be skipped)

```bash
# Generate the (M, α) sample plan
python generate_lhs_samples.py --output samples_list.csv --seed 42

# Run SU2 on all 134 cases (32-way parallel)
python run_su2_batch.py \
    --samples samples_list.csv \
    --mesh mesh/NACA0012_su2.su2 \
    --template su2_template.cfg \
    --data_root ./data \
    --max_workers 32 \
    --timeout 600

# Retry any that failed
python rerun_failed.py --report batch_report.csv

# Align SU2 VTU output onto the PLOT3D node ordering (KDTree match)
python postprocess_su2.py \
    --data_root ./data \
    --output ./data/processed \
    --xfile mesh/NACA0012_400_200.x \
    --reference_case wassing_a
```

The result is `data/processed/` containing 134 `.pt` files
(one per case), a `grid_info.pt`, and a `meta.json` with the
data-split assignments.

### Stage 2 — training (≈12 min per seed on RTX 5090, can be skipped)

A pretrained seed-42 checkpoint is included under
`checkpoints/run_seed42/best_model.pt`. To retrain from scratch:

```bash
# Single seed (matches the seed-42 anchor of the paper)
python train_main.py \
    --processed_root ./data/processed \
    --output ./checkpoints/run_seed42 \
    --adam_iter 10000 --lbfgs_iter 300 \
    --seed 42

# Three seeds for the multi-seed analysis (paper Section 5.3 / Task 1)
python train_multiseed.py --seeds 42 123 2024
```

Pre-flight sanity check — one-case overfit should reach RMSE < 1e-3
in under 5 000 iterations:

```bash
python train_overfit.py --case_id wassing_a --max_iter 5000
```

### Stage 3 — hybrid inference and Pareto scans

```bash
# Single case, K-sweep
python hybrid_pareto_v2.py \
    --case_ids wassing_a \
    --K_steps 0 50 100 200 500 1000 2000 \
    --nn_ckpt checkpoints/run_seed42/best_model.pt \
    --output ./out_hybrid_v2

# All four in-distribution + ten OOD cases (paper Figures 5–7)
python hybrid_pareto_batch.py \
    --processed_root ./data/processed \
    --nn_ckpt checkpoints/run_seed42/best_model.pt \
    --output ./out_hybrid_batch

# Paper Figure 8 — triple-panel prediction comparisons
python hybrid_compare_plots.py \
    --cases wassing_a wassing_d ood_highM_2 ood_highM_3 \
    --K 1000 --use_muscl \
    --nn_ckpt checkpoints/run_seed42/best_model.pt \
    --output ./out_compare
```

### Stage 4 — paper revisions (the three Task scripts)

Each script is self-contained and reproduces one of the three revision
experiments referenced in the paper.

```bash
# Task 1 — multi-seed evaluation (Section 5.3, Table 2 spread column)
python eval_multiseed.py --include_original \
    --processed_root ./data/processed

# Task 2 — extended FS-init verification across (a)/(b)/(c)/(d)
python solver_validation_4cases.py \
    --processed_root ./data/processed \
    --xfile mesh/NACA0012_400_200.x \
    --nn_ckpt checkpoints/run_seed42/best_model.pt \
    --output ./out_solver_validation

# Task 3 — discretization sensitivity decomposition (Section 5.2)
python discretization_sensitivity.py \
    --processed_root ./data/processed \
    --xfile mesh/NACA0012_400_200.x \
    --nn_ckpt checkpoints/run_seed42/best_model.pt \
    --output ./out_disc_sensitivity
```

The three outputs reproduce the headline numbers reported in the paper:
3-seed RMSE (4.05 ± 0.34) × 10⁻³ on the four reference cases; 4-case
FS-init/NN-only RMSE ratios in the 1.2–3.5× range; sensitivity
decomposition showing limiter choice accounts for −7.7% of the
in-distribution gap and reconstruction order for +86.9%.

---

## Comparing against the paper

The two JSON files under `paper_data/` are the exact data used to plot
the paper's hybrid Pareto figures. Any reproduction of Stage 3 above
should land within a few percent of these values; substantial
divergence indicates either a different mesh, a different solver build,
or a different random seed.

The included `checkpoints/run_seed42/eval_summary.json` reports the
full evaluation of the bundled checkpoint across all four data splits
(train, val_wassing, val_lhs, test_ood). The seed-42 anchor used in all
per-case figures of the paper is the `val_wassing` row of this file:
mean RMSE 3.83 × 10⁻³, max 5.76 × 10⁻³ (case d).

---

## Hardware and timing

All numbers in the paper are wall-clock-measured on a single
NVIDIA RTX 5090 (32 GB VRAM) with CUDA 13.0 and PyTorch 2.8.0+cu128;
the host has 128 cores and 754 GB RAM. SU2 batch generation was run
with 32 parallel workers and the reported per-case cost is
about 4 min single-core. A full reproduction from raw geometry to all
paper figures takes about ten hours on this hardware, dominated by SU2
data generation. Training, inference, and the three revision
experiments together take about two hours.

---

## Citation

```bibtex
@article{nnfoil-hybrid-2026,
  title  = {Targeted Out-of-Distribution Recovery in Transonic Airfoil
            Surrogates via Neural-Initialized Finite-Volume Refinement},
  author = {[fill in]},
  journal = {Computers \& Fluids},
  year   = {2026},
  note   = {Submitted}
}
```

The Wassing PINN baseline this work compares to:

```bibtex
@article{wassing2025pinn,
  title  = {[Wassing et al. 2025 — fill in full citation]},
  author = {Wassing, [...]},
  year   = {2025}
}
```

---

## License

MIT for the code in this repository — see `LICENSE`. The vendored
`vendor/v5_solver.py` is included under the same MIT terms as the rest
of the repository.

The SU2 mesh and configuration template under `mesh/` and
`su2_template.cfg` are derived from public SU2 tutorial files and
inherit those licenses; see https://github.com/su2code/SU2.

---

## Known limitations and gotchas

- **Single airfoil, single grid, inviscid Euler.** Quantitative
  conclusions of the paper apply within these constraints. See the
  Limitations section of the paper for what should not be extrapolated.
- **All errors are SU2-relative**, not physics-relative. The trained
  surrogate has learned the discretization signature of the SU2
  reference, and the converged in-house solver carries an
  ≈8.3 × 10⁻³ floor of solver-pairing bias. This is by design and is
  the central object of study in Section 5.1 of the paper.
- **Mesh files differ by format but should be physically identical.**
  Both `mesh/NACA0012_su2.su2` and `mesh/NACA0012_400_200.x` describe
  the same 400 × 200 O-grid around a NACA 0012. The KDTree matcher in
  `postprocess_su2.py` re-establishes node correspondence; mesh
  tolerance is asserted at 1 × 10⁻⁶ by default.
- **Far-field treatment differs deliberately.** The in-house solver
  uses simple Dirichlet far-field values; SU2 uses multi-dimensional
  characteristic conditions. This is a deliberate part of the
  discretization-mismatch study and is one of the three structural
  axes whose contribution to the NN-FV gap is bounded in Section 5.2
  via the discretization-sensitivity decomposition.
