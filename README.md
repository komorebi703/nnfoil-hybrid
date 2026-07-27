# NNFoil-Hybrid

Supervised neural surrogate plus HLLC–MUSCL finite-volume refinement for
inviscid transonic flow around the NACA 0012 airfoil.

This repository accompanies:

> Yanbing Liu, Liping Chen, Jianwan Ding, and Duansen Shangguan,
> *Targeted Out-of-Distribution Recovery in Transonic Airfoil Surrogates via
> Neural-Initialized Finite-Volume Refinement*, revised for
> *Computers & Fluids* (manuscript CAFD2600733), 2026.

The immutable audited revision snapshot is tagged
`cafd2600733-revision-1`.

## What the revised evidence supports

The refinement direction depends on whether the surrogate labels and the
inference-time solver share a discrete fixed point.

- In the matched in-house-label/in-house-refinement control, all 12
  seed–case combinations improve and the mean reference-case RMSE falls by
  82.56% at `K=10000`.
- Across three seeds and ten original-label OOD cases, all 30 seed–case
  combinations have a beneficial post-hoc checkpoint. The mean best
  reduction is 59.86% ± 0.52%, but the fixed `K=2000` budget improves only
  26/30 combinations.
- Residual, force, positivity, and non-finite-value monitors are useful
  admissibility checks, but they do not identify the SU2-relative optimum.
  Operational iteration budgets must therefore be calibrated offline and
  frozen.
- A paired coarse/fine-grid audit passed 7 of 8 solver tasks. The repository
  and paper deliberately make no grid-convergence or grid-independence claim.

All errors above are relative to a selected discrete reference. They are not
experimental-error estimates or rankings of physical truth. Compact frozen
values and their inference boundaries are recorded in
[`paper_data/revision_summary.json`](paper_data/revision_summary.json).

## Repository contents

```text
nnfoil-hybrid/
├── README.md
├── REPRODUCIBILITY.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── verify_install.py
│
├── model.py, dataset.py, losses.py, visualize.py
├── solver_core.py, solver_runner.py
├── hybrid_runner.py
├── hybrid_pareto_v2.py, hybrid_pareto_batch.py
├── train_main.py, train_multiseed.py, train_overfit.py
├── generate_lhs_samples.py, run_su2_batch.py, postprocess_su2.py
│
├── vendor/
│   ├── v5_solver.py                 dependency-free HLLC/geometry/limiter
│   └── README.md
├── mesh/
│   ├── NACA0012_400_200.x           400 × 200 PLOT3D node grid
│   └── NACA0012_su2.su2             matching 80,000-node SU2 mesh
├── checkpoints/run_seed42/
│   ├── best_model.pt
│   ├── config.json
│   ├── eval_summary.json
│   └── training_curves.png
├── paper_data/
│   ├── wassing_pareto.json
│   ├── ood_pareto.json
│   └── revision_summary.json
└── revision_tools/                  scripts used for revision controls/audits
```

The earlier public snapshot claimed that several of these directories were
bundled even though they were absent. The CAFD2600733 revision package adds
the mesh, dependency-free solver kernel, seed-42 checkpoint, compact result
files, verification entry point, and revision scripts.

## Installation

Python 3.10–3.12 is supported. The audited revision environment used
PyTorch 2.8.0+cu128 on an NVIDIA RTX 5090 with CUDA 13.0. CPU execution is
supported for the installation check and inference diagnostics, but training
and full refinement scans are intended for a CUDA device.

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

SU2 is required only to regenerate reference fields or repeat the SU2
controls. The original 134 archived label fields are recorded in the revised
manuscript as SU2 7.5 outputs. Revision-only controls were run in a separate
SU2 8.5.0 environment and are not pooled as version-identical runs.

## Verify the package

Packaging and syntax checks do not require PyTorch:

```bash
python verify_install.py --static-only
```

After installing the dependencies, run the one-step CPU runtime check:

```bash
python verify_install.py
```

The runtime check loads the public PLOT3D mesh, constructs all 400 × 199
finite-volume cells with the bundled kernel, advances one first-order RK step,
and verifies finite state, positive density/pressure, and recorded residual
history. The full convergence driver remains available as:

```bash
python solver_runner.py
```

That command is a complete first-order warm-up followed by second-order
MUSCL refinement; it is not the short installation check.

## Reproduce the main pipeline

### 1. Generate the deterministic operating-condition plan

```bash
python generate_lhs_samples.py --output samples_list.csv --seed 42
```

### 2. Generate and align SU2 fields

```bash
python run_su2_batch.py \
  --samples samples_list.csv \
  --mesh mesh/NACA0012_su2.su2 \
  --template su2_template.cfg \
  --data_root ./data \
  --max_workers 32 \
  --timeout 600

python postprocess_su2.py \
  --data_root ./data \
  --output ./data/processed \
  --xfile mesh/NACA0012_400_200.x \
  --reference_case wassing_a
```

The resulting `data/processed/` contains 134 field files plus `grid_info.pt`
and `meta.json`. This full binary field archive is intentionally excluded
from Git because it is approximately 250 MB; see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the included/excluded artifact
contract.

### 3. Train the surrogate

```bash
python train_main.py \
  --processed_root ./data/processed \
  --output ./checkpoints/run_seed42 \
  --adam_iter 10000 \
  --lbfgs_iter 300 \
  --seed 42

python train_multiseed.py --seeds 42 123 2024
```

The bundled `checkpoints/run_seed42/best_model.pt` is the seed-42 anchor used
for the per-case figures. The multi-seed conclusions use seeds 42, 123, and
2024.

### 4. Run hybrid refinement

```bash
python hybrid_pareto_v2.py \
  --case_ids wassing_a \
  --K_steps 0 50 100 200 500 1000 2000 5000 10000 \
  --nn_ckpt checkpoints/run_seed42/best_model.pt \
  --output ./out_hybrid_v2

python hybrid_pareto_batch.py \
  --processed_root ./data/processed \
  --nn_ckpt checkpoints/run_seed42/best_model.pt \
  --output ./out_hybrid_batch
```

The `revision_tools/` directory contains the matched-solver training and
Pareto controls, multi-seed OOD refinement, training-budget ablation,
grid/solver acceptance study, SU2 restart controls, timing audits,
engineering-metric evaluation, reference-free stopping audit, and final
figure/table generators. Their frozen scientific outputs are summarized in
`paper_data/revision_summary.json`; large intermediate histories are not
silently treated as public repository inputs.

## Hardware-specific timing

The following values are wall-clock measurements from the audited revision
environment:

| operation | median time |
|---|---:|
| neural forward pass | 0.000859 s |
| neural forward plus state transform | 0.001058 s |
| in-house first-order solver step | 0.019441 s |
| in-house second-order solver step | 0.021070 s |
| SU2 `wassing_a`, single core | 146.887 s |

These values are not combined into a cross-hardware speedup. The original
aggregate data-generation time could not be independently reconstructed from
the archived evidence, so this README does not repeat the earlier approximate
“8 h” or “4 min/case” claims. Surrogate training took approximately 12 minutes
per seed on the RTX 5090.

## Data and artifact availability

Included in the revision repository:

- all public Python source and revision-analysis scripts;
- deterministic sample plan and both mesh formats;
- dependency-free finite-volume runtime kernel;
- seed-42 checkpoint, configuration, evaluation summary, and training plot;
- compact Pareto data and the frozen revision summary.

Not included in Git:

- the approximately 250 MB full 134-field processed training/reference
  archive;
- raw SU2 volume/surface histories and large intermediate revision outputs;
- seed-123 and seed-2024 binary checkpoints.

The manuscript’s Code and data availability statement distinguishes these
categories rather than claiming that every binary artifact is present in the
Git repository.

## Citation

```bibtex
@article{liu2026nnfoilhybrid,
  title   = {Targeted Out-of-Distribution Recovery in Transonic Airfoil
             Surrogates via Neural-Initialized Finite-Volume Refinement},
  author  = {Liu, Yanbing and Chen, Liping and Ding, Jianwan and
             Shangguan, Duansen},
  journal = {Computers \& Fluids},
  year    = {2026},
  note    = {Revised manuscript, CAFD2600733}
}
```

The non-commensurate PINN calibration is:

```bibtex
@article{wassing2025pinn,
  author  = {Wassing, S. and Langer, S. and Bekemeyer, P.},
  title   = {Physics-informed neural networks for inviscid transonic flows
             around an airfoil},
  journal = {Physics of Fluids},
  volume  = {37},
  number  = {8},
  pages   = {086169},
  year    = {2025},
  doi     = {10.1063/5.0276518}
}
```

## Limitations

- One airfoil, one selected coarse grid, and inviscid Euler flow.
- SU2-relative errors are not physical-truth errors.
- The heterogeneous in-house and SU2 solvers use different flux,
  reconstruction, limiter, time-integration, and far-field treatments.
- Post-hoc best `K` uses reference fields and is not an online stopping rule.
- The 7/8 paired-grid result is an acceptance boundary, not evidence of grid
  independence.

## License

The repository code is released under the MIT License. SU2 remains governed
by its own upstream license.
