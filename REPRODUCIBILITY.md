# Reproducibility and artifact contract

This file defines what the CAFD2600733 revision repository can reproduce
directly and what requires the separately archived field/history data.

## Directly verifiable from the repository

1. Python syntax and required-file integrity:

   ```bash
   python verify_install.py --static-only
   ```

2. One-step CPU finite-volume runtime check after installing dependencies:

   ```bash
   python verify_install.py
   ```

3. Seed-42 architecture/checkpoint metadata and the compact Wassing/OOD
   Pareto records.

4. Frozen revised-manuscript headline values and their inference boundaries
   in `paper_data/revision_summary.json`.

## Requires regeneration or the full binary archive

- training the network;
- repeating the 134-case evaluation;
- three-seed matched-label and original-label controls;
- SU2 restart, fine-grid, and engineering-metric recomputations;
- regeneration of figures that consume raw histories or full flow fields.

These workflows require the approximately 250 MB `data/processed/` archive
and, for some controls, the archived raw SU2 and solver histories. They are
not represented by fabricated placeholders or interpolated data in Git.

## Version boundary

- Original 134 archived label fields: recorded in the revised manuscript as
  SU2 7.5 outputs.
- Revision-only SU2 controls: SU2 8.5.0.
- PyTorch revision environment: 2.8.0+cu128.
- CUDA revision environment: 13.0.
- Primary GPU: NVIDIA RTX 5090, 32 GB.

Outputs from the two SU2 versions are not described as version-identical.

## Numerical interpretation

Every field error is a discrepancy from the selected discrete reference.
The post-hoc best checkpoint uses that reference and cannot serve as an
online stopping rule. The incomplete 7/8 paired-grid audit prevents a
grid-independent conclusion.

## Immutable revision target

The planned immutable tag for the audited repository snapshot is
`cafd2600733-revision-1`. The manuscript should point to this tag only after
the remote tag exists and its commit SHA has been verified.
