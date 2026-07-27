# Bundled finite-volume kernel

`v5_solver.py` is the dependency-free runtime subset used by
`solver_core.py`. It exports:

- `hllc_flux_torch`
- `compute_cell_geometry_torch`
- `van_albada_limiter`

The functions were extracted without numerical changes from the archived
`test_step5_phase3_v5.py` research script. The archived file also imports an
unpublished Phase-2 training module and is therefore retained only for
provenance; it is not used by the public runtime.

Set `NNFOIL_V5_PATH` only when deliberately overriding this bundled kernel.
