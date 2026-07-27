#!/usr/bin/env python3
"""T15 minimal history completion for the two missing U-shaped OOD cases.

This wrapper reuses the fully audited T13 implementation and changes only
the frozen case/route matrix:

* cases: ood_highM_2 and ood_highM_4;
* route: NN direct second-order MUSCL at CFL=0.3;
* checkpoints: 0, 50, 100, 200, 500, 1000, 2000, 5000, 10000.

The output root remains non-overwritable and every compressed history is
hashed by the underlying T13 driver.
"""

from __future__ import annotations

import run_t13_protocol_control as t13


t13.SCHEMA_VERSION = "T15-missing-ushape-history-v1"
t13.PROTOCOL_NAME = "T15_missing_ushape_history_protocol.json"
t13.SUMMARY_NAME = "T15_missing_ushape_history_summary.json"
# The original T13 OOD source predates ``ood_highM_4``.  Freeze the already
# audited T09 seed-42 refinement file instead; the CLI path must hash to this
# exact value before any solver work can start.
t13.EXPECTED_OOD_JSON_SHA256 = (
    "3a19708ea4c062ce513a2a8396a101e5fbce0446636a3fc507fdf5ece4265624"
)
t13.WASSING_CASES = []
t13.OOD_U_SHAPE_CASES = ["ood_highM_2", "ood_highM_4"]
t13.ALL_CASES = list(t13.OOD_U_SHAPE_CASES)
t13.K_BY_PROFILE = {
    "ood_u_shape": [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
}
t13.ROUTES = {
    "nn_direct_cfl030": {
        "initialization": "nn",
        "schedule": "direct",
        "cfl_second_order": 0.3,
        "fatal_on_diagnostic": True,
    }
}


if __name__ == "__main__":
    raise SystemExit(t13.main())
