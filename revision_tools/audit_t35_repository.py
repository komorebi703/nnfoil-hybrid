"""Audit the local CAFD2600733 repository publication candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REMOTE_BASE = {
    "repository": "komorebi703/nnfoil-hybrid",
    "default_branch": "main",
    "commit": "d25c4e301c4ffab0a9918908afd6755d15e58273",
    "commit_count_observed": 1,
    "release_count_observed": 0,
}

REQUIRED = [
    "README.md",
    "REPRODUCIBILITY.md",
    "LICENSE",
    "verify_install.py",
    "solver_core.py",
    "solver_runner.py",
    "vendor/v5_solver.py",
    "vendor/README.md",
    "mesh/NACA0012_400_200.x",
    "mesh/NACA0012_su2.su2",
    "checkpoints/run_seed42/best_model.pt",
    "checkpoints/run_seed42/config.json",
    "checkpoints/run_seed42/eval_summary.json",
    "checkpoints/run_seed42/training_curves.png",
    "paper_data/wassing_pareto.json",
    "paper_data/ood_pareto.json",
    "paper_data/revision_summary.json",
    "revision_tools/run_t07_matched_training.py",
    "revision_tools/run_t09_multiseed_refinement.py",
    "revision_tools/run_t10_ablation_training.py",
    "revision_tools/run_t11_grid_sensitivity.py",
    "revision_tools/run_t13_protocol_control.py",
    "revision_tools/run_t16_sampled_strategy_map.py",
    "revision_tools/run_t18_engineering_metrics.py",
]

REQUIRED_README_TOKENS = [
    "82.56%",
    "59.86% ± 0.52%",
    "26/30",
    "7 of 8",
    "146.887 s",
    "cafd2600733-revision-1",
]

FORBIDDEN_README_TOKENS = [
    "1.5×–3.4×",
    "≈8 h",
    "about 4 min",
    "the three Task scripts",
    "[fill in]",
    "All files needed at runtime are bundled",
]

FORBIDDEN_PARTS = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".git",
}
FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".aux",
    ".bbl",
    ".blg",
    ".log",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--verify-static", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.candidate.resolve()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    relatives = [path.relative_to(root).as_posix() for path in files]
    missing = [path for path in REQUIRED if path not in relatives]
    forbidden = [
        relative
        for relative, path in zip(relatives, files)
        if FORBIDDEN_PARTS.intersection(path.relative_to(root).parts)
        or path.suffix.lower() in FORBIDDEN_SUFFIXES
    ]

    syntax_errors = []
    for path in files:
        if path.suffix.lower() != ".py":
            continue
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeDecodeError) as exc:
            syntax_errors.append(
                {"path": path.relative_to(root).as_posix(), "error": str(exc)}
            )

    readme = (root / "README.md").read_text(encoding="utf-8")
    readme_required = {
        token: token in readme for token in REQUIRED_README_TOKENS
    }
    readme_forbidden = {
        token: token in readme for token in FORBIDDEN_README_TOKENS
    }
    verify_static = json.loads(args.verify_static.read_text(encoding="utf-8"))
    largest = max(files, key=lambda path: path.stat().st_size)

    hard_checks = {
        "required_files_present": not missing,
        "no_build_or_cache_artifacts": not forbidden,
        "all_python_sources_compile": not syntax_errors,
        "readme_contains_frozen_claims": all(readme_required.values()),
        "readme_excludes_stale_claims": not any(readme_forbidden.values()),
        "static_verification_passed": verify_static.get("status") == "passed",
        "largest_file_below_github_100mb_limit": largest.stat().st_size
        < 100 * 1024 * 1024,
        "candidate_has_no_empty_files": all(path.stat().st_size > 0 for path in files),
    }
    warnings = {
        "runtime_verification_requires_pytorch_environment": True,
        "remote_revision_branch_not_created": True,
        "remote_revision_tag_not_created": True,
        "manuscript_code_availability_not_updated_until_tag_exists": True,
    }
    payload = {
        "schema": "CAFD2600733.T35.repository-audit.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "passed_local_candidate_pending_runtime_and_remote"
            if all(hard_checks.values())
            else "failed"
        ),
        "remote_base": REMOTE_BASE,
        "planned_branch": "agent/cafd2600733-revision",
        "planned_tag": "cafd2600733-revision-1",
        "hard_checks": hard_checks,
        "warnings": warnings,
        "candidate": {
            "path": str(root),
            "file_count": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "largest_file": {
                "path": largest.relative_to(root).as_posix(),
                "bytes": largest.stat().st_size,
            },
            "missing": missing,
            "forbidden": forbidden,
            "syntax_errors": syntax_errors,
            "readme_required_tokens": readme_required,
            "readme_forbidden_tokens": readme_forbidden,
            "files": [
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
                for relative, path in zip(relatives, files)
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "hard_checks": hard_checks,
                "warnings": warnings,
                "file_count": payload["candidate"]["file_count"],
                "bytes": payload["candidate"]["bytes"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if all(hard_checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
