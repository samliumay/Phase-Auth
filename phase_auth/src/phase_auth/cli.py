"""Command-line interface for Phase-Auth (`data`, `validate`, `run`, `mutual`, `report`).

Sets BLAS/OpenMP thread environment variables to `"1"` before importing NumPy/SciPy
so worker processes spawned by `ProcessPoolExecutor` never oversubscribe CPU cores.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Keep BLAS/OpenMP single-threaded so ProcessPoolExecutor workers never oversubscribe CPU cores.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from .config import load_config  # noqa: E402
from .data import build_manifests, validate_manifests  # noqa: E402
from .mutual import run_mutual_experiments  # noqa: E402
from .runner import print_report, run_all_experiments  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested Phase-Auth subcommand.

    Args:
        argv: Optional argument list (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status code (`0` on success).
    """
    parser = argparse.ArgumentParser(prog="phase-auth", description="Phase-Auth experiment CLI (P10)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("data", help="Build speaker-disjoint train/dev/test manifests from LibriSpeech")
    sub.add_parser("validate", help="Run the dataset validation gate on benchmark/data/*.jsonl")
    p_run = sub.add_parser("run", help="Run extraction, GMM training, channel/attack eval and export report")
    p_run.add_argument("--run-id", type=str, default=None, help="Output folder name under results/runs/")
    p_mut = sub.add_parser("mutual", help="Run two-way mutual call verification on held-out speaker pairs")
    p_mut.add_argument("run_dir", type=Path, help="Existing run folder under results/runs/<run_id>/")
    p_rep = sub.add_parser("report", help="Print terminal tables from an existing summary.json")
    p_rep.add_argument("summary_json", type=Path, help="Path to results/runs/<run_id>/summary.json")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    match args.cmd:
        case "data":
            splits = build_manifests(cfg)
            for name, recs in splits.items():
                spks = len({r.speaker_id for r in recs})
                out_p = cfg.data.manifest_dir / f"{name}.jsonl"
                print(f"{name:5s}: {len(recs):3d} sides across {spks:2d} speakers -> {out_p}")
            counts = validate_manifests(cfg)
            print("Validation passed:", counts)
        case "validate":
            counts = validate_manifests(cfg)
            print("Validation passed:", counts)
        case "run":
            validate_manifests(cfg)
            run_all_experiments(cfg, run_id=args.run_id)
        case "mutual":
            validate_manifests(cfg)
            run_mutual_experiments(cfg, run_dir=args.run_dir.resolve())
        case "report":
            summary = json.loads(args.summary_json.read_text())
            print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
