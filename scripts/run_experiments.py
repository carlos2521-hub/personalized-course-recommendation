#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from course_recommender.experiment import ExperimentConfig, run_full_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full-data course recommendation experiments.")
    parser.add_argument("--mooccube-raw", type=Path, default=Path("data/raw"), help="Directory containing MOOCCube.zip or extracted MOOCCube files.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Prepared CSV directory. Overrides --mooccube-raw when provided.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for result tables and figures.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--gru-epochs", type=int, default=8)
    parser.add_argument("--sasrec-epochs", type=int, default=8)
    parser.add_argument("--kg-alpha", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        max_seq_len=args.max_seq_len,
        gru_epochs=args.gru_epochs,
        sasrec_epochs=args.sasrec_epochs,
        kg_alpha=args.kg_alpha,
    )
    tables = run_full_experiment(
        output_dir=args.output_dir,
        config=config,
        data_dir=args.data_dir,
        mooccube_raw=None if args.data_dir else args.mooccube_raw,
    )
    print("Generated result tables:")
    for name, table in tables.items():
        print(f"- {name}: {table.shape[0]} rows")


if __name__ == "__main__":
    main()
