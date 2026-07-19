#!/usr/bin/env python3
"""Run LIT-PCBA inference for a trained PLAID student checkpoint."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sequence-map", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (args.data_dir, args.sequence_map, args.checkpoint):
        if not path.exists():
            raise SystemExit(f"Required path does not exist: {path}")

    repository_root = Path(__file__).resolve().parents[1]
    test_script = repository_root / "unimol" / "test.py"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(test_script),
        "--user-dir", str(repository_root / "unimol"),
        str(args.data_dir),
        "--valid-subset", "test",
        "--results-path", str(args.results_dir),
        "--num-workers", "0",
        "--ddp-backend", "c10d",
        "--distributed-world-size", "1",
        "--batch-size", str(args.batch_size),
        "--task", "drugclip",
        "--loss", "in_batch_softmax",
        "--arch", "drugclip",
        "--max-pocket-atoms", "256",
        "--bf16",
        "--seed", "1",
        "--path", str(args.checkpoint),
        "--log-interval", "100",
        "--log-format", "simple",
        "--pdb-seq-map", str(args.sequence_map),
        "--test-task", "PCBA",
    ]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu, "OMP_NUM_THREADS": "1"}
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=repository_root, env=environment, check=True)


if __name__ == "__main__":
    main()