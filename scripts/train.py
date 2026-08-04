#!/usr/bin/env python3
"""Train a PLAID cross-encoder teacher or distilled bi-encoder student."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("teacher", "student"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sequence-map", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument(
        "--unfreeze-teacher-unimol",
        action="store_true",
        help="Teacher stage only: fine-tune the UniMol mol encoder instead of "
             "freezing it (default: frozen).",
    )
    parser.add_argument(
        "--hard-negative-mining",
        action="store_true",
        help="Use teacher-guided cross-batch hard-negative mining "
             "(--loss contrastive_distill_hnm) instead of plain in-batch "
             "distillation for the student stage.",
    )
    parser.add_argument("--hnm-queue-size", type=int, default=4096)
    parser.add_argument("--hnm-topk", type=int, default=8)
    parser.add_argument("--hnm-ambiguous-frac", type=float, default=0.25)
    parser.add_argument("--hnm-warmup-updates", type=int, default=200)
    parser.add_argument("--gpus", default="0,1", help="Comma-separated CUDA device IDs.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--update-freq", type=int, default=None)
    parser.add_argument("--max-epoch", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> None:
    for path in (args.data_dir, args.sequence_map, args.base_checkpoint):
        if not path.exists():
            raise SystemExit(f"Required path does not exist: {path}")
    if args.stage == "student":
        if args.teacher_checkpoint is None:
            raise SystemExit("--teacher-checkpoint is required for student training.")
        if not args.teacher_checkpoint.exists():
            raise SystemExit(f"Required path does not exist: {args.teacher_checkpoint}")
        if not 0.0 <= args.alpha <= 1.0:
            raise SystemExit("--alpha must be between 0 and 1.")
        if args.temperature <= 0:
            raise SystemExit("--temperature must be greater than zero.")


def main() -> None:
    args = parse_args()
    validate_inputs(args)

    repository_root = Path(__file__).resolve().parents[1]
    user_dir = repository_root / "unimol"
    unicore_train = shutil.which("unicore-train")
    if unicore_train is None:
        raise SystemExit("unicore-train was not found. Install the requirements first.")

    gpu_ids = [gpu_id for gpu_id in args.gpus.split(",") if gpu_id]
    if not gpu_ids:
        raise SystemExit("--gpus must specify at least one CUDA device ID.")

    is_teacher = args.stage == "teacher"
    batch_size = args.batch_size or (8 if is_teacher else 16)
    update_freq = args.update_freq or (12 if is_teacher else 6)
    architecture = "plaid_teacher" if is_teacher else "plaid"
    if is_teacher:
        loss = "in_batch_softmax"
    else:
        loss = "contrastive_distill_hnm" if args.hard_negative_mining else "contrastive_distill"
    temporary_output = args.output_dir.with_name(f"{args.output_dir.name}.tmp")
    tensorboard_output = args.output_dir.with_name(f"{args.output_dir.name}.tensorboard")
    for output_path in (args.output_dir, temporary_output, tensorboard_output):
        output_path.mkdir(parents=True, exist_ok=True)

    command = [
        unicore_train,
        str(args.data_dir),
        "--user-dir", str(user_dir),
        "--train-subset", "train",
        "--valid-subset", "valid",
        "--num-workers", "0",
        "--ddp-backend", "c10d",
        "--nprocs-per-node", str(len(gpu_ids)),
        "--task", "drugclip",
        "--loss", loss,
        "--arch", architecture,
        "--dist-threshold", "8.0",
        "--recycling", "3",
        "--max-pocket-atoms", "256",
        "--optimizer", "adam",
        "--adam-betas", "(0.9, 0.999)",
        "--adam-eps", "1e-8",
        "--clip-norm", "1.0",
        "--lr-scheduler", "polynomial_decay",
        "--lr", str(args.learning_rate),
        "--warmup-ratio", "0.06",
        "--max-epoch", str(args.max_epoch),
        "--batch-size", str(batch_size),
        "--batch-size-valid", "32",
        "--bf16",
        "--update-freq", str(update_freq),
        "--seed", "1",
        "--tensorboard-logdir", str(tensorboard_output),
        "--log-interval", "100",
        "--log-format", "simple",
        "--validate-interval", "1",
        "--best-checkpoint-metric", "valid_bedroc",
        "--maximize-best-checkpoint-metric",
        "--patience", "2000",
        "--all-gather-list-size", "2048000",
        "--save-dir", str(args.output_dir),
        "--tmp-save-dir", str(temporary_output),
        "--keep-last-epochs", "5",
        "--find-unused-parameters",
        "--pdb-seq-map", str(args.sequence_map),
        "--finetune-mol-model", str(args.base_checkpoint),
        "--finetune-pocket-model", str(args.base_checkpoint),
    ]
    if is_teacher and args.unfreeze_teacher_unimol:
        command.append("--unfreeze-teacher-unimol")
    if not is_teacher:
        command.extend([
            "--teacher-checkpoint", str(args.teacher_checkpoint),
            "--distill-alpha", str(args.alpha),
            "--distill-temperature", str(args.temperature),
        ])
        if args.hard_negative_mining:
            command.extend([
                "--hnm-enable",
                "--hnm-queue-size", str(args.hnm_queue_size),
                "--hnm-topk", str(args.hnm_topk),
                "--hnm-ambiguous-frac", str(args.hnm_ambiguous_frac),
                "--hnm-warmup-updates", str(args.hnm_warmup_updates),
            ])

    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": args.gpus,
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "OMP_NUM_THREADS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=repository_root, env=environment, check=True)


if __name__ == "__main__":
    main()