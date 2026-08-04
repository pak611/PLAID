# PLAID

PLAID is a protein-ligand retrieval model trained by distilling a cross-encoder teacher into a fast bi-encoder student.

- **Ligand encoder:** UniMol over 3D ligand conformers.
- **Protein encoder:** ProtBERT over full protein sequences.
- **Teacher:** bidirectional token-level cross-attention between protein and ligand representations.
- **Student:** independent protein and ligand encoders scored by a dot product.
- **Objective:** $\alpha L_{\mathrm{InfoNCE}} + (1 - \alpha)L_{\mathrm{KL}}$, with bidirectional temperature-scaled KL distillation.

This repository is the standalone, source-only extraction of the PLAID workflow from `project-root/benchmarks/experiments/EXP_NO9_TEACHER_STUDENT`. It intentionally excludes benchmark-specific analysis, large datasets, cached embeddings, TensorBoard logs, and generated figures, aside from the two trained checkpoints described below.

## Repository layout

```
unimol/             UniMol/DrugCLIP user module with PLAID extensions
scripts/train.py    Train a cross-encoder teacher or distilled student
scripts/evaluate.py Run LIT-PCBA inference for a trained student
data/README.md      Required external data and checkpoint layout
docs/PROVENANCE.md  Extraction scope and upstream attribution
```

## Installation

Use Python 3.10 or newer with CUDA-compatible PyTorch. PLAID is intended to run in its own virtual environment; do not rely on a broader project environment whose packages may mask missing dependencies. Create and activate an environment from this repository:

```bash
cd PLAID
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the CUDA-compatible PyTorch build for the target machine from [pytorch.org](https://pytorch.org/get-started/locally/), then install PLAID's remaining dependencies:

```bash
python -m pip install -r requirements.txt ipykernel
```

Verify that the active environment can run PLAID before starting a training job:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
unicore-train --help
```

`ipykernel` is needed only for the included notebook. `transformers` downloads ProtBERT weights on first use. Configure `HF_HOME` when its cache should live outside the default user cache, for example `export HF_HOME="$PWD/.cache/huggingface"`. Select this `.venv` as the notebook kernel before running [notebooks/PLAID_training_and_evaluation.ipynb](notebooks/PLAID_training_and_evaluation.ipynb).

## Training

Prepare the PDBBind LMDB dataset, its sequence map, and the base DrugCLIP checkpoint as described in [data/README.md](data/README.md).

Train the cross-encoder teacher:

```bash
python scripts/train.py teacher \
  --data-dir /path/to/pdbbind_only \
  --sequence-map /path/to/pdbbind_pdbid_to_seq.pkl \
  --base-checkpoint /path/to/checkpoint_best.pt \
  --output-dir runs/teacher
```

Train the distilled student with the recommended balanced objective ($\alpha = 0.5$, $T = 4$):

```bash
python scripts/train.py student \
  --data-dir /path/to/pdbbind_only \
  --sequence-map /path/to/pdbbind_pdbid_to_seq.pkl \
  --base-checkpoint /path/to/checkpoint_best.pt \
  --teacher-checkpoint runs/teacher/checkpoint_best.pt \
  --output-dir runs/student-alpha05 \
  --alpha 0.5 --temperature 4.0
```

Use `--gpus`, `--batch-size`, `--update-freq`, and `--max-epoch` to match available hardware. The defaults reproduce the two-GPU PDBBind setup used in EXP_NO9.

### Teacher-guided hard-negative mining (optional)

Plain distillation (above) only ever contrasts a query pocket against the ligands in its own minibatch, which are usually easy negatives and give the student little signal about its specific ranking mistakes. Pass `--hard-negative-mining` to instead train with `--loss contrastive_distill_hnm`, which maintains a rolling cross-batch memory bank of recently seen ligands and, for every query pocket:

1. retrieves the student's current top-K highest-scoring ligands from that memory bank (not just the current batch);
2. rescores those candidates with the frozen teacher;
3. splits them by teacher score — low-scoring candidates become extra **corrective hard negatives** appended to the InfoNCE denominator, while high-scoring candidates are treated as **ambiguous, teacher-supported** pairs that only contribute through an auxiliary KL term (never punished as negatives).

```bash
python scripts/train.py student \
  --data-dir /path/to/pdbbind_only \
  --sequence-map /path/to/pdbbind_pdbid_to_seq.pkl \
  --base-checkpoint /path/to/checkpoint_best.pt \
  --teacher-checkpoint runs/teacher/checkpoint_best.pt \
  --output-dir runs/student-hnm \
  --alpha 0.5 --temperature 4.0 \
  --hard-negative-mining --hnm-queue-size 4096 --hnm-topk 8 --hnm-ambiguous-frac 0.25
```

`--hnm-warmup-updates` (default 200) delays mining until the memory bank has filled up. See [unimol/losses/distillation_hnm.py](unimol/losses/distillation_hnm.py) for the full design notes.

**Memory note:** each HNM step re-encodes up to `hnm_topk * batch_size` extra candidates through both the student's and the teacher's mol encoders, on top of the regular batch. This adds a variable, batch-dependent amount of GPU memory that can approach the device limit on large models/pockets. The loss catches out-of-memory errors from this candidate re-encoding locally and just skips the HNM terms for that step (rather than letting the exception propagate to `unicore`'s generic per-rank OOM recovery, which can desynchronize DDP ranks and hang on the next collective). It's still recommended to set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce allocator fragmentation, and to lower `--hnm-topk`/`--hnm-queue-size` if OOMs are frequent.

## Evaluation

Run LIT-PCBA inference for a trained bi-encoder student:

```bash
ln -s /path/to/lit_pcba data/lit_pcba   # unimol/tasks/drugclip.py reads PCBA targets relative to cwd
python scripts/evaluate.py \
  --data-dir /path/to/pdbbind_only \
  --sequence-map /path/to/pdbbind_pdbid_to_seq.pkl \
  --checkpoint runs/student-alpha05/checkpoint_best.pt \
  --results-dir results/litpcba
```

`--data-dir` only supplies `dict_mol.txt`/`dict_pkt.txt` for model setup; point it at `pdbbind_only`, not `lit_pcba`. The PCBA target LMDBs themselves are read from `./data/lit_pcba/<target>/` relative to the repository root, hence the symlink.

The training and evaluation scripts print their exact `unicore-train` or `unimol/test.py` command before executing it.

## Pretrained checkpoints

This repository ships the two checkpoints used to produce the LIT-PCBA results below, tracked with [Git LFS](https://git-lfs.com) (`git lfs install` before cloning, or `git lfs pull` after). GitHub LFS caps individual files at 2 GiB, so each checkpoint is split into parts and must be reassembled after checkout:

| Checkpoint | Size | Description |
| --- | --- | --- |
| `runs/teacher/checkpoint_best.pt.part*` | ~2.2 GB | `plaid_teacher` cross-encoder, 50 epochs on PDBBind |
| `runs/student-alpha05/checkpoint_best.pt.part*` | ~4.0 GB | `plaid` distilled student ($\alpha=0.5$, $T=4$), 50 epochs, `valid_bedroc 0.493` |

```bash
cat runs/teacher/checkpoint_best.pt.part* > runs/teacher/checkpoint_best.pt
cat runs/student-alpha05/checkpoint_best.pt.part* > runs/student-alpha05/checkpoint_best.pt
```

Zero-shot LIT-PCBA evaluation of the student checkpoint across all 15 targets: mean AUC **0.575**, mean BEDROC **0.045**, mean EF at 0.5%/1%/2%/5% cutoffs of **4.58 / 3.25 / 3.13 / 1.98**. Best-performing targets were PPARG, ESR1_ago, and OPRK1; weakest were GBA and IDH1 (near random), consistent with LIT-PCBA's known difficulty for structure-based virtual screening.

## Provenance and license

PLAID is based on the MIT-licensed [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) codebase and uses its UniMol user module. See [LICENSE](LICENSE) and [docs/PROVENANCE.md](docs/PROVENANCE.md) for attribution and the precise extraction scope.