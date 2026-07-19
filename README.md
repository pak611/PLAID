# PLAID

PLAID is a protein-ligand retrieval model trained by distilling a cross-encoder teacher into a fast bi-encoder student.

- **Ligand encoder:** UniMol over 3D ligand conformers.
- **Protein encoder:** ProtBERT over full protein sequences.
- **Teacher:** bidirectional token-level cross-attention between protein and ligand representations.
- **Student:** independent protein and ligand encoders scored by a dot product.
- **Objective:** $\alpha L_{\mathrm{InfoNCE}} + (1 - \alpha)L_{\mathrm{KL}}$, with bidirectional temperature-scaled KL distillation.

This repository is the standalone, source-only extraction of the PLAID workflow from `project-root/benchmarks/experiments/EXP_NO9_TEACHER_STUDENT`. It intentionally excludes benchmark-specific analysis, large datasets, checkpoints, cached embeddings, TensorBoard logs, and generated figures.

## Repository layout

```
unimol/             UniMol/DrugCLIP user module with PLAID extensions
scripts/train.py    Train a cross-encoder teacher or distilled student
scripts/evaluate.py Run LIT-PCBA inference for a trained student
data/README.md      Required external data and checkpoint layout
docs/PROVENANCE.md  Extraction scope and upstream attribution
```

## Installation

Use Python 3.10 or newer with CUDA-compatible PyTorch. Create an environment, install the dependencies, and make the UniMol module available to UniCore:

```bash
python -m pip install -r requirements.txt
```

`transformers` downloads ProtBERT weights on first use. Configure `HF_HOME` when its cache should live outside the default user cache.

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

## Evaluation

Run LIT-PCBA inference for a trained bi-encoder student:

```bash
python scripts/evaluate.py \
  --data-dir /path/to/lit_pcba \
  --sequence-map /path/to/pdbbind_pdbid_to_seq.pkl \
  --checkpoint runs/student-alpha05/checkpoint_best.pt \
  --results-dir results/litpcba
```

The training and evaluation scripts print their exact `unicore-train` or `unimol/test.py` command before executing it.

## Provenance and license

PLAID is based on the MIT-licensed [DrugCLIP](https://github.com/bowen-gao/DrugCLIP) codebase and uses its UniMol user module. See [LICENSE](LICENSE) and [docs/PROVENANCE.md](docs/PROVENANCE.md) for attribution and the precise extraction scope.