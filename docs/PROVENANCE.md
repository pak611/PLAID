# Provenance

This repository extracts the PLAID method from the local EXP_NO9 teacher-student study while deliberately excluding the broader benchmarking project.

## Included

- The complete `unimol` user module required by UniCore, including the PLAID-specific teacher/student model, distillation loss, sequence-aware data helpers, task implementation, and test entry point.
- Parameterized training and LIT-PCBA evaluation scripts derived from the EXP_NO9 alpha-specific wrappers.
- Documentation of the external PDBBind, LIT-PCBA, sequence-map, checkpoint, and ProtBERT dependencies.

## Excluded

- The EXP_NO9 analysis notebooks and their output-heavy execution state.
- Alpha ablation wrappers, resume wrappers, plotting scripts, Cohen's $d$ analyses, result CSVs, figures, cached embeddings, logs, and TensorBoard runs.
- Checkpoints, LMDB datasets, Hugging Face caches, and all other generated artifacts.
- Unrelated project-root benchmarks and model families.

## Upstream attribution

The `unimol` module originated from [DrugCLIP](https://github.com/bowen-gao/DrugCLIP), which is MIT licensed. PLAID-specific local additions are in `unimol/models/plaid.py`, `unimol/losses/distillation.py`, and the associated sequence-aware task and data files. The original MIT license is preserved in [LICENSE](../LICENSE).

Please cite DrugCLIP when using the inherited implementation:

```bibtex
@inproceedings{gao2023drugclip,
  author = {Gao, Bowen and Qiang, Bo and Tan, Haichuan and Jia, Yinjun and Ren, Minsi and Lu, Minsi and Liu, Jingjing and Ma, Wei-Ying and Lan, Yanyan},
  title = {DrugCLIP: Contrastive Protein-Molecule Representation Learning for Virtual Screening},
  booktitle = {NeurIPS},
  year = {2023}
}
```