# EXP_NO9 inventory

The following local artifacts were reviewed when extracting PLAID from `project-root/benchmarks/experiments/EXP_NO9_TEACHER_STUDENT`.

| Artifact | Role | Standalone treatment |
| --- | --- | --- |
| `EXP_NO9.ipynb` | Main stage-by-stage teacher/student experiment | Replaced by parameterized `scripts/train.py` and `scripts/evaluate.py`; excluded because it embeds long execution output and machine-specific paths. |
| `EXP_NO9_LITPCBA_PERPROTEIN.ipynb` | Per-protein LIT-PCBA analysis | Excluded as benchmark analysis. |
| `dude_finetuning_evaluation.ipynb` | DUD-E finetuning evaluation | Excluded as benchmark analysis. |
| `teacher_top_ranked_viz.ipynb` | Teacher ranking visualization | Excluded as benchmark analysis. |
| `train_fusionclip_alpha{0.0,0.25,0.75,1.0}.py` | Student ablation launchers | Consolidated into `scripts/train.py student --alpha`. |
| `resume_train_alpha*_to100.py` | Ablation resume launchers | Excluded; use UniCore checkpoint resume options when needed. |
| `eval_litpcba_alpha{0.0,0.25,0.75,1.0}.py` | Student LIT-PCBA launchers | Consolidated into `scripts/evaluate.py`. |
| `compute_cohens_d_*.py`, `plot_*.py` | Statistical and publication plotting | Excluded as benchmark reporting. |
| `results/`, `figures/`, `cohens_d_results/`, PNG files | Generated outputs and cached embeddings | Excluded. |

## Runtime assets

| Asset | Original local location | Standalone treatment |
| --- | --- | --- |
| Base DrugCLIP checkpoint | `/data/DrugCLIP/checkpoint_best.pt` | External `--base-checkpoint` input. |
| PDBBind LMDB train/validation data | `/data/DrugCLIP/pdbbind_only/` | External `--data-dir` input for training. |
| PDB ID to sequence mapping | `/data/DrugCLIP/pdbbind_pdbid_to_seq.pkl` | External `--sequence-map` input. |
| LIT-PCBA target data | `/data/DrugCLIP/lit_pcba/` | External `--data-dir` input for evaluation. |
| Teacher and student checkpoints | historical experiment `savedir_*` directories | External inputs or outputs under ignored `runs/`. |
| ProtBERT model weights | Hugging Face Transformers cache | Downloaded/cached at runtime; not committed. |

The source necessary to run the teacher and student is included under `unimol/`; no runtime asset above is included in this repository.