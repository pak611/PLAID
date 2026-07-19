# External data and weights

PLAID does not redistribute datasets or model weights. Supply these local paths to the commands in the repository root.

## Training inputs

| Asset | Required contents | CLI argument |
| --- | --- | --- |
| PDBBind LMDB directory | `train.lmdb`, `valid.lmdb`, `dict_mol.txt`, `dict_pkt.txt` | `--data-dir` |
| PDB ID sequence map | serialized PDB ID to protein sequence mapping | `--sequence-map` |
| Base DrugCLIP checkpoint | pretrained UniMol molecule and pocket encoder weights | `--base-checkpoint` |
| PLAID teacher checkpoint | trained `plaid_teacher` checkpoint | `--teacher-checkpoint` for student training |

The dataset must include the sequence information consumed by the sequence-aware `drugclip` task. The experiment source used `/data/DrugCLIP/pdbbind_only`, `/data/DrugCLIP/pdbbind_pdbid_to_seq.pkl`, and `/data/DrugCLIP/checkpoint_best.pt`; the standalone scripts accept arbitrary paths instead.

## LIT-PCBA evaluation inputs

Pass the LIT-PCBA directory containing the target datasets to `scripts/evaluate.py --data-dir`. The original experiment used `/data/DrugCLIP/lit_pcba` with targets ADRB2, ALDH1, ESR1_ago, ESR1_ant, FEN1, GBA, IDH1, KAT2A, MAPK1, MTORC1, OPRK1, PKM2, PPARG, TP53, and VDR.

## ProtBERT weights

ProtBERT weights are loaded through Hugging Face Transformers at runtime. They are cached by Transformers and are not committed to this repository.