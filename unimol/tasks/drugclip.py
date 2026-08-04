# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from IPython import embed as debug_embedded
import json
import logging
import os
from collections.abc import Iterable
from sklearn.metrics import roc_auc_score
from xmlrpc.client import Boolean
import numpy as np
import torch
import pickle
import lmdb
from tqdm import tqdm
from unicore import checkpoint_utils
import unicore
from unicore.data import (AppendTokenDataset, Dictionary, EpochShuffleDataset,
                          FromNumpyDataset, NestedDictionaryDataset,
                          PrependTokenDataset, RawArrayDataset,LMDBDataset, RawLabelDataset,
                          RightPadDataset, RightPadDataset2D, TokenizeDataset,SortDataset,data_utils)
from unicore.tasks import UnicoreTask, register_task
from unimol.data import (AffinityDataset, CroppingPocketDataset,
                         CrossDistanceDataset, DistanceDataset,
                         EdgeTypeDataset, KeyDataset, LengthDataset,
                         NormalizeDataset, NormalizeDockingPoseDataset,
                         PrependAndAppend2DDataset, RemoveHydrogenDataset,
                         RemoveHydrogenPocketDataset, RightPadDatasetCoord,
                         RightPadDatasetCross2D, TTADockingPoseDataset, AffinityTestDataset, AffinityValidDataset, AffinityMolDataset, AffinityPocketDataset, ResamplingDataset,
                         ResidueToSeqDataset, PdbSeqDataset)
#from skchem.metrics import bedroc_score
from rdkit.ML.Scoring.Scoring import CalcBEDROC, CalcAUC, CalcEnrichment
from sklearn.metrics import roc_curve
logger = logging.getLogger(__name__)


def _ensure_task_max_seq_len(args, default: int = 512) -> int:
    max_seq_len = getattr(args, "max_seq_len", None)
    if not isinstance(max_seq_len, int) or max_seq_len <= 1:
        max_seq_len = default
        args.max_seq_len = max_seq_len
    return max_seq_len


def re_new(y_true, y_score, ratio):
    fp = 0
    tp = 0
    p = sum(y_true)
    n = len(y_true) - p
    num = ratio*n
    sort_index = np.argsort(y_score)[::-1]
    for i in range(len(sort_index)):
        index = sort_index[i]
        if y_true[index] == 1:
            tp += 1
        else:
            fp += 1
            if fp>= num:
                break
    return (tp*n)/(p*fp)


def calc_re(y_true, y_score, ratio_list):
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    #print(fpr, tpr)
    res = {}
    res2 = {}
    total_active_compounds = sum(y_true)
    total_compounds = len(y_true)

    # for ratio in ratio_list:
    #     for i, t in enumerate(fpr):
    #         if t > ratio:
    #             #print(fpr[i], tpr[i])
    #             if fpr[i-1]==0:
    #                 res[str(ratio)]=tpr[i]/fpr[i]
    #             else:
    #                 res[str(ratio)]=tpr[i-1]/fpr[i-1]
    #             break
    
    for ratio in ratio_list:
        res2[str(ratio)] = re_new(y_true, y_score, ratio)

    #print(res)
    #print(res2)
    return res2

def cal_metrics(y_true, y_score, alpha):
    """
    Calculate BEDROC score.

    Parameters:
    - y_true: true binary labels (0 or 1)
    - y_score: predicted scores or probabilities
    - alpha: parameter controlling the degree of early retrieval emphasis

    Returns:
    - BEDROC score
    """
    
        # concate res_single and labels
    scores = np.expand_dims(y_score, axis=1)
    y_true = np.expand_dims(y_true, axis=1)
    scores = np.concatenate((scores, y_true), axis=1)
    # inverse sort scores based on first column
    scores = scores[scores[:,0].argsort()[::-1]]
    bedroc = CalcBEDROC(scores, 1, 80.5)
    count = 0
    # sort y_score, return index
    index  = np.argsort(y_score)[::-1]
    for i in range(int(len(index)*0.005)):
        if y_true[index[i]] == 1:
            count += 1
    auc = CalcAUC(scores, 1)
    ef_list = CalcEnrichment(scores, 1, [0.005, 0.01, 0.02, 0.05])
    ef = {
        "0.005": ef_list[0],
        "0.01": ef_list[1],
        "0.02": ef_list[2],
        "0.05": ef_list[3]
    }
    re_list = calc_re(y_true, y_score, [0.005, 0.01, 0.02, 0.05])
    return auc, bedroc, ef, re_list


def _score_distribution(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
    }


def _metric_distribution(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {
            "p25": None,
            "p50": None,
            "p75": None,
            "mean": None,
        }
    return {
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "mean": float(np.mean(values)),
    }


def _target_pocket_similarity_scores(pocket_reps, mol_reps):
    pocket_reps = np.asarray(pocket_reps, dtype=np.float32)
    mol_reps = np.asarray(mol_reps, dtype=np.float32)

    if pocket_reps.ndim == 1:
        pocket_reps = pocket_reps[None, :]

    target_pocket_rep = pocket_reps.mean(axis=0)
    target_pocket_norm = np.linalg.norm(target_pocket_rep)
    if target_pocket_norm > 0:
        target_pocket_rep = target_pocket_rep / target_pocket_norm

    return mol_reps @ target_pocket_rep



@register_task("drugclip")
class DrugCLIP(UnicoreTask):
    """Task for training transformer auto-encoder models."""

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument(
            "data",
            help="downstream data path",
        )
        parser.add_argument(
            "--finetune-mol-model",
            default=None,
            type=str,
            help="pretrained molecular model path",
        )
        parser.add_argument(
            "--finetune-pocket-model",
            default=None,
            type=str,
            help="pretrained pocket model path",
        )
        parser.add_argument(
            "--dist-threshold",
            type=float,
            default=6.0,
            help="threshold for the distance between the molecule and the pocket",
        )
        parser.add_argument(
            "--max-pocket-atoms",
            type=int,
            default=256,
            help="selected maximum number of atoms in a pocket",
        )
        parser.add_argument(
            "--test-model",
            default=False,
            type=Boolean,
            help="whether test model",
        )
        parser.add_argument("--reg", action="store_true", help="regression task")
        parser.add_argument(
            "--pdb-seq-map",
            default=None,
            type=str,
            help="path to pickle file mapping PDB IDs to full protein sequences "
                 "(built by py_scripts/build_pdbid_seq_map.py). When provided, "
                 "ProtBERT receives the full canonical protein sequence instead "
                 "of only the pocket residues.",
        )
        # PLAID distillation hyperparameters
        parser.add_argument(
            "--distill-alpha",
            type=float,
            default=0.5,
            help="Weight of InfoNCE loss vs KL distillation loss (0=pure KL, 1=pure InfoNCE).",
        )
        parser.add_argument(
            "--distill-temperature",
            type=float,
            default=4.0,
            help="Temperature for soft targets in contrastive distillation.",
        )
        # PLAID teacher-guided hard-negative mining (contrastive_distill_hnm loss)
        parser.add_argument(
            "--hnm-enable",
            action="store_true",
            help="Enable teacher-guided cross-batch hard-negative mining "
                 "(requires --loss contrastive_distill_hnm).",
        )
        parser.add_argument(
            "--hnm-queue-size",
            type=int,
            default=4096,
            help="Capacity (in ligands) of the rolling cross-batch memory bank.",
        )
        parser.add_argument(
            "--hnm-topk",
            type=int,
            default=8,
            help="Number of candidates the student retrieves per query pocket "
                 "from the memory bank.",
        )
        parser.add_argument(
            "--hnm-ambiguous-frac",
            type=float,
            default=0.25,
            help="Fraction of the top-K retrieved candidates (ranked by teacher "
                 "score) treated as ambiguous/teacher-supported rather than as "
                 "corrective hard negatives.",
        )
        parser.add_argument(
            "--hnm-warmup-updates",
            type=int,
            default=200,
            help="Number of optimizer steps to fill the memory bank before "
                 "hard-negative mining kicks in.",
        )

    def __init__(self, args, dictionary, pocket_dictionary):
        super().__init__(args)
        self.dictionary = dictionary
        self.pocket_dictionary = pocket_dictionary
        self.seed = args.seed
        # add mask token
        self.mask_idx = dictionary.add_symbol("[MASK]", is_special=True)
        self.pocket_mask_idx = pocket_dictionary.add_symbol("[MASK]", is_special=True)
        self.mol_reps = None
        self.keys = None

    @classmethod
    def setup_task(cls, args, **kwargs):
        mol_dictionary = Dictionary.load(os.path.join(args.data, "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(os.path.join(args.data, "dict_pkt.txt"))
        logger.info("ligand dictionary: {} types".format(len(mol_dictionary)))
        logger.info("pocket dictionary: {} types".format(len(pocket_dictionary)))
        return cls(args, mol_dictionary, pocket_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        'smi','pocket','atoms','coordinates','pocket_atoms','pocket_coordinates'
        Args:
            split (str): name of the data scoure (e.g., bppp)
        """
        max_seq_len = _ensure_task_max_seq_len(self.args)
        data_path = os.path.join(self.args.data, split + ".lmdb")
        dataset = LMDBDataset(data_path)
        if split.startswith("train"):
            smi_dataset = KeyDataset(dataset, "smi")
            poc_dataset = KeyDataset(dataset, "pocket")
            # FusionCLIP: full-protein AA sequence for ProtBERT (falls back to
            # pocket residue sequence when PDB ID is absent from the map).
            pdb_seq_map_path = getattr(self.args, 'pdb_seq_map', None)
            pocket_seq_dataset = PdbSeqDataset(
                KeyDataset(dataset, "pocket"),
                KeyDataset(dataset, "residue"),
                seq_map_path=pdb_seq_map_path,
            )
            
            dataset = AffinityDataset(
                dataset,
                self.args.seed,
                "atoms",
                "coordinates",
                "pocket_atoms",
                "pocket_coordinates",
                "label",
                True,
            )
            tgt_dataset = KeyDataset(dataset, "affinity")
            
        else:
            # FusionCLIP: read sequences from raw LMDB before AffinityDataset drops the keys
            pdb_seq_map_path = getattr(self.args, 'pdb_seq_map', None)
            pocket_seq_dataset = PdbSeqDataset(
                KeyDataset(dataset, "pocket"),
                KeyDataset(dataset, "residue"),
                seq_map_path=pdb_seq_map_path,
            )
            dataset = AffinityDataset(
                dataset,
                self.args.seed,
                "atoms",
                "coordinates",
                "pocket_atoms",
                "pocket_coordinates",
                "label",
            )
            tgt_dataset = KeyDataset(dataset, "affinity")
            smi_dataset = KeyDataset(dataset, "smi")
            poc_dataset = KeyDataset(dataset, "pocket")


        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenPocketDataset(
            dataset,
            "pocket_atoms",
            "pocket_coordinates",
            True,
            True,
        )
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket_atoms",
            "pocket_coordinates",
            self.args.max_pocket_atoms,
        )

        dataset = RemoveHydrogenDataset(dataset, "atoms", "coordinates", True, True)


        apo_dataset = NormalizeDataset(dataset, "coordinates")
        apo_dataset = NormalizeDataset(apo_dataset, "pocket_coordinates")

        src_dataset = KeyDataset(apo_dataset, "atoms")
        mol_len_dataset = LengthDataset(src_dataset)
        src_dataset = TokenizeDataset(
            src_dataset, self.dictionary, max_seq_len=max_seq_len
        )
        coord_dataset = KeyDataset(apo_dataset, "coordinates")
        src_dataset = PrependAndAppend(
            src_dataset, self.dictionary.bos(), self.dictionary.eos()
        )
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)

        src_pocket_dataset = KeyDataset(apo_dataset, "pocket_atoms")
        pocket_len_dataset = LengthDataset(src_pocket_dataset)
        src_pocket_dataset = TokenizeDataset(
            src_pocket_dataset,
            self.pocket_dictionary,
            max_seq_len=max_seq_len,
        )
        coord_pocket_dataset = KeyDataset(apo_dataset, "pocket_coordinates")
        src_pocket_dataset = PrependAndAppend(
            src_pocket_dataset,
            self.pocket_dictionary.bos(),
            self.pocket_dictionary.eos(),
        )
        pocket_edge_type = EdgeTypeDataset(
            src_pocket_dataset, len(self.pocket_dictionary)
        )
        coord_pocket_dataset = FromNumpyDataset(coord_pocket_dataset)
        distance_pocket_dataset = DistanceDataset(coord_pocket_dataset)
        coord_pocket_dataset = PrependAndAppend(coord_pocket_dataset, 0.0, 0.0)
        distance_pocket_dataset = PrependAndAppend2DDataset(
            distance_pocket_dataset, 0.0
        )

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "mol_src_tokens": RightPadDataset(
                        src_dataset,
                        pad_idx=self.dictionary.pad(),
                    ),
                    "mol_src_distance": RightPadDataset2D(
                        distance_dataset,
                        pad_idx=0,
                    ),
                    "mol_src_edge_type": RightPadDataset2D(
                        edge_type,
                        pad_idx=0,
                    ),
                    "pocket_src_tokens": RightPadDataset(
                        src_pocket_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket_src_distance": RightPadDataset2D(
                        distance_pocket_dataset,
                        pad_idx=0,
                    ),
                    "pocket_src_edge_type": RightPadDataset2D(
                        pocket_edge_type,
                        pad_idx=0,
                    ),
                    "pocket_src_coord": RightPadDatasetCoord(
                        coord_pocket_dataset,
                        pad_idx=0,
                    ),
                    "mol_len": RawArrayDataset(mol_len_dataset),
                    "pocket_len": RawArrayDataset(pocket_len_dataset)
                },
                "target": {
                    "finetune_target": RawLabelDataset(tgt_dataset),
                },
                "smi_name": RawArrayDataset(smi_dataset),
                "pocket_name": RawArrayDataset(poc_dataset),
                "pocket_seq": RawArrayDataset(pocket_seq_dataset),
            },
        )
        if split == "train":
            with data_utils.numpy_seed(self.args.seed):
                shuffle = np.random.permutation(len(src_dataset))

            self.datasets[split] = SortDataset(
                nest_dataset,
                sort_order=[shuffle],
            )
            self.datasets[split] = ResamplingDataset(
                self.datasets[split]
            )
        else:
            self.datasets[split] = nest_dataset


    

    def load_mols_dataset(self, data_path,atoms,coords, **kwargs):
        max_seq_len = _ensure_task_max_seq_len(self.args)
 
        dataset = LMDBDataset(data_path)
        label_dataset = KeyDataset(dataset, "label")
        dataset = AffinityMolDataset(
            dataset,
            self.args.seed,
            atoms,
            coords,
            False,
        )
        
        smi_dataset = KeyDataset(dataset, "smi")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)



        dataset = RemoveHydrogenDataset(dataset, "atoms", "coordinates", True, True)


        apo_dataset = NormalizeDataset(dataset, "coordinates")

        src_dataset = KeyDataset(apo_dataset, "atoms")
        len_dataset = LengthDataset(src_dataset)
        src_dataset = TokenizeDataset(
            src_dataset, self.dictionary, max_seq_len=max_seq_len
        )
        coord_dataset = KeyDataset(apo_dataset, "coordinates")
        src_dataset = PrependAndAppend(
            src_dataset, self.dictionary.bos(), self.dictionary.eos()
        )
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)


        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "mol_src_tokens": RightPadDataset(
                        src_dataset,
                        pad_idx=self.dictionary.pad(),
                    ),
                    "mol_src_distance": RightPadDataset2D(
                        distance_dataset,
                        pad_idx=0,
                    ),
                    "mol_src_edge_type": RightPadDataset2D(
                        edge_type,
                        pad_idx=0,
                    ),
                },
                "smi_name": RawArrayDataset(smi_dataset),
                "target":  RawArrayDataset(label_dataset),
                "mol_len": RawArrayDataset(len_dataset),
            },
        )
        return nest_dataset
    

    def load_retrieval_mols_dataset(self, data_path,atoms,coords, **kwargs):
        max_seq_len = _ensure_task_max_seq_len(self.args)
 
        dataset = LMDBDataset(data_path)
        dataset = AffinityMolDataset(
            dataset,
            self.args.seed,
            atoms,
            coords,
            False,
        )
        
        smi_dataset = KeyDataset(dataset, "smi")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)



        dataset = RemoveHydrogenDataset(dataset, "atoms", "coordinates", True, True)


        apo_dataset = NormalizeDataset(dataset, "coordinates")

        src_dataset = KeyDataset(apo_dataset, "atoms")
        len_dataset = LengthDataset(src_dataset)
        src_dataset = TokenizeDataset(
            src_dataset, self.dictionary, max_seq_len=max_seq_len
        )
        coord_dataset = KeyDataset(apo_dataset, "coordinates")
        src_dataset = PrependAndAppend(
            src_dataset, self.dictionary.bos(), self.dictionary.eos()
        )
        edge_type = EdgeTypeDataset(src_dataset, len(self.dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        distance_dataset = DistanceDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = PrependAndAppend2DDataset(distance_dataset, 0.0)


        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "mol_src_tokens": RightPadDataset(
                        src_dataset,
                        pad_idx=self.dictionary.pad(),
                    ),
                    "mol_src_distance": RightPadDataset2D(
                        distance_dataset,
                        pad_idx=0,
                    ),
                    "mol_src_edge_type": RightPadDataset2D(
                        edge_type,
                        pad_idx=0,
                    ),
                },
                "smi_name": RawArrayDataset(smi_dataset),
                "mol_len": RawArrayDataset(len_dataset),
            },
        )
        return nest_dataset

    def load_pockets_dataset(self, data_path, **kwargs):
        max_seq_len = _ensure_task_max_seq_len(self.args)

        raw_dataset = LMDBDataset(data_path)
        # FusionCLIP: full-protein sequence for ProtBERT; falls back to
        # pocket residue sequence for pocket IDs absent from the map.
        pdb_seq_map_path = getattr(self.args, 'pdb_seq_map', None)
        pocket_seq_dataset = PdbSeqDataset(
            KeyDataset(raw_dataset, "pocket"),
            KeyDataset(raw_dataset, "residue"),
            seq_map_path=pdb_seq_map_path,
        )

        dataset = AffinityPocketDataset(
            raw_dataset,
            self.args.seed,
            "pocket_atoms",
            "pocket_coordinates",
            False,
            "pocket"
        )
        poc_dataset = KeyDataset(dataset, "pocket")

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = RemoveHydrogenPocketDataset(
            dataset,
            "pocket_atoms",
            "pocket_coordinates",
            True,
            True,
        )
        dataset = CroppingPocketDataset(
            dataset,
            self.seed,
            "pocket_atoms",
            "pocket_coordinates",
            self.args.max_pocket_atoms,
        )




        apo_dataset = NormalizeDataset(dataset, "pocket_coordinates")



        src_pocket_dataset = KeyDataset(apo_dataset, "pocket_atoms")
        len_dataset = LengthDataset(src_pocket_dataset)
        src_pocket_dataset = TokenizeDataset(
            src_pocket_dataset,
            self.pocket_dictionary,
            max_seq_len=max_seq_len,
        )
        coord_pocket_dataset = KeyDataset(apo_dataset, "pocket_coordinates")
        src_pocket_dataset = PrependAndAppend(
            src_pocket_dataset,
            self.pocket_dictionary.bos(),
            self.pocket_dictionary.eos(),
        )
        pocket_edge_type = EdgeTypeDataset(
            src_pocket_dataset, len(self.pocket_dictionary)
        )
        coord_pocket_dataset = FromNumpyDataset(coord_pocket_dataset)
        distance_pocket_dataset = DistanceDataset(coord_pocket_dataset)
        coord_pocket_dataset = PrependAndAppend(coord_pocket_dataset, 0.0, 0.0)
        distance_pocket_dataset = PrependAndAppend2DDataset(
            distance_pocket_dataset, 0.0
        )

        nest_dataset = NestedDictionaryDataset(
            {
                "net_input": {
                    "pocket_src_tokens": RightPadDataset(
                        src_pocket_dataset,
                        pad_idx=self.pocket_dictionary.pad(),
                    ),
                    "pocket_src_distance": RightPadDataset2D(
                        distance_pocket_dataset,
                        pad_idx=0,
                    ),
                    "pocket_src_edge_type": RightPadDataset2D(
                        pocket_edge_type,
                        pad_idx=0,
                    ),
                    "pocket_src_coord": RightPadDatasetCoord(
                        coord_pocket_dataset,
                        pad_idx=0,
                    ),
                },
                "pocket_name": RawArrayDataset(poc_dataset),
                "pocket_len": RawArrayDataset(len_dataset),
                "pocket_seq": RawArrayDataset(pocket_seq_dataset),
            },
        )
        return nest_dataset

    def build_model(self, args):
        from unicore import models

        model = models.build_model(args, self)
        
        if args.finetune_mol_model is not None:
            print("load pretrain model weight from...", args.finetune_mol_model)
            state = checkpoint_utils.load_checkpoint_to_cpu(
                args.finetune_mol_model,
            )
            model.mol_model.load_state_dict(state["model"], strict=False)
            
        if args.finetune_pocket_model is not None:
            if hasattr(model, 'pocket_model'):
                print("load pretrain model weight from...", args.finetune_pocket_model)
                state = checkpoint_utils.load_checkpoint_to_cpu(
                    args.finetune_pocket_model,
                )
                model.pocket_model.load_state_dict(state["model"], strict=False)
            else:
                print("Skipping --finetune-pocket-model: model has no pocket_model (ProtBERT-only pocket).")

        return model

    def train_step(
        self, sample, model, loss, optimizer, update_num, ignore_grad=False
    ):
        """
        Do forward and backward, and return the loss as computed by *loss*
        for the given *model* and *sample*.

        Args:
            sample (dict): the mini-batch. The format is defined by the
                :class:`~unicore.data.UnicoreDataset`.
            model (~unicore.models.BaseUnicoreModel): the model
            loss (~unicore.losses.UnicoreLoss): the loss
            optimizer (~unicore.optim.UnicoreOptimizer): the optimizer
            update_num (int): the current update
            ignore_grad (bool): multiply loss by 0 if this is set to True

        Returns:
            tuple:
                - the loss
                - the sample size, which is used as the denominator for the
                  gradient
                - logging outputs to display while training
        """

        model.train()
        model.set_num_updates(update_num)
        with torch.autograd.profiler.record_function("forward"):
            loss, sample_size, logging_output = loss(model, sample)
        if ignore_grad:
            loss *= 0
        with torch.autograd.profiler.record_function("backward"):
            optimizer.backward(loss)
        return loss, sample_size, logging_output
    
    def valid_step(self, sample, model, loss, test=False):
        model.eval()
        with torch.no_grad():
            loss, sample_size, logging_output = loss(model, sample)
        return loss, sample_size, logging_output


    def test_pcba_target(self, name, model, **kwargs):
        """Encode a dataset with the molecule encoder."""

        #names = "PPARG"
        data_path = "./data/lit_pcba/" + name + "/mols.lmdb"
        mol_dataset = self.load_mols_dataset(data_path, "atoms", "coordinates")
        num_data = len(mol_dataset)
        bsz=64
        #print(num_data//bsz)
        mol_reps = []
        mol_names = []
        labels = []
        
        # generate mol data
        
        mol_data = torch.utils.data.DataLoader(mol_dataset, batch_size=bsz, collate_fn=mol_dataset.collater)
        for _, sample in enumerate(tqdm(mol_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["mol_src_distance"]
            et = sample["net_input"]["mol_src_edge_type"]
            st = sample["net_input"]["mol_src_tokens"]
            mol_emb, _ = model.encode_mol(st, dist, et)
            mol_emb = mol_emb.detach().cpu().numpy()
            mol_reps.append(mol_emb)
            mol_names.extend(sample["smi_name"])
            labels.extend(sample["target"].detach().cpu().numpy())
        mol_reps = np.concatenate(mol_reps, axis=0)
        labels = np.array(labels, dtype=np.int32)
        # generate pocket data
        data_path = "./data/lit_pcba/" + name + "/pockets.lmdb"
        pocket_dataset = self.load_pockets_dataset(data_path)
        pocket_data = torch.utils.data.DataLoader(pocket_dataset, batch_size=bsz, collate_fn=pocket_dataset.collater)
        pocket_reps = []

        for _, sample in enumerate(tqdm(pocket_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["pocket_src_distance"]
            et = sample["net_input"]["pocket_src_edge_type"]
            st = sample["net_input"]["pocket_src_tokens"]
            # FusionCLIP: use encode_pocket which applies ProtBERT cross-attention
            pocket_emb = model.encode_pocket(
                st, dist, et, pocket_seq_list=sample["pocket_seq"]
            )
            pocket_emb = pocket_emb.detach().cpu().numpy()
            pocket_names = sample["pocket_name"]
            pocket_reps.append(pocket_emb)
        pocket_reps = np.concatenate(pocket_reps, axis=0)

        pocket_reps = pocket_reps.astype(np.float32, copy=False)
        mol_reps = mol_reps.astype(np.float32, copy=False)
        res = pocket_reps @ mol_reps.T
        res_single = res.max(axis=0)
        target_similarity_scores = _target_pocket_similarity_scores(pocket_reps, mol_reps)

        if np.allclose(res_single, 0.0):
            print(
                f"[warning] cosine similarities for target {name} collapsed to zero; "
                "run PCBA evaluation in float32 instead of fp16."
            )
        auc, bedroc, ef_list, re_list = cal_metrics(labels, res_single, 80.5)

        similarity_summary = {
            "target": name,
            "strategy": "cosine_similarity_to_mean_target_pocket_embedding",
            "num_pockets": int(pocket_reps.shape[0]),
            "num_samples": int(labels.shape[0]),
            "num_actives": int(np.sum(labels == 1)),
            "num_decoys": int(np.sum(labels == 0)),
            "active_scores": _score_distribution(target_similarity_scores[labels == 1]),
            "decoy_scores": _score_distribution(target_similarity_scores[labels == 0]),
        }

        return auc, bedroc, ef_list, re_list, res_single, labels, similarity_summary, target_similarity_scores
    
    
    

    def test_pcba(self, model, **kwargs):
        #ckpt_date = self.args.finetune_from_model.split("/")[-2]
        #save_name = "/home/gaobowen/DrugClip/test_results/pcba/" + ckpt_date + ".txt"
        save_name = ""
        
        targets = sorted(os.listdir("./data/lit_pcba/"))

        #print(targets)
        auc_list = []
        ef_list = []
        bedroc_list = []

        re_list = {
            "0.005": [],
            "0.01": [],
            "0.02": [],
            "0.05": []
        }
        ef_list = {
            "0.005": [],
            "0.01": [],
            "0.02": [],
            "0.05": []
        }
        similarity_metric_lists = {
            "active_mean": [],
            "active_median": [],
            "active_std": [],
            "decoy_mean": [],
            "decoy_median": [],
            "decoy_std": [],
        }
        all_active_scores = []
        all_decoy_scores = []
        per_target_similarity = []
        for target in targets:
            auc, bedroc, ef, re, res_single, labels, similarity_summary, target_similarity_scores = self.test_pcba_target(target, model)
            auc_list.append(auc)
            bedroc_list.append(bedroc)
            for key in ef:
                ef_list[key].append(ef[key])
            # print("re", re)
            # print("ef", ef)
            for key in re:
                re_list[key].append(re[key])
            all_active_scores.append(target_similarity_scores[labels == 1])
            all_decoy_scores.append(target_similarity_scores[labels == 0])
            per_target_similarity.append(
                {
                    "target": target,
                    "auc": float(auc),
                    "bedroc": float(bedroc),
                    "ef": {k: float(v) for k, v in ef.items()},
                    "re": {k: float(v) for k, v in re.items()},
                    "similarity": similarity_summary,
                    "_scores": res_single.tolist(),
                    "_labels": labels.tolist(),
                }
            )
            active_scores = similarity_summary["active_scores"]
            decoy_scores = similarity_summary["decoy_scores"]
            if active_scores["mean"] is not None:
                similarity_metric_lists["active_mean"].append(active_scores["mean"])
                similarity_metric_lists["active_median"].append(active_scores["median"])
                similarity_metric_lists["active_std"].append(active_scores["std"])
            if decoy_scores["mean"] is not None:
                similarity_metric_lists["decoy_mean"].append(decoy_scores["mean"])
                similarity_metric_lists["decoy_median"].append(decoy_scores["median"])
                similarity_metric_lists["decoy_std"].append(decoy_scores["std"])
        print(auc_list)
        print(ef_list)
        print("auc 25%", np.percentile(auc_list, 25))
        print("auc 50%", np.percentile(auc_list, 50))
        print("auc 75%", np.percentile(auc_list, 75))
        print("auc mean", np.mean(auc_list))
        print("bedroc 25%", np.percentile(bedroc_list, 25))
        print("bedroc 50%", np.percentile(bedroc_list, 50))
        print("bedroc 75%", np.percentile(bedroc_list, 75))
        print("bedroc mean", np.mean(bedroc_list))
        #print(np.median(auc_list))
        #print(np.median(ef_list))
        for key in ef_list:
            print("ef", key, "25%", np.percentile(ef_list[key], 25))
            print("ef",key, "50%", np.percentile(ef_list[key], 50))
            print("ef",key, "75%", np.percentile(ef_list[key], 75))
            print("ef",key, "mean", np.mean(ef_list[key]))
        for key in re_list:
            print("re",key, "25%", np.percentile(re_list[key], 25))
            print("re",key, "50%", np.percentile(re_list[key], 50))
            print("re",key, "75%", np.percentile(re_list[key], 75))
            print("re",key, "mean", np.mean(re_list[key]))

        global_similarity_summary = {
            "active_scores": _score_distribution(np.concatenate(all_active_scores, axis=0) if all_active_scores else []),
            "decoy_scores": _score_distribution(np.concatenate(all_decoy_scores, axis=0) if all_decoy_scores else []),
        }
        per_target_similarity_summary = {
            metric_name: _metric_distribution(metric_values)
            for metric_name, metric_values in similarity_metric_lists.items()
        }

        print("global active similarity", global_similarity_summary["active_scores"])
        print("global decoy similarity", global_similarity_summary["decoy_scores"])
        for metric_name, metric_summary in per_target_similarity_summary.items():
            print(metric_name, metric_summary)

        if self.args.results_path:
            os.makedirs(self.args.results_path, exist_ok=True)
            similarity_output = {
                "global": global_similarity_summary,
                "per_target_summary": per_target_similarity_summary,
                "per_target": per_target_similarity,
            }
            output_path = os.path.join(self.args.results_path, "pcba_similarity_score_summary.json")
            with open(output_path, "w") as f:
                json.dump(similarity_output, f, indent=2)
            print("saved similarity summary", output_path)
            npz_data = {}
            for item in per_target_similarity:
                t = item["target"]
                npz_data[f"{t}_scores"] = item["_scores"]
                npz_data[f"{t}_labels"] = item["_labels"]
            npz_path = os.path.join(self.args.results_path, "scores_labels.npz")
            np.savez_compressed(npz_path, **npz_data)
            print("saved scores/labels", npz_path)

        return 
    
    def test_dude_target(self, target, model, data_dir="./data/DUD-E/raw/all", **kwargs):

        data_path = os.path.join(data_dir, target, "mols.lmdb")
        mol_dataset = self.load_mols_dataset(data_path, "atoms", "coordinates")
        num_data = len(mol_dataset)
        bsz=64
        print(num_data//bsz)
        mol_reps = []
        mol_names = []
        labels = []
        
        # generate mol data
        
        mol_data = torch.utils.data.DataLoader(mol_dataset, batch_size=bsz, collate_fn=mol_dataset.collater)
        for _, sample in enumerate(tqdm(mol_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["mol_src_distance"]
            et = sample["net_input"]["mol_src_edge_type"]
            st = sample["net_input"]["mol_src_tokens"]
            mol_emb, _ = model.encode_mol(st, dist, et)
            mol_emb = mol_emb.detach().cpu().numpy()
            mol_reps.append(mol_emb)
            mol_names.extend(sample["smi_name"])
            labels.extend(sample["target"].detach().cpu().numpy())
        mol_reps = np.concatenate(mol_reps, axis=0)
        labels = np.array(labels, dtype=np.int32)
        # generate pocket data
        data_path = os.path.join(data_dir, target, "pocket.lmdb")
        pocket_dataset = self.load_pockets_dataset(data_path)
        pocket_data = torch.utils.data.DataLoader(pocket_dataset, batch_size=bsz, collate_fn=pocket_dataset.collater)
        pocket_reps = []

        for _, sample in enumerate(tqdm(pocket_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["pocket_src_distance"]
            et = sample["net_input"]["pocket_src_edge_type"]
            st = sample["net_input"]["pocket_src_tokens"]
            # FusionCLIP: use encode_pocket with ProtBERT cross-attention
            pocket_emb = model.encode_pocket(
                st, dist, et, pocket_seq_list=sample["pocket_seq"]
            )
            pocket_emb = pocket_emb.detach().cpu().numpy()
            pocket_reps.append(pocket_emb)
        pocket_reps = np.concatenate(pocket_reps, axis=0)
        print(pocket_reps.shape)
        res = pocket_reps @ mol_reps.T

        res_single = res.max(axis=0)

        auc, bedroc, ef_list, re_list = cal_metrics(labels, res_single, 80.5)
        
        
        print(target)

        print(np.sum(labels), len(labels)-np.sum(labels))

        return auc, bedroc, ef_list, re_list, res_single, labels

    def test_dude(self, model, data_dir="./data/DUD-E/raw/all", **kwargs):

        targets = os.listdir(data_dir)
        auc_list = []
        bedroc_list = []
        ef_list = []
        res_list= []
        labels_list = []
        re_list = {
            "0.005": [],
            "0.01": [],
            "0.02": [],
            "0.05": [],
        }
        ef_list = {
            "0.005": [],
            "0.01": [],
            "0.02": [],
            "0.05": [],
        }
        for i,target in enumerate(targets):
            auc, bedroc, ef, re, res_single, labels = self.test_dude_target(target, model, data_dir=data_dir)
            auc_list.append(auc)
            bedroc_list.append(bedroc)
            for key in ef:
                ef_list[key].append(ef[key])
            for key in re_list:
                re_list[key].append(re[key])
            res_list.append(res_single)
            labels_list.append(labels)
        res = np.concatenate(res_list, axis=0)
        labels = np.concatenate(labels_list, axis=0)
        print("auc mean", np.mean(auc_list))
        print("bedroc mean", np.mean(bedroc_list))

        for key in ef_list:
            print("ef", key, "mean", np.mean(ef_list[key]))

        for key in re_list:
            print("re", key, "mean",  np.mean(re_list[key]))

        # save printed results 
        
        
        return
    
    
    
    
    
    def encode_mols_once(self, model, data_path, emb_dir, atoms, coords, **kwargs):
        
        # cache path is embdir/data_path.pkl

        cache_path = os.path.join(emb_dir, data_path.split("/")[-1] + ".pkl")

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                mol_reps, mol_names = pickle.load(f)
            return mol_reps, mol_names

        mol_dataset = self.load_retrieval_mols_dataset(data_path,atoms,coords)
        mol_reps = []
        mol_names = []
        bsz=32
        mol_data = torch.utils.data.DataLoader(mol_dataset, batch_size=bsz, collate_fn=mol_dataset.collater)
        for _, sample in enumerate(tqdm(mol_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["mol_src_distance"]
            et = sample["net_input"]["mol_src_edge_type"]
            st = sample["net_input"]["mol_src_tokens"]
            mol_emb, _ = model.encode_mol(st, dist, et)
            mol_emb = mol_emb.detach().cpu().numpy()
            mol_reps.append(mol_emb)
            mol_names.extend(sample["smi_name"])

        mol_reps = np.concatenate(mol_reps, axis=0)

        # save the results
        
        with open(cache_path, "wb") as f:
            pickle.dump([mol_reps, mol_names], f)

        return mol_reps, mol_names
    
    def retrieve_mols(self, model, mol_path, pocket_path, emb_dir, k, **kwargs):
 
        os.makedirs(emb_dir, exist_ok=True)        
        mol_reps, mol_names = self.encode_mols_once(model, mol_path, emb_dir,  "atoms", "coordinates")
        
        pocket_dataset = self.load_pockets_dataset(pocket_path)
        pocket_data = torch.utils.data.DataLoader(pocket_dataset, batch_size=16, collate_fn=pocket_dataset.collater)
        pocket_reps = []
        pocket_names = []
        for _, sample in enumerate(tqdm(pocket_data)):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["pocket_src_distance"]
            et = sample["net_input"]["pocket_src_edge_type"]
            st = sample["net_input"]["pocket_src_tokens"]
            # FusionCLIP: use encode_pocket with ProtBERT cross-attention
            pocket_emb = model.encode_pocket(
                st, dist, et, pocket_seq_list=sample["pocket_seq"]
            )
            pocket_emb = pocket_emb.detach().cpu().numpy()
            pocket_reps.append(pocket_emb)
            pocket_names.extend(sample["pocket_name"])
        pocket_reps = np.concatenate(pocket_reps, axis=0)
        
        res = pocket_reps @ mol_reps.T
        res = res.max(axis=0)


        # get top k results

        
        top_k = np.argsort(res)[::-1][:k]

        # return names and scores
        
        return [mol_names[i] for i in top_k], res[top_k]

    def test_bindingdb(self, model, gt_lmdb_dir, emb_dir, **kwargs):
        """AUC / BEDROC / EF evaluation on BindingDB using in-batch negatives.

        Evaluation design (mirrors test_pcba_target):
          - Molecule library : unique mols from train.lmdb
          - Query pockets    : each unique pocket from valid.lmdb
          - Labels           : 1 if mol is a known binder to that pocket,
                               0 otherwise (cross-target negatives — same
                               idea as in-batch negatives during training)
          - Metrics          : AUC, BEDROC (α=80.5), EF / RE @ 0.5/1/2/5%
                               averaged across all valid pockets
        """
        import tempfile
        from rdkit import Chem

        os.makedirs(emb_dir, exist_ok=True)

        train_path = os.path.join(gt_lmdb_dir, "train.lmdb")
        valid_path = os.path.join(gt_lmdb_dir, "valid.lmdb")

        def canonical(smi):
            try:
                m = Chem.MolFromSmiles(smi)
                return Chem.MolToSmiles(m) if m is not None else smi
            except Exception:
                return smi

        def read_lmdb(path):
            env = lmdb.open(path, subdir=False, readonly=True, lock=False,
                            readahead=False, meminit=False)
            records = []
            with env.begin() as txn:
                n = txn.stat()["entries"]
                for i in range(n):
                    records.append(pickle.loads(txn.get(str(i).encode())))
            env.close()
            return records

        # ── 1. Read train records; build unique mol library + GT ─────────────
        train_recs = read_lmdb(train_path)
        print(f"Train records: {len(train_recs)}")

        # Deduplicate mols by canonical SMILES
        smi_to_lib_idx = {}   # canonical_smi → index in library
        lib_records = []       # records for temp lmdb (mol fields only)
        gt = {}               # pocket_name → set of lib indices

        for rec in train_recs:
            smi = rec.get("smi", "")
            csmi = canonical(smi)
            pname = rec.get("pocket", "")
            if not csmi or not pname:
                continue
            if csmi not in smi_to_lib_idx:
                smi_to_lib_idx[csmi] = len(lib_records)
                lib_records.append({
                    "atoms": rec["atoms"],
                    "coordinates": rec["coordinates"],
                    "smi": smi,
                })
            gt.setdefault(pname, set()).add(smi_to_lib_idx[csmi])

        n_mols = len(lib_records)
        print(f"Unique mol library: {n_mols} molecules")
        print(f"Training GT pockets: {len(gt)}")

        # ── 2. Write temp mols LMDB and encode ───────────────────────────────
        tmp_dir = tempfile.mkdtemp()
        tmp_mol_lmdb = os.path.join(tmp_dir, "train_mols.lmdb")
        env_tmp = lmdb.open(tmp_mol_lmdb, subdir=False, readonly=False, lock=False,
                            readahead=False, meminit=False, map_size=1099511627776)
        with env_tmp.begin(write=True) as txn:
            for i, rec in enumerate(lib_records):
                txn.put(str(i).encode(), pickle.dumps(rec))
        env_tmp.close()

        mol_reps, mol_smiles = self.encode_mols_once(
            model, tmp_mol_lmdb, emb_dir, "atoms", "coordinates"
        )
        # mol_smiles are the raw smi strings; map canonical back to lib index
        mol_csmi = [canonical(s) for s in mol_smiles]

        # ── 3. Encode valid pockets ───────────────────────────────────────────
        # Write a temp pocket-only lmdb from valid.lmdb records
        valid_recs = read_lmdb(valid_path)
        print(f"Valid records: {len(valid_recs)}")

        tmp_pkt_lmdb = os.path.join(tmp_dir, "valid_pockets.lmdb")
        env_pkt = lmdb.open(tmp_pkt_lmdb, subdir=False, readonly=False, lock=False,
                            readahead=False, meminit=False, map_size=1099511627776)
        with env_pkt.begin(write=True) as txn:
            for i, rec in enumerate(valid_recs):
                txn.put(str(i).encode(), pickle.dumps({
                    "pocket_atoms": rec["pocket_atoms"],
                    "pocket_coordinates": rec["pocket_coordinates"],
                    "pocket": rec["pocket"],
                }))
        env_pkt.close()

        pocket_dataset = self.load_pockets_dataset(tmp_pkt_lmdb)
        pocket_data = torch.utils.data.DataLoader(
            pocket_dataset, batch_size=32, collate_fn=pocket_dataset.collater
        )
        pocket_reps = []
        pocket_names = []

        for _, sample in enumerate(tqdm(pocket_data, desc="Encoding valid pockets")):
            sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["pocket_src_distance"]
            et   = sample["net_input"]["pocket_src_edge_type"]
            st   = sample["net_input"]["pocket_src_tokens"]
            # FusionCLIP: use encode_pocket with ProtBERT cross-attention
            pocket_emb = model.encode_pocket(
                st, dist, et, pocket_seq_list=sample["pocket_seq"]
            )
            pocket_reps.append(pocket_emb.detach().cpu().numpy())
            pocket_names.extend(sample["pocket_name"])

        pocket_reps = np.concatenate(pocket_reps, axis=0)
        print(f"Encoded {len(pocket_names)} valid pockets")

        # ── 4. Deduplicate query pockets (keep one embedding per pocket name) ─
        seen = {}
        uniq_pocket_reps = []
        uniq_pocket_names = []
        for i, pname in enumerate(pocket_names):
            if pname not in seen:
                seen[pname] = len(uniq_pocket_names)
                uniq_pocket_reps.append(pocket_reps[i])
                uniq_pocket_names.append(pname)
        pocket_reps = np.stack(uniq_pocket_reps, axis=0)

        # ── 5. Compute AUC / BEDROC / EF per pocket, then average ───────────
        sim = pocket_reps @ mol_reps.T  # (n_query_pockets, n_mols)

        auc_list    = []
        bedroc_list = []
        ef_list  = {"0.005": [], "0.01": [], "0.02": [], "0.05": []}
        re_list  = {"0.005": [], "0.01": [], "0.02": [], "0.05": []}
        n_eval = 0

        for i, pname in enumerate(uniq_pocket_names):
            true_idx_set = gt.get(pname)
            if not true_idx_set:
                continue  # pocket not seen in train → skip
            n_eval += 1

            # binary label vector: 1 for known binders, 0 for everything else
            labels = np.zeros(n_mols, dtype=np.int32)
            for idx in true_idx_set:
                labels[idx] = 1

            scores = sim[i]
            auc, bedroc, ef, re = cal_metrics(labels, scores, 80.5)
            auc_list.append(auc)
            bedroc_list.append(bedroc)
            for key in ef:
                ef_list[key].append(ef[key])
            for key in re:
                re_list[key].append(re[key])

        print(f"\nBindingDB Evaluation — {n_eval} valid pockets, library {n_mols} mols")
        print(f"  (negatives = all cross-target molecules in library)")
        print(f"  AUC    mean={np.mean(auc_list):.4f}  "
              f"median={np.median(auc_list):.4f}")
        print(f"  BEDROC mean={np.mean(bedroc_list):.4f}  "
              f"median={np.median(bedroc_list):.4f}")
        for key in ["0.005", "0.01", "0.02", "0.05"]:
            print(f"  EF@{key}  mean={np.mean(ef_list[key]):.4f}")
        for key in ["0.005", "0.01", "0.02", "0.05"]:
            print(f"  RE@{key}  mean={np.mean(re_list[key]):.4f}")

        # Cleanup temp files
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        return {
            "auc_mean":    float(np.mean(auc_list)),
            "bedroc_mean": float(np.mean(bedroc_list)),
            "ef":          {k: float(np.mean(v)) for k, v in ef_list.items()},
            "re":          {k: float(np.mean(v)) for k, v in re_list.items()},
            "n_eval":      n_eval,
            "n_mols":      n_mols,
        }


        

        
         


    

    

        
            
         

        
    
    
