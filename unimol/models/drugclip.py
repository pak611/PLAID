# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# FusionCLIP: adds a frozen ProtBERT encoder + cross-attention on the pocket
# branch of DrugCLIP. The molecule branch is unchanged (UniMol 3D only).

import argparse
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import utils
from unicore.data import Dictionary
from unicore.models import (BaseUnicoreModel, register_model,
                            register_model_architecture)
from unicore.modules import LayerNorm
import unicore


from .transformer_encoder_with_pair import TransformerEncoderWithPair
from .unimol import NonLinearHead, UniMolModel, base_architecture

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ProtBERT integration helpers
# ---------------------------------------------------------------------------

PROTBERT_MODEL_NAME = "Rostlab/prot_bert_bfd"


class ProtBertEncoder(nn.Module):
    """Frozen (by default) HuggingFace BERT language encoder.

    - For protein pockets: expects space-separated single-letter AA sequences
      produced by ResidueToSeqDataset, e.g. ``"M A T K L V ..."``.
    - For ligands: converts SMILES to uppercase space-separated characters,
      e.g. ``"C C ( O ) N ..."``.  Most SMILES element symbols overlap with
      amino-acid single-letter codes; remaining characters are tokenized as
      [UNK] by the ProtBERT tokenizer which preserves relative contextual
      signal from structural neighbourhood.

    Output: last_hidden_state of shape [B, T, hidden_size] (hidden_size=1024
    for prot_bert_bfd).
    """

    def __init__(self, model_name: str = PROTBERT_MODEL_NAME, frozen: bool = True):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, do_lower_case=False, use_fast=False
        )
        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size: int = self.bert.config.hidden_size
        if frozen:
            for p in self.bert.parameters():
                p.requires_grad_(False)

    @staticmethod
    def _smiles_to_protbert_fmt(smiles_list):
        """Uppercase every SMILES char and space-separate for BERT tokenization."""
        return [' '.join(list(s.upper())) for s in smiles_list]

    def forward(self, sequences, device, is_smiles: bool = False):
        """
        Args:
            sequences:  list[str] – either AA sequences or SMILES strings.
            device:     torch.device – target device for token tensors.
            is_smiles:  bool – if True, convert sequences from SMILES format.

        Returns:
            last_hidden_state: Tensor[B, T, hidden_size]
            attention_mask:    Tensor[B, T]  (1=real token, 0=padding)
        """
        if is_smiles:
            sequences = self._smiles_to_protbert_fmt(sequences)
        enc = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=True,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        if any(p.requires_grad for p in self.bert.parameters()):
            out = self.bert(**enc)
        else:
            with torch.no_grad():
                out = self.bert(**enc)
        return out.last_hidden_state, enc["attention_mask"]


class LanguageCrossAttention(nn.Module):
    """Single cross-attention layer that enriches UniMol structural features
    with context from a ProtBERT language model.

    UniMol token features are the *queries*; ProtBERT token features (after a
    linear projection to match the UniMol dimension) are *keys and values*.
    A residual connection and layer normalisation stabilise training.
    """

    def __init__(
        self,
        struct_dim: int,
        lang_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lang_proj = nn.Linear(lang_dim, struct_dim)
        self.cross_attn = nn.MultiheadAttention(
            struct_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(struct_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, struct_feats, lang_feats, lang_padding_mask=None):
        """
        Args:
            struct_feats:      Tensor[B, T_struct, struct_dim]
            lang_feats:        Tensor[B, T_lang,   lang_dim]
            lang_padding_mask: BoolTensor[B, T_lang], True where PADDING

        Returns:
            Tensor[B, T_struct, struct_dim]
        """
        kv = self.lang_proj(lang_feats)            # [B, T_lang, struct_dim]
        attn_out, _ = self.cross_attn(
            query=struct_feats,
            key=kv,
            value=kv,
            key_padding_mask=lang_padding_mask,
        )
        return self.norm(struct_feats + self.drop(attn_out))


@register_model("drugclip")
class BindingAffinityModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--mol-pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--pocket-pooler-dropout",
            type=float,
            metavar="D",
            help="dropout probability in the masked_lm pooler layers",
        )
        parser.add_argument(
            "--pocket-encoder-layers",
            type=int,
            help="pocket encoder layers",
        )
        parser.add_argument(
            "--recycling",
            type=int,
            default=1,
            help="recycling nums of decoder",
        )


    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__()
        drugclip_architecture(args)
        self.args = args
        self.mol_model = UniMolModel(args.mol, mol_dictionary)
        # pocket_model removed: pocket branch is now ProtBERT-only (no UniMol 3D pocket encoder)

        self.cross_distance_project = NonLinearHead(
            args.mol.encoder_embed_dim * 2 + args.mol.encoder_attention_heads, 1, "relu"
        )
        self.holo_distance_project = DistanceHead(
            args.mol.encoder_embed_dim + args.mol.encoder_attention_heads, "relu"
        )

        self.mol_project = NonLinearHead(
            args.mol.encoder_embed_dim, 128, "relu"
        )

        self.logit_scale = nn.Parameter(torch.ones([1], device="cuda") * np.log(14))

        # ---- ProtBERT-only pocket branch ------------------------------------
        # Frozen ProtBERT encodes the full protein sequence; mean-pooled output
        # is projected to 128-d (same space as mol_project).
        self.pocket_lang = ProtBertEncoder(PROTBERT_MODEL_NAME, frozen=True)
        _lang_hidden = self.pocket_lang.hidden_size  # 1024 for prot_bert_bfd

        self.pocket_project = NonLinearHead(
            _lang_hidden, 128, "relu"
        )
        # --------------------------------------------------------------------

        self.fuse_project = NonLinearHead(
            256, 1, "relu"
        )
        self.classification_head = nn.Sequential(
            nn.Linear(_lang_hidden + _lang_hidden, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        return cls(args, task.dictionary, task.pocket_dictionary)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_dist_features(self, dist, et, flag):
        """Compute graph-attention bias from distance / edge-type tensors (mol only)."""
        n_node = dist.size(-1)
        gbf_feature = self.mol_model.gbf(dist, et)
        gbf_result = self.mol_model.gbf_proj(gbf_feature)
        graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous()
        return graph_attn_bias.view(-1, n_node, n_node)

    # ------------------------------------------------------------------
    # Public encoding methods (used by forward AND evaluation helpers)
    # ------------------------------------------------------------------

    def encode_mol(
        self,
        mol_src_tokens,
        mol_src_distance,
        mol_src_edge_type,
    ):
        """UniMol 3D structural encoder → 128-d embedding.

        Args:
            mol_src_tokens:    LongTensor [B, T_mol]
            mol_src_distance:  FloatTensor [B, T_mol, T_mol]
            mol_src_edge_type: LongTensor  [B, T_mol, T_mol]

        Returns:
            mol_emb:   FloatTensor [B, 128]  (L2-normalised)
            pair_rep:  attention pair representations from UniMol
        """
        mol_padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        mol_x = self.mol_model.embed_tokens(mol_src_tokens)
        mol_graph_attn_bias = self._get_dist_features(
            mol_src_distance, mol_src_edge_type, "mol"
        )
        mol_outputs = self.mol_model.encoder(
            mol_x, padding_mask=mol_padding_mask, attn_mask=mol_graph_attn_bias
        )
        mol_encoder_rep = mol_outputs[0]          # [B, T_struct, 512]
        encoder_pair_rep = mol_outputs[1]

        mol_rep = mol_encoder_rep[:, 0, :]        # CLS token
        mol_emb = self.mol_project(mol_rep)
        mol_emb = mol_emb / mol_emb.norm(dim=1, keepdim=True)
        return mol_emb, encoder_pair_rep

    def encode_pocket(
        self,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        pocket_seq_list=None,
    ):
        """ProtBERT-only pocket encoder → 128-d embedding.

        The 3D pocket inputs are accepted for API compatibility but are not used;
        the pocket is encoded purely from the protein sequence via frozen ProtBERT,
        mean-pooled over non-padding tokens, then projected to 128-d.

        Args:
            pocket_src_tokens:    LongTensor [B, T_pkt]  (unused, kept for API compat)
            pocket_src_distance:  FloatTensor [B, T_pkt, T_pkt]  (unused)
            pocket_src_edge_type: LongTensor  [B, T_pkt, T_pkt]  (unused)
            pocket_seq_list:      list[str] of space-separated AA sequences
                                  (ProtBERT format).  Must be provided.

        Returns:
            pocket_emb: FloatTensor [B, 128]  (L2-normalised)
        """
        assert pocket_seq_list is not None, \
            "pocket_seq_list is required: ProtBERT-only pocket encoder has no 3D fallback"
        device = pocket_src_tokens.device
        lang_feats, lang_mask = self.pocket_lang(
            pocket_seq_list, device, is_smiles=False
        )  # lang_feats: [B, T, 1024],  lang_mask: [B, T] (1=real, 0=pad)

        # Mean pool over real (non-padding) tokens
        mask_float = lang_mask.unsqueeze(-1).float()           # [B, T, 1]
        pocket_rep = (lang_feats * mask_float).sum(dim=1) \
                     / mask_float.sum(dim=1).clamp(min=1)      # [B, 1024]

        # Cast to match model dtype (ProtBERT runs in fp32; model may be bf16/fp16)
        pocket_rep = pocket_rep.to(dtype=next(self.pocket_project.parameters()).dtype)
        pocket_emb = self.pocket_project(pocket_rep)
        pocket_emb = pocket_emb / pocket_emb.norm(dim=1, keepdim=True)
        return pocket_emb

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------

    def forward(
        self,
        mol_src_tokens,
        mol_src_distance,
        mol_src_edge_type,
        pocket_src_tokens,
        pocket_src_distance,
        pocket_src_edge_type,
        smi_list=None,
        pocket_list=None,
        pocket_seq_list=None,
        encode=False,
        masked_tokens=None,
        features_only=True,
        is_train=True,
        **kwargs
    ):
        mol_emb, encoder_pair_rep = self.encode_mol(
            mol_src_tokens, mol_src_distance, mol_src_edge_type,
        )
        pocket_emb = self.encode_pocket(
            pocket_src_tokens, pocket_src_distance, pocket_src_edge_type,
            pocket_seq_list=pocket_seq_list,
        )

        ba_predict = torch.matmul(pocket_emb, torch.transpose(mol_emb, 0, 1))

        # mask duplicate mols and pockets in the same batch
        bsz = ba_predict.shape[0]

        pockets = np.array(pocket_list, dtype=str)
        pockets = np.expand_dims(pockets, 1)
        matrix1 = np.repeat(pockets, len(pockets), 1)
        matrix2 = np.repeat(np.transpose(pockets), len(pockets), 0)
        pocket_duplicate_matrix = matrix1 == matrix2
        pocket_duplicate_matrix = 1 * pocket_duplicate_matrix
        pocket_duplicate_matrix = torch.tensor(
            pocket_duplicate_matrix, dtype=ba_predict.dtype
        ).cuda()

        mols = np.array(smi_list, dtype=str)
        mols = np.expand_dims(mols, 1)
        matrix1 = np.repeat(mols, len(mols), 1)
        matrix2 = np.repeat(np.transpose(mols), len(mols), 0)
        mol_duplicate_matrix = matrix1 == matrix2
        mol_duplicate_matrix = 1 * mol_duplicate_matrix
        mol_duplicate_matrix = torch.tensor(
            mol_duplicate_matrix, dtype=ba_predict.dtype
        ).cuda()

        onehot_labels = torch.eye(bsz).cuda()
        indicater_matrix = (
            pocket_duplicate_matrix + mol_duplicate_matrix - 2 * onehot_labels
        )

        ba_predict = ba_predict * self.logit_scale.exp().detach()
        ba_predict = indicater_matrix * -1e6 + ba_predict

        return ba_predict, self.logit_scale.exp()

    def set_num_updates(self, num_updates):
        """State from trainer to pass along to model at every update."""

        self._num_updates = num_updates

    def get_num_updates(self):
        return self._num_updates



class DistanceHead(nn.Module):
    def __init__(
        self,
        heads,
        activation_fn,
    ):
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        bsz, seq_len, seq_len, _ = x.size()
        x[x == float("-inf")] = 0
        x = self.dense(x)
        x = self.activation_fn(x)
        x = self.layer_norm(x)
        x = self.out_proj(x).view(bsz, seq_len, seq_len)
        x = (x + x.transpose(-1, -2)) * 0.5
        return x




@register_model_architecture("drugclip", "drugclip")
def drugclip_architecture(args):

    parser = argparse.ArgumentParser()
    args.mol = parser.parse_args([])
    args.pocket = parser.parse_args([])

    args.mol.encoder_layers = getattr(args, "mol_encoder_layers", 15)
    args.mol.encoder_embed_dim = getattr(args, "mol_encoder_embed_dim", 512)
    args.mol.encoder_ffn_embed_dim = getattr(args, "mol_encoder_ffn_embed_dim", 2048)
    args.mol.encoder_attention_heads = getattr(args, "mol_encoder_attention_heads", 64)
    args.mol.dropout = getattr(args, "mol_dropout", 0.1)
    args.mol.emb_dropout = getattr(args, "mol_emb_dropout", 0.1)
    args.mol.attention_dropout = getattr(args, "mol_attention_dropout", 0.1)
    args.mol.activation_dropout = getattr(args, "mol_activation_dropout", 0.0)
    args.mol.pooler_dropout = getattr(args, "mol_pooler_dropout", 0.0)
    args.mol.max_seq_len = getattr(args, "mol_max_seq_len", 512)
    args.mol.activation_fn = getattr(args, "mol_activation_fn", "gelu")
    args.mol.pooler_activation_fn = getattr(args, "mol_pooler_activation_fn", "tanh")
    args.mol.post_ln = getattr(args, "mol_post_ln", False)
    args.mol.masked_token_loss = -1.0
    args.mol.masked_coord_loss = -1.0
    args.mol.masked_dist_loss = -1.0
    args.mol.x_norm_loss = -1.0
    args.mol.delta_pair_repr_norm_loss = -1.0

    args.pocket.encoder_layers = getattr(args, "pocket_encoder_layers", 15)
    args.pocket.encoder_embed_dim = getattr(args, "pocket_encoder_embed_dim", 512)
    args.pocket.encoder_ffn_embed_dim = getattr(
        args, "pocket_encoder_ffn_embed_dim", 2048
    )
    args.pocket.encoder_attention_heads = getattr(
        args, "pocket_encoder_attention_heads", 64
    )
    args.pocket.dropout = getattr(args, "pocket_dropout", 0.1)
    args.pocket.emb_dropout = getattr(args, "pocket_emb_dropout", 0.1)
    args.pocket.attention_dropout = getattr(args, "pocket_attention_dropout", 0.1)
    args.pocket.activation_dropout = getattr(args, "pocket_activation_dropout", 0.0)
    args.pocket.pooler_dropout = getattr(args, "pocket_pooler_dropout", 0.0)
    args.pocket.max_seq_len = getattr(args, "pocket_max_seq_len", 512)
    args.pocket.activation_fn = getattr(args, "pocket_activation_fn", "gelu")
    args.pocket.pooler_activation_fn = getattr(
        args, "pocket_pooler_activation_fn", "tanh"
    )
    args.pocket.post_ln = getattr(args, "pocket_post_ln", False)
    args.pocket.masked_token_loss = -1.0
    args.pocket.masked_coord_loss = -1.0
    args.pocket.masked_dist_loss = -1.0
    args.pocket.x_norm_loss = -1.0
    args.pocket.delta_pair_repr_norm_loss = -1.0

    base_architecture(args)



