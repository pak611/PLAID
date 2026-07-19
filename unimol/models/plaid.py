# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
PLAID — Contrastive Distillation with UniMol and ProtBERT
=========================================================

Two model architectures:

    plaid_teacher     — Cross-encoder *teacher*.  Encodes molecules via UniMol
                      (3D structural encoder) and pockets via ProtBERT (full
                      protein sequence).  Computes token-level interaction via
                      FULLY BIDIRECTIONAL cross-attention between all mol tokens 
                      and all pocket tokens → full [B, B] pairwise score matrix.
                      Both pocket→mol and mol→pocket cross-attention are computed,
                      and both CLS representations are concatenated for scoring.
                      Trained with `--loss in_batch_softmax`.

    plaid             — Bi-encoder *student*. Same ProtBERT pocket + UniMol
                                            mol CLS dot-product as the baseline DrugCLIP model, but
                                            trained with `--loss contrastive_distill` which distils
                                            soft scores from a frozen PLAIDTeacher.
"""

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import checkpoint_utils
from unicore.models import register_model, register_model_architecture

from .drugclip import BindingAffinityModel, drugclip_architecture

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cross-attention interaction head
# ---------------------------------------------------------------------------

class CrossAttentionInteractionHead(nn.Module):
    """
    Fully bidirectional interaction-aware CLS scoring head.

    Architecture:
      1. Bidirectional cross-attention enrichment:
         a) Pocket tokens attend to mol tokens → enriched pocket
         b) Mol tokens attend to pocket tokens → enriched mol
      2. Learned CLS queries soft-pool over both enriched representations
      3. Concatenate both CLS vectors → score head

    When scoring all B_pkt × B_mol pairs in a batch the sequences are
    expanded to [B_pkt * B_mol, T/S, D] before the attention calls so that
    a single batched forward pass covers the full pairwise matrix.
    """

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        # Step 1a: pocket → mol cross-attention
        self.pkt_to_mol = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_pkt = nn.LayerNorm(d_model)
        
        # Step 1b: mol → pocket cross-attention (BIDIRECTIONAL)
        self.mol_to_pkt = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_mol = nn.LayerNorm(d_model)
        
        # Step 2: learned CLS queries for both modalities
        self.cls_query_pkt = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_query_mol = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_query_pkt, std=0.02)
        nn.init.trunc_normal_(self.cls_query_mol, std=0.02)
        
        self.cls_attn_pkt = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.cls_attn_mol = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_cls_pkt = nn.LayerNorm(d_model)
        self.norm_cls_mol = nn.LayerNorm(d_model)
        
        # Step 3: score head (2*d_model input due to concatenation)
        self.score_head = nn.Linear(d_model * 2, 1)

    def forward(
        self,
        pocket_tokens: torch.Tensor,       # [B_pkt, T, D]
        pocket_padding_mask: torch.Tensor,  # [B_pkt, T]  True = pad
        mol_tokens: torch.Tensor,           # [B_mol, S, D]
        mol_padding_mask: torch.Tensor,     # [B_mol, S]
    ) -> torch.Tensor:
        """Returns pairwise interaction score matrix [B_pkt, B_mol]."""
        B_p, T, D = pocket_tokens.shape
        B_m, S, _ = mol_tokens.shape
        N = B_p * B_m

        # ── Expand to all (pocket_i, mol_j) pairs → [N, T/S, D] ──────────
        pkt_exp = (
            pocket_tokens.unsqueeze(1).expand(B_p, B_m, T, D).reshape(N, T, D)
        )
        pkt_mask_exp = (
            pocket_padding_mask.unsqueeze(1).expand(B_p, B_m, T).reshape(N, T)
        )
        mol_exp = (
            mol_tokens.unsqueeze(0).expand(B_p, B_m, S, D).reshape(N, S, D)
        )
        mol_mask_exp = (
            mol_padding_mask.unsqueeze(0).expand(B_p, B_m, S).reshape(N, S)
        )

        # ── Step 1a: pocket → mol cross-attention enrichment ──────────────
        attended_pkt, _ = self.pkt_to_mol(
            pkt_exp, mol_exp, mol_exp,
            key_padding_mask=mol_mask_exp,
        )  # [N, T, D]
        attended_pkt = self.norm_pkt(attended_pkt.to(self.norm_pkt.weight.dtype))

        # ── Step 1b: mol → pocket cross-attention enrichment (BIDIRECTIONAL) ──
        attended_mol, _ = self.mol_to_pkt(
            mol_exp, pkt_exp, pkt_exp,
            key_padding_mask=pkt_mask_exp,
        )  # [N, S, D]
        attended_mol = self.norm_mol(attended_mol.to(self.norm_mol.weight.dtype))

        # ── Step 2a: pocket CLS pooling ───────────────────────────────────
        cls_q_pkt = self.cls_query_pkt.expand(N, 1, D).to(attended_pkt.dtype)
        cls_out_pkt, _ = self.cls_attn_pkt(
            cls_q_pkt, attended_pkt, attended_pkt,
            key_padding_mask=pkt_mask_exp,
        )  # [N, 1, D]
        cls_out_pkt = self.norm_cls_pkt(cls_out_pkt.to(self.norm_cls_pkt.weight.dtype))

        # ── Step 2b: mol CLS pooling ──────────────────────────────────────
        cls_q_mol = self.cls_query_mol.expand(N, 1, D).to(attended_mol.dtype)
        cls_out_mol, _ = self.cls_attn_mol(
            cls_q_mol, attended_mol, attended_mol,
            key_padding_mask=mol_mask_exp,
        )  # [N, 1, D]
        cls_out_mol = self.norm_cls_mol(cls_out_mol.to(self.norm_cls_mol.weight.dtype))

        # ── Step 3: concatenate and score ─────────────────────────────────
        # Concatenate pocket and mol CLS representations
        cls_combined = torch.cat([
            cls_out_pkt.squeeze(1),  # [N, D]
            cls_out_mol.squeeze(1),  # [N, D]
        ], dim=-1)  # [N, 2*D]
        
        score = self.score_head(cls_combined)  # [N, 1]
        return score.squeeze(-1).view(B_p, B_m)      # [B_pkt, B_mol]


# ---------------------------------------------------------------------------
# Cross-attention interaction head V1 (original unidirectional architecture)
# ---------------------------------------------------------------------------

class CrossAttentionInteractionHeadV1(nn.Module):
    """
    Original unidirectional cross-attention head (pocket→mol only).

    This matches checkpoints trained before the bidirectional upgrade.
    Architecture:
      1. Pocket tokens attend to mol tokens (pocket enriched with mol context)
      2. Learned CLS query soft-pools over enriched pocket representation
      3. score_head = Linear(d_model, 1)  ← [1, 512] in checkpoint
    """

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.pkt_to_mol = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_pkt = nn.LayerNorm(d_model)
        self.cls_query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_query, std=0.02)
        self.cls_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_cls = nn.LayerNorm(d_model)
        self.score_head = nn.Linear(d_model, 1)

    def forward(
        self,
        pocket_tokens: torch.Tensor,
        pocket_padding_mask: torch.Tensor,
        mol_tokens: torch.Tensor,
        mol_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        B_p, T, D = pocket_tokens.shape
        B_m, S, _ = mol_tokens.shape
        N = B_p * B_m

        pkt_exp = pocket_tokens.unsqueeze(1).expand(B_p, B_m, T, D).reshape(N, T, D)
        pkt_mask_exp = pocket_padding_mask.unsqueeze(1).expand(B_p, B_m, T).reshape(N, T)
        mol_exp = mol_tokens.unsqueeze(0).expand(B_p, B_m, S, D).reshape(N, S, D)
        mol_mask_exp = mol_padding_mask.unsqueeze(0).expand(B_p, B_m, S).reshape(N, S)

        attended_pkt, _ = self.pkt_to_mol(
            pkt_exp, mol_exp, mol_exp,
            key_padding_mask=mol_mask_exp,
        )
        attended_pkt = self.norm_pkt(attended_pkt.to(self.norm_pkt.weight.dtype))

        cls_q = self.cls_query.expand(N, 1, D).to(attended_pkt.dtype)
        cls_out, _ = self.cls_attn(
            cls_q, attended_pkt, attended_pkt,
            key_padding_mask=pkt_mask_exp,
        )
        cls_out = self.norm_cls(cls_out.to(self.norm_cls.weight.dtype))

        score = self.score_head(cls_out.squeeze(1))
        return score.squeeze(-1).view(B_p, B_m)


# ---------------------------------------------------------------------------
# Teacher model
# ---------------------------------------------------------------------------

@register_model("plaid_teacher")
class PLAIDTeacher(BindingAffinityModel):
    """
    Fully bidirectional cross-encoder teacher for PLAID.

    Keeps the same UniMol mol encoder and ProtBERT pocket encoder as
    BindingAffinityModel, but replaces the CLS dot-product scoring with
    a fully bidirectional CrossAttentionInteractionHead that operates on all 
    token sequences:
      - Mol tokens: UniMol hidden states  [B, T_mol, 512]
      - Pocket tokens: ProtBERT all hidden states projected to 512  [B, T_pkt, 512]

    The full [B, B] pairwise score matrix is computed via bidirectional token-level
    cross-attention:
      1. Pocket tokens attend to molecule tokens (pocket enriched with mol context)
      2. Molecule tokens attend to pocket tokens (mol enriched with pocket context)
      3. Both enriched representations are pooled via learned CLS queries
      4. Concatenated CLS vectors → score head
      
    Compatible with `--loss in_batch_softmax`.
    """

    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__(args, mol_dictionary, pocket_dictionary)
        d_model = args.mol.encoder_embed_dim  # 512

        # Project ProtBERT hidden states (1024-d) to UniMol dimension (512-d)
        pocket_lang_dim = self.pocket_lang.hidden_size  # 1024
        self.pocket_token_proj = nn.Linear(pocket_lang_dim, d_model)

        self.interaction_head = CrossAttentionInteractionHeadV1(
            d_model, n_heads=8, dropout=0.1
        )

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task.dictionary, task.pocket_dictionary)

    # ------------------------------------------------------------------
    # Token-level encoding helpers
    # ------------------------------------------------------------------

    def _encode_mol_tokens(self, mol_src_tokens, mol_src_distance, mol_src_edge_type):
        """UniMol mol encoder → all tokens + padding mask.

        Returns:
            tokens:       [B, T_mol, 512]
            padding_mask: [B, T_mol]  True = padding
        """
        padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        x = self.mol_model.embed_tokens(mol_src_tokens)
        n_node = mol_src_distance.size(-1)
        gbf_feature = self.mol_model.gbf(mol_src_distance, mol_src_edge_type)
        gbf_result = self.mol_model.gbf_proj(gbf_feature)
        attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
        encoder_out = self.mol_model.encoder(
            x, padding_mask=padding_mask, attn_mask=attn_bias
        )
        return encoder_out[0], padding_mask  # [B, T, 512], [B, T]

    def _encode_pocket_tokens(self, pocket_seq_list, device):
        """ProtBERT pocket encoder → all tokens projected to 512-d + padding mask.

        Args:
            pocket_seq_list: list[str] — space-separated AA sequences (ProtBERT format)
            device:          torch.device

        Returns:
            tokens:       [B, T_pkt, 512]   (float dtype, dtype-cast to model dtype)
            padding_mask: [B, T_pkt]         True = padding
        """
        lang_feats, lang_mask = self.pocket_lang(
            pocket_seq_list, device, is_smiles=False
        )  # lang_feats: [B, T, 1024], lang_mask: [B, T] (1=real, 0=pad)

        # Convert HuggingFace attention_mask (1=real) → padding_mask (True=pad)
        padding_mask = (lang_mask == 0)  # [B, T] bool

        # Project 1024 → 512, cast to model dtype (bf16/fp16 safe)
        target_dtype = next(self.pocket_token_proj.parameters()).dtype
        pocket_tokens = self.pocket_token_proj(
            lang_feats.to(dtype=target_dtype)
        )  # [B, T, 512]

        return pocket_tokens, padding_mask

    # ------------------------------------------------------------------
    # forward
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
        **kwargs,
    ):
        assert pocket_seq_list is not None, \
            "pocket_seq_list is required for PLAIDTeacher (ProtBERT pocket branch)"

        device = mol_src_tokens.device

        # Encode molecules → all tokens
        mol_tokens, mol_padding_mask = self._encode_mol_tokens(
            mol_src_tokens, mol_src_distance, mol_src_edge_type
        )

        # Encode pockets via ProtBERT → all tokens projected to 512-d
        pocket_tokens, pocket_padding_mask = self._encode_pocket_tokens(
            pocket_seq_list, device
        )

        # Cast mol tokens to match pocket (both should be same dtype after proj)
        mol_tokens = mol_tokens.to(dtype=pocket_tokens.dtype)

        # Full pairwise interaction score matrix [B_pkt, B_mol]
        ba_predict = self.interaction_head(
            pocket_tokens, pocket_padding_mask,
            mol_tokens, mol_padding_mask,
        )

        # Scale by logit_scale
        ba_predict = ba_predict * self.logit_scale.exp().detach()

        # Mask duplicate molecules / pockets in the same batch
        bsz = ba_predict.shape[0]
        if smi_list is not None and pocket_list is not None:
            pockets = np.array(pocket_list, dtype=str)
            pockets = np.expand_dims(pockets, 1)
            pocket_dup = (
                np.repeat(pockets, len(pockets), 1)
                == np.repeat(pockets.T, len(pockets), 0)
            ).astype(float)
            pocket_dup = torch.tensor(
                pocket_dup, dtype=ba_predict.dtype, device=ba_predict.device
            )

            mols = np.array(smi_list, dtype=str)
            mols = np.expand_dims(mols, 1)
            mol_dup = (
                np.repeat(mols, len(mols), 1)
                == np.repeat(mols.T, len(mols), 0)
            ).astype(float)
            mol_dup = torch.tensor(
                mol_dup, dtype=ba_predict.dtype, device=ba_predict.device
            )

            onehot = torch.eye(bsz, device=ba_predict.device, dtype=ba_predict.dtype)
            indicator = pocket_dup + mol_dup - 2 * onehot
            ba_predict = indicator * -1e6 + ba_predict

        return ba_predict, self.logit_scale.exp()


@register_model_architecture("plaid_teacher", "plaid_teacher")
def plaid_teacher_architecture(args):
    drugclip_architecture(args)


# ---------------------------------------------------------------------------
# Teacher model V1 (backward-compatible with old unidirectional checkpoints)
# ---------------------------------------------------------------------------

class PLAIDTeacherV1(BindingAffinityModel):
    """
    Backward-compatible teacher that matches checkpoints trained with the
    original unidirectional CrossAttentionInteractionHeadV1 architecture.

    Identical to PLAIDTeacher except uses CrossAttentionInteractionHeadV1
    (pocket→mol only, score_head=Linear(512,1)) instead of the bidirectional head.
    Not registered as a model — instantiated directly in PLAIDStudent.
    """

    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__(args, mol_dictionary, pocket_dictionary)
        d_model = args.mol.encoder_embed_dim  # 512
        pocket_lang_dim = self.pocket_lang.hidden_size  # 1024
        self.pocket_token_proj = nn.Linear(pocket_lang_dim, d_model)
        self.interaction_head = CrossAttentionInteractionHeadV1(
            d_model, n_heads=8, dropout=0.1
        )

    def _encode_mol_tokens(self, mol_src_tokens, mol_src_distance, mol_src_edge_type):
        padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        x = self.mol_model.embed_tokens(mol_src_tokens)
        n_node = mol_src_distance.size(-1)
        gbf_feature = self.mol_model.gbf(mol_src_distance, mol_src_edge_type)
        gbf_result = self.mol_model.gbf_proj(gbf_feature)
        attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
        encoder_out = self.mol_model.encoder(
            x, padding_mask=padding_mask, attn_mask=attn_bias
        )
        return encoder_out[0], padding_mask

    def _encode_pocket_tokens(self, pocket_seq_list, device):
        lang_feats, lang_mask = self.pocket_lang(
            pocket_seq_list, device, is_smiles=False
        )
        padding_mask = (lang_mask == 0)
        target_dtype = next(self.pocket_token_proj.parameters()).dtype
        pocket_tokens = self.pocket_token_proj(lang_feats.to(dtype=target_dtype))
        return pocket_tokens, padding_mask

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
        **kwargs,
    ):
        assert pocket_seq_list is not None
        device = mol_src_tokens.device

        mol_tokens, mol_padding_mask = self._encode_mol_tokens(
            mol_src_tokens, mol_src_distance, mol_src_edge_type
        )
        pocket_tokens, pocket_padding_mask = self._encode_pocket_tokens(
            pocket_seq_list, device
        )
        mol_tokens = mol_tokens.to(dtype=pocket_tokens.dtype)

        ba_predict = self.interaction_head(
            pocket_tokens, pocket_padding_mask,
            mol_tokens, mol_padding_mask,
        )
        ba_predict = ba_predict * self.logit_scale.exp().detach()

        bsz = ba_predict.shape[0]
        if smi_list is not None and pocket_list is not None:
            pockets = np.array(pocket_list, dtype=str)
            pockets = np.expand_dims(pockets, 1)
            pocket_dup = (
                np.repeat(pockets, len(pockets), 1)
                == np.repeat(pockets.T, len(pockets), 0)
            ).astype(float)
            pocket_dup = torch.tensor(
                pocket_dup, dtype=ba_predict.dtype, device=ba_predict.device
            )
            mols = np.array(smi_list, dtype=str)
            mols = np.expand_dims(mols, 1)
            mol_dup = (
                np.repeat(mols, len(mols), 1)
                == np.repeat(mols.T, len(mols), 0)
            ).astype(float)
            mol_dup = torch.tensor(
                mol_dup, dtype=ba_predict.dtype, device=ba_predict.device
            )
            onehot = torch.eye(bsz, device=ba_predict.device, dtype=ba_predict.dtype)
            indicator = pocket_dup + mol_dup - 2 * onehot
            ba_predict = indicator * -1e6 + ba_predict

        return ba_predict, self.logit_scale.exp()


# ---------------------------------------------------------------------------
# Student model with frozen teacher
# ---------------------------------------------------------------------------

@register_model("plaid")
class PLAIDStudent(BindingAffinityModel):
    """
    PLAID bi-encoder student for contrastive distillation with ProtBERT pocket.

    Same ProtBERT pocket + UniMol mol CLS dot-product as the baseline
    DrugCLIP, but holds a frozen PLAIDTeacher during training.
    `forward()` runs the teacher in no-grad mode and returns its soft score
    matrix as a third output element so that `ContrastiveDistillLoss` can
    compute the KL divergence term.

    Usage
    -----
    --arch plaid
    --loss contrastive_distill
    --teacher-checkpoint /path/to/teacher/checkpoint_best.pt
    --pdb-seq-map /path/to/pdbbind_pdbid_to_seq.pkl
    """

    @staticmethod
    def add_args(parser):
        BindingAffinityModel.add_args(parser)
        parser.add_argument(
            "--teacher-checkpoint",
            type=str,
            default=None,
            help="Path to a trained PLAID teacher checkpoint for distillation.",
        )

    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__(args, mol_dictionary, pocket_dictionary)
        self.teacher: PLAIDTeacher | None = None

    @classmethod
    def build_model(cls, args, task):
        model = cls(args, task.dictionary, task.pocket_dictionary)

        teacher_ckpt = getattr(args, "teacher_checkpoint", None)
        if teacher_ckpt is not None:
            logger.info(f"[PLAIDStudent] Loading teacher from {teacher_ckpt}")
            print(f"[PLAIDStudent] Loading teacher from {teacher_ckpt}")
            state = checkpoint_utils.load_checkpoint_to_cpu(teacher_ckpt)
            # Auto-detect teacher architecture from checkpoint:
            # Old unidirectional checkpoints have score_head.weight shape [1, 512] (d_model)
            # New bidirectional checkpoints have score_head.weight shape [1, 1024] (2*d_model)
            score_head_w = state["model"].get("interaction_head.score_head.weight")
            if score_head_w is not None and score_head_w.shape[1] == 512:
                logger.info("[PLAIDStudent] Detected V1 teacher checkpoint "
                            "(unidirectional, score_head=[1,512])")
                print("[PLAIDStudent] Using PLAIDTeacherV1 (unidirectional arch)")
                teacher = PLAIDTeacherV1(args, task.dictionary, task.pocket_dictionary)
            else:
                logger.info("[PLAIDStudent] Using PLAIDTeacher (bidirectional arch)")
                teacher = PLAIDTeacher(args, task.dictionary, task.pocket_dictionary)
            teacher.load_state_dict(state["model"], strict=False)
            for p in teacher.parameters():
                p.requires_grad_(False)
            teacher.eval()
            model.teacher = teacher
            logger.info("[PLAIDStudent] Teacher loaded and frozen.")
        else:
            logger.warning(
                "[PLAIDStudent] --teacher-checkpoint not set; "
                "training without distillation (plain InfoNCE)."
            )

        return model

    def train(self, mode: bool = True):
        """Keep the teacher permanently in eval mode regardless of trainer state."""
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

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
        **kwargs,
    ):
        # ── Student forward (ProtBERT bi-encoder, same as baseline DrugCLIP) ──
        student_out = super().forward(
            mol_src_tokens, mol_src_distance, mol_src_edge_type,
            pocket_src_tokens, pocket_src_distance, pocket_src_edge_type,
            smi_list=smi_list,
            pocket_list=pocket_list,
            pocket_seq_list=pocket_seq_list,
            features_only=features_only,
            is_train=is_train,
        )
        student_scores = student_out[0]  # [B, B]
        logit_scale    = student_out[1]  # scalar

        # ── Teacher forward (frozen cross-encoder) — training only ───────────
        teacher_scores = None
        if self.training and self.teacher is not None:
            with torch.no_grad():
                teacher_out = self.teacher(
                    mol_src_tokens, mol_src_distance, mol_src_edge_type,
                    pocket_src_tokens, pocket_src_distance, pocket_src_edge_type,
                    smi_list=smi_list,
                    pocket_list=pocket_list,
                    pocket_seq_list=pocket_seq_list,
                    features_only=True,
                    is_train=False,
                )
            teacher_scores = teacher_out[0]  # [B, B]

        return student_scores, logit_scale, teacher_scores


@register_model_architecture("plaid", "plaid")
def plaid_architecture(args):
    drugclip_architecture(args)
