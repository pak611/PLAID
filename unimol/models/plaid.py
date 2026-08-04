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

import contextlib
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

    Pocket and mol tokens may have different widths (each compressed from
    its own encoder by a similar ratio; see PLAIDTeacher.__init__) — the
    cross-attention modules use `kdim`/`vdim` to bridge the two modalities
    while each branch's own CLS query/pooling stays in its native width.

    When scoring all B_pkt × B_mol pairs in a batch the sequences are
    expanded to [B_pkt * B_mol, T/S, D] before the attention calls so that
    a single batched forward pass covers the full pairwise matrix.
    """

    def __init__(self, pocket_dim: int, mol_dim: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        # Step 1a: pocket → mol cross-attention (query=pocket_dim, key/value=mol_dim)
        self.pkt_to_mol = nn.MultiheadAttention(
            pocket_dim, n_heads, dropout=dropout, batch_first=True,
            kdim=mol_dim, vdim=mol_dim,
        )
        self.norm_pkt = nn.LayerNorm(pocket_dim)

        # Step 1b: mol → pocket cross-attention (query=mol_dim, key/value=pocket_dim) (BIDIRECTIONAL)
        self.mol_to_pkt = nn.MultiheadAttention(
            mol_dim, n_heads, dropout=dropout, batch_first=True,
            kdim=pocket_dim, vdim=pocket_dim,
        )
        self.norm_mol = nn.LayerNorm(mol_dim)

        # Step 2: learned CLS queries for both modalities (native width each)
        self.cls_query_pkt = nn.Parameter(torch.zeros(1, 1, pocket_dim))
        self.cls_query_mol = nn.Parameter(torch.zeros(1, 1, mol_dim))
        nn.init.trunc_normal_(self.cls_query_pkt, std=0.02)
        nn.init.trunc_normal_(self.cls_query_mol, std=0.02)

        self.cls_attn_pkt = nn.MultiheadAttention(
            pocket_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.cls_attn_mol = nn.MultiheadAttention(
            mol_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_cls_pkt = nn.LayerNorm(pocket_dim)
        self.norm_cls_mol = nn.LayerNorm(mol_dim)

        # Step 3: score head (pocket_dim + mol_dim input due to concatenation)
        self.score_head = nn.Linear(pocket_dim + mol_dim, 1)

    def forward(
        self,
        pocket_tokens: torch.Tensor,       # [B_pkt, T, D_pkt]
        pocket_padding_mask: torch.Tensor,  # [B_pkt, T]  True = pad
        mol_tokens: torch.Tensor,           # [B_mol, S, D_mol]
        mol_padding_mask: torch.Tensor,     # [B_mol, S]
    ) -> torch.Tensor:
        """Returns pairwise interaction score matrix [B_pkt, B_mol]."""
        B_p, T, D_p = pocket_tokens.shape
        B_m, S, D_m = mol_tokens.shape
        N = B_p * B_m

        # ── Expand to all (pocket_i, mol_j) pairs → [N, T/S, D] ──────────
        pkt_exp = (
            pocket_tokens.unsqueeze(1).expand(B_p, B_m, T, D_p).reshape(N, T, D_p)
        )
        pkt_mask_exp = (
            pocket_padding_mask.unsqueeze(1).expand(B_p, B_m, T).reshape(N, T)
        )
        mol_exp = (
            mol_tokens.unsqueeze(0).expand(B_p, B_m, S, D_m).reshape(N, S, D_m)
        )
        mol_mask_exp = (
            mol_padding_mask.unsqueeze(0).expand(B_p, B_m, S).reshape(N, S)
        )

        # ── Step 1a: pocket → mol cross-attention enrichment ──────────────
        attended_pkt, _ = self.pkt_to_mol(
            pkt_exp, mol_exp, mol_exp,
            key_padding_mask=mol_mask_exp,
        )  # [N, T, D_pkt]
        attended_pkt = self.norm_pkt(attended_pkt.to(self.norm_pkt.weight.dtype))

        # ── Step 1b: mol → pocket cross-attention enrichment (BIDIRECTIONAL) ──
        attended_mol, _ = self.mol_to_pkt(
            mol_exp, pkt_exp, pkt_exp,
            key_padding_mask=pkt_mask_exp,
        )  # [N, S, D_mol]
        attended_mol = self.norm_mol(attended_mol.to(self.norm_mol.weight.dtype))

        # ── Step 2a: pocket CLS pooling ───────────────────────────────────
        cls_q_pkt = self.cls_query_pkt.expand(N, 1, D_p).to(attended_pkt.dtype)
        cls_out_pkt, _ = self.cls_attn_pkt(
            cls_q_pkt, attended_pkt, attended_pkt,
            key_padding_mask=pkt_mask_exp,
        )  # [N, 1, D_pkt]
        cls_out_pkt = self.norm_cls_pkt(cls_out_pkt.to(self.norm_cls_pkt.weight.dtype))

        # ── Step 2b: mol CLS pooling ──────────────────────────────────────
        cls_q_mol = self.cls_query_mol.expand(N, 1, D_m).to(attended_mol.dtype)
        cls_out_mol, _ = self.cls_attn_mol(
            cls_q_mol, attended_mol, attended_mol,
            key_padding_mask=mol_mask_exp,
        )  # [N, 1, D_mol]
        cls_out_mol = self.norm_cls_mol(cls_out_mol.to(self.norm_cls_mol.weight.dtype))

        # ── Step 3: concatenate and score ─────────────────────────────────
        # Concatenate pocket and mol CLS representations
        cls_combined = torch.cat([
            cls_out_pkt.squeeze(1),  # [N, D_pkt]
            cls_out_mol.squeeze(1),  # [N, D_mol]
        ], dim=-1)  # [N, D_pkt + D_mol]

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
    token sequences, both compressed into a shared 256-d interaction space:
      - Mol tokens: UniMol hidden states (encoder frozen), compressed 512→256
        [B, T_mol, 256] — 2x compression ratio
      - Pocket tokens: ProtBERT all hidden states (encoder frozen), compressed
        1024→256  [B, T_pkt, 256] — 4x compression ratio

    By default both encoders (UniMol, ProtBERT) are frozen; only the
    compression projections and interaction head are trained. PDBBind is
    small (~16.7k pairs) so keeping the pretrained encoders frozen limits
    trainable capacity and reduces overfitting risk. Sharing a single
    compressed dimension (rather than matching ratios via kdim/vdim) keeps
    the interaction head simple and shrinks it further. Pass
    `--unfreeze-teacher-unimol` to fine-tune the UniMol encoder instead
    (ProtBERT remains frozen either way).

    The full [B, B] pairwise score matrix is computed via bidirectional token-level
    cross-attention:
      1. Pocket tokens attend to molecule tokens (pocket enriched with mol context)
      2. Molecule tokens attend to pocket tokens (mol enriched with pocket context)
      3. Both enriched representations are pooled via learned CLS queries
      4. Concatenated CLS vectors → score head
      
    Compatible with `--loss in_batch_softmax`.
    """

    @staticmethod
    def add_args(parser):
        BindingAffinityModel.add_args(parser)
        parser.add_argument(
            "--unfreeze-teacher-unimol",
            action="store_true",
            default=False,
            help="Fine-tune the UniMol mol encoder in PLAIDTeacher instead of "
                 "freezing it (default: frozen).",
        )

    def __init__(self, args, mol_dictionary, pocket_dictionary):
        super().__init__(args, mol_dictionary, pocket_dictionary)
        mol_native_dim = args.mol.encoder_embed_dim  # 512
        pocket_lang_dim = self.pocket_lang.hidden_size  # 1024

        # Compress both branches into one shared interaction space (256-d):
        # ProtBERT 1024→256 (4x), UniMol 512→256 (2x). A shared dim keeps
        # the interaction head simple (no kdim/vdim bridging needed).
        compressed_dim = mol_native_dim // 2
        pocket_dim = compressed_dim
        mol_dim = compressed_dim
        self.pocket_token_proj = nn.Linear(pocket_lang_dim, pocket_dim)
        self.mol_token_proj = nn.Linear(mol_native_dim, mol_dim)

        self.interaction_head = CrossAttentionInteractionHead(
            pocket_dim=pocket_dim, mol_dim=mol_dim, n_heads=8, dropout=0.1
        )

        # Freeze the pretrained UniMol structural encoder by default (ProtBERT
        # is always frozen via self.pocket_lang). --unfreeze-teacher-unimol
        # opts into fine-tuning it instead.
        self.freeze_mol_encoder = not getattr(args, "unfreeze_teacher_unimol", False)
        if self.freeze_mol_encoder:
            for p in self.mol_model.parameters():
                p.requires_grad_(False)

    @classmethod
    def build_model(cls, args, task):
        return cls(args, task.dictionary, task.pocket_dictionary)

    # ------------------------------------------------------------------
    # Token-level encoding helpers
    # ------------------------------------------------------------------

    def _encode_mol_tokens(self, mol_src_tokens, mol_src_distance, mol_src_edge_type):
        """Frozen UniMol mol encoder → all tokens, compressed 512→256 + padding mask.

        Returns:
            tokens:       [B, T_mol, 256]
            padding_mask: [B, T_mol]  True = padding
        """
        padding_mask = mol_src_tokens.eq(self.mol_model.padding_idx)
        grad_ctx = torch.no_grad() if self.freeze_mol_encoder else contextlib.nullcontext()
        with grad_ctx:
            x = self.mol_model.embed_tokens(mol_src_tokens)
            n_node = mol_src_distance.size(-1)
            gbf_feature = self.mol_model.gbf(mol_src_distance, mol_src_edge_type)
            gbf_result = self.mol_model.gbf_proj(gbf_feature)
            attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
            encoder_out = self.mol_model.encoder(
                x, padding_mask=padding_mask, attn_mask=attn_bias
            )
            mol_tokens = encoder_out[0]  # [B, T, 512]
        target_dtype = next(self.mol_token_proj.parameters()).dtype
        mol_tokens = self.mol_token_proj(mol_tokens.to(dtype=target_dtype))
        return mol_tokens, padding_mask  # [B, T, 256], [B, T]

    def _encode_pocket_tokens(self, pocket_seq_list, device):
        """ProtBERT pocket encoder → all tokens compressed 1024→256 + padding mask.

        Args:
            pocket_seq_list: list[str] — space-separated AA sequences (ProtBERT format)
            device:          torch.device

        Returns:
            tokens:       [B, T_pkt, 256]   (float dtype, dtype-cast to model dtype)
            padding_mask: [B, T_pkt]         True = padding
        """
        lang_feats, lang_mask = self.pocket_lang(
            pocket_seq_list, device, is_smiles=False
        )  # lang_feats: [B, T, 1024], lang_mask: [B, T] (1=real, 0=pad)

        # Convert HuggingFace attention_mask (1=real) → padding_mask (True=pad)
        padding_mask = (lang_mask == 0)  # [B, T] bool

        # Project 1024 → 256, cast to model dtype (bf16/fp16 safe)
        target_dtype = next(self.pocket_token_proj.parameters()).dtype
        pocket_tokens = self.pocket_token_proj(
            lang_feats.to(dtype=target_dtype)
        )  # [B, T, 256]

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

        # Encode pockets via ProtBERT → all tokens compressed to 256-d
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
            # Auto-detect teacher architecture from checkpoint: bidirectional
            # checkpoints have an "interaction_head.mol_to_pkt.*" key (mol→pocket
            # cross-attention), which V1 (unidirectional, pocket→mol only) never
            # has. Do NOT key off score_head width -- with differing pocket_dim/
            # mol_dim compression choices the concatenated score_head width can
            # coincidentally match V1's d_model, making shape-based detection
            # ambiguous.
            has_bidirectional_key = "interaction_head.mol_to_pkt.in_proj_weight" in state["model"]
            if not has_bidirectional_key:
                logger.info("[PLAIDStudent] Detected V1 teacher checkpoint "
                            "(unidirectional, no mol_to_pkt key)")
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
