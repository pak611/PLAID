# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Contrastive distillation loss for PLAID.

ContrastiveDistillLoss combines:
  - Standard InfoNCE (in-batch softmax) on the student's score matrix
  - KL divergence from the frozen teacher's soft-score distribution

The combined loss is:

    L = alpha * L_InfoNCE(student) + (1 - alpha) * L_KL(teacher_soft || student_soft)

where:
  - L_KL is computed in both pocket→mol and mol→pocket directions (averaged)
  - Soft targets are computed at temperature T (Hinton et al., 2015)
  - The T² factor restores the gradient magnitude to match the hard-label scale

The student model (PLAIDStudent) returns a 3-tuple:
    (student_scores [B, B], logit_scale, teacher_scores [B, B] or None)

During validation, teacher_scores is None and the loss falls back to
plain InfoNCE — identical to IBSLoss.

Key difference from the pocket-only DrugCLIP distillation loss:
    The model call passes `pocket_seq_list` (required by the ProtBERT pocket
    branch in FusionCLIP) from `sample.get("pocket_seq", None)`.
"""

import math

import torch
import torch.nn.functional as F
from unicore import metrics
from unicore.losses import register_loss

from .cross_entropy import IBSLoss


@register_loss("contrastive_distill")
class ContrastiveDistillLoss(IBSLoss):
    """
    Contrastive distillation loss for PLAID teacher-student training.

    Parameters (read from task.args, with sensible defaults):
        distill_alpha        (float, default 0.5)  — weight of InfoNCE vs KL.
                              0.0 = pure KL distillation, 1.0 = pure InfoNCE.
        distill_temperature  (float, default 4.0)  — softmax temperature T for
                              soft targets (higher → softer distributions).
    """

    def __init__(self, task):
        super().__init__(task)
        self.distill_alpha = float(getattr(task.args, "distill_alpha", 0.5))
        self.distill_temperature = float(getattr(task.args, "distill_temperature", 4.0))

    def forward(self, model, sample, reduce=True, fix_encoder=False):
        net_output = model(
            **sample["net_input"],
            smi_list=sample["smi_name"],
            pocket_list=sample["pocket_name"],
            pocket_seq_list=sample.get("pocket_seq", None),
            features_only=True,
            fix_encoder=fix_encoder,
            is_train=self.training,
        )

        student_scores = net_output[0]  # [B, B]
        logit_scale    = net_output[1]  # scalar
        teacher_scores = net_output[2]  # [B, B] during training, else None

        # --- InfoNCE on student (inherited from IBSLoss) ---
        loss_infonce = self.compute_loss(model, student_scores, sample, reduce=reduce)

        if self.training and teacher_scores is not None:
            # --- KL distillation at temperature T ---
            T = self.distill_temperature

            # Pocket → mol direction
            teacher_soft_pm = F.softmax(teacher_scores.float() / T, dim=-1)   # [B, B]
            student_lsft_pm = F.log_softmax(student_scores.float() / T, dim=-1)
            kl_pm = F.kl_div(student_lsft_pm, teacher_soft_pm, reduction="batchmean")

            # Mol → pocket direction (transpose)
            teacher_soft_mp = F.softmax(teacher_scores.float().T / T, dim=-1)
            student_lsft_mp = F.log_softmax(student_scores.float().T / T, dim=-1)
            kl_mp = F.kl_div(student_lsft_mp, teacher_soft_mp, reduction="batchmean")

            # T² correction: restores gradient magnitude relative to hard-label loss
            # (Hinton et al., 2015 — "Distilling the Knowledge in a Neural Network")
            loss_kl = 0.5 * (kl_pm + kl_mp) * (T * T)

            alpha = self.distill_alpha
            loss = alpha * loss_infonce + (1.0 - alpha) * loss_kl
        else:
            # Validation or no teacher loaded — plain InfoNCE
            loss = loss_infonce

        sample_size = student_scores.size(0)
        targets = torch.arange(sample_size, dtype=torch.long, device=student_scores.device)
        affinities = sample["target"]["finetune_target"].view(-1)

        if not self.training:
            logit_sq = student_scores[:, :sample_size]
            probs = F.softmax(logit_sq.float(), dim=-1)
            logging_output = {
                "loss":        loss.data,
                "prob":        probs.data,
                "target":      targets,
                "smi_name":    sample["smi_name"],
                "sample_size": sample_size,
                "bsz":         targets.size(0),
                "scale":       logit_scale.data,
                "affinity":    affinities,
            }
        else:
            logging_output = {
                "loss":        loss.data,
                "sample_size": sample_size,
                "bsz":         targets.size(0),
                "scale":       logit_scale.data,
            }

        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        IBSLoss.reduce_metrics(logging_outputs, split=split)

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        return is_train
