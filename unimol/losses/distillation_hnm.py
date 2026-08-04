# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Teacher-guided hard-negative-mining (HNM) distillation loss for PLAID.

Motivation
----------
Plain in-batch distillation (`ContrastiveDistillLoss`) only ever compares a
query pocket against the handful of ligands that happen to share its
minibatch. Those in-batch negatives are usually too easy (random ligands),
so the student gets little signal about the specific ranking mistakes it is
making, and the KL term only ever sees a narrow, batch-sized slice of the
teacher's score distribution.

This loss extends `ContrastiveDistillLoss` with a rolling cross-batch memory
bank of recently seen ligands ("library"), following a per-protein
candidate-construction scheme:

  1. Retrieval  — for each query pocket in the batch, the *student* retrieves
     its current top-K highest-scoring ligands from the memory bank (not just
     the current minibatch).
  2. Rescoring  — the frozen *teacher* (cross-encoder) rescores those K
     candidates against the same query pocket.
  3. Partitioning — per query pocket, the K retrieved candidates are split by
     teacher score:
       - low teacher score  -> "corrective hard negative": the student scored
         it highly but the teacher disagrees, so it is appended as an extra
         negative column in the pocket->mol InfoNCE softmax.
       - high teacher score -> "ambiguous, teacher-supported": the teacher is
         confident despite the pair being unlabeled, so it is *not* punished
         as a negative; it only contributes through an auxiliary KL term that
         pulls the student's relative ranking toward the teacher's, alongside
         the true positive.

This avoids the two failure modes of naive negative sampling described in
the PLAID design notes: in-batch/random negatives are too easy and carry
little information, while mining only the single hardest negative
over-concentrates training on a narrow slice of the score spectrum and
discards the teacher's calibrated notion of "plausible but unlabeled"
binders.

New task args (read from task.args, added to `DrugCLIP.add_args`):
    hnm_enable          (bool,  default False) — turn HNM on.
    hnm_queue_size       (int,   default 4096)  — memory bank capacity (ligands).
    hnm_topk             (int,   default 8)     — candidates retrieved per query pocket.
    hnm_ambiguous_frac   (float, default 0.25)   — fraction of the K retrieved
                          candidates (ranked by teacher score) treated as
                          ambiguous rather than corrective hard negatives.
    hnm_warmup_updates   (int,   default 200)   — skip HNM until the memory
                          bank has been fed for at least this many steps.
"""

import torch
import torch.nn.functional as F
from unicore.losses import register_loss

from .distillation import ContrastiveDistillLoss

# Large finite sentinel used to mask out candidate columns before softmax/
# log_softmax. A true -inf is avoided because F.kl_div computes
# target * (log(target) - input) elementwise, and 0 * (-inf - (-inf)) is NaN
# in IEEE-754, not 0.
_NEG_INF = -1e9


class _MolCandidateQueue:
    """Rolling FIFO memory bank of recently seen ligands (cross-batch negatives).

    Stores unpadded per-molecule tensors on CPU (cheap, avoids holding onto
    GPU memory) along with the student's mol embedding *at enqueue time*
    (detached). Re-collated/padded on demand for teacher rescoring.
    """

    def __init__(self, capacity: int, pad_idx: int):
        self.capacity = capacity
        self.pad_idx = pad_idx
        self._items = []  # list of (tokens[T], distance[T,T], edge_type[T,T], smi, emb[D])
        self._next = 0

    def __len__(self):
        return len(self._items)

    @torch.no_grad()
    def enqueue(self, mol_src_tokens, mol_src_distance, mol_src_edge_type, smi_list, student_mol_emb):
        tokens_cpu = mol_src_tokens.detach().to("cpu")
        dist_cpu = mol_src_distance.detach().to("cpu")
        edge_cpu = mol_src_edge_type.detach().to("cpu")
        emb_cpu = student_mol_emb.detach().to("cpu")

        for i in range(tokens_cpu.size(0)):
            real_len = int((tokens_cpu[i] != self.pad_idx).sum().item())
            item = (
                tokens_cpu[i, :real_len].clone(),
                dist_cpu[i, :real_len, :real_len].clone(),
                edge_cpu[i, :real_len, :real_len].clone(),
                smi_list[i],
                emb_cpu[i].clone(),
            )
            if len(self._items) < self.capacity:
                self._items.append(item)
            else:
                self._items[self._next] = item
                self._next = (self._next + 1) % self.capacity

    def student_embeddings(self, device, dtype):
        """Stacked [Q, D] tensor of cached (stale, detached) student mol embeddings."""
        return torch.stack([it[4] for it in self._items]).to(device=device, dtype=dtype)

    def collate(self, indices, device):
        """Pad-collate the queue items at `indices` (list[int]) into a mini-batch.

        Returns (mol_src_tokens[N,Tmax], mol_src_distance[N,Tmax,Tmax],
        mol_src_edge_type[N,Tmax,Tmax], smi_list[N]).
        """
        items = [self._items[i] for i in indices]
        max_len = max(it[0].size(0) for it in items)
        n = len(items)
        tokens = torch.full((n, max_len), self.pad_idx, dtype=items[0][0].dtype)
        dist = torch.zeros((n, max_len, max_len), dtype=items[0][1].dtype)
        edge = torch.zeros((n, max_len, max_len), dtype=items[0][2].dtype)
        smi_list = []
        for row, (tok, d, e, smi, _emb) in enumerate(items):
            L = tok.size(0)
            tokens[row, :L] = tok
            dist[row, :L, :L] = d
            edge[row, :L, :L] = e
            smi_list.append(smi)
        return tokens.to(device), dist.to(device), edge.to(device), smi_list


@register_loss("contrastive_distill_hnm")
class ContrastiveDistillHNMLoss(ContrastiveDistillLoss):
    """ContrastiveDistillLoss + teacher-guided cross-batch hard-negative mining."""

    def __init__(self, task):
        super().__init__(task)
        self.hnm_enable = bool(getattr(task.args, "hnm_enable", False))
        self.hnm_queue_size = int(getattr(task.args, "hnm_queue_size", 4096))
        self.hnm_topk = int(getattr(task.args, "hnm_topk", 8))
        self.hnm_ambiguous_frac = float(getattr(task.args, "hnm_ambiguous_frac", 0.25))
        self.hnm_warmup_updates = int(getattr(task.args, "hnm_warmup_updates", 200))
        self._mol_pad_idx = task.dictionary.pad()
        self._updates_seen = 0
        self._queue = _MolCandidateQueue(self.hnm_queue_size, self._mol_pad_idx) if self.hnm_enable else None

    def forward(self, model, sample, reduce=True, fix_encoder=False):
        net_input = sample["net_input"]
        student_out = model(
            **net_input,
            smi_list=sample["smi_name"],
            pocket_list=sample["pocket_name"],
            pocket_seq_list=sample.get("pocket_seq", None),
            features_only=True,
            fix_encoder=fix_encoder,
            is_train=self.training,
        )
        student_scores = student_out[0]  # [B, B]
        logit_scale = student_out[1]     # scalar
        teacher_scores = student_out[2]  # [B, B] during training, else None

        loss_infonce = self.compute_loss(model, student_scores, sample, reduce=reduce)

        loss_corrective = None
        loss_ambig_kl = None
        hnm_active = (
            self.hnm_enable
            and self.training
            and teacher_scores is not None
            and getattr(model, "teacher", None) is not None
        )

        if hnm_active:
            loss_corrective, loss_ambig_kl = self._hard_negative_mining(
                model=model,
                net_input=net_input,
                smi_list=sample["smi_name"],
                pocket_seq_list=sample.get("pocket_seq", None),
                student_scores=student_scores,
                teacher_scores=teacher_scores,
                logit_scale=logit_scale,
                reduce=reduce,
            )
            self._queue.enqueue(
                net_input["mol_src_tokens"],
                net_input["mol_src_distance"],
                net_input["mol_src_edge_type"],
                sample["smi_name"],
                self._last_student_mol_emb,
            )
            self._updates_seen += 1

        if self.training and teacher_scores is not None:
            T = self.distill_temperature
            teacher_soft_pm = F.softmax(teacher_scores.float() / T, dim=-1)
            student_lsft_pm = F.log_softmax(student_scores.float() / T, dim=-1)
            kl_pm = F.kl_div(student_lsft_pm, teacher_soft_pm, reduction="batchmean")

            teacher_soft_mp = F.softmax(teacher_scores.float().T / T, dim=-1)
            student_lsft_mp = F.log_softmax(student_scores.float().T / T, dim=-1)
            kl_mp = F.kl_div(student_lsft_mp, teacher_soft_mp, reduction="batchmean")

            loss_kl = 0.5 * (kl_pm + kl_mp) * (T * T)

            alpha = self.distill_alpha
            loss = alpha * loss_infonce + (1.0 - alpha) * loss_kl
        else:
            loss = loss_infonce

        if loss_corrective is not None:
            loss = loss + self.distill_alpha * loss_corrective
        if loss_ambig_kl is not None:
            loss = loss + (1.0 - self.distill_alpha) * loss_ambig_kl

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
            if hnm_active:
                logging_output["hnm_queue_size"] = len(self._queue)

        return loss, sample_size, logging_output

    def _hard_negative_mining(
        self, model, net_input, smi_list, pocket_seq_list,
        student_scores, teacher_scores, logit_scale, reduce,
    ):
        """Returns (loss_corrective, loss_ambig_kl), either element may be None."""
        mol_src_tokens = net_input["mol_src_tokens"]
        mol_src_distance = net_input["mol_src_distance"]
        mol_src_edge_type = net_input["mol_src_edge_type"]
        device = mol_src_tokens.device
        B = mol_src_tokens.size(0)

        # Student mol embedding for the current batch — recomputed here (rather
        # than threaded through from the model's own forward) so the queue can
        # be updated with fresh embeddings regardless of loss configuration.
        student_mol_emb, _ = model.encode_mol(mol_src_tokens, mol_src_distance, mol_src_edge_type)
        self._last_student_mol_emb = student_mol_emb

        queue = self._queue
        min_queue = max(self.hnm_topk * 4, 64)
        if len(queue) < min_queue or self._updates_seen < self.hnm_warmup_updates:
            return None, None

        # The retrieval + candidate re-encoding + teacher rescoring below adds a
        # variable, batch-dependent amount of extra GPU memory on top of the
        # regular training step (re-running both the student's and the
        # teacher's mol encoders on up to hnm_topk*B extra ligands). Under DDP,
        # if this OOMs on only one rank, letting the exception propagate up to
        # unicore's generic per-rank OOM recovery causes the ranks to fall out
        # of lockstep on their collective calls (NCCL allreduce), which hangs
        # for the full watchdog timeout and kills the whole job. Catch OOM
        # locally here instead and just skip the HNM terms for this step.
        try:
            return self._hard_negative_mining_inner(
                model, net_input, smi_list, pocket_seq_list, student_scores,
                teacher_scores, logit_scale, reduce, device, B,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return None, None

    def _hard_negative_mining_inner(
        self, model, net_input, smi_list, pocket_seq_list, student_scores,
        teacher_scores, logit_scale, reduce, device, B,
    ):
        queue = self._queue

        student_pocket_emb = model.encode_pocket(
            net_input["pocket_src_tokens"], net_input["pocket_src_distance"],
            net_input["pocket_src_edge_type"], pocket_seq_list=pocket_seq_list,
        )

        K = min(self.hnm_topk, len(queue))

        with torch.no_grad():
            queue_emb = queue.student_embeddings(device, student_pocket_emb.dtype)  # [Q, D]
            sim = student_pocket_emb.detach() @ queue_emb.t()                       # [B, Q]
            _, topk_idx = sim.topk(K, dim=-1)                                       # [B, K]

        flat_idx = topk_idx.reshape(-1)
        unique_idx, inverse = torch.unique(flat_idx, return_inverse=True)
        inverse = inverse.view(B, K)  # index into the U-sized unique-candidate axis

        cand_tokens, cand_dist, cand_edge, cand_smi = queue.collate(unique_idx.tolist(), device)

        # --- Student score for the union of candidates (grad flows into the
        # pocket encoder, teaching it to avoid over-scoring corrective negatives)
        cand_student_emb, _ = model.encode_mol(cand_tokens, cand_dist, cand_edge)  # [U, D]
        student_cand_scores = (student_pocket_emb @ cand_student_emb.t()) * logit_scale.detach()  # [B, U]

        # --- Teacher rescoring of the same (pocket, candidate) pairs ---
        teacher = model.teacher
        with torch.no_grad():
            teacher_mol_tokens, teacher_mol_mask = teacher._encode_mol_tokens(
                cand_tokens, cand_dist, cand_edge
            )
            teacher_pocket_tokens, teacher_pocket_mask = teacher._encode_pocket_tokens(
                pocket_seq_list, device
            )
            teacher_mol_tokens = teacher_mol_tokens.to(dtype=teacher_pocket_tokens.dtype)
            teacher_cand_scores = teacher.interaction_head(
                teacher_pocket_tokens, teacher_pocket_mask,
                teacher_mol_tokens, teacher_mol_mask,
            ) * teacher.logit_scale.exp().detach()  # [B, U]

        row_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, K)
        cand_student_row = student_cand_scores[row_idx, inverse]  # [B, K]
        cand_teacher_row = teacher_cand_scores[row_idx, inverse]  # [B, K]

        # Exclude accidental re-retrieval of the row's own positive ligand.
        self_mask = torch.zeros(B, K, dtype=torch.bool, device=device)
        for b in range(B):
            row_smi = smi_list[b]
            for k in range(K):
                if cand_smi[inverse[b, k].item()] == row_smi:
                    self_mask[b, k] = True

        n_ambig = max(1, int(round(K * self.hnm_ambiguous_frac))) if K > 1 else 0
        teacher_for_rank = cand_teacher_row.masked_fill(self_mask, _NEG_INF)
        order = teacher_for_rank.argsort(dim=-1, descending=True)
        ambiguous_mask = torch.zeros(B, K, dtype=torch.bool, device=device)
        if n_ambig > 0:
            ambiguous_mask.scatter_(1, order[:, :n_ambig], True)
        ambiguous_mask &= ~self_mask
        corrective_mask = (~ambiguous_mask) & (~self_mask)

        loss_corrective = None
        if corrective_mask.any():
            neg_scores = cand_student_row.masked_fill(~corrective_mask, _NEG_INF)
            extended_logits = torch.cat([student_scores, neg_scores], dim=-1)
            targets = torch.arange(B, dtype=torch.long, device=device)
            lprobs = F.log_softmax(extended_logits.float(), dim=-1)
            loss_corrective = F.nll_loss(lprobs, targets, reduction="sum" if reduce else "none")

        loss_ambig_kl = None
        if ambiguous_mask.any():
            # NOTE: use a large finite sentinel rather than -inf here. F.kl_div
            # computes target * (log(target) - input) elementwise; when a
            # masked column has target==0 (log(target)=-inf) and input==-inf
            # too, torch evaluates 0 * nan == nan instead of 0. A finite
            # sentinel keeps target effectively 0 without the -inf - (-inf) trap.
            T = self.distill_temperature
            ambig_student = cand_student_row.masked_fill(~ambiguous_mask, _NEG_INF)
            ambig_teacher = cand_teacher_row.masked_fill(~ambiguous_mask, _NEG_INF)
            ext_student = torch.cat([student_scores, ambig_student], dim=-1)
            ext_teacher = torch.cat([teacher_scores, ambig_teacher], dim=-1)
            teacher_soft = F.softmax(ext_teacher.float() / T, dim=-1)
            student_lsft = F.log_softmax(ext_student.float() / T, dim=-1)
            loss_ambig_kl = F.kl_div(student_lsft, teacher_soft, reduction="batchmean") * (T * T)

        return loss_corrective, loss_ambig_kl

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        ContrastiveDistillLoss.reduce_metrics(logging_outputs, split=split)

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        return is_train
