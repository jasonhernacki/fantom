"""infonce: a high-cardinality target's next value, picked out of the batch's candidates instead of the whole vocab:
every sequence's true next value at the same step plus the shared negatives (batch["negatives"][name],
spec["num_negatives"] uniform draws, batching.make_batch). Head and table as for categorical.
    L = InfoNCE over those candidates
    R = InfoNCE of the context-free scorer on the same candidates"""
import numpy as np
import torch
import torch.nn.functional as F

from ...model import heads
from .base import LossKind, frequency_stats, reference_over_train_batches, row_mean


class InfoNCE(LossKind):
    view = "grid"
    value_dtype = np.int64

    def build_head(self, spec, d_model, transform, stats): 
        return heads.QueryHead(d_model, transform)

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        seq_idx, step_idx = batch["rows"]["next_seq"], batch["rows"]["next_step"]             # the scored rows
        query_grid = model[spec["head"]][name](view)                                          # [B, L - 1, d]
        embedding_table, valid_next = model["tables"][name].weight, batch["valid_mask"][:, 1:]

        router = model["router"]
        positive_emb = router.table_view(name, F.embedding(batch["targets"][name], embedding_table))    # [B, L - 1, d]
        negative_emb = router.table_view(name, F.embedding(batch["negatives"][name], embedding_table))  # [n_neg, d]
        # every query against every sequence's positive at the same step: [L - 1, B, B]
        step_scores = torch.bmm(query_grid.transpose(0, 1), positive_emb.permute(1, 2, 0))
        positive_score = step_scores.diagonal(dim1=1, dim2=2)[step_idx, seq_idx]              # own positive, [n_scored]
        # the log-sum-exp over the step's positives (padding left out) and the one over the shared
        # negatives, joined per row with logaddexp: the same value as one log-sum-exp over both, without the
        # [n_scored, B + n_neg] matrix
        in_batch = torch.logsumexp(step_scores.masked_fill(~valid_next.T[:, None, :], float("-inf")), dim=2)   # [L - 1, B]
        negatives = torch.logsumexp(query_grid[seq_idx, step_idx] @ negative_emb.T, dim=1)                    # [n_scored]
        if details is not None:
            details["n_rows"] = seq_idx.shape[0]
        return row_mean(torch.logaddexp(in_batch[step_idx, seq_idx], negatives) - positive_score)

    def reference(self, stats, name, spec, batch):
        """InfoNCE of the scorer s0(v) = log pi(v) - log q(v) on the loss's candidates; q = the step's candidate
        distribution, n_valid positives drawn from pi mixed with n_neg uniform negatives."""
        rows, log_pi = batch["rows"], stats["log_pi"]
        target_grid, valid_next, negatives = batch["targets"][name], batch["valid_mask"][:, 1:], batch["negatives"][name]
        n_valid = valid_next.sum(0).float()[:, None]                                          # [L - 1, 1]
        n_neg, vocab = negatives.shape[0], log_pi.shape[0]

        def s0(log_pi_v):                                                                     # [L - 1, n] -> scores
            return log_pi_v - torch.log((n_valid * log_pi_v.exp() + n_neg / vocab) / (n_valid + n_neg))

        positive_s0 = s0(log_pi[target_grid].T).masked_fill(~valid_next.T, float("-inf"))     # [L - 1, B]
        step_lse = torch.logaddexp(torch.logsumexp(positive_s0, 1), torch.logsumexp(s0(log_pi[negatives][None]), 1))
        own = positive_s0[rows["next_step"], rows["next_seq"]]                                # [n_scored]
        return row_mean(step_lse[rows["next_step"]] - own)

    def reference_global(self, name, spec, context):
        """log_pi as for categorical;  reference = `reference` averaged over the train batches."""
        log_pi = frequency_stats(name, spec, context)["log_pi"]
        return {"log_pi": log_pi, "reference": reference_over_train_batches(
            self, {"log_pi": log_pi}, name, spec, context, lambda batch: batch["rows"]["next_step"].shape[0])}

    def init_head(self, model, name, spec, stats, weight_scale):
        """Left as built, so its gain does not start at 0."""
        return None
