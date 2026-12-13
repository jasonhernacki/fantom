"""latent_nce: InfoNCE from the state against stop-grad embeddings of the card's future rows
(build_latent_candidate_emb). A row's candidates: its positives, `own` later rows of the card, and other cards' rows
drawn from the whole split. The batch entries come from horizons.ext_batch.
    L = InfoNCE over those candidates, the positives weighted
    R = the uniform scorer's, log(candidate count)"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ...model import heads
from ...model.layers import device_constant
from .. import horizons
from .base import LossKind, reference_over_train_batches, row_mean

DETAIL_SUMS = ("gain_own", "gain_other_cards", "performance", "performance_reference")


def build_latent_candidate_emb(model, batch, names, targets):
    """{"card_emb": [B, L + max_look_ahead, d] (the batch's cards' rows), "other_emb": [M, d] (other cards' rows)},
    or {} without a latent target: a no_grad, eval-mode pass of the dynamic input module (stop-grad), then the
    shared, trained candidate MLP. Rebuilt every step.
    candidate_fields (one list shared by every latent target) = the fields an embedding reads; every other field is
    blank (a categorical a zero vector, a number 0). The card's static fields are always blank, or they alone would
    tell the card's own rows from other cards'. Ex. candidate_fields ["mcc", "amount"] over (card_product, mcc,
    currency, amount): the card_product and currency terms are 0"""
    latent = [targets[name] for name in names if targets[name]["kind"] == "latent_nce"]
    if not latent:
        return {}
    candidate_fields, candidate_mlp = latent[0]["candidate_fields"], model["latent_candidate"]
    assert all(spec["candidate_fields"] == candidate_fields for spec in latent), \
        "the latent losses share one set of candidate embeddings: every latent target needs the same candidate_fields"
    module, ext, other = model["dynamic_input"], batch["ext"], batch["other_cards"]
    device = ext["dyn_cat"].device
    # per field of the module: 1 = read by the candidate embeddings, 0 = blank
    keep_cat = device_constant([int(name in candidate_fields) for name in module.cat_names], device)
    keep_num = device_constant([int(name in candidate_fields) for name in module.num_names], device)
    # a blank categorical reads row 0 of a table of one zero row, in place of its own table
    width = next(iter(model["tables"].values())).embedding_dim
    blank = nn.Embedding.from_pretrained(ext["dyn_num"].new_zeros(1, width))
    candidate_tables = {name: model["tables"][name] if name in candidate_fields else blank for name in module.cat_names}
    # the rows carry the transaction fields only. The module's fields in front of them are the card's static
    # fields (a model with no static input), added here as blank columns
    front_cat = len(module.cat_names) - ext["dyn_cat"].shape[-1]
    front_num = len(module.num_names) - ext["dyn_num"].shape[-1]
    was_training = module.training
    module.train(False)                                                                   # a Python toggle: no sync
    with torch.no_grad():
        # rows [B, L + max_look_ahead, d], and the other cards' rows as one more sequence, [1, M, d]
        rows, other_rows = [module(F.pad(cat, (front_cat, 0)) * keep_cat, F.pad(num, (front_num, 0)) * keep_num,
                                   candidate_tables, context=None)
                            for cat, num in ((ext["dyn_cat"], ext["dyn_num"]),
                                             (other["dyn_cat"][None], other["dyn_num"][None]))]
    module.train(was_training)
    return {"card_emb": F.normalize(candidate_mlp(rows), dim=-1),
            "other_emb": F.normalize(candidate_mlp(other_rows[0]), dim=-1)}


def band_at_rows(queries, card_emb, seq, step, width, chunk=8192):
    """s[i, o - 1] = <queries[i], card_emb[seq[i], step[i] + o]> for o = 1..width: [n, d] -> [n, width]. The rows go
    in chunks, so the gathered card rows stay [chunk, width, d]."""
    offset = torch.arange(1, width + 1, device=card_emb.device)
    return torch.cat([torch.einsum("nd,nwd->nw", queries[lo:lo + chunk],
                                   card_emb[seq[lo:lo + chunk, None], step[lo:lo + chunk, None] + offset])
                      for lo in range(0, max(seq.shape[0], 1), chunk)])


def _candidate_scores(band, other_scores, candidate_mask, other_mask):
    """[n, W + M]: the band scores then the other cards' scores, -inf where a row is not a candidate."""
    return torch.cat([band.masked_fill(~candidate_mask, -math.inf), other_scores.masked_fill(~other_mask, -math.inf)], 1)


def _nce_rows(band, other_scores, candidate_mask, other_mask, weight):
    """Per-row InfoNCE: log-sum-exp over the candidates minus the positives' weighted scores (weight [n, W] sums to 1
    over a row's positives). Ex. scores (2, 0, 0), the first the positive: log(e^2 + 1 + 1) - 2 = 0.24."""
    everything = torch.logsumexp(_candidate_scores(band, other_scores, candidate_mask, other_mask), 1)
    return everything - (weight * band).sum(1)


class LatentNCE(LossKind):
    view = "grid"
    batch_builder = staticmethod(horizons.ext_batch)
    performance_name = "top candidate accuracy"

    def build_head(self, spec, d_model, transform, stats):
        return heads.QueryHead(d_model, transform, horizon_bounds=horizons.horizon_bounds(spec["horizon"]),
                               learned_scale=True)

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        """view = the [B, L - 1, d] next-step grid. details gets the gain per candidate group (own / other cards' rows,
        each against its own uniform reference) and the performance (share of rows whose top candidate is a positive,
        next to the same for a random pick)."""
        target, head = batch["targets"][name], model[spec["head"]][name]
        seq, step = target["seq"], target["step"]
        queries = F.normalize(head(view[seq, step], target["log_T"]), dim=-1)                 # [n, d], the query rows only 
        card_emb = latent_candidate_emb["card_emb"]
        alpha = head.scale()
        candidate_mask, weight = target["candidate_mask"], target["weight"]
        width = candidate_mask.shape[1]
        band = band_at_rows(queries, card_emb.to(queries.dtype), seq, step, width).float() * alpha   # [n, W]
        other_scores = (queries @ latent_candidate_emb["other_emb"].to(queries.dtype).T).float() * alpha    # [n, M]
        other_mask = target["card"][:, None] != batch["other_cards"]["card"][None]                      # [n, M] other cards only
        per_row = _nce_rows(band, other_scores, candidate_mask, other_mask, weight)
        if details is not None:
            with torch.no_grad():
                details["n_rows"] = seq.shape[0]
                # the gain by candidate group: "own" = the band alone, "other_cards" = the positives and the other cards'
                # rows. Each against the uniform scorer on the group's own candidates, log(their count)
                no_other_mask = torch.zeros_like(other_mask)
                positive_mask = candidate_mask & (weight > 0)
                for group, (group_band_mask, group_other_mask) in {"own": (candidate_mask, no_other_mask),
                                                                   "other_cards": (positive_mask, other_mask)}.items():
                    group_loss = _nce_rows(band, other_scores, group_band_mask, group_other_mask, weight)
                    group_reference = torch.log((group_band_mask.sum(1) + group_other_mask.sum(1)).float())
                    details[f"gain_{group}"] = (group_reference - group_loss).sum().double()
                scores = _candidate_scores(band, other_scores, candidate_mask, other_mask)        # [n, W + M]
                is_positive = F.pad(positive_mask, (0, other_mask.shape[1]))
                details["performance"] = is_positive.gather(1, scores.argmax(1, keepdim=True)).sum().double()
                details["performance_reference"] = (positive_mask.sum(1) / (candidate_mask.sum(1) + other_mask.sum(1))).sum().double()
        return row_mean(per_row)

    def reference(self, stats, name, spec, batch):
        """log K, K = the row's candidate count."""
        target = batch["targets"][name]
        k = target["candidate_mask"].sum(1) + target["n_other_valid"]                                # = other_mask.sum(1), cheaper
        return row_mean(torch.log(k.float()))

    def reference_global(self, name, spec, context):
        """reference = `reference` averaged over the train batches."""
        return {"reference": reference_over_train_batches(self, None, name, spec, context,
                                                          lambda batch: batch["targets"][name]["seq"].shape[0])}

    def init_head(self, model, name, spec, stats, weight_scale):
        """Left as built: the uniform scorer has no weights to start from."""
        return None

    def add_batch_sums(self, running_sums, loss, reference, details, batch, name, spec, stats):
        super().add_batch_sums(running_sums, loss, reference, details, batch, name, spec, stats)
        for key in DETAIL_SUMS:
            running_sums[key] += details[key]

    def report_stats(self, running_sums, spec):
        row = super().report_stats(running_sums, spec)
        return row | {key: running_sums[key] / max(running_sums["n"], 1) for key in DETAIL_SUMS}
