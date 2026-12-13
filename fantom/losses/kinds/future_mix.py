
"""future_mix: one field's distribution over the row's future rows (a soft label), scored against the field's table.
    L = soft-label cross entropy of the field's future values
    R = the same under the field's train frequencies
The batch entries (query, log_T, values, weights) come from horizons.ext_batch."""
import torch

from ...model import heads
from .. import horizons
from .base import LossKind, fit_query_bias, frequency_stats, row_mean


class FutureMix(LossKind):
    batch_builder = staticmethod(horizons.ext_batch)
    performance_name = "overlap with the true mix"  

    def build_head(self, spec, d_model, transform, stats):
        return heads.QueryHead(d_model, transform, horizon_bounds=horizons.horizon_bounds(spec["horizon"]))

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        """view = the next-row states."""
        target, head = batch["targets"][name], model[spec["head"]][name]
        states = view.index_select(0, target["query"])
        # router is able to apply some of the weights to the table updates to better scale updates with the trunk push
        table = model["router"].table_view(name, model["tables"][spec["table"]].weight)

        logits = (head(states, target["log_T"]) @ table.T).float()
        per_row = torch.logsumexp(logits, 1) - (target["weights"] * logits.gather(1, target["values"])).sum(1)

        if details is not None:
            details |= {"n_rows": states.shape[0], "probabilities": torch.softmax(logits, 1).detach()}

        return row_mean(per_row)

    # FUTURE WORK: instead of only one global dist, consider [T buckets, Vocab_size] windows 
    # since 1hr probs diff from 30 days
    def reference(self, stats, name, spec, batch):
        target = batch["targets"][name]
        return row_mean(-(target["weights"] * stats["log_pi"][target["values"]]).sum(1))

    def reference_global(self, name, spec, context):
        return frequency_stats(name, spec, context)

    def init_head(self, model, name, spec, stats, weight_scale):
        return fit_query_bias(model[spec["head"]][name], model["tables"][spec["table"]], stats["log_pi"], weight_scale)

    def add_batch_sums(self, running_sums, loss, reference, details, batch, name, spec, stats):
        """Performance = overlap of the predicted and true mix, sum of min(predicted, true); also for the train frequencies.
        Ex. true mix (grocery 0.5, fuel 0.5), predicted (grocery 0.7, fuel 0.1, other 0.2): 0.5 + 0.1 = 0.6"""
        super().add_batch_sums(running_sums, loss, reference, details, batch, name, spec, stats)
        target = batch["targets"][name]
        # overlap is the % of agreement
        true_mix = torch.zeros_like(details["probabilities"]).scatter_add_(1, target["values"], target["weights"])
        running_sums["overlap"] += torch.minimum(details["probabilities"], true_mix).sum().double()
        running_sums["reference_overlap"] += torch.minimum(stats["log_pi"].exp(), true_mix).sum().double()

    def report_stats(self, running_sums, spec):
        n = max(running_sums["n"], 1)
        return super().report_stats(running_sums, spec) | {"performance": running_sums["overlap"] / n,
                                               "performance_reference": running_sums["reference_overlap"] / n}
