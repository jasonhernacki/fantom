
import numpy as np
import torch.nn.functional as F

from ...model import heads
from .base import LossKind, fit_query_bias, frequency_stats, row_mean


class Categorical(LossKind):
    value_dtype = np.int64

    def build_head(self, spec, d_model, transform, stats):
        return heads.QueryHead(d_model, transform)

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        # router is able to apply some of the weights to the table updates to better scale updates with the trunk push
        table = model["router"].table_view(name, model["tables"][name].weight)
        logits = model[spec["head"]][name](view) @ table.T                                    # [n_rows, V]
        per_row = F.cross_entropy(logits, batch["targets"][name], reduction="none")           # [n_rows]
        if details is not None:
            details["n_rows"] = per_row.shape[0]
        return row_mean(per_row)

    def reference(self, stats, name, spec, batch):
        return row_mean(-stats["log_pi"][batch["targets"][name]])

    def reference_global(self, name, spec, context):
        return frequency_stats(name, spec, context)

    def init_head(self, model, name, spec, stats, weight_scale):
        return fit_query_bias(model[spec["head"]][name], model["tables"][name], stats["log_pi"], weight_scale)
