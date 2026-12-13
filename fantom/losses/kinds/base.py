"""LossKind, the template every loss kind fills in, and the functions more than one kind uses."""
import math

import numpy as np
import torch


class LossKind:
    """The basis of a single loss"""

    # the states the router hands the loss: "current" | "next" | "grid" (the [B, L - 1] next-step grid).
    # None = the spec's rows
    view = None
    # where the batch values come from, one of the two:
    value_dtype = None      # datatype of infed data
    batch_builder = None    # or staticmethod(the numpy function in horizons.py that builds the kind's entries)
    
    performance_name = None # string name of the metrics report_stats/add_batch_sums calcs

    def build_head(self, spec, d_model, transform, stats):
        """The target's head, a fantom.model.heads type; stats = the target's reference_global_stats entry."""
        raise NotImplementedError(f"loss kind {type(self).__name__} has no build_head")

    def loss(self, model, name, spec, view, batch, details, latent_candidate_emb=None):
        raise NotImplementedError(f"loss kind {type(self).__name__} has no loss")

    def reference(self, stats, name, spec, batch):
        """The baseline's loss in nats on this batch, from reference_global's stats."""
        raise NotImplementedError(f"loss kind {type(self).__name__} has no reference")

    def reference_global(self, name, spec, context):
        """The baseline fit once on the train split (e.g. log pi and its entropy, or mean and std)."""
        raise NotImplementedError(f"loss kind {type(self).__name__} has no reference_global")

    def init_head(self, model, name, spec, stats, weight_scale):
        """Start the head at its reference stats, so the gain starts near 0. -> the fit's rms residual in nats, or None."""
        raise NotImplementedError(f"loss kind {type(self).__name__} has no init_head")

    def add_batch_sums(self, running_sums, loss, reference, details, batch, name, spec, stats):
        """Add one validation batch's sums to running_sums (missing keys read 0)."""
        add_rows(running_sums, loss, reference, details["n_rows"])

    def report_stats(self, running_sums, spec):
        """-> the target's report stats {loss, reference, gain, n, loss_ratio}."""
        weight = running_sums["weight"] if running_sums["weight"] else math.nan     # nothing scored
        loss, reference = running_sums["loss"] / weight, running_sums["reference"] / weight
        return {"loss": loss, "reference": reference, "gain": reference - loss, "n": running_sums["n"],
                "loss_ratio": self.loss_ratio(loss, reference)}

    def loss_ratio(self, loss, reference):
        """loss / reference: 1 = the reference, 0 = a perfect prediction."""
        return loss / reference if reference > 0 else math.nan                           # zero-reference guard


# ---- losses and reference stats
def row_mean(values):
    """Mean over the scored rows, 0 for an empty set (no host sync)."""
    return values.sum() / max(values.shape[0], 1)


def source_column(arrays, source):
    """A target's values out of {array name: array}. source = (array name, column); column None = the whole array."""
    array, column = source
    return arrays[array] if column is None else arrays[array][..., column]


def train_values(spec, context):
    """A target's column over the train split's scored rows, 1-D."""
    return source_column(context["train"], spec["source"])[context["train_rows"]]


# categorical, infonce and future_mix share these stats
def frequency_stats(name, spec, context, chunk=4_000_000):
    """{"log_pi", "reference": the entropy of pi}, pi = the add-half train frequencies (count + 1/2) / (N + V / 2)."""
    values = train_values(spec, context)
    vocab_size = context["vocab_size"][spec.get("table", name)]
    counts = np.zeros(vocab_size, dtype=np.float64)

    for start in range(0, len(values), chunk):
        counts += np.bincount(np.asarray(values[start:start + chunk]).astype(np.int64), minlength=vocab_size)

    pi = (counts + 0.5) / (counts.sum() + (0.5 * vocab_size))
    return {"log_pi": torch.tensor(np.log(pi), dtype=torch.float32, device=context["device"]),
            "reference": float(-(pi * np.log(pi)).sum())}


# infonce and latent_nce
def reference_over_train_batches(kind, stats, name, spec, context, rows_of):
    """kind.reference averaged over the train batches' scored rows; rows_of(batch) = a batch's scored row count."""
    total, n_rows = 0.0, 0
    for batch in context["train_batches"](name):
        n = rows_of(batch)
        total += kind.reference(stats, name, spec, batch).item() * n
        n_rows += n
    assert n_rows, f"{name}: the train batches hold no scored row"
    return total / n_rows


@torch.no_grad()
def fit_query_bias(head, table, log_pi, weight_scale):
    """solve for the bias that makes the head's logits match log_pi, and scale the weight; 
    return the rms residual in nats."""
    table = table.weight.float()                                                          # [V, d]
    design = torch.cat([table, torch.ones_like(table[:, :1])], dim=1)                     # free constant c
    log_pi = log_pi.to(table.device)[:, None]
    solution = torch.linalg.lstsq(design.cpu().double(), 
                                  log_pi.cpu().double(), 
                                  driver="gelsd").solution.float()
    
    head.linear.bias.copy_(solution[:-1, 0].to(head.linear.bias.device))
    head.linear.weight.mul_(weight_scale)
    fitted = design @ solution.to(table.device)
    return (fitted - log_pi).pow(2).mean().sqrt().item()


# loss, reference, gain, loss_ratio match the training log
def add_rows(running_sums, loss, reference, n, weight=None):
    """Add n scored rows; loss and reference are means over `weight` units (default n). The sums stay on the device
    in float64 (no host sync per batch); evaluation turns them into floats once, after the pass.""" 
    weight = n if weight is None else weight
    running_sums["n"] += n
    running_sums["weight"] += weight.double() if torch.is_tensor(weight) else weight
    running_sums["loss"] += loss.detach().double() * weight
    running_sums["reference"] += reference.detach().double() * weight
