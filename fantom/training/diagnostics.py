"""
Unvalidated Claude code
Running gradient statistics for the router: how the K per-loss gradients at the states relate to each other and
to the combined trunk push u = sum_k c_k g_k (g_k = loss k's raw gradient, c_k = beta_k w_k s_k, see router.py).
Computed in the router's backward on stats steps, over every scored row, and kept as running averages
x <- a x + (1 - a) x_new with a = exp(-stride / window). The probe gradient uses a longer window and keeps its weight sums
w1, w2, so pure noise has an expected SNR of w2 / w1^2 under any schedule.

Per step   gram [K, K] = <g_j, g_k> over the rows both score
           probe_gradient [K, d, r] = sum over rows of g_k (Z probe_projection)^T: the gradient a linear probe on the
           states would get, read through probe_projection [d, r], fixed random numbers drawn once and never trained, so
           backbones compare
           Everything about u comes from gram: no K x rows x d buffer. A row-level conflict rule (router.ROW_CONFLICT)
           needs the per-row products before they are summed: gradient_products hands each chunk's [m, K, K] to an
           optional on_chunk callback, and the push terms below then come from that loop (PushFromRows) instead of
           from gram (push_from_gram).
Derived    
           cos = gram_jk / sqrt(gram_jj gram_kk)
           delta_k = cos(g_k, u): < 0 means the combined push moves loss k backwards
           push_kept = |u|^2 / sum_k |c_k g_k|^2: 1 for unrelated losses, < 1 when pushes cancel, > 1 reinforce
           snr_k = |mean probe_gradient_k|^2 / mean |probe_gradient_k|^2, against snr_floor = w2 / w1^2
A "grid" view's gradient (infonce) is gathered at the scored next rows first, so it lines up with the "next" set.
"""
import torch


def new_stats(n_losses, d_model, probe_projection_rank):
    """Zeroed running-statistic buffers (registered on the router as stats_<name>)."""
    zeros = torch.zeros
    return {"gram": zeros(n_losses, n_losses), "grad_dot_push": zeros(n_losses), "own_push_sq": zeros(n_losses),
            "push_sq": zeros(()),
            "grad_dot_push_per_coef": zeros(n_losses), 
            "probe_gradient_mean": zeros(n_losses, d_model, probe_projection_rank), "probe_gradient_sq": zeros(n_losses),
            "w1": zeros(()), "w2": zeros(())}


def gradient_products(grads, views, set_states, rows, probe_projection, with_stats, on_chunk=None, precise=False):
    # each loss's gradient on its row set: a grid gradient is gathered at the next rows
    grads = [grad.flatten(0, 1).index_select(0, rows["next_grid"]) if view == "grid" else grad
             for grad, view in zip(grads, views)]
    is_current = [view == "current" for view in views]
    positions = [rows["current_in_union"] if current else rows["next_in_union"] for current in is_current]
    n_losses, d_model = len(grads), grads[0].shape[-1]
    gram = grads[0].new_zeros(n_losses, n_losses, dtype=torch.float32)
    probe_gradient = gram.new_zeros(n_losses, d_model, probe_projection.shape[1]) if with_stats else None
    if with_stats:                                                                       # Z probe_projection per row set, [n, r]
        next_states = set_states.get("next")
        if next_states is None and "grid" in set_states:
            next_states = set_states["grid"].flatten(0, 1).index_select(0, rows["next_grid"])
        projected = {"current": set_states["current"] @ probe_projection.to(set_states["current"].dtype) if "current" in set_states else None,
                     "next": next_states @ probe_projection.to(next_states.dtype) if next_states is not None else None}
    for union_lo, union_hi, current_lo, current_hi, next_lo, next_hi in rows["chunks"]:
        block = grads[0].new_zeros(union_hi - union_lo, n_losses, d_model)               # [m, K, d]
        for k, (grad, position, current) in enumerate(zip(grads, positions, is_current)):
            lo, hi = (current_lo, current_hi) if current else (next_lo, next_hi)
            block[:, k].index_copy_(0, position[lo:hi] - union_lo, grad[lo:hi])
        if precise:
            with torch.autocast(block.device.type, enabled=False):
                exact = block.float()
                per_row = torch.bmm(exact, exact.transpose(1, 2))                         # [m, K, K], fp32
        else:
            per_row = torch.bmm(block, block.transpose(1, 2)).float()                     # [m, K, K]
        gram += per_row.sum(0)
        if on_chunk is not None:
            on_chunk(per_row, (union_lo, union_hi, current_lo, current_hi, next_lo, next_hi))
        if with_stats:
            projected_block = block.new_zeros(union_hi - union_lo, probe_projection.shape[1])   # Z probe_projection, union rows
            for name, (lo, hi) in (("current", (current_lo, current_hi)), ("next", (next_lo, next_hi))):
                if projected[name] is not None:
                    key = "current_in_union" if name == "current" else "next_in_union"
                    projected_block.index_copy_(0, rows[key][lo:hi] - union_lo, projected[name][lo:hi].to(block.dtype))
            probe_gradient += (block.flatten(1).T @ projected_block).float().view(n_losses, d_model, -1)
    return gram, probe_gradient


PUSH_KEYS = ("grad_dot_push", "own_push_sq", "push_sq")


@torch.no_grad()
def push_from_gram(gram, coef, beta):

    c = coef * beta
    grad_dot_push = gram @ c                                                              # <g_k, u>, [K]
    return {"grad_dot_push": grad_dot_push, "own_push_sq": c ** 2 * gram.diagonal(), "push_sq": c @ grad_dot_push}


class PushFromRows:
    def __init__(self, n_losses, device):          
        self.grad_dot_push = torch.zeros(n_losses, device=device)
        self.own_push_sq = torch.zeros(n_losses, device=device)
        self.push_sq = torch.zeros((), device=device)

    def add(self, per_row, c):                    
        with torch.autocast(per_row.device.type, enabled=False):                         # fp32 like the products
            gp = torch.bmm(per_row, c[:, :, None])[:, :, 0]                              # <g_k,i, u_i>, [m, K]
        self.grad_dot_push += gp.sum(0)
        self.own_push_sq += (c ** 2 * per_row.diagonal(dim1=1, dim2=2)).sum(0)
        self.push_sq += (c * gp).sum()

    def terms(self):
        return {"grad_dot_push": self.grad_dot_push, "own_push_sq": self.own_push_sq, "push_sq": self.push_sq}


@torch.no_grad()
def update_running_stats(stats, gram, push, probe_gradient, decay, probe_gradient_decay, coef):
    """One stats step into the running averages (module docstring). push = the push terms (PUSH_KEYS) from
    push_from_gram or PushFromRows.terms(); the probe gradient uses probe_gradient_decay, its longer memory, since one
    batch's probe gradient is mostly noise. coef = this step's w_k s_k."""
    fresh = {"gram": gram, **{key: push[key] for key in PUSH_KEYS},
             "grad_dot_push_per_coef": push["grad_dot_push"] / coef,
             "probe_gradient_mean": probe_gradient, "probe_gradient_sq": probe_gradient.pow(2).sum((1, 2))}
    for key, value in fresh.items():
        a = probe_gradient_decay if key.startswith("probe_gradient") else decay
        stats[key].mul_(a).add_(value, alpha=1 - a)
    stats["w1"].mul_(probe_gradient_decay).add_(1 - probe_gradient_decay)                 # the probe gradient's weight sums
    stats["w2"].mul_(probe_gradient_decay ** 2).add_((1 - probe_gradient_decay) ** 2)


@torch.no_grad()
def derived_stats(stats):
    """The readable statistics from the running averages, on the GPU (definitions: module docstring)."""
    gram = stats["gram"]
    norm = gram.diagonal().clamp_min(1e-30).sqrt()                                        # [K]
    push_sq = stats["push_sq"].clamp_min(1e-30)
    return {"cos": gram / (norm[:, None] * norm[None, :]),
            "delta": stats["grad_dot_push"] / (norm * push_sq.sqrt()),
            "push_kept": push_sq / stats["own_push_sq"].sum().clamp_min(1e-30),
            "snr": stats["probe_gradient_mean"].pow(2).sum((1, 2)) / (stats["w1"] * stats["probe_gradient_sq"]).clamp_min(1e-30),
            "snr_floor": stats["w2"] / (stats["w1"] ** 2).clamp_min(1e-30)}
