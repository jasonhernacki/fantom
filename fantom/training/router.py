import math
import random

import torch
from torch import nn

from . import diagnostics
from ..model.layers import device_constant


def weights_from_shares(names, fixed_shares, aux_weights=None):
    """Per-loss weights, sum 1, from fixed shares of the trunk push (e.g. {primary: 0.5}); the other losses split
    the remainder in proportion to aux_weights (default 1 each). A weight of 0 drops the loss."""
    aux_weights = aux_weights or {}
    non_fixed = [name for name in names if name not in fixed_shares]
    remaining_total = sum(aux_weights.get(name, 1.0) for name in non_fixed)
    remaining = 1.0 - sum(fixed_shares.values())                 
    
    weights = {name: fixed_shares.get(name, remaining * aux_weights.get(name, 1.0) / remaining_total if remaining_total else 0.0)
              for name in names}
    return weights


def cap_to_primary(losses, primary):
    """Eq. 4: the primary loss plus the mean of the auxiliary losses, each capped at the primary's current value
    (an auxiliary above it has its gradient scaled by primary / aux)."""
    primary_loss = losses[primary]
    if len(losses) == 1:                                                                  # no auxiliary targets
        return primary_loss
    aux_losses = torch.stack([loss for key, loss in losses.items() if key != primary])
    aux_values = aux_losses.detach()
    aux_values = torch.where(aux_values.abs() < 1e-8, torch.full_like(aux_values, 1e-8), aux_values)
    scaled_aux_losses = torch.minimum(aux_losses, aux_losses * primary_loss.detach() / aux_values)
    return primary_loss + scaled_aux_losses.mean()


def monitor_views(states, rows, view_of):
    """{name: the states a monitored loss reads}, detached. A monitored loss is scored like any other, but it sends
    nothing into the trunk and is not one of the router's losses: no weight, balance, conflict rule or statistic
    sees it. view_of = {name: "current" | "next" | "grid"} (losses.kinds.loss_view)."""
    states = states.detach()
    flat = states.flatten(0, 1)                                                           # [B * L, d]
    sets = {view: states[:, :-1] if view == "grid" else flat.index_select(0, rows[view])
            for view in dict.fromkeys(view_of.values())}
    return {name: sets[view] for name, view in view_of.items()}


# ---- conflict coefficients: fn(products [K, K] of the scaled gradients u_k = w_k s_k g_k, primaries) -> beta [K]
def _no_conflict_handling(products, primaries):
    return torch.ones_like(products[0])


def _protect_primary(products, primaries):
    """Remove from the non-primary losses' push the part that opposes each primary f, so that at the states
    <push, u_f> >= |u_f|^2."""
    # masks come from cached device constants: an element write like x[p] = 0 copies a CPU scalar (a host sync)
    n_losses = products.shape[0]
    others = device_constant([0 if k in primaries else 1 for k in range(n_losses)], products.device).to(products.dtype)
    beta = torch.ones_like(products[0])
    for f in primaries:
        opposing = (products[:, f].clamp(max=0) * others).sum()                          # primaries are not projected
        is_f = device_constant([int(k == f) for k in range(n_losses)], products.device).to(products.dtype)
        beta = beta - is_f * (opposing / products[f, f].clamp_min(1e-30))
    return beta


def _pcgrad(products, primaries):
    """PCGrad (Yu et al. 2020) in coefficient space: for each k in random order and each j != k, drop the part of
    u_k' that opposes u_j. Returns beta_j = sum_k A_kj, where u_k' = sum_j A_kj u_j."""
    n = len(products)
    mixing = torch.eye(n, device=products.device, dtype=products.dtype)
    order = random.sample(range(n), n)
    for k in order:
        for j in order:
            if j != k:
                dot = mixing[k] @ products[:, j]
                mixing[k, j] = mixing[k, j] - dot.clamp(max=0) / products[j, j].clamp_min(1e-30)
    return mixing.sum(0)


CONFLICT = {"none": _no_conflict_handling, "protect_primary": _protect_primary, "pcgrad": _pcgrad}
BALANCE = ("grad_share", "reference", "weighted", "cap_to_primary")   # s = G / m, the reference scale, 1, 1 (+ TREASURE Eq. 4 total)


# ---- row-level conflict coefficients:
# fn(products [m, K, K] of the scaled gradients on m rows, primaries index [P], others mask [K]) -> beta [m, P] for
# the primaries on those rows. The other losses keep beta = 1: every removed part lies along the primary's own row
# gradient, so (as in _protect_primary) the rule only boosts the primary, here row by row
def _protect_primary_rows(products, primaries, others):
    """_protect_primary on every row by itself: on row i, the part of each non-primary push that opposes u_f,i is
    removed, so <push_i, u_f,i> >= |u_f,i|^2 on every row (summed over rows, the global guarantee follows). A row
    where loss k agrees with the primary is left alone; the removed part is bounded by |u_k,i| whatever |u_f,i| is,
    so the floor only guards 0 / 0 (rows the primary does not score, or masked rows)."""
    against = products.index_select(2, primaries)                                        # <u_k,i, u_f,i>, [m, K, P]
    opposing = (against.clamp(max=0) * others[None, :, None]).sum(1)                     # [m, P], primaries not projected
    own = against.index_select(1, primaries).diagonal(dim1=1, dim2=2)                    # |u_f,i|^2, [m, P]
    return 1 - opposing / own.clamp_min(1e-30)


ROW_CONFLICT = {"protect_primary_rows": _protect_primary_rows}


class _RowPass:
    """One joint backward under a row-level rule. gradient_products calls chunk() with
    each chunk's per-row products: the rule's beta for the primaries on those rows is gathered onto each primary's
    own row set (beta[j], [n_f]) and, on a stats step, the push terms are accumulated from the per-row products with
    the per-row coefficients c_k,i = w_k s_k beta_k,i (diagnostics.PushFromRows). factors() then gives each loss the
    per-row factor its gradient is multiplied by (None = 1).
    Costs per chunk: the per-row products in fp32 (gradient_products precise=True: 2x the chunk block's memory),
    the [m, K, K] scaling, one clamp / sum / divide and P gathers; no host sync (the index tensors are cached
    device constants, the slice bounds are Python ints)."""
    def __init__(self, router, coef, views, rows, lengths, with_push):
        n_losses, device = len(router.names), coef.device
        self.rule, self.coef, self.primaries, self.rows = ROW_CONFLICT[router.conflict], coef, router.primaries, rows
        self.is_current = [view == "current" for view in views]
        self.positions = [rows["current_in_union"] if current else rows["next_in_union"] for current in self.is_current]
        self.index = device_constant(self.primaries, device)
        self.others = device_constant([0 if k in self.primaries else 1 for k in range(n_losses)], device).to(coef.dtype)
        self.beta = [coef.new_ones(lengths[f]) for f in self.primaries]
        self.push = diagnostics.PushFromRows(n_losses, device) if with_push else None

    def chunk(self, per_row, bounds):
        union_lo, union_hi, current_lo, current_hi, next_lo, next_hi = bounds
        products = per_row * self.coef[:, None] * self.coef[None, :]                      # of u_k = w_k s_k g_k
        beta = self.rule(products, self.index, self.others)                               # [m, P]
        for j, f in enumerate(self.primaries):
            lo, hi = (current_lo, current_hi) if self.is_current[f] else (next_lo, next_hi)
            self.beta[j][lo:hi] = beta[:, j].index_select(0, self.positions[f][lo:hi] - union_lo)
        if self.push is not None:
            c = self.coef.expand(per_row.shape[0], -1).clone()                           # c_k,i, [m, K]
            c.index_copy_(1, self.index, c.index_select(1, self.index) * beta)
            self.push.add(per_row, c)

    def factors(self, grads, views):
        """Per loss: None, or the per-row factor broadcastable to its gradient (a grid gradient gets its rows'
        factors scattered onto the [B, L - 1] grid, 1 elsewhere)."""
        out = [None] * len(views)
        for j, f in enumerate(self.primaries):
            if views[f] == "grid":
                batch_size, steps = grads[f].shape[:2]
                full = self.coef.new_ones(batch_size * steps).index_copy_(0, self.rows["next_grid"], self.beta[j])
                out[f] = full.view(batch_size, steps, 1)
            else:
                out[f] = self.beta[j][:, None]
        return out


class _Scale(torch.autograd.Function):
    """Identity view of one loss's states; backward scales g by w_k s_k and adds |g| into the router's norm buffer."""
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, states, router, k):
        ctx.router, ctx.k = router, k
        return states.view_as(states)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        router, k = ctx.router, ctx.k
        router.norm_sum[k] += torch.linalg.vector_norm(grad, dtype=torch.float32)
        return grad * (router.weight[k] * router.scale[k]).to(grad.dtype), None, None


class _ScaleTable(torch.autograd.Function):
    """Identity view of the table rows one loss scores against; backward scales the gradient by w_k s_k."""
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, table, router, k):
        ctx.router, ctx.k = router, k
        return table.view_as(table)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad):
        router, k = ctx.router, ctx.k
        return grad * (router.weight[k] * router.scale[k]).to(grad.dtype), None, None


class _Route(torch.autograd.Function):
    """One identity view per loss over the shared row sets; backward gets all K gradients at once."""
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, router, rows, set_names, *set_states):
        ctx.router, ctx.rows, ctx.set_names = router, rows, set_names
        ctx.save_for_backward(*set_states)
        own = [set_states[set_names.index(router.view_of[name])] for name in router.names]
        return tuple(states.view_as(states) for states in own)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, *grads):
        router, set_names = ctx.router, ctx.set_names
        coef = router.weight * router.scale                                               # [K]
        router.norm_sum += torch.stack([torch.linalg.vector_norm(g, dtype=torch.float32) for g in grads])
        views = [router.view_of[name] for name in router.names]
        row_pass = None
        if router.conflict in ROW_CONFLICT:
            lengths = [ctx.rows["next"].shape[0] if view == "grid" else grad.shape[0] for grad, view in zip(grads, views)]
            row_pass = _RowPass(router, coef, views, ctx.rows, lengths, router.stats_now)
        gram, probe_gradient = diagnostics.gradient_products(
            grads, views, dict(zip(set_names, ctx.saved_tensors)), ctx.rows, router.probe_projection, router.stats_now,
            on_chunk=None if row_pass is None else row_pass.chunk, precise=row_pass is not None)
        if row_pass is None:
            beta = CONFLICT[router.conflict](gram * coef[:, None] * coef[None, :], router.primaries)
            factors = [beta[k] for k in range(len(views))]
            push = diagnostics.push_from_gram(gram, coef, beta) if router.stats_now else None
        else:
            factors = row_pass.factors(grads, views)
            push = row_pass.push.terms() if router.stats_now else None
        if router.stats_now:
            diagnostics.update_running_stats(router.stats(), gram, push, probe_gradient, 
                                             router.stats_decay, router.probe_gradient_decay, coef)
        set_grads = [None] * len(set_names)
        for k, (grad, view, factor) in enumerate(zip(grads, views, factors)):
            term = grad * (coef[k] if factor is None else coef[k] * factor).to(grad.dtype)
            i = set_names.index(view)
            set_grads[i] = term if set_grads[i] is None else set_grads[i] + term
        return (None, None, None, *set_grads)


class LossRouter(nn.Module):
    """Routes the backbone states to each loss and their gradients back into the trunk (module docstring).
    views       {name: "current" | "next" | "grid"}, every target with a non-zero weight, in loss order
    weights     {name: w}, e.g. from weights_from_shares
    references  {name: R_k}, each loss's fixed global reference, all > 0
    primaries   the losses protect_primary / protect_primary_rows protect; the first is the primary of
                balance="cap_to_primary"
    conflict    a global rule (CONFLICT: one beta per loss from the products over all rows) or a row-level rule
                (ROW_CONFLICT: the primaries get one beta per scored row). Both force the joint backward every step
    cap         grad_share: the scale stays within this factor of the reference scale; None = no cap (the default)
    anomaly_cap grad_share: a loss's measured size counts in G only within this factor of the median size; None =
                no clip (the default). Both are logged whether on or off (scale, g_clip)
    enabled     False = the router is off: every loss reads the plain states and the
                training loss is the weighted sum of the losses, sum_k w_k L_k (total). Nothing else runs: no
                balance, conflict rule or statistics, no extra work in the backward pass and none of their buffers.
                balance, conflict and the settings after them are then not used
    Checkpointed buffers: scale, running_norm, norm_sum, noise, the running statistics and probe_projection
    (fixed random numbers, never trained).
    The weights are rebuilt from the settings on every run, and the target names are checked on load."""
    def __init__(self, views, weights, references, primaries=(), balance="grad_share", conflict="none",
                 balance_every=10, window=50, cap=None, anomaly_cap=None,
                 grad_sample_every=5, grad_sample_dense_until=100, noise_window=500,   
                 d_model=256, probe_projection_rank=16, seed=0, enabled=True):   
        super().__init__()
        assert balance in BALANCE and (conflict in CONFLICT or conflict in ROW_CONFLICT), (balance, conflict)
        self.names, self.view_of = list(views), dict(views)
        self.enabled = enabled
        self.primaries = [self.names.index(name) for name in primaries if name in self.names]
        assert balance != "cap_to_primary" or self.primaries, \
            f"balance=\"cap_to_primary\" needs a primary among the trained losses {self.names}, got primaries={list(primaries)}"
        self.balance, self.conflict, self.balance_every, self.window, self.cap = balance, conflict, balance_every, window, cap
        self.anomaly_cap = anomaly_cap       
        self.grad_sample_every, self.grad_sample_dense_until = grad_sample_every, grad_sample_dense_until
        self.noise_window = noise_window
        n_losses = len(self.names)
        weight = [1.0] * n_losses if balance == "cap_to_primary" and enabled else [weights[name] for name in self.names]
        self.register_buffer("weight", torch.tensor(weight), persistent=False)
        # the reference must be positive and unit-free: the log below and the NOISE stall threshold use it
        assert all(references[name] > 0 for name in self.names), {name: references[name] for name in self.names}
        self.references = {name: float(references[name]) for name in self.names}
        self.step, self.norm_steps, self.last_stats_step = 0, 0, None                      # Python ints: no syncs
        if not enabled:
            self.loss_weights = [float(value) for value in weight]
            self.register_buffer("scale", torch.ones(n_losses), persistent=False)
            self.conflict, self.grad_sample_every = "none", 0
            self._set_flags()
            return
        ref_scale = torch.tensor([1.0 / references[name] for name in self.names])
        self.register_buffer("ref_scale", ref_scale / ref_scale.log().mean().exp(), persistent=False)   # geometric mean 1
        self.register_buffer("scale", self.ref_scale.clone() if balance == "reference" else torch.ones(n_losses))
        self.register_buffer("running_norm", torch.zeros(n_losses))                          # m_k
        self.register_buffer("norm_sum", torch.zeros(n_losses))                              # sum of |g_k| since the last refresh
        self.register_buffer("noise", torch.zeros(n_losses, dtype=torch.bool))               # NOISE alarm per loss (set by tracking)
        self.register_buffer("g_clip", torch.ones(n_losses), persistent=False)              # size clipped for G / real size, last refresh
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("probe_projection",
                             torch.randn(d_model, probe_projection_rank, generator=generator) / probe_projection_rank ** 0.5)
        for key, value in diagnostics.new_stats(n_losses, d_model, probe_projection_rank).items():
            self.register_buffer(f"stats_{key}", value)
        self._set_flags()

    def stats(self):
        """The running statistics, {name: buffer} (diagnostics.new_stats)."""
        return {key[len("stats_"):]: buffer for key, buffer in self.named_buffers() if key.startswith("stats_")}

    def _set_flags(self):
        """Python-int schedule for the coming step: stats now? which EMA decay? joint backward?"""
        self.stats_now = self.grad_sample_every > 0 and (self.step < self.grad_sample_dense_until    
                                                         or self.step % self.grad_sample_every == 0)
        self.joint_now = self.stats_now or self.conflict != "none"
        stride = 1 if self.last_stats_step is None else self.step - self.last_stats_step
        self.stats_decay, self.probe_gradient_decay = math.exp(-stride / self.window), math.exp(-stride / self.noise_window) 

    def forward(self, states, rows):
        """{name: the states this loss reads}; gathered once per row set, identity in value."""
        flat = states.flatten(0, 1)                                                       # [B * L, d]
        sets = {}
        for view in dict.fromkeys(self.view_of[name] for name in self.names):
            sets[view] = states[:, :-1] if view == "grid" else flat.index_select(0, rows[view])
        if not (self.enabled and self.training and torch.is_grad_enabled()):
            return {name: sets[self.view_of[name]] for name in self.names}
        if self.joint_now:
            set_names = list(sets)
            return dict(zip(self.names, _Route.apply(self, rows, set_names, *sets.values())))
        return {name: _Scale.apply(sets[self.view_of[name]], self, k) for k, name in enumerate(self.names)}

    def table_view(self, name, table):
        """The table rows loss `name` scores against (a table's weight, or rows looked up from it), identity in
        value. In training their gradient is scaled by w_k s_k, the number the trunk gets for this loss. A loss the
        router does not route (a monitored loss) reads them as they are, and so does every loss when the router is
        off (the weights are then in the training loss itself)."""
        if name not in self.names or not (self.enabled and self.training and torch.is_grad_enabled()):
            return table
        return _ScaleTable.apply(table, self, self.names.index(name))

    def total(self, losses):
        if not self.enabled:
            return sum(weight * losses[name] for name, weight in zip(self.names, self.loss_weights))
        if self.balance == "cap_to_primary":                             
            return cap_to_primary(losses, self.names[self.primaries[0]])
        return sum(losses.values())

    @torch.no_grad()
    def after_step(self):
        """After an optimizer step: refresh s on its schedule and set the next step's flags."""
        if not self.enabled:
            self.step += 1
            return
        if self.stats_now:
            self.last_stats_step = self.step
        self.step, self.norm_steps = self.step + 1, self.norm_steps + 1

        if self.step == 1 or self.step % self.balance_every == 0:
            had_size = self.running_norm > 0
            mean_norm = self.norm_sum / self.norm_steps
            decay = math.exp(-self.balance_every / self.window)
            self.running_norm.mul_(decay).add_(mean_norm, alpha=1 - decay)
            self.running_norm.copy_(torch.where(had_size, self.running_norm, mean_norm))
            self.norm_sum.zero_()
            self.norm_steps = 0
            if self.balance == "grad_share":             # the other balances keep their fixed scale: m_k is only logged
                # each loss's scale s_k
                has_size = self.running_norm > 0
                norm = self.running_norm.clamp_min(1e-30)
                # the anomaly clip. G is taken over the sizes clipped to within anomaly_cap of their median, so one
                # anomalous loss cannot drag every other scale with it. Its own scale still uses its real size.
                # g_clip records the clip per loss (1 = untouched), tracking logs it next to the scale
                for_g = norm
                if self.anomaly_cap:
                    median = norm.masked_fill(~has_size, torch.nan).nanmedian()           # over the sizes that exist
                    for_g = norm.clamp(median / self.anomaly_cap, median * self.anomaly_cap)
                self.g_clip.copy_((for_g / norm).masked_fill(~has_size, 1.0))
                log_g = (for_g.log() * has_size).sum() / has_size.sum().clamp_min(1)      # G over the sizes that exist
                target = log_g.exp() / norm                                               # G / m_k
                limited = torch.minimum(torch.maximum(target, self.scale / 3), self.scale * 3)
                target = torch.where(had_size, limited, target)       # at most x3 per refresh, after the first size
                if self.cap:                                                              # the cap
                    target = torch.minimum(torch.maximum(target, self.ref_scale / self.cap), self.ref_scale * self.cap)
                target = torch.where(self.noise, torch.minimum(target, self.ref_scale), target)   # noise: never up
                self.scale.copy_(torch.where(has_size, target, self.scale))
        self._set_flags()

    def get_extra_state(self):
        return {"names": self.names, "step": self.step, "last_stats_step": self.last_stats_step}

    def set_extra_state(self, state):
        assert state["names"] == self.names, f"checkpoint targets {state['names']} != {self.names}"
        self.step, self.last_stats_step = state["step"], state["last_stats_step"]
        self._set_flags()
