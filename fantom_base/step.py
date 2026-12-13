import torch
from fantom.losses.kinds import batch_references, build_latent_candidate_emb, loss_view, target_losses
from fantom.training.router import monitor_views


def encode(model, batch):
    """One state per transaction, [batch_size, seq_len, d_model]; state t has seen the static vector and transactions 0..t."""

    if "static_input" not in model:
        seq_len = batch["dyn_cat_in"].shape[1]
        cat_codes = torch.cat([batch["static_cat"][:, None].expand(-1, seq_len, -1), batch["dyn_cat_in"]], dim=-1)
        num_values = torch.cat([batch["static_num"][:, None].expand(-1, seq_len, -1), batch["dyn_num"]], dim=-1)
        rows = model["dynamic_input"](cat_codes, num_values, model["tables"])
        return model["backbone"](rows, batch["valid_mask"])
    static = model["static_input"](batch["static_cat"], batch["static_num"], model["tables"])        # [batch_size, d_model]
    rows = model["dynamic_input"](batch["dyn_cat_in"], batch["dyn_num"], model["tables"],
                                  context=static[:, None])                               # [batch_size, seq_len, d_model]
    return model["backbone"](rows, batch["valid_mask"], context=static)


def compute_loss(model, batch, loss_inputs, details=None):
    router, targets = model["router"], loss_inputs["targets"]
    monitors = loss_inputs.get("monitors", ())
    names = [*router.names, *monitors]
    with torch.autocast(device_type=batch["valid_mask"].device.type, dtype=torch.bfloat16, enabled=loss_inputs["amp"]):
        states = encode(model, batch)
        if details is not None:
            details["states"] = states
        latent_candidate_emb = build_latent_candidate_emb(model, batch, names, targets)
        views = router(states, batch["rows"])
        if monitors:
            views |= monitor_views(states, batch["rows"], {name: loss_view(targets[name]) for name in monitors})
        losses = target_losses(model, views, batch, targets, details, latent_candidate_emb)
    return router.total({name: losses[name] for name in router.names}), losses

def train_step(model, batch, optimizer, loss_inputs, with_references=True):
    """forward, backward (through the router), AdamW step, router schedule.
    loss_inputs: targets, reference_global_stats, amp, monitors. Returns (losses, references) as device tensors, for the log.
    with_references=False skips the batch references (references is None): they are only read by the log, so a step
    that is not logged does not need them."""
    monitors = loss_inputs.get("monitors", ())
    names = [*model["router"].names, *monitors]
    total, losses = compute_loss(model, batch, loss_inputs)
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    if monitors:
        own = [param for param in model.parameters() if param.grad is None]
        grads = torch.autograd.grad(sum(losses[name] for name in monitors), own, allow_unused=True)
        for param, grad in zip(own, grads):
            param.grad = grad
    optimizer.step()
    model["router"].after_step()
    references = None
    if with_references:
        references = batch_references(batch, names, loss_inputs["targets"], loss_inputs["reference_global_stats"])
    return losses, references