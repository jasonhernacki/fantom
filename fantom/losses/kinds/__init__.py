"""The loss kinds: one file per kind, each a class that fills in the LossKind template (base.py).

    categorical           the target's value out of its whole vocab
    infonce               the same for a high-cardinality target, out of the batch's candidates
    gaussian              a number, as N(mean, sigma^2)
    velocity_projection   the card's transaction count or spend over the next T seconds, binned per horizon
    future_mix            one field's distribution over the row's future rows
    latent_nce            the card's future rows picked out of its own later rows and other cards' rows

To add a kind: write its file and list it in LOSS_KINDS. To remove one: delete both. The functions below run one
piece of the template over every target; fantom.training.batching gathers the batch values on the CPU, so nothing
here syncs with the host."""
import torch
from torch import nn

from ...model.heads import TRANSFORMS
from .base import LossKind
from .categorical import Categorical
from .future_mix import FutureMix
from .gaussian import Gaussian
from .infonce import InfoNCE
from .latent_nce import LatentNCE, build_latent_candidate_emb
from .velocity_projection import VelocityProjection

LOSS_KINDS = {
    "categorical": Categorical(),
    "infonce": InfoNCE(),
    "gaussian": Gaussian(),
    "velocity_projection": VelocityProjection(),
    "future_mix": FutureMix(),
    "latent_nce": LatentNCE(),
}

REQUIRED_PIECES = ("build_head", "loss", "reference", "reference_global", "init_head")


def check_loss_kinds():
    """Stop with every piece every kind is missing, so an unfinished kind is found here and not in the middle of
    a run."""
    missing = []
    for name, kind in LOSS_KINDS.items():
        missing += [f"{name!r}: no {piece!r} in its class" for piece in REQUIRED_PIECES
                    if getattr(type(kind), piece) is getattr(LossKind, piece)]
        if (kind.value_dtype is None) == (kind.batch_builder is None):
            missing.append(f"{name!r}: its batch values need one of value_dtype (a column kind) and batch_builder")
    if missing:
        raise NotImplementedError("loss kinds with missing pieces:\n  " + "\n  ".join(missing))


check_loss_kinds()


def kind_of(spec):
    """The LossKind of a target spec."""
    if spec["kind"] not in LOSS_KINDS:
        raise NotImplementedError(f"loss kind {spec['kind']!r} is not built. The built kinds: {sorted(LOSS_KINDS)}")
    return LOSS_KINDS[spec["kind"]]


def loss_view(spec):
    """The states the router hands a target's loss: "current" | "next" | "grid" (the [B, L - 1] next-step grid)."""
    return kind_of(spec).view or spec["rows"]


def reference_global(targets, context):
    """{name: the target's reference stats}, each from its kind (LossKind.reference_global gives context's keys)."""
    return {name: kind_of(spec).reference_global(name, spec, context) for name, spec in targets.items()}


def build_heads(targets, slot, d_model, reference_global_stats, output_module="linear", output_settings=None):
    """One head slot of the model: nn.ModuleDict {name: head} over the targets whose spec names the slot, in the
    targets' order. reference_global_stats = reference_global(targets, context); output_module = a heads.TRANSFORMS key,
    output_settings = that transform's settings."""
    make = TRANSFORMS[output_module]
    transform = None if make is None else (lambda d: make(d, **(output_settings or {})))
    return nn.ModuleDict({name: kind_of(spec).build_head(spec, d_model, transform, reference_global_stats[name])
                          for name, spec in targets.items() if spec["head"] == slot})


@torch.no_grad()
def init_heads_to_reference(model, targets, reference_global_stats, weight_scale=0.1):
    """Start every head at its reference stats, so each target's gain starts near 0 (head_init = "reference"); each
    kind's init_head says how. Returns {name: rms residual in nats} for the heads fitted by least squares."""
    residuals = {}
    for name, spec in targets.items():
        residual = kind_of(spec).init_head(model, name, spec, reference_global_stats[name], weight_scale)
        if residual is not None:
            residuals[name] = residual
    return residuals


def target_losses(model, views, batch, targets, details=None, latent_candidate_emb=None):
    """Every target's loss for one batch, {name: scalar}. views = the router's {name: states} (targets with non-zero
    weight); details = {} collects per-target tensors; latent_candidate_emb from build_latent_candidate_emb."""
    losses = {}
    for name, view in views.items():
        spec = targets[name]
        part = details.setdefault(name, {}) if details is not None else None
        losses[name] = kind_of(spec).loss(model, name, spec, view, batch, part, latent_candidate_emb)
    return losses


@torch.no_grad()
def batch_references(batch, names, targets, reference_global_stats):
    """Every target's reference on the same rows (and candidates) as its loss: {name: scalar}."""
    return {name: kind_of(targets[name]).reference(reference_global_stats[name], name, targets[name], batch)
            for name in names}