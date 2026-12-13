import torch
from torch import nn

from ..layers import GRN
from .common import concat_linear, per_field_sum


class TFTInput(nn.Module):
    """row = sum_j v_j * GRN_j(xi_j), with v = Softmax(GRN_v(flatten(xi), c_s))     (TFT Eq. 6-8)
        xi_j    categorical: its table row; numerical j: x_j * w_j + b_j
        v       one weight per variable
        GRN_j   each variable its own GRN
        c_s     GRN_cs(context), the static covariate encoder; the static TFT module gets no context, as in the paper
    Fast paths: GRN_v's first layer and skip run through concat_linear (folded
    per table); the categorical GRN_j run on table rows and are summed by one weighted embedding_bag.
    With dropout > 0 the per-variable GRNs are not folded during training (each occurrence keeps its own mask).
    Latency: per row ~ n_vars x 4 x d_hidden x d_model for the variable GRNs (less once categoricals fold) plus the
    selection GRN. d_hidden = d_model is the paper; a smaller d_hidden is the main latency knob."""
    def __init__(self, cat_names, num_names, d_model, d_hidden=None, use_context=True, dropout=0.0):
        super().__init__()
        self.cat_names, self.num_names = list(cat_names), list(num_names)
        n_cat, n_num = len(self.cat_names), len(self.num_names)
        self.n_vars, d_hidden = n_cat + n_num, d_hidden or d_model
        self.num_weight = nn.Parameter(torch.randn(n_num, d_model) * d_model ** -0.5)   # xi_j = x_j * w_j + b_j
        self.num_bias = nn.Parameter(torch.zeros(n_num, d_model))
        self.context_grn = GRN(d_model, d_hidden, d_model) if use_context else None
        self.selection_grn = GRN(self.n_vars * d_model, d_hidden, self.n_vars, d_context=d_model if use_context else None,
                                 dropout=dropout)
        self.variable_grns = GRN(d_model, d_hidden, d_model, dropout=dropout, n_vars=self.n_vars)

    def forward(self, cat_codes, num_values, tables, context=None):
        cat_tables, n_cat = [tables[name] for name in self.cat_names], len(self.cat_names)
        num_xi = num_values[..., None] * self.num_weight + self.num_bias  # [..., n_num, d]

        # Eq. 6: W2 and the skip projection of GRN_v share one folded pass over the flattened variables
        grn_v = self.selection_grn
        hidden_width = grn_v.w2.out_features
        both = concat_linear(cat_tables, cat_codes, num_xi.flatten(-2), torch.cat([grn_v.w2.weight, grn_v.skip.weight]),
                             torch.cat([grn_v.w2.bias, grn_v.skip.bias]))
        c_s = self.context_grn(context) if self.context_grn is not None and context is not None else None
        weights = torch.softmax(grn_v.finish(both[..., :hidden_width], both[..., hidden_width:], c_s), dim=-1)

        # Eq. 7 + 8: each variable through its own GRN, weighted and summed; the [..., n_vars, d] stack is never built
        fold = False if self.training and self.variable_grns.dropout.p > 0 else None
        num_out = self.variable_grns(num_xi, fields=list(range(n_cat, self.n_vars)))          # [..., n_num, d]
        out = (weights[..., n_cat:, None] * num_out).sum(dim=-2)
        if cat_tables:
            out = out + per_field_sum(cat_tables, cat_codes, lambda x, fields: self.variable_grns(x, fields=fields),
                                      weights[..., :n_cat], fold)
        return out
