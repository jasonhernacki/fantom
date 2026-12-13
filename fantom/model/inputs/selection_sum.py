import torch
import torch.nn.functional as F
from torch import nn

from ..layers import StackedLinear
from .common import concat_linear, per_field, per_field_sum


class FieldMLP(nn.Module):
    """phi_f(x) = x + W2_f GELU(W1_f x + b1_f) + b2_f: one residual MLP per field, stacked into one einsum.
    Depends only on (field, value), so it folds onto the tables."""
    def __init__(self, n_fields, d_model, d_hidden):
        super().__init__()
        self.up = StackedLinear(n_fields, d_model, d_hidden)
        self.down = StackedLinear(n_fields, d_hidden, d_model)

    def forward(self, x, fields=None):
        return x + self.down(F.gelu(self.up(x, fields)), fields)


class SelectionSumInput(nn.Module):
    """row = Dropout(LayerNorm(sum_j v_j * phi_j(xi_j))), v = Softmax(scores), then an optional Linear -> GELU -> Dropout
    (out_layer)
        xi_j     categorical: its table row; numerical j: x_j * w_j + b_j
        c        the context (static row vector); only the scores see it, so phi stays foldable
        scores   "linear":  W_s concat(xi) + b_s (+ U c)                       one Linear, folds per table
                 "mlp":     W_2 GELU(W_1 concat(xi) + b_1 + U c) + b_2         W_1 folds; scores nonlinear in the fields
                 "query":   q . K_f xi_f / sqrt(d_score), q = Q c + b_q         one query per context attending over the
                                                                                fields; needs the context, raises without
        phi_j    transform="mlp": FieldMLP; None: identity
    transform=None, use_context=False, scorer="linear" is a learned weighted sum of the feature vectors.
    "query" materialises [rows, fields, d_score] keys, so it is the dearest scorer."""
    def __init__(self, cat_names, num_names, d_model, scorer="mlp", d_score=64, transform="mlp", d_hidden=64,
                 use_context=True, out_layer=False, dropout=0.0):
        super().__init__()
        self.cat_names, self.num_names = list(cat_names), list(num_names)
        self.scorer, n_vars = scorer, len(self.cat_names) + len(self.num_names)
        self.n_vars, self.d_score = n_vars, d_score
        self.num_weight = nn.Parameter(torch.randn(len(self.num_names), d_model) * d_model ** -0.5)
        self.num_bias = nn.Parameter(torch.zeros(len(self.num_names), d_model))
        if scorer == "linear":
            self.score = nn.Linear(n_vars * d_model, n_vars)              # applied through concat_linear (folded)
            self.context_score = nn.Linear(d_model, n_vars, bias=False) if use_context else None
        elif scorer == "mlp":
            self.score_hidden = nn.Linear(n_vars * d_model, d_score)      # applied through concat_linear (folded)
            self.context_score = nn.Linear(d_model, d_score, bias=False) if use_context else None
            self.score = nn.Linear(d_score, n_vars)
        elif scorer == "query":
            if not use_context:
                raise ValueError('scorer "query" needs use_context=True: its query is made from the context')
            self.keys = StackedLinear(n_vars, d_model, d_score, bias=False)   # K_f, folded per table via per_field
            self.query = nn.Linear(d_model, d_score)                          # q = Q c + b_q
        else:
            raise ValueError(f"scorer must be 'linear', 'mlp' or 'query', got {scorer!r}")
        self.transform = FieldMLP(n_vars, d_model, d_hidden) if transform == "mlp" else None
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = (nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout)) if out_layer
                    else nn.Identity())

    def scores(self, cat_tables, cat_codes, num_values, context):
        # xi_j is linear in x_j, so each scorer's numerical block becomes effective weights on the raw values:
        # no [rows, n_num, d] tensor is built
        n_cat = len(self.cat_names)
        if self.scorer == "query":
            if context is None:
                raise ValueError('scorer "query" got no context: it can only be the dynamic input of a model that '
                                 'has a static input')
            num_k = self.keys.weight[n_cat:]                              # K_j [n_num, d, d_score]
            num_keys = (num_values[..., None] * torch.einsum("jd,jds->js", self.num_weight, num_k)
                        + torch.einsum("jd,jds->js", self.num_bias, num_k))   # K_j xi_j = x_j (w_j K_j) + b_j K_j
            keys = num_keys                                               # [..., n_vars, d_score]
            if cat_tables:
                keys = torch.cat([per_field(cat_tables, cat_codes, self.keys), num_keys], dim=-2)
            return (keys @ self.query(context)[..., None])[..., 0] / self.d_score ** 0.5
        first = self.score if self.scorer == "linear" else self.score_hidden
        d_model = self.num_weight.shape[1]
        w_cat, w_num = first.weight[:, :n_cat * d_model], first.weight[:, n_cat * d_model:].unflatten(1, (-1, d_model))
        w_eff = torch.einsum("ojd,jd->oj", w_num, self.num_weight)        # W_j w_j: [d_out, n_num]
        b_eff = first.bias + torch.einsum("ojd,jd->o", w_num, self.num_bias)   # + sum_j W_j b_j
        hidden = concat_linear(cat_tables, cat_codes, num_values, torch.cat([w_cat, w_eff], dim=1), b_eff)
        if context is not None and self.context_score is not None:
            hidden = hidden + self.context_score(context)
        return hidden if self.scorer == "linear" else self.score(F.gelu(hidden))

    def forward(self, cat_codes, num_values, tables, context=None):
        cat_tables = [tables[name] for name in self.cat_names]
        n_cat = len(self.cat_names)
        weights = torch.softmax(self.scores(cat_tables, cat_codes, num_values, context), dim=-1)    # [..., n_vars]

        num_weights = weights[..., n_cat:]
        if self.transform is None:                                        # sum_j v_j (x_j w_j + b_j), in closed form
            out = (num_weights * num_values) @ self.num_weight + num_weights @ self.num_bias
        else:
            num_xi = num_values[..., None] * self.num_weight + self.num_bias   # [..., n_num, d]
            out = torch.einsum("...j,...jd->...d", num_weights, self.transform(num_xi, list(range(n_cat, self.n_vars))))
        if cat_tables:
            out = out + per_field_sum(cat_tables, cat_codes, self.transform, weights[..., :n_cat])
        return self.out(self.dropout(self.norm(out)))
