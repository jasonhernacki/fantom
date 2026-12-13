"""Sequence encoders (backbones): row vectors [B, L, d] -> one state per row [B, L, d].

forward(rows, valid_mask, context=None) -> states. State t has seen rows 0..t and the context (the
static row vector); how the context enters is up to the backbone. Padding sits after each sequence's last row.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .layers import GRN


class DecoderBlock(nn.Module):
    """Pre-norm causal self-attention block: x + Drop(Attn(LN(x))), then x + Drop(FFN(LN(x)))."""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.attention_dropout = dropout
        self.residual_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))

    def forward(self, tokens):
        batch_size, seq_len, d_model = tokens.shape
        head_dim = d_model // self.n_heads
        queries, keys, values = (self.qkv(self.attn_norm(tokens)).view(batch_size, seq_len, 3, self.n_heads, head_dim)
                                 .permute(2, 0, 3, 1, 4))   # each [batch_size, n_heads, seq_len, head_dim]
        attended = F.scaled_dot_product_attention(queries, keys, values, is_causal=True,
                                                  dropout_p=self.attention_dropout if self.training else 0.0)

        tokens = tokens + self.residual_dropout(self.attn_out(attended.transpose(1, 2).reshape(batch_size, seq_len, d_model)))
        return tokens + self.residual_dropout(self.feed_forward(self.ff_norm(tokens)))


class CausalDecoder(nn.Module):
    """A stack of causal decoder blocks. No positional encoding: the causal mask carries the order.
    final_norm: LayerNorm on the stream leaving the stack. Every block reads LN(x) but adds back to the raw stream, so
    without it the output is the one vector nothing has normalised (GPT-2's ln_f). False = the raw stream.
    context = how the context (the static vector c) enters
        "token"   c is prepended as a token, so every row can attend to it (the default)
        "enrich"  no token. Every row is mixed with c before the blocks: row_t <- GRN(row_t, c_e), c_e = GRN_ce(c).
                  TFT's static enrichment (Lim et al. 2021, Eq. 17), one GRN shared by all rows
        "none"    c is not used here. Only for input modules that read c themselves (use_context); even then c only
                  reaches the states through their selection weights
    d_enrich: the hidden width of the two "enrich" GRNs, None = d_model (the paper's).
    Latency per row: ~ n_layers x (4 d^2 + 2 d d_ff) plus causal attention over up to L rows. "enrich" adds
    ~ 4 d d_enrich per row and attends over one position less."""
    def __init__(self, d_model, n_layers, n_heads, d_ff, final_norm=False, context="token", d_enrich=None, dropout=0.0):
        super().__init__()
        if context not in ("token", "enrich", "none"):
            raise ValueError(f"context must be 'token', 'enrich' or 'none', got {context!r}")
        self.context = context
        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model) if final_norm else nn.Identity()

        self.context_grn = GRN(d_model, d_enrich or d_model, d_model, dropout=dropout) if context == "enrich" else None
        self.enrich = GRN(d_model, d_enrich or d_model, d_model, d_context=d_model, dropout=dropout) if context == "enrich" else None

    def forward(self, rows, valid_mask=None, context=None):
        as_token = context is not None and self.context == "token"
        if context is not None and self.context == "enrich":
            rows = self.enrich(rows, self.context_grn(context)[:, None, :])      # c_e broadcast over the rows
        tokens = torch.cat([context[:, None, :], rows], dim=1) if as_token else rows
        
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 1:] if as_token else tokens                       # drop the context position


BACKBONES = {"causal_decoder": CausalDecoder}
