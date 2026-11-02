"""Reference-conditioned comparator: how does this shot differ from these K references, and where?

Unlike the encoders in ``models.py`` it is trained on the comparison task itself, with synthetic
faults as supervision, and is evaluated only on fault types it never trained on.

- Shared encoder: the v2 ``SpatioTemporalTransformer`` (initialised from its task 9 checkpoint for
  the player fold, fine-tuned), applied to the query and to each of K = 10 references.
- Optional B5 input: per query token, B5's dense Mahalanobis score against the references
  (``dense.raw_scorer``; log1p-scaled), concatenated to the token feature and mapped back to 128-d.
- 3 comparison blocks: cross-attention from every query token (t, j) to the reference tokens of the
  same joint j in all frames of all references, then spatial and temporal self-attention over the
  query tokens and an MLP (``models.SpatioTemporalBlock``); pre-LayerNorm, residuals.
- Heads: a per-token deviation logit [48, 17] (the deviation map); a shot logit from attention
  pooling over the map; fault-type logits (the training fault types + "clean").
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from courtvision.pose import dense, models, train

V2_VARIANT = "v2-stt-nce0"                      # task 9's selected v2 variant initialises the encoder
K = 10


class JointCrossAttention(nn.Module):
    """Every query token (t, j) attends to the reference tokens of joint j in all frames of all references."""

    def __init__(self, width=128, heads=4, dropout=0.1):
        super().__init__()
        self.query_norm, self.reference_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, references, reference_invisible):
        """query [B, T, J, C]; references [B, K, T, J, C]; reference_invisible [B, K, T, J] -> [B, T, J, C]."""
        b, t, j, c = query.shape
        k = references.shape[1]
        q = self.query_norm(query).transpose(1, 2).reshape(b * j, t, c)
        r = self.reference_norm(references).permute(0, 3, 1, 2, 4).reshape(b * j, k * t, c)
        hidden = reference_invisible.permute(0, 3, 1, 2).reshape(b * j, k * t)
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        out = self.attention(q, r, r, key_padding_mask=hidden, need_weights=False)[0]
        return query + self.drop(out.reshape(b, j, t, c).transpose(1, 2))


def encoder_parameters(encoder):
    """The parts of a ``SpatioTemporalTransformer`` that produce token features (no pooling, head or decoder)."""
    modules = [encoder.input, encoder.blocks, encoder.norm]
    return [p for m in modules for p in m.parameters()] + [encoder.mask_token, encoder.joint_embedding,
                                                          encoder.frame_embedding]


class Comparator(nn.Module):
    def __init__(self, fault_types, encoder=None, use_b5=True, width=128, heads=4, hidden=256, depth=3, dropout=0.1):
        super().__init__()
        self.fault_types = list(fault_types)
        self.encoder = encoder or models.SpatioTemporalTransformer(width=width, heads=heads, hidden=hidden)
        self.use_b5 = use_b5
        self.merge = nn.Linear(width + 1, width) if use_b5 else None
        self.cross = nn.ModuleList(JointCrossAttention(width, heads, dropout) for _ in range(depth))
        self.blocks = nn.ModuleList(models.SpatioTemporalBlock(width, heads, hidden, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.token_head = nn.Linear(width, 1)
        self.pool_weight = nn.Linear(width, 1)
        self.shot_scale, self.shot_bias = nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(()))
        self.type_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.type_pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.type_head = nn.Linear(width, len(self.fault_types) + 1)          # + "clean" (class 0)

    @classmethod
    def from_v2(cls, fold, seed, fault_types, device="cpu", **kwargs):
        """Comparator whose encoder starts from the task 9 v2 checkpoint of this fold and seed."""
        encoder = models.SpatioTemporalTransformer()
        checkpoint = torch.load(train.RUNS / V2_VARIANT / f"fold{fold}" / f"seed{seed}" / "model.pt", map_location=device)
        encoder.load_state_dict(checkpoint["state_dict"])
        return cls(fault_types, encoder=encoder, **kwargs)

    def encode(self, sequences):
        """[N, T, J, 3] -> token features [N, T, J, C] and invisible [N, T, J]."""
        return self.encoder.tokens(sequences), self.encoder.invisible(sequences)

    def forward(self, queries, references, b5=None, reference_tokens=None):
        """queries [B, Q, T, J, 3] (Q queries share the B-th reference set); references [B, K, T, J, 3];
        b5 [B, Q, T, J] (log1p B5 scores, if ``use_b5``). Returns map [B, Q, T, J], shot [B, Q], fault_type [B, Q, F+1]."""
        b, q_count, t, j, _ = queries.shape
        k = references.shape[1]
        if reference_tokens is None:
            reference_tokens = self.encode(references.reshape(b * k, t, j, -1))
        tokens, invisible_refs = reference_tokens
        tokens = tokens.reshape(b, 1, k, t, j, -1).expand(b, q_count, k, t, j, tokens.shape[-1]).reshape(b * q_count, k, t, j, -1)
        invisible_refs = invisible_refs.reshape(b, 1, k, t, j).expand(b, q_count, k, t, j).reshape(b * q_count, k, t, j)
        flat = queries.reshape(b * q_count, t, j, -1)
        h, invisible = self.encode(flat)
        if self.use_b5:
            h = self.merge(torch.cat([h, b5.reshape(b * q_count, t, j, 1).to(h.dtype)], dim=-1))
        for cross, block in zip(self.cross, self.blocks):
            h = block(cross(h, tokens, invisible_refs), invisible)
        h = self.norm(h)
        logits = self.token_head(h).squeeze(-1)                                   # [BQ, T, J]
        hidden = invisible.reshape(b * q_count, -1)
        hidden = hidden & ~hidden.all(dim=1, keepdim=True)
        weights = torch.softmax(self.pool_weight(h).squeeze(-1).reshape(b * q_count, -1)
                                .float().masked_fill(hidden, float("-inf")), dim=1)
        shot = self.shot_scale * (weights * logits.reshape(b * q_count, -1).float()).sum(dim=1) + self.shot_bias
        flat_h = h.reshape(b * q_count, t * j, -1)
        pooled = self.type_pool(self.type_query.expand(b * q_count, -1, -1).to(flat_h.dtype), flat_h, flat_h,
                                key_padding_mask=hidden, need_weights=False)[0][:, 0]
        return {"map": logits.reshape(b, q_count, t, j), "shot": shot.reshape(b, q_count),
                "fault_type": self.type_head(pooled).reshape(b, q_count, -1)}

    def parameter_counts(self):
        encoder = sum(p.numel() for p in encoder_parameters(self.encoder))
        own = sum(p.numel() for name, p in self.named_parameters() if not name.startswith("encoder."))
        return {"encoder (token features)": encoder, "comparator (blocks + heads)": own, "total used": encoder + own}


def b5_input(queries, references):
    """log1p of B5's dense Mahalanobis map of each query [Q, T, J] against the references (NaN -> 0)."""
    maps = dense.DenseScorer(dense.RawTokens(), "mahalanobis").deviation_map(np.asarray(queries), np.asarray(references))
    return np.log1p(np.nan_to_num(maps, nan=0.0)).astype(np.float32)
