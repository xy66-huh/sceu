import math

import torch
import torch.nn.functional as F
from torch import nn


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.encoder(x))


class TargetPatchUtility(nn.Module):
    """Multi-scale horizon-to-patch utility without correlation injection."""

    def __init__(
        self, seq_len, pred_len, series_dim, patch_sizes,
        d_model, d_ff, n_heads, e_layers, dropout,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.series_dim = series_dim
        self.patch_sizes = patch_sizes
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")

        self.patch_embeddings = nn.ModuleList(
            [nn.Linear(size, d_model) for size in patch_sizes]
        )
        self.scale_embeddings = nn.Parameter(
            torch.randn(len(patch_sizes), d_model) / math.sqrt(d_model)
        )
        self.encoders = nn.ModuleList([
            nn.Sequential(*[
                TransformerBlock(d_model, n_heads, d_ff, dropout)
                for _ in range(e_layers)
            ]) for _ in patch_sizes
        ])
        self.horizon_embedding = nn.Parameter(
            torch.randn(pred_len, d_model) / math.sqrt(d_model)
        )
        self.state_query = nn.Linear(d_model, d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.scale_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(),
            nn.Linear(d_model, len(patch_sizes)),
        )
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _encode_scale(self, x, index):
        # Non-overlapping patches keep the long-horizon path efficient.
        size = self.patch_sizes[index]
        usable = (x.shape[1] // size) * size
        patches = x[:, -usable:].transpose(1, 2).unfold(-1, size, size)
        batch, channels, patch_num, _ = patches.shape
        tokens = self.patch_embeddings[index](patches)
        tokens = tokens + self.scale_embeddings[index]
        flat = tokens.reshape(batch * channels, patch_num, self.d_model)
        encoded = self.encoders[index](flat)
        return encoded.reshape(batch, channels, patch_num, self.d_model)

    def forward(self, target_history, state):
        batch = target_history.shape[0]
        q_base = self.horizon_embedding[None] + self.state_query(state)[:, None]
        q = self.query(q_base).view(
            batch, self.pred_len, self.n_heads, self.head_dim
        )
        contexts, utilities = [], []
        for index in range(len(self.patch_sizes)):
            tokens = self._encode_scale(target_history, index)
            patch_num = tokens.shape[2]
            k = self.key(tokens).view(
                batch, self.series_dim, patch_num, self.n_heads, self.head_dim
            )
            v = self.value(tokens).view(
                batch, self.series_dim, patch_num, self.n_heads, self.head_dim
            )
            scores = torch.einsum("bhnd,bcpnd->bcnhp", q, k)
            scores = scores / math.sqrt(self.head_dim)
            weights = self.dropout(torch.softmax(scores, dim=-1))
            context = torch.einsum("bcnhp,bcpnd->bchnd", weights, v)
            context = context.reshape(
                batch, self.series_dim, self.pred_len, self.d_model
            )
            contexts.append(context)
            utilities.append(weights.mean(dim=2))

        state_x = state[:, None].expand(-1, self.pred_len, -1)
        scale_logits = self.scale_gate(torch.cat([
            state_x,
            self.horizon_embedding[None].expand(batch, -1, -1),
            torch.stack(contexts, dim=0).mean((0, 2)),
        ], dim=-1))
        scale_weights = torch.softmax(scale_logits, dim=-1)
        stacked = torch.stack(contexts, dim=-1)
        mixed = (stacked * scale_weights[:, None, :, None, :]).sum(dim=-1)
        return self.output(mixed), utilities, scale_weights


class ExogenousVariableUtility(nn.Module):
    """Unified exogenous encoding and learnable multi-context variable utility."""

    def __init__(
        self, seq_len, pred_len, exog_dim, d_model, d_ff, n_heads,
        e_layers, context_lengths, dropout,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.exog_dim = exog_dim
        self.d_model = d_model
        self.context_lengths = [min(x, seq_len) for x in context_lengths]

        # Identical value encoder for historical and future values.
        self.value_embedding = nn.Linear(1, d_model)
        self.variable_embedding = nn.Parameter(
            torch.randn(exog_dim, d_model) / math.sqrt(d_model)
        )
        self.time_projection = nn.Linear(3, d_model)
        self.encoder = nn.Sequential(*[
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(e_layers)
        ])
        self.horizon_embedding = nn.Parameter(
            torch.randn(pred_len, d_model) / math.sqrt(d_model)
        )
        self.future_value = nn.Linear(1, d_model)
        self.history_summaries = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU())
            for _ in self.context_lengths
        ])
        self.context_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(),
            nn.Linear(d_model, len(self.context_lengths)),
        )
        self.variable_utility = nn.Sequential(
            nn.Linear(d_model * 4, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.output = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def _time_features(self, length, device, dtype):
        pos = torch.linspace(-1, 1, length, device=device, dtype=dtype)
        return torch.stack([pos, torch.sin(math.pi * pos), torch.cos(math.pi * pos)], -1)

    def _encode_history(self, history):
        batch, length, variables = history.shape
        tokens = self.value_embedding(history.unsqueeze(-1))
        time = self.time_projection(
            self._time_features(length, history.device, history.dtype)
        )
        tokens = tokens + time[None, :, None] + self.variable_embedding[None, None]
        # Encode time independently per variable with shared parameters.
        flat = tokens.permute(0, 2, 1, 3).reshape(
            batch * variables, length, self.d_model
        )
        encoded = self.encoder(flat).reshape(
            batch, variables, length, self.d_model
        )
        return encoded

    def forward(self, exog_history, exog_future, state):
        batch = exog_history.shape[0]
        encoded = self._encode_history(exog_history)
        summaries = []
        for module, length in zip(self.history_summaries, self.context_lengths):
            local = encoded[:, :, -length:]
            summary = module(torch.cat([local.mean(2), local[:, :, -1]], dim=-1))
            summaries.append(summary)

        future = self.future_value(exog_future.unsqueeze(-1))
        future = future + self.variable_embedding[None, None]
        horizon = self.horizon_embedding[None, :, None].expand(
            batch, -1, self.exog_dim, -1
        )
        state_x = state[:, None, None].expand(-1, self.pred_len, self.exog_dim, -1)

        # Learn short/medium/global historical context for each horizon and variable.
        context_stack = torch.stack(summaries, dim=2)
        mean_context = context_stack.mean(2)[:, None].expand(-1, self.pred_len, -1, -1)
        context_logits = self.context_gate(torch.cat([
            state_x, horizon, mean_context
        ], dim=-1))
        context_weights = torch.softmax(context_logits, dim=-1)
        history_context = (
            context_stack[:, None] * context_weights.unsqueeze(-1)
        ).sum(dim=3)

        token = self.norm(future + history_context + horizon)
        utility = torch.sigmoid(self.variable_utility(torch.cat([
            token, history_context, state_x, horizon
        ], dim=-1)).squeeze(-1))
        weighted = token * utility.unsqueeze(-1)
        context = weighted.sum(2) / utility.sum(2, keepdim=True).clamp_min(1e-6)
        return self.output(context), utility, context_weights





