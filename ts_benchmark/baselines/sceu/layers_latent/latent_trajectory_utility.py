import math

import torch
import torch.nn.functional as F
from torch import nn


class LinearTrajectoryMixer(nn.Module):
    """Linear-complexity local mixing along the patch axis."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=3, padding=1, groups=d_model
        )
        self.channel_mixer = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        temporal = self.depthwise(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + temporal
        return x + self.channel_mixer(self.norm2(x))


class LatentExogenousTrajectoryUtility(nn.Module):
    """Patch-level variable interaction through a low-rank latent bottleneck.

    Every exogenous variable participates. Variables communicate through R
    latent factors, reducing variable interaction from O(C^2) to O(CR).
    """

    def __init__(
        self,
        pred_len,
        exog_dim,
        patch_sizes,
        d_model,
        d_ff,
        n_heads,
        e_layers,
        dropout,
        latent_count=8,
    ):
        super().__init__()
        if exog_dim < 1:
            raise ValueError("SCEULatent requires at least one exogenous variable")
        if latent_count < 1:
            raise ValueError("latent_count must be positive")
        self.pred_len = pred_len
        self.exog_dim = exog_dim
        self.patch_sizes = list(patch_sizes)
        self.d_model = d_model
        self.latent_count = int(latent_count)

        self.patch_embeddings = nn.ModuleList(
            [nn.Linear(size, d_model) for size in self.patch_sizes]
        )
        self.trajectory_mixers = nn.ModuleList(
            [
                nn.Sequential(
                    *[
                        LinearTrajectoryMixer(d_model, d_ff, dropout)
                        for _ in range(e_layers)
                    ],
                    nn.LayerNorm(d_model),
                )
                for _ in self.patch_sizes
            ]
        )
        self.scale_embedding = nn.Parameter(
            torch.randn(len(self.patch_sizes), d_model) / math.sqrt(d_model)
        )
        self.variable_embedding = nn.Parameter(
            torch.randn(exog_dim, d_model) / math.sqrt(d_model)
        )
        self.latent_embedding = nn.Parameter(
            torch.randn(self.latent_count, d_model) / math.sqrt(d_model)
        )
        self.position_projection = nn.Linear(3, d_model)
        self.horizon_embedding = nn.Parameter(
            torch.randn(pred_len, d_model) / math.sqrt(d_model)
        )
        self.history_summary = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.future_projection = nn.Linear(d_model, d_model)
        self.history_projection = nn.Linear(d_model, d_model)
        self.interaction_activation = nn.GELU()
        self.interaction_norm = nn.LayerNorm(d_model)
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.direction_variable = nn.Linear(d_model, 1)
        self.direction_state = nn.Linear(d_model, 1, bias=False)
        self.latent_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.latent_gate = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

        self.last_importance = None
        self.last_direction = None
        self.last_signed_utility = None
        self.last_latent_gate = None

    @staticmethod
    def _position_features(length, device, dtype):
        position = torch.linspace(-1, 1, length, device=device, dtype=dtype)
        return torch.stack(
            [position, torch.sin(math.pi * position), torch.cos(math.pi * position)],
            dim=-1,
        )

    @staticmethod
    def _patchify(x, patch_size):
        batch, length, variables = x.shape
        pad = (-length) % patch_size
        values = x.transpose(1, 2)
        if pad:
            values = F.pad(values, (0, pad), mode="replicate")
        return values.unfold(-1, patch_size, patch_size)

    def _encode(self, x, scale_index):
        patches = self._patchify(x, self.patch_sizes[scale_index])
        batch, variables, patch_num, _ = patches.shape
        tokens = self.patch_embeddings[scale_index](patches)
        positions = self.position_projection(
            self._position_features(patch_num, x.device, x.dtype)
        )
        tokens = (
            tokens
            + positions[None, None]
            + self.variable_embedding[None, :, None]
            + self.scale_embedding[scale_index]
        )
        tokens = self.trajectory_mixers[scale_index](
            tokens.reshape(batch * variables, patch_num, self.d_model)
        )
        return tokens.reshape(batch, variables, patch_num, self.d_model)

    def _patch_horizon_embedding(self, patch_num, patch_size):
        horizon_index = torch.arange(self.pred_len, device=self.horizon_embedding.device)
        horizon_index = torch.div(
            horizon_index, patch_size, rounding_mode="floor"
        ).clamp_max(patch_num - 1)
        embeddings = []
        for patch_index in range(patch_num):
            mask = horizon_index == patch_index
            embeddings.append(
                self.horizon_embedding[mask].mean(dim=0)
                if mask.any()
                else self.horizon_embedding[-1]
            )
        return torch.stack(embeddings), horizon_index

    def forward(self, history, future, state):
        batch = history.shape[0]
        numerator = future.new_zeros(batch, self.pred_len, self.d_model)
        denominator = future.new_zeros(batch, self.pred_len, 1)
        importance_summaries = []
        direction_summaries = []
        latent_gate_summaries = []

        for scale_index, patch_size in enumerate(self.patch_sizes):
            historical_tokens = self._encode(history, scale_index)
            future_tokens = self._encode(future, scale_index)
            historical_context = self.history_summary(
                torch.cat(
                    [historical_tokens.mean(dim=2), historical_tokens[:, :, -1]],
                    dim=-1,
                )
            )
            patch_num = future_tokens.shape[2]
            history_patch = historical_context[:, :, None].expand(
                -1, -1, patch_num, -1
            )
            interaction = self.interaction_norm(
                self.interaction_activation(
                    self.future_projection(future_tokens)
                    + self.history_projection(history_patch)
                )
            ).permute(0, 2, 1, 3)  # [B, P, C, D]

            patch_horizon, horizon_index = self._patch_horizon_embedding(
                patch_num, patch_size
            )
            query = (
                self.latent_embedding[None, None]
                + state[:, None, None]
                + patch_horizon[None, :, None]
            )
            query = self.query_projection(query)
            key = self.key_projection(interaction)
            value = self.value_projection(interaction)

            # [B, P, R, C]: all variables participate, without C x C maps.
            attention_logits = torch.einsum("bprd,bpcd->bprc", query, key)
            attention_logits = attention_logits / math.sqrt(self.d_model)
            importance = torch.softmax(attention_logits, dim=-1)

            direction = torch.tanh(
                self.direction_variable(interaction).squeeze(-1)
                + self.direction_state(state)[:, None, :]
            )
            signed_value = value * direction.unsqueeze(-1)
            latent = torch.einsum("bprc,bpcd->bprd", importance, signed_value)

            latent_flat = latent.reshape(
                batch * patch_num, self.latent_count, self.d_model
            )
            latent_flat, _ = self.latent_attention(
                latent_flat, latent_flat, latent_flat, need_weights=False
            )
            latent = latent_flat.reshape(
                batch, patch_num, self.latent_count, self.d_model
            )
            gate_input = torch.cat(
                [
                    latent,
                    state[:, None, None].expand(-1, patch_num, self.latent_count, -1),
                    patch_horizon[None, :, None].expand(
                        batch, -1, self.latent_count, -1
                    ),
                ],
                dim=-1,
            )
            latent_gate = torch.softmax(
                self.latent_gate(gate_input).squeeze(-1), dim=-1
            )
            patch_context = (latent * latent_gate.unsqueeze(-1)).sum(dim=2)

            # A learned positive scale confidence supports streaming scale fusion.
            scale_confidence = latent_gate.amax(dim=-1, keepdim=True).clamp_min(1e-4)
            numerator = numerator + (
                patch_context * scale_confidence
            )[:, horizon_index]
            denominator = denominator + scale_confidence[:, horizon_index]

            importance_summaries.append(importance.mean(dim=(1, 2)).detach())
            direction_summaries.append(direction.mean(dim=1).detach())
            latent_gate_summaries.append(latent_gate.mean(dim=1).detach())

        context = numerator / denominator.clamp_min(1e-8)
        diagnostic_importance = torch.stack(importance_summaries, dim=-1)
        diagnostic_direction = torch.stack(direction_summaries, dim=-1)
        diagnostic_signed = diagnostic_importance * diagnostic_direction
        self.last_importance = diagnostic_importance
        self.last_direction = diagnostic_direction
        self.last_signed_utility = diagnostic_signed
        self.last_latent_gate = torch.stack(latent_gate_summaries, dim=-1)
        return (
            self.output(context),
            diagnostic_importance,
            diagnostic_direction,
            diagnostic_signed,
        )

