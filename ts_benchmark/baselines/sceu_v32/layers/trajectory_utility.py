import math

import torch
import torch.nn.functional as F
from torch import nn


class TrajectoryEncoder(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, e_layers, dropout):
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
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.encoder(x))


class UnifiedExogenousTrajectoryUtility(nn.Module):
    """Shared historical/future patch encoding with signed horizon utility."""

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
    ):
        super().__init__()
        if exog_dim < 1:
            raise ValueError("SCEU-v3 requires at least one exogenous variable")
        self.pred_len = pred_len
        self.exog_dim = exog_dim
        self.patch_sizes = list(patch_sizes)
        self.d_model = d_model

        # Historical and future exogenous trajectories share these parameters.
        self.patch_embeddings = nn.ModuleList(
            [nn.Linear(size, d_model) for size in self.patch_sizes]
        )
        self.trajectory_encoders = nn.ModuleList(
            [
                TrajectoryEncoder(
                    d_model, n_heads, d_ff, e_layers, dropout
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
        self.position_projection = nn.Linear(3, d_model)
        self.horizon_embedding = nn.Parameter(
            torch.randn(pred_len, d_model) / math.sqrt(d_model)
        )
        self.history_summary = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.variable_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        utility_dim = d_model * 4
        self.importance = nn.Sequential(
            nn.Linear(utility_dim, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.direction = nn.Sequential(
            nn.Linear(utility_dim, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        self.value_projection = nn.Linear(d_model * 2, d_model)
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

        self.last_importance = None
        self.last_direction = None
        self.last_signed_utility = None

    @staticmethod
    def _position_features(length, device, dtype):
        position = torch.linspace(-1, 1, length, device=device, dtype=dtype)
        return torch.stack(
            [position, torch.sin(math.pi * position), torch.cos(math.pi * position)],
            dim=-1,
        )

    @staticmethod
    def _patchify(x, patch_size):
        # Right padding keeps patch indices aligned with forecast horizons.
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
        flat = tokens.reshape(batch * variables, patch_num, self.d_model)
        encoded = self.trajectory_encoders[scale_index](flat)
        return encoded.reshape(batch, variables, patch_num, self.d_model)

    def forward(self, history, future, state):
        batch = history.shape[0]
        horizon = self.horizon_embedding[None, :, None].expand(
            batch, -1, self.exog_dim, -1
        )
        state_h = state[:, None, None].expand(
            -1, self.pred_len, self.exog_dim, -1
        )
        scale_values = []
        scale_features = []

        for scale_index, patch_size in enumerate(self.patch_sizes):
            historical_tokens = self._encode(history, scale_index)
            future_tokens = self._encode(future, scale_index)
            historical_context = self.history_summary(
                torch.cat(
                    [historical_tokens.mean(dim=2), historical_tokens[:, :, -1]],
                    dim=-1,
                )
            )

            patch_index = torch.arange(self.pred_len, device=future.device)
            patch_index = torch.div(patch_index, patch_size, rounding_mode="floor")
            future_at_horizon = future_tokens[:, :, patch_index]
            future_at_horizon = future_at_horizon.permute(0, 2, 1, 3)
            history_at_horizon = historical_context[:, None].expand(
                -1, self.pred_len, -1, -1
            )

            # Model interactions between exogenous variables at every horizon.
            interaction_input = future_at_horizon + history_at_horizon
            interaction_flat = interaction_input.reshape(
                batch * self.pred_len, self.exog_dim, self.d_model
            )
            interaction, _ = self.variable_attention(
                interaction_flat, interaction_flat, interaction_flat,
                need_weights=False,
            )
            interaction = interaction.reshape(
                batch, self.pred_len, self.exog_dim, self.d_model
            )
            feature = torch.cat(
                [future_at_horizon, history_at_horizon, state_h, horizon], dim=-1
            )
            value = self.value_projection(
                torch.cat([interaction, future_at_horizon], dim=-1)
            )
            scale_features.append(feature)
            scale_values.append(value)

        features = torch.stack(scale_features, dim=3)
        values = torch.stack(scale_values, dim=3)
        importance_logits = self.importance(features).squeeze(-1)
        direction = torch.tanh(self.direction(features).squeeze(-1))

        # Compete across variable-scale pairs while preserving effect direction.
        importance = torch.softmax(
            importance_logits.flatten(2), dim=-1
        ).reshape_as(importance_logits)
        signed_utility = importance * direction
        context = (values * signed_utility.unsqueeze(-1)).sum(dim=(2, 3))

        self.last_importance = importance.detach()
        self.last_direction = direction.detach()
        self.last_signed_utility = signed_utility.detach()
        return self.output(context), importance, direction, signed_utility


