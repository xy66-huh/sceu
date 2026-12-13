import math

import torch
import torch.nn.functional as F
from torch import nn

from ts_benchmark.baselines.sceu_v32.layers import (
    TargetPatchUtility,
    UnifiedExogenousTrajectoryUtility,
)


class SCEUV32Model(nn.Module):
    """Stable target forecast with target-patch and signed exogenous trajectory utility."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.series_dim = config.series_dim
        self.exog_dim = config.enc_in - config.series_dim
        self.d_model = config.d_model
        self.state_window = min(config.state_window, config.seq_len)
        self.max_utility_correction = config.max_utility_correction
        self.use_decomposition = bool(getattr(config, "use_decomposition", True))
        self.use_adaptive_correction = bool(
            getattr(config, "use_adaptive_correction", True)
        )
        self.moving_avg = int(getattr(config, "moving_avg", 25))
        if self.moving_avg % 2 == 0:
            raise ValueError("moving_avg must be odd")
        self.correction_min = float(getattr(config, "correction_min", 0.1))
        self.correction_max = float(getattr(config, "correction_max", 1.0))
        if not 0 <= self.correction_min < self.correction_max:
            raise ValueError("correction range must satisfy 0 <= min < max")
        self.use_target_patch = bool(getattr(config, "use_target_patch", True))
        self.use_exog_trajectory = bool(
            getattr(config, "use_exog_trajectory", True)
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(self.series_dim * self.state_window, self.d_model),
            nn.GELU(),
            nn.LayerNorm(self.d_model),
        )
        self.target_branch = TargetPatchUtility(
            config.seq_len,
            config.pred_len,
            config.series_dim,
            list(config.target_patch_sizes),
            config.d_model,
            config.d_ff,
            config.n_heads,
            config.e_layers,
            config.dropout,
        )
        self.exogenous_branch = UnifiedExogenousTrajectoryUtility(
            config.pred_len,
            self.exog_dim,
            list(config.exog_patch_sizes),
            config.d_model,
            config.d_ff,
            config.n_heads,
            config.e_layers,
            config.dropout,
        )

        self.base_head = nn.Linear(config.seq_len, config.pred_len)
        self.trend_head = nn.Linear(config.seq_len, config.pred_len)
        self.residual_head = nn.Linear(config.seq_len, config.pred_len)
        self.fusion_gate = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 2),
        )
        self.utility_delta = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(self.d_model, 1),
        )
        self.horizon_embedding = nn.Parameter(
            torch.randn(config.pred_len, self.d_model) / self.d_model**0.5
        )
        self.correction_gate = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        nn.init.constant_(self.correction_gate[-1].bias, -3.0)
        self.response_range = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )
        # Begin at the v3 correction range (0.5), then adapt only if useful.
        initial_ratio = (0.5 - self.correction_min) / (
            self.correction_max - self.correction_min
        )
        initial_ratio = min(max(initial_ratio, 1e-4), 1 - 1e-4)
        nn.init.zeros_(self.response_range[-1].weight)
        nn.init.constant_(
            self.response_range[-1].bias,
            math.log(initial_ratio / (1 - initial_ratio)),
        )

        self.last_patch_utility = None
        self.last_scale_utility = None
        self.last_exog_importance = None
        self.last_exog_direction = None
        self.last_signed_utility = None
        self.last_fusion = None
        self.last_correction_gate = None
        self.last_response_range = None

    def _decomposed_base(self, target_norm):
        values = target_norm.transpose(1, 2)
        pad = self.moving_avg // 2
        padded = F.pad(values, (pad, pad), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=self.moving_avg, stride=1)
        residual = values - trend
        trend_prediction = self.trend_head(trend).transpose(1, 2)
        residual_prediction = self.residual_head(residual).transpose(1, 2)
        return trend_prediction + residual_prediction

    @staticmethod
    def _normalize_target(target):
        mean = target.mean(dim=1, keepdim=True).detach()
        std = target.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5).detach()
        return (target - mean) / std, mean, std

    @staticmethod
    def _normalize_exogenous(history, future):
        mean = history.mean(dim=1, keepdim=True).detach()
        std = history.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5).detach()
        return (history - mean) / std, (future - mean) / std

    def forward(self, inputs, exog_future):
        if exog_future is None:
            raise ValueError("SCEU-v3 requires known future exogenous values")

        target = inputs[:, :, : self.series_dim]
        exog_history = inputs[:, :, self.series_dim :]
        target_norm, target_mean, target_std = self._normalize_target(target)
        exog_history_norm, exog_future_norm = self._normalize_exogenous(
            exog_history, exog_future
        )
        batch = inputs.shape[0]
        state = self.state_encoder(
            target_norm[:, -self.state_window :].reshape(batch, -1)
        )

        target_context, self.last_patch_utility, self.last_scale_utility = (
            self.target_branch(target_norm, state)
        )
        (
            exog_context,
            self.last_exog_importance,
            self.last_exog_direction,
            self.last_signed_utility,
        ) = self.exogenous_branch(exog_history_norm, exog_future_norm, state)
        exog_context = exog_context[:, None].expand(-1, self.series_dim, -1, -1)
        if not self.use_target_patch:
            target_context = torch.zeros_like(target_context)
        if not self.use_exog_trajectory:
            exog_context = torch.zeros_like(exog_context)

        state_context = state[:, None, None].expand(
            -1, self.series_dim, self.pred_len, -1
        )
        fusion_input = torch.cat(
            [target_context, exog_context, state_context, target_context * exog_context],
            dim=-1,
        )
        fusion = torch.softmax(self.fusion_gate(fusion_input), dim=-1)
        self.last_fusion = fusion.detach()
        if self.use_target_patch and self.use_exog_trajectory:
            utility_context = (
                fusion[..., :1] * target_context + fusion[..., 1:] * exog_context
            )
        elif self.use_target_patch:
            utility_context = target_context
        elif self.use_exog_trajectory:
            utility_context = exog_context
        else:
            utility_context = torch.zeros_like(target_context)

        delta = self.utility_delta(utility_context).squeeze(-1).permute(0, 2, 1)
        delta = torch.tanh(delta)
        horizon_context = self.horizon_embedding[None, None].expand(
            batch, self.series_dim, -1, -1
        )
        gate_input = torch.cat(
            [target_context, exog_context, state_context, horizon_context], dim=-1
        )
        correction_gate = torch.sigmoid(self.correction_gate(gate_input))
        correction_gate = correction_gate.squeeze(-1).permute(0, 2, 1)
        if not (self.use_target_patch or self.use_exog_trajectory):
            correction_gate = torch.zeros_like(correction_gate)
        self.last_correction_gate = correction_gate.detach()

        if self.use_adaptive_correction:
            range_input = torch.cat(
                [state_context, exog_context, horizon_context], dim=-1
            )
            response_range = self.correction_min + (
                self.correction_max - self.correction_min
            ) * torch.sigmoid(self.response_range(range_input))
            response_range = response_range.squeeze(-1).permute(0, 2, 1)
        else:
            response_range = torch.full_like(
                correction_gate, self.max_utility_correction
            )
        self.last_response_range = response_range.detach()

        if self.use_decomposition:
            base = self._decomposed_base(target_norm)
        else:
            base = self.base_head(target_norm.transpose(1, 2)).transpose(1, 2)
        prediction_norm = base + correction_gate * response_range * delta
        prediction = prediction_norm * target_std + target_mean
        return prediction, prediction.new_tensor(0.0)

