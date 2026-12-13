from ts_benchmark.baselines.sceu_lag.layers import (
    LagAwareExogenousTrajectoryUtility,
)
from ts_benchmark.baselines.sceu_v32.models.sceu_v32_model import SCEUV32Model


class SCEULagModel(SCEUV32Model):
    """SCEU-v3.2 trunk with lag-aware, interaction-aware exogenous utility."""

    def __init__(self, config):
        super().__init__(config)
        self.exogenous_branch = LagAwareExogenousTrajectoryUtility(
            config.pred_len,
            self.exog_dim,
            list(config.exog_patch_sizes),
            config.d_model,
            config.d_ff,
            config.n_heads,
            config.e_layers,
            config.dropout,
            use_null_utility=getattr(config, "use_null_utility", True),
            use_lag_attention=getattr(config, "use_lag_attention", True),
            use_interaction_utility=getattr(
                config, "use_interaction_utility", True
            ),
        )
