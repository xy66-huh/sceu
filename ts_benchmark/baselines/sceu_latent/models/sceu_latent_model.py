from ts_benchmark.baselines.sceu_v32.models.sceu_v32_model import SCEUV32Model
from ts_benchmark.baselines.sceu_latent.layers import LatentExogenousTrajectoryUtility


class SCEULatentModel(SCEUV32Model):
    """SCEU-v3.2 trunk with low-rank all-variable interaction."""

    def __init__(self, config):
        super().__init__(config)
        self.exogenous_branch = LatentExogenousTrajectoryUtility(
            config.pred_len,
            self.exog_dim,
            list(config.exog_patch_sizes),
            config.d_model,
            config.d_ff,
            config.n_heads,
            config.e_layers,
            config.dropout,
            latent_count=getattr(config, "latent_count", 8),
        )
