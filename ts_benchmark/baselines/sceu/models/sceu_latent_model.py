from ts_benchmark.baselines.sceu.models.sceu_model import SCEUModel
from ts_benchmark.baselines.sceu.layers_latent import LatentExogenousTrajectoryUtility


class SCEULatentModel(SCEUModel):
    """SCEU trunk with low-rank all-variable interaction."""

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
