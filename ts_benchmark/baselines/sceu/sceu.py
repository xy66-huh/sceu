import torch.nn as nn

from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.sceu.models import (
    SCEULagModel,
    SCEULatentModel,
    SCEUModel,
)


MODEL_HYPER_PARAMS = {
    "d_model": 64,
    "d_ff": 128,
    "n_heads": 4,
    "e_layers": 1,
    "target_patch_sizes": [8, 24, 48],
    "exog_patch_sizes": [4, 8, 24],
    "state_window": 24,
    "max_utility_correction": 0.5,
    "use_adaptive_correction": True,
    "correction_min": 0.1,
    "correction_max": 1.0,
    "use_target_patch": True,
    "use_exog_trajectory": True,
    "batch_size": 64,
    "dropout": 0.0,
    "lradj": "type3",
    "lr": 0.0001,
    "num_epochs": 50,
    "num_workers": 0,
    "loss": "MAE",
    "patience": 5,
    "infer_use_future": True,
    "variant": "standard",
    "latent_count": 8,
    "use_null_utility": True,
    "use_lag_attention": True,
    "use_interaction_utility": True,
}


class SCEU(DeepForecastingModelBase):
    def __init__(self, **kwargs):
        super().__init__(MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "SCEU"

    def _init_criterion(self):
        if self.config.loss == "MSE":
            criterion = nn.MSELoss()
        elif self.config.loss == "MAE":
            criterion = nn.L1Loss()
        else:
            criterion = nn.HuberLoss(delta=0.5)
        self.config.criterion = criterion
        return criterion

    def _init_model(self):
        variant = str(getattr(self.config, "variant", "standard")).lower()
        if variant == "standard":
            return SCEUModel(self.config)
        if variant == "latent":
            return SCEULatentModel(self.config)
        if variant == "lag":
            return SCEULagModel(self.config)
        raise ValueError(
            f"Unknown SCEU variant: {variant}. "
            "Expected standard, latent, or lag."
        )

    def _process(self, input, target, input_mark, target_mark, exog_future=None):
        output, extra = self.model(input, exog_future)
        result = {"output": output}
        if self.model.training:
            result["additional_loss"] = extra
        return result
