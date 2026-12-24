"""Forecast one target per turbine from a history and known target-time weather."""

from types import SimpleNamespace
import torch
from torch import nn
from .dlinear.DLinear import Model as DLinear
from .itransformer.iTransformer import Model as ITransformer
from .timesnet.TimesNet import Model as TimesNet
from .timemixer.TimeMixer import Model as TimeMixer
from .periods import by_origin

CORES = {
    "DLinear": DLinear,
    "iTransformer": ITransformer,
    "TimesNet": TimesNet,
    "TimeMixer": TimeMixer,
}


def config(name, dim):
    c = dict(
        seq_len=96,
        pred_len=1,
        enc_in=dim + 2,
        c_out=dim + 2,
        task_name="long_term_forecast",
        label_len=0,
        embed="timeF",
        freq="t",
        dropout=0.1,
        e_layers=2,
    )
    if name == "DLinear":
        c = dict(seq_len=96, pred_len=1, enc_in=1, individual=False)
    elif name == "iTransformer":
        c.update(
            d_model=128,
            n_heads=4,
            d_ff=256,
            use_norm=True,
            activation="gelu",
            factor=5,
            output_attention=False,
            class_strategy="projection",
        )
    elif name == "TimesNet":
        c.update(d_model=64, d_ff=32, top_k=2, num_kernels=3)
    elif name == "TimeMixer":
        c.update(
            d_model=64,
            d_ff=128,
            down_sampling_layers=2,
            down_sampling_window=2,
            down_sampling_method="avg",
            channel_independence=0,
            moving_avg=25,
            decomp_method="moving_avg",
            use_norm=1,
            use_future_temporal_feature=0,
        )
    else:
        raise ValueError(name)
    return c


class WindAdapter(nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        self.name = name
        self.settings = config(name, dim)
        constructor = CORES[name]
        self.nwp_dim = dim
        self.hist_dim = dim + 2
        if name == "DLinear":
            self.hist_proj = nn.Linear(dim + 2, 1)
            self.target_proj = nn.Linear(dim, 1)
        self.core = constructor(SimpleNamespace(**self.settings))
        if name != "DLinear":
            self.target_proj = nn.Linear(dim, 1)

    def predict_window(self, hist, future):
        # Hist is [origins, turbines, time, channels] in power, wind, NWP order.
        # Each origin has one common known weather vector across turbines.
        b, n, t, c = hist.shape
        x = hist.reshape(b * n, t, c)
        if self.name == "DLinear":
            y = self.core(self.hist_proj(x))
        elif self.name == "TimesNet" and not self.training and b > 1:
            # Original period selection averages spectra over the batch. Never share spectra
            # between forecast origins during validation, testing or fault injection.
            y = by_origin(self.core, x, n)
        else:
            y = self.core(x, None, None, None)
        power = y[:, 0, 0].reshape(b, n)
        if future.ndim == 3:
            return power + self.target_proj(future).squeeze(-1)
        return power + self.target_proj(future)

    def forward(self, x_p, x_w=None, x_n_hist=None, x_nwp_target=None):
        """Use the common [batch, turbine, time, feature] baseline interface."""
        b, n, t, c = x_p.shape
        if t != 96 or c != 1:
            raise ValueError("Expected 96 power observations per turbine")
        if x_w is None:
            x_w = torch.zeros_like(x_p)
        if x_n_hist is None:
            x_n_hist = x_p.new_zeros(b, n, t, self.nwp_dim)
        if x_nwp_target is None:
            x_nwp_target = x_p.new_zeros(b, n, self.nwp_dim)
        if x_nwp_target.shape != (b, n, self.nwp_dim):
            raise ValueError("Incorrect target NWP dimensions")
        hist = torch.cat([x_p, x_w, x_n_hist], dim=-1)
        return self.predict_window(hist, x_nwp_target)


class DLinearModel(WindAdapter):
    def __init__(self, seq_len=96, nwp_dim=12):
        if seq_len != 96:
            raise ValueError("Use the published DLinear architecture")
        super().__init__("DLinear", nwp_dim)


class ITransformerModel(WindAdapter):
    def __init__(self, seq_len=96, d_model=128, n_heads=4, nwp_dim=12):
        if seq_len != 96 or d_model != 128 or n_heads != 4:
            raise ValueError("Use the published iTransformer architecture")
        super().__init__("iTransformer", nwp_dim)


class TimesNetModel(WindAdapter):
    def __init__(self, seq_len=96, d_model=64, nwp_dim=12):
        if seq_len != 96 or d_model != 64:
            raise ValueError("Use the published TimesNet architecture")
        super().__init__("TimesNet", nwp_dim)


class TimeMixerModel(WindAdapter):
    def __init__(self, seq_len=96, hidden=64, nwp_dim=12):
        if seq_len != 96 or hidden != 64:
            raise ValueError("Use the published TimeMixer architecture")
        super().__init__("TimeMixer", nwp_dim)
