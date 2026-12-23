"""DLinear (Zeng et al. 2023): trend/remainder split + one Linear(L -> H) per part."""
import torch
import torch.nn.functional as F
from torch import nn
from tsbench.config import H_MAX
from .common import ModelSpec


class DLinear(nn.Module):
    def __init__(self, L, H=H_MAX, kernel=25, norm=False):
        super().__init__()
        assert kernel % 2 == 1
        self.kernel, self.norm = kernel, norm
        self.trend_fc = nn.Linear(L, H)
        self.rest_fc = nn.Linear(L, H)

    def _trend(self, x):                       # moving average, edges padded by repeating end values
        pad = (self.kernel - 1) // 2
        xp = torch.cat([x[:, :1].repeat(1, pad), x, x[:, -1:].repeat(1, pad)], dim=1)
        return F.avg_pool1d(xp.unsqueeze(1), self.kernel, stride=1).squeeze(1)

    def forward(self, x):                      # (B, L) -> (B, H)
        level = x.mean(dim=1, keepdim=True) if self.norm else 0.0
        x = x - level
        trend = self._trend(x)
        return self.trend_fc(trend) + self.rest_fc(x - trend) + level


def get_spec(variant):
    norm = variant.endswith("_norm")
    return ModelSpec(
        build=lambda c: DLinear(c["L"], H_MAX, c["kernel"], norm=norm),
        default_cfg=dict(L=336, kernel=25, lr=1e-3, weight_decay=0.0, batch_size=128),
        space=dict(L=[168, 336, 720, 1440], lr=[1e-3, 5e-4, 2e-4],
                   weight_decay=[0.0, 1e-5, 1e-4], batch_size=[64, 128, 256]),
        smoke_cfg=dict(L=168, batch_size=256))