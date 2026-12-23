"""Generic N-BEATS (Oreshkin et al.): a stack of blocks, each sees the residual
input and emits a backcast (what it explains of the input) and a forecast.
Residual connection: next_input = input - backcast. Final forecast = sum of block forecasts."""
import torch
from torch import nn
from tsbench.config import H_MAX
from .common import ModelSpec

class Block(nn.Module):
    def __init__(self, L, H, width, n_layers, dropout):
        super().__init__()
        layers, d = [], L
        for _ in range(n_layers):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.fc = nn.Sequential(*layers)
        self.backcast = nn.Linear(width, L)   # generic basis: learned linear map
        self.forecast = nn.Linear(width, H)

    def forward(self, x):
        h = self.fc(x)
        return self.backcast(h), self.forecast(h)


class NBeats(nn.Module):
    def __init__(self, L, H=720, n_blocks=3, width=256, n_layers=4, dropout=0.0, norm=False):
        super().__init__()
        self.L, self.H, self.norm = L, H, norm
        self.blocks = nn.ModuleList(Block(L, H, width, n_layers, dropout) for _ in range(n_blocks))

    def forward(self, x):                     # x: (batch, L)
        level = x.mean(dim=1, keepdim=True) if self.norm else 0.0
        residual = x - level                  # nbeats_norm: remove window mean
        forecast = torch.zeros(x.shape[0], self.H, device=x.device, dtype=x.dtype)
        for block in self.blocks:
            back, fore = block(residual)
            residual = residual - back
            forecast = forecast + fore
        return forecast + level               # add the mean back


DEFAULT_CFG = dict(L=336, n_blocks=3, width=256, n_layers=4, lr=1e-3,
                   dropout=0.0, weight_decay=0.0, batch_size=128)
SPACE = dict(L=[168, 336, 720, 1440], n_blocks=[1, 2, 3, 6], width=[64, 128, 256, 512],
             lr=[1e-3, 5e-4, 2e-4], dropout=[0.0, 0.1, 0.2, 0.3],
             weight_decay=[0.0, 1e-5, 1e-4, 1e-3], batch_size=[64, 128, 256])
SMOKE = dict(L=168, n_blocks=1, width=32, batch_size=256)

def get_spec(variant):
    norm = variant.endswith("_norm")
    return ModelSpec(
        build=lambda c: NBeats(c["L"], H_MAX, c["n_blocks"], c["width"], c["n_layers"], c["dropout"], norm=norm),
        default_cfg=DEFAULT_CFG, space=SPACE, smoke_cfg=SMOKE)