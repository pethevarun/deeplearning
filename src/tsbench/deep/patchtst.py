"""PatchTST (Nie et al., ICLR 2023), univariate, own implementation.
Naming: "patchtst" = RevIN ON, "patchtst_norevin" = RevIN OFF (only the global train-fit scaler).
This differs from D, where the plain name is the raw model and "_norm" removes the window mean."""
import torch
from torch import nn
from tsbench.config import H_MAX
from .common import ModelSpec

EPS = 1e-5


def n_patches(L, P, S):
    return (L - P) // S + 1


def check_patch(L, P, S):
    """None if valid, else a reason string. No padding: P <= L and (L - P) % S == 0."""
    if P < 1 or S < 1:
        return f"P={P}, S={S} must be positive"
    if P > L:
        return f"L={L} P={P} S={S}: P > L"
    if (L - P) % S:
        return f"L={L} P={P} S={S}: (L-P)%S={(L - P) % S} != 0"
    return None


def check_cfg(c):
    P, S = c["patch"]
    why = check_patch(c["L"], P, S)
    if why:
        return why
    if c["d_model"] % c["n_heads"]:
        return f"d_model={c['d_model']} not divisible by n_heads={c['n_heads']}"
    return None


def revin_norm(x):
    """x (B, L): subtract each window's mean, divide by its std."""
    mean = x.mean(dim=1, keepdim=True)
    std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + EPS)
    return (x - mean) / std, mean, std


def revin_denorm(y, mean, std):
    return y * std + mean


class PatchTST(nn.Module):
    def __init__(self, L, patch, d_model, n_layers, n_heads, dropout, head_dim, revin, H=H_MAX):
        super().__init__()
        P, S = patch
        why = check_cfg(dict(L=L, patch=patch, d_model=d_model, n_heads=n_heads))
        if why:
            raise ValueError(f"invalid PatchTST config: {why}")
        self.P, self.S, self.revin = P, S, revin
        self.n_patches = n_patches(L, P, S)
        self.embed = nn.Linear(P, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        layers = [nn.Linear(d_model, head_dim), nn.GELU()] if head_dim else []
        width = head_dim if head_dim else d_model
        self.head = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(self.n_patches * width, H))

    def forward(self, x):                      # (B, L) -> (B, H)
        if self.revin:
            x, mean, std = revin_norm(x)
        z = x.unfold(1, self.P, self.S)        # (B, n_patches, P); channel dim is implicit (univariate)
        z = self.drop(self.embed(z) + self.pos)
        z = self.norm(self.encoder(z))
        y = self.head(z)
        return revin_denorm(y, mean, std) if self.revin else y


def get_spec(variant):
    if variant not in ("patchtst", "patchtst_norevin"):
        raise ValueError(f"unknown variant {variant}")
    revin = variant == "patchtst"
    return ModelSpec(
        build=lambda c: PatchTST(c["L"], tuple(c["patch"]), c["d_model"], c["n_layers"], c["n_heads"],
                                 c["dropout"], c["head_dim"], revin),
        default_cfg=dict(L=336, patch=(16, 8), d_model=64, n_layers=2, n_heads=4, dropout=0.2, head_dim=16,
                         lr=1e-3, weight_decay=1e-4, batch_size=128),
        space=dict(L=[336, 512], patch=[(16, 8), (24, 12)], d_model=[64, 128], n_layers=[2, 3],
                   n_heads=[4, 8], dropout=[0.1, 0.2, 0.3], head_dim=[0, 16, 32],
                   lr=[1e-3, 5e-4, 2e-4], batch_size=[64, 128]),
        smoke_cfg=dict(L=96, patch=(16, 8), d_model=16, n_layers=1, n_heads=2, head_dim=8, batch_size=256),
        check_cfg=check_cfg)
