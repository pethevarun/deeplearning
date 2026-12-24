"""Shared deep-model infrastructure (reused by N-BEATS, DLinear, PatchTST, TFT/DeepAR).
Model files only define a network plus get_spec(variant) -> ModelSpec."""
import copy, importlib, random, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from tsbench.config import H_MAX, HORIZONS, SEASON, TRAIN_END, VAL_END
from tsbench.splits import get_val_origins, train_slice
from tsbench.metrics import mase_scale, mase, smape, rmse

REFIT_POLICY = "train once on train block, early stop on val, no refit at test origins"
REFERENCE_MASE = {  # mean MASE at 24 / 168 / 720 h (Parts B, C final)
    "ETTh1": {"snaive": (0.435, 0.917, 1.090), "ets": (0.388, 0.987, 1.169), "arima": (0.336, 0.918, 1.102),
              "xgb_direct_rel": (0.421, 0.944, 0.942), "xgb_direct": (0.474, 0.892, 1.135)},
    "ETTh2": {"snaive": (0.756, 1.290, 1.664), "ets": (0.658, 1.504, 1.783), "arima": (0.603, 1.376, 1.681),
              "xgb_direct_rel": (0.726, 1.168, 1.377)},
}

# ---------- model registry ----------
@dataclass
class ModelSpec:
    """Contract for a model file src/tsbench/deep/<name>.py (follow dlinear.py; nbeats.py has more options).

    The file defines an nn.Module mapping a float tensor (B, L) -> (B, 720), and
        get_spec(variant: str) -> ModelSpec
    where `variant` is the registered name (a "_norm" suffix means subtract each window's mean).
      build        cfg dict -> nn.Module
      default_cfg  must contain L, lr, weight_decay, batch_size (the trainer reads these)
      space        key -> list of values for random search (default config is always included)
      smoke_cfg    tiny overrides used by --smoke
    Register the name in MODEL_MODULES and add it to VARIANTS in tests/test_common.py.
    The trainer uses Adam, L1 loss, grad-clip 1.0 and early stopping; the model only defines the network.
    """
    build: callable          # cfg dict -> nn.Module (input (B, L) -> output (B, H_MAX))
    default_cfg: dict        # must contain L, lr, weight_decay, batch_size
    space: dict              # random-search space: key -> list of values
    smoke_cfg: dict = field(default_factory=dict)   # tiny overrides for --smoke
    check_cfg: callable = None   # optional: cfg -> None if valid, else a reason string (invalid cfgs are never sampled)

MODEL_MODULES = {"nbeats": "nbeats", "nbeats_norm": "nbeats", "dlinear": "dlinear", "dlinear_norm": "dlinear", "patchtst": "patchtst", "patchtst_norevin": "patchtst"}

def get_spec(variant):
    mod = importlib.import_module(f"tsbench.deep.{MODEL_MODULES[variant]}")  # lazy: avoids circular import
    return mod.get_spec(variant)

def count_params(model):
    return sum(p.numel() for p in model.parameters())

# ---------- seeds / device ----------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def pick_device(requested=None):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# ---------- scaler and windows ----------
@dataclass
class Scaler:
    mean: float
    std: float
    @classmethod
    def fit(cls, train_values):
        v = np.asarray(train_values, float)
        return cls(float(v.mean()), float(v.std()))
    def transform(self, v):
        return (np.asarray(v, float) - self.mean) / self.std
    def inverse(self, v):
        return np.asarray(v, float) * self.std + self.mean

def train_starts(L, H=H_MAX, train_end=TRAIN_END):
    return np.arange(0, train_end - L - H + 1)       # last target index = train_end-1

def val_starts(L, H=H_MAX, stride=24, train_end=TRAIN_END, val_end=VAL_END):
    origins = np.arange(train_end, val_end - H + 1, stride)
    starts = origins - L
    return starts[starts >= 0]

class WindowDataset(Dataset):
    def __init__(self, scaled, starts, L, H=H_MAX):
        self.x = np.asarray(scaled, np.float32)
        self.starts, self.L, self.H = np.asarray(starts), L, H
    def __len__(self):
        return len(self.starts)
    def __getitem__(self, i):
        s = int(self.starts[i])
        return (torch.from_numpy(self.x[s:s + self.L]),
                torch.from_numpy(self.x[s + self.L:s + self.L + self.H]))
    def max_target_index(self):
        return int(self.starts.max()) + self.L + self.H - 1
    def min_target_index(self):
        return int(self.starts.min()) + self.L

# ---------- trainer ----------
def _val_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            tot += (model(x) - y).abs().mean(dim=1).sum().item()
            n += len(x)
    return tot / n

def fit(cfg, scaled_trainval, variant, seed, device, ckpt_path=None, max_epochs=40, patience=5):
    """scaled_trainval = scaled rows 0..VAL_END-1 only. Returns dict with model, history, timings."""
    set_seed(seed)
    spec, L = get_spec(variant), cfg["L"]
    g = torch.Generator().manual_seed(seed)
    tr = DataLoader(WindowDataset(scaled_trainval, train_starts(L), L), batch_size=cfg["batch_size"],
                    shuffle=True, generator=g, num_workers=0)
    va = DataLoader(WindowDataset(scaled_trainval, val_starts(L), L), batch_size=256)
    model = spec.build(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        te = time.time()
        model.train()
        run, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = (model(x) - y).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(x); n += len(x)
        v = _val_loss(model, va, device)
        hist.append(dict(epoch=epoch, train_loss=run / n, val_loss=v, epoch_seconds=time.time() - te))
        if v < best - 1e-6:
            best, bad, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    fit_seconds = time.time() - t0
    model.load_state_dict(best_state)
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_state, cfg=cfg, variant=variant, seed=seed), ckpt_path)
    return dict(model=model, history=hist, fit_seconds=fit_seconds, best_val_loss=best,
                epochs=len(hist), cfg=cfg, n_params=count_params(model))

def save_curve(history, csv_path):
    """CSV always; PNG too if matplotlib is installed."""
    csv_path = Path(csv_path); csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history); df.to_csv(csv_path, index=False)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = df.plot(x="epoch", y=["train_loss", "val_loss"], title=csv_path.stem)
        ax.set_ylabel("L1 loss (scaled units)")
        ax.figure.savefig(csv_path.with_suffix(".png"), dpi=120); plt.close(ax.figure)
    except ImportError:
        pass

# ---------- inference and scoring ----------
def predict_origins(model, values, scaler, origins, L, device):
    """Uses ONLY values[o-L:o] per origin. Returns ({o: array(720)}, n_fallbacks)."""
    model.eval()
    xs = np.stack([scaler.transform(values[o - L:o]) for o in origins]).astype(np.float32)
    with torch.no_grad():
        out = model(torch.from_numpy(xs).to(device)).cpu().numpy()
    preds, fallbacks = {}, 0
    for o, row in zip(origins, out):
        p = scaler.inverse(row)
        if not np.isfinite(p).all():
            p = np.resize(np.asarray(values[o - SEASON:o], float), H_MAX); fallbacks += 1
        preds[o] = p
    return preds, fallbacks

def val_score(model, series, scaler, L, device):
    """Tuning score: mean scaled MAE over 720 steps and the 10 val origins."""
    v = series.values.astype(float)
    origins = get_val_origins()
    preds, _ = predict_origins(model, v, scaler, origins, L, device)
    return float(np.mean([mase(v[o:o + H_MAX], preds[o], mase_scale(train_slice(series, o).values))
                          for o in origins]))

def summarize(series, preds):
    """{'1d': (MASE, sMAPE, RMSE), ...} averaged over origins."""
    v = series.values.astype(float)
    out = {}
    for name, h in HORIZONS.items():
        m, s, r = [], [], []
        for o, p in preds.items():
            y, f = v[o:o + h], p[:h]
            m.append(mase(y, f, mase_scale(train_slice(series, o).values)))
            s.append(smape(y, f)); r.append(rmse(y, f))
        out[name] = (float(np.mean(m)), float(np.mean(s)), float(np.mean(r)))
    return out

# ---------- tuning ----------
def sample_configs(spec, n=12, rng_seed=1234, max_attempts=None):
    """Default config first, then random draws. Optional spec.check_cfg rejects invalid configs (logged).
    Draws are capped so rejections cannot loop forever; fewer than n configs is reported, not hidden."""
    rng = np.random.default_rng(rng_seed)
    check = spec.check_cfg
    cfgs = [dict(spec.default_cfg)]
    if check is not None and check(cfgs[0]):
        raise ValueError(f"default config is invalid: {check(cfgs[0])}")
    cap = max_attempts if max_attempts is not None else 50 * n
    attempts = rejected = 0
    while len(cfgs) < n and attempts < cap:
        attempts += 1
        c = {**spec.default_cfg, **{k: v[int(rng.integers(len(v)))] for k, v in spec.space.items()}}
        why = check(c) if check is not None else None
        if why:
            rejected += 1
            print(f"  rejected cfg: {why}")
            continue
        if c not in cfgs:
            cfgs.append(c)
    if len(cfgs) < n:
        print(f"  WARNING: only {len(cfgs)} of {n} configs after {attempts} attempts ({rejected} rejected)")
    return cfgs

def tune(series, scaled_trainval, scaler, variant, device, ckpt_dir, n=12,
         max_epochs=40, patience=5, tag=""):
    spec, t0 = get_spec(variant), time.time()
    rows, best_res, best_score = [], None, np.inf
    for i, cfg in enumerate(sample_configs(spec, n)):
        res = fit(cfg, scaled_trainval, variant, 0, device,
                  ckpt_path=Path(ckpt_dir, f"{tag}__cand{i}.pt"), max_epochs=max_epochs, patience=patience)
        score = val_score(res["model"], series, scaler, cfg["L"], device)
        rows.append(dict(i=i, cfg=cfg, val_score=score, fit_seconds=res["fit_seconds"],
                         epochs=res["epochs"], n_params=res["n_params"]))
        print(f"  cand {i}: L={cfg['L']} score={score:.4f} ({res['fit_seconds']:.0f}s, {res['epochs']} ep)")
        if score < best_score:
            best_score, best_res = score, res
    return dict(candidates=rows, best_cfg=best_res["cfg"], best_score=best_score,
                tuning_seconds=time.time() - t0), best_res

# ---------- meta ----------
def build_meta(*, variant, dataset, seed, res, device, inference_seconds, n_fallbacks, tuning):
    """tuning = the seed-0 tuning summary. Tuning cost is booked once (seed 0); seeds 1, 2 point to it."""
    first = seed == 0
    return dict(model=variant, dataset=dataset, seed=seed, fit_seconds=res["fit_seconds"], device=device,
                hyperparameters=res["cfg"], refit_policy=REFIT_POLICY,
                tuning_seconds=tuning["tuning_seconds"] if first else 0.0,
                tuning_breakdown=tuning["candidates"], tuning_candidates=len(tuning["candidates"]),
                tuning_shared_from_seed=None if first else 0, n_fallbacks=n_fallbacks,
                inference_seconds=inference_seconds, n_parameters=res["n_params"],
                epochs_trained=res["epochs"], seconds_per_epoch=res["fit_seconds"] / res["epochs"],
                best_val_loss=res["best_val_loss"])