"""Part E PatchTST. Examples:
  python scripts/05_patchtst.py --dataset ETTh1 --variant patchtst --smoke
  python scripts/05_patchtst.py --dataset ETTh1 --variant patchtst --no-tune     (default config, writes nothing)
  python scripts/05_patchtst.py --dataset ETTh1 --variant patchtst_norevin --seed 0
Naming: patchtst = RevIN ON; patchtst_norevin = RevIN OFF.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

from tsbench.config import HORIZONS, VAL_END
from tsbench.data import load_ett
from tsbench.splits import get_origins
from tsbench.schema import build_frame, write_forecasts
from tsbench.deep.common import (Scaler, get_spec, fit, tune, predict_origins, pick_device,
                                 build_meta, summarize, save_curve, REFERENCE_MASE, MODEL_MODULES)

VARIANTS = ["patchtst", "patchtst_norevin"]


def bias_stats(series, preds):
    """Per origin: truncate to h first, e = y_true - y_hat. Same definitions as scripts/bias_test.py."""
    v = series.values.astype(float)
    out = {}
    for name, h in HORIZONS.items():
        mae, deb, babs, bsig, b2, mse = [], [], [], [], [], []
        for o, p in preds.items():
            e = v[o:o + h] - p[:h]
            mae.append(np.mean(np.abs(e))); deb.append(np.mean(np.abs(e - e.mean())))
            babs.append(abs(e.mean())); bsig.append(e.mean())
            b2.append(e.mean() ** 2); mse.append(np.mean(e ** 2))
        out[name] = dict(mae=np.mean(mae), mae_debiased=np.mean(deb), bias_abs=np.mean(babs),
                         bias_signed=np.mean(bsig), bias_share=np.mean(b2) / np.mean(mse))
    return out


def print_table(a, ours, bias):
    print("MASE 24h / 168h / 720h")
    print(f"{a.variant:>16}: " + " / ".join(f"{ours[h][0]:.3f}" for h in HORIZONS))
    for b, vals in REFERENCE_MASE[a.dataset].items():
        print(f"{b:>16}: " + " / ".join(f"{x:.3f}" for x in vals))
    for h in HORIZONS:
        bs = bias[h]
        print(f"  {h}: sMAPE={ours[h][1]:.2f}%  RMSE={ours[h][2]:.3f}  MAE={bs['mae']:.3f}  "
              f"debiasedMAE={bs['mae_debiased']:.3f}  |bias|={bs['bias_abs']:.3f}  "
              f"bias={bs['bias_signed']:+.3f}  bias_share={bs['bias_share']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1", choices=["ETTh1", "ETTh2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="patchtst", choices=VARIANTS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-tune", action="store_true",
                    help="train the default config once, print timing and metrics, write nothing")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()
    if a.variant not in MODEL_MODULES:
        sys.exit(f'"{a.variant}" is not in common.MODEL_MODULES (registry commit missing)')

    device = pick_device(a.device)
    series = load_ett(a.dataset)
    values = series.values.astype(float)
    scaler = Scaler.fit(values[:8640])                  # train rows only
    scaled_tv = scaler.transform(values[:VAL_END])      # test rows are never passed to training
    tune_file = Path("results/tuning") / f"{a.dataset}__{a.variant}.json"
    spec = get_spec(a.variant)

    if a.smoke or a.no_tune:
        cfg = {**spec.default_cfg, **spec.smoke_cfg} if a.smoke else dict(spec.default_cfg)
        why = spec.check_cfg(cfg)
        if why:
            sys.exit(f"invalid config rejected before training: {why}")

    if a.smoke:
        t0 = time.time()
        res = fit(cfg, scaled_tv, a.variant, 0, device, max_epochs=2)
        origins = get_origins()[:2]
        preds, nf = predict_origins(res["model"], values, scaler, origins, cfg["L"], device)
        print(f"SMOKE {a.variant} device={device} total={time.time()-t0:.1f}s fit={res['fit_seconds']:.1f}s "
              f"epochs={res['epochs']} s/epoch={res['fit_seconds']/res['epochs']:.2f} "
              f"params={res['n_params']} fallbacks={nf}")
        print({k: tuple(round(x, 3) for x in v) for k, v in summarize(series, preds).items()})
        return

    if a.no_tune:
        res = fit(cfg, scaled_tv, a.variant, a.seed, device, max_epochs=a.max_epochs, patience=a.patience)
        t0 = time.time()
        preds, nf = predict_origins(res["model"], values, scaler, get_origins(), cfg["L"], device)
        print(f"NO-TUNE {a.dataset} {a.variant} seed{a.seed} device={device} cfg={cfg}")
        print(f"fit={res['fit_seconds']:.1f}s epochs={res['epochs']} "
              f"s/epoch={res['fit_seconds']/res['epochs']:.2f} params={res['n_params']:,} "
              f"best_val_loss={res['best_val_loss']:.4f} inference={time.time()-t0:.2f}s fallbacks={nf}")
        print_table(a, summarize(series, preds), bias_stats(series, preds))
        return

    ckpt = Path("models") / f"{a.dataset}__{a.variant}__seed{a.seed}.pt"
    if a.seed == 0 and not tune_file.exists():
        print("Tuning (seed 0, validation only)...")
        tuning, res = tune(series, scaled_tv, scaler, a.variant, device, "models",
                           max_epochs=a.max_epochs, patience=a.patience,
                           tag=f"{a.dataset}__{a.variant}")
        tune_file.parent.mkdir(parents=True, exist_ok=True)
        tune_file.write_text(json.dumps(tuning, indent=2))
        torch.save(dict(state=res["model"].state_dict(), cfg=res["cfg"]), ckpt)
    else:
        if not tune_file.exists():
            sys.exit(f"Run seed 0 first: {tune_file} missing")
        tuning = json.loads(tune_file.read_text())
        res = fit(tuning["best_cfg"], scaled_tv, a.variant, a.seed, device, ckpt_path=ckpt,
                  max_epochs=a.max_epochs, patience=a.patience)
    cfg, model = res["cfg"], res["model"]
    why = spec.check_cfg(cfg)
    if why:
        sys.exit(f"invalid config in tuning file: {why}")

    t0 = time.time()
    origins = get_origins()
    preds, nf = predict_origins(model, values, scaler, origins, cfg["L"], device)
    inf_s = time.time() - t0

    save_curve(res["history"], Path("results/curves") / f"{a.dataset}__{a.variant}__seed{a.seed}.csv")
    meta = build_meta(variant=a.variant, dataset=a.dataset, seed=a.seed, res=res, device=device,
                      inference_seconds=inf_s, n_fallbacks=nf, tuning=tuning)
    df = build_frame(series, a.dataset, a.variant, a.seed, origins, preds)
    print("wrote", write_forecasts(df, meta, series=series))

    print(f"\n{a.dataset} {a.variant} seed{a.seed} device={device} fit={res['fit_seconds']:.0f}s "
          f"({meta['seconds_per_epoch']:.2f}s/epoch, {res['epochs']} epochs, {res['n_params']:,} params, "
          f"tuning_candidates={meta['tuning_candidates']})")
    print_table(a, summarize(series, preds), bias_stats(series, preds))
    subprocess.run([sys.executable, "scripts/bias_test.py"], check=False)


if __name__ == "__main__":
    main()
