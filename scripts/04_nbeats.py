"""Part D deep models. Examples:
  python scripts/04_nbeats.py --dataset ETTh1 --variant dlinear --smoke
  python scripts/04_nbeats.py --dataset ETTh1 --variant nbeats --no-tune     (default config, writes nothing)
  python scripts/04_nbeats.py --dataset ETTh1 --variant nbeats --seed 0
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import torch

from tsbench.config import HORIZONS, VAL_END
from tsbench.data import load_ett
from tsbench.splits import get_origins
from tsbench.schema import build_frame, write_forecasts
from tsbench.deep.common import (Scaler, get_spec, fit, tune, predict_origins, pick_device,
                                 build_meta, summarize, save_curve, REFERENCE_MASE, MODEL_MODULES)


def print_table(a, ours):
    print("MASE 24h / 168h / 720h")
    print(f"{a.variant:>16}: " + " / ".join(f"{ours[h][0]:.3f}" for h in HORIZONS))
    for b, vals in REFERENCE_MASE[a.dataset].items():
        print(f"{b:>16}: " + " / ".join(f"{x:.3f}" for x in vals))
    for h in HORIZONS:
        print(f"  {h}: sMAPE={ours[h][1]:.2f}%  RMSE={ours[h][2]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1", choices=["ETTh1", "ETTh2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="nbeats", choices=list(MODEL_MODULES))
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-tune", action="store_true",
                    help="train the default config once, print timing and metrics, write nothing")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()

    device = pick_device(a.device)
    series = load_ett(a.dataset)
    values = series.values.astype(float)
    scaler = Scaler.fit(values[:8640])                  # train rows only
    scaled_tv = scaler.transform(values[:VAL_END])      # test rows are never passed to training
    tune_file = Path("results/tuning") / f"{a.dataset}__{a.variant}.json"
    spec = get_spec(a.variant)

    # ---------- smoke: tiny model, 2 epochs, 2 origins, writes nothing ----------
    if a.smoke:
        cfg = {**spec.default_cfg, **spec.smoke_cfg}
        t0 = time.time()
        res = fit(cfg, scaled_tv, a.variant, 0, device, max_epochs=2)
        origins = get_origins()[:2]
        preds, nf = predict_origins(res["model"], values, scaler, origins, cfg["L"], device)
        print(f"SMOKE {a.variant} device={device} total={time.time()-t0:.1f}s fit={res['fit_seconds']:.1f}s "
              f"epochs={res['epochs']} s/epoch={res['fit_seconds']/res['epochs']:.2f} "
              f"params={res['n_params']} fallbacks={nf}")
        print({k: tuple(round(x, 3) for x in v) for k, v in summarize(series, preds).items()})
        return

    # ---------- no-tune: default config, full data, writes nothing ----------
    if a.no_tune:
        cfg = dict(spec.default_cfg)
        res = fit(cfg, scaled_tv, a.variant, a.seed, device,
                  max_epochs=a.max_epochs, patience=a.patience)
        t0 = time.time()
        preds, nf = predict_origins(res["model"], values, scaler, get_origins(), cfg["L"], device)
        print(f"NO-TUNE {a.dataset} {a.variant} seed{a.seed} device={device} cfg={cfg}")
        print(f"fit={res['fit_seconds']:.1f}s epochs={res['epochs']} "
              f"s/epoch={res['fit_seconds']/res['epochs']:.2f} params={res['n_params']:,} "
              f"best_val_loss={res['best_val_loss']:.4f} inference={time.time()-t0:.2f}s fallbacks={nf}")
        print_table(a, summarize(series, preds))
        return

    # ---------- real run ----------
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
          f"({meta['seconds_per_epoch']:.2f}s/epoch, {res['epochs']} epochs, {res['n_params']:,} params)")
    print_table(a, summarize(series, preds))
    # bias_share / debiased MAE come from your existing script
    subprocess.run([sys.executable, "scripts/bias_test.py"], check=False)


if __name__ == "__main__":
    main()