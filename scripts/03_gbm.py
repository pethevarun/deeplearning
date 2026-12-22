import argparse, json, time
from pathlib import Path
import numpy as np
from tsbench.data import load_ett
from tsbench.splits import get_origins, get_val_origins
from tsbench.schema import build_frame, write_forecasts
from tsbench import gbm
from tsbench.metrics import mase_scale, mase, smape, rmse
from tsbench.splits import train_slice

REF = {  # mean MASE at 24/168/720
 "ETTh1": {"snaive": (0.435, 0.917, 1.090), "ets": (0.388, 0.987, 1.169), "arima": (0.338, 0.926, 1.102)},
 "ETTh2": {"snaive": (0.756, 1.290, 1.664), "ets": (0.657, 1.504, 1.783), "arima": (0.603, 1.376, 1.681)}}
NAME = {"xgb_rec": "xgb_rec", "xgb_direct": "xgb_direct", "xgb_direct_rel": "xgb_direct_rel"}
HZ = (24, 168, 720)

def evaluate(series, origins, preds):
    out = {}
    for hz in HZ:
        R = []
        for o in origins:
            sc = mase_scale(train_slice(series, o).values)
            y = series.iloc[o:o + hz].to_numpy(float); f = np.asarray(preds[o][:hz])
            e = y - f
            R.append((mase(y, f, sc), smape(y, f), rmse(y, f),
                      np.mean(e**2), np.mean(e)**2, np.mean(np.abs(e - e.mean())), abs(e.mean())))
        m, sm, r, mse, b2, dmae, babs = np.mean(R, axis=0)
        out[hz] = (m, sm, r, b2 / mse, dmae, babs)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ETTh1", "ETTh2"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=list(NAME), required=True)
    ap.add_argument("--origins", type=int, default=None, help="dry run: first N origins, writes nothing")
    ap.add_argument("--no-tune", action="store_true")
    a = ap.parse_args()

    series = load_ett(a.dataset)
    origins = [int(o) for o in get_origins(a.dataset)]
    dry = a.origins is not None
    if dry: origins = origins[:a.origins]

    cache = Path("results/tuning") / f"{a.dataset}_{a.variant}.json"
    if a.no_tune:
        tinfo = dict(best_params=gbm.DEFAULTS, tuning_seconds=0.0, tuning_candidates=0,
                     tuning_breakdown={}, best_val_mase=None)
    elif cache.exists():
        tinfo = json.loads(cache.read_text())
    else:
        vo = get_val_origins()                       # no dataset argument; 10 origins 8640..10800
        tinfo = gbm.tune(series, a.variant, vo[:a.origins] if dry else vo, seed=0) 
        if not dry:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(tinfo, indent=1))
    params = tinfo["best_params"]

    preds, fb, t0 = {}, [], time.perf_counter()
    for o in origins:
        p, f = gbm.forecast_at_origin(series, o, a.variant, 720, params, a.seed)
        preds[o] = p
        if f: fb.append(o)
        print(f"origin {o} done ({time.perf_counter()-t0:.0f}s){' FALLBACK' if f else ''}", flush=True)
    fit_s = time.perf_counter() - t0

    res = evaluate(series, origins, preds)
    print(f"\n{a.dataset} {NAME[a.variant]} seed={a.seed} params={params} fit={fit_s:.0f}s "
          f"tuning={tinfo['tuning_seconds']:.0f}s fallbacks={len(fb)}")
    print("h     MASE   sMAPE   RMSE   biasShare  debiasedMAE  |bias|")
    for hz in HZ:
        m, sm, r, bs, db, babs = res[hz]
        print(f"{hz:<5} {m:.3f}  {sm:6.2f}  {r:.3f}  {bs:.2f}       {db:.3f}        {babs:.3f}")
        
    for k, v in REF[a.dataset].items():
        print(f"ref {k:7s} MASE 24/168/720: {v}")
    print("this model  MASE 24/168/720:", tuple(round(float(res[h][0]), 3) for h in HZ))

    if dry:
        print("dry run: nothing written"); return
    meta = dict(model=NAME[a.variant], dataset=a.dataset, seed=a.seed, fit_seconds=fit_s,
                device="cpu", hyperparameters=params,
                refit_policy="refit at every origin on train_slice(series, origin) only",
                tuning_seconds=tinfo["tuning_seconds"],
                tuning_candidates=tinfo["tuning_candidates"],
                tuning_configs=tinfo["tuning_configs"],
                tuning_breakdown=tinfo["tuning_breakdown"],
                tuning_shared_from_seed=0,
                n_fallbacks=len(fb), fallback_origins=fb)
    df = build_frame(series, a.dataset, NAME[a.variant], a.seed, origins, preds)
    write_forecasts(df, meta, series=series)

if __name__ == "__main__":
    main()