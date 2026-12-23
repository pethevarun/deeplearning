import argparse, time
import numpy as np
from tsbench.config import SEASON, H_MAX, HORIZONS
from tsbench.data import load_ett
from tsbench.splits import get_origins, get_val_origins, train_slice
from tsbench.metrics import mase_scale, mase, smape, rmse
from tsbench.schema import build_frame, write_forecasts
from tsbench import baselines as B

ORDERS = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (1, 1, 1)]
KS = [2, 3, 4]
WINDOW_DAYS = [14, 28, 56, 84, 112, 140, 180, 252]

BEFORE = {
    ("ETTh1", "ets"): (0.388, 0.987, 1.169),
    ("ETTh1", "arima"): (0.338, 0.926, 1.102),
    ("ETTh2", "ets"): (0.657, 1.504, 1.783),
    ("ETTh2", "arima"): (0.603, 1.376, 1.681),
}


def run_model(series, origins, fn, **kw):
    preds, secs, fallbacks = {}, {}, []
    for o in origins:
        t0 = time.perf_counter()
        fc, fb, err = B.forecast_with_fallback(series, o, fn, H_MAX, **kw)
        secs[int(o)] = round(time.perf_counter() - t0, 3)
        preds[o] = fc
        if fb:
            fallbacks.append(int(o))
            print(f"  FALLBACK origin {o}: {err}")
    return preds, secs, fallbacks


def evaluate(series, preds):
    rows = {}
    for name, h in HORIZONS.items():
        ms, sm, rm = [], [], []
        for o, fc in preds.items():
            y = series.iloc[o:o + h].to_numpy()
            f = fc[:h]
            sc = mase_scale(train_slice(series, o).to_numpy(), SEASON)
            ms.append(mase(y, f, sc)); sm.append(smape(y, f)); rm.append(rmse(y, f))
        rows[name] = (np.mean(ms), np.mean(sm), np.mean(rm))
    return rows


def show(label, rows):
    print(f"  {label:<16}" + "".join(
        f"{k}: MASE {v[0]:.3f} sMAPE {v[1]:.2f} RMSE {v[2]:.3f} | " for k, v in rows.items()))


def before_after(ds, model, rows):
    b = BEFORE[(ds, model)]
    a = tuple(round(float(v[0]), 3) for v in rows.values())
    print(f"  BEFORE/AFTER {ds} {model} MASE (24h / 168h / 720h)")
    print(f"    before: {b[0]:.3f} / {b[1]:.3f} / {b[2]:.3f}")
    print(f"    after : {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origins", type=int, default=None)
    ap.add_argument("--dataset", choices=["ETTh1", "ETTh2"], default=None)
    a = ap.parse_args()
    datasets = [a.dataset] if a.dataset else ["ETTh1", "ETTh2"]
    scale_fn = lambda x: mase_scale(x, SEASON)

    for ds in datasets:
        series = load_ett(ds)
        origins = list(get_origins(ds))
        if a.origins:
            origins = origins[:a.origins]
        print(f"\n=== {ds}: {len(origins)} origins ===")

        sn, _, _ = run_model(series, origins, lambda tr, h: B.seasonal_naive(tr, h))
        show("seasonal_naive", evaluate(series, sn))

        val_o = get_val_origins()[::3]
        days_ok, skipped = B.usable_windows(WINDOW_DAYS, val_o[0])
        print(f"  tuning origins {val_o}; windows used (days) {days_ok}; skipped {skipped}")

        t0 = time.perf_counter()
        (order, K), vscore, otab = B.tune_arima(series, val_o, ORDERS, KS, scale_fn=scale_fn)
        t_order = time.perf_counter() - t0
        print(f"  ARIMA order/K: order={order} K={K} (val {vscore:.3f}, {t_order:.0f}s)")

        t0 = time.perf_counter()
        ets_kw, ets_score, ets_tab = B.tune_configs(
            series, val_o, B.ets_forecast, [{"window": d * 24} for d in days_ok], scale_fn)
        t_ets = time.perf_counter() - t0
        print(f"  ETS window: {ets_kw['window']//24}d (val {ets_score:.3f}, {t_ets:.0f}s)")
        for c, s in ets_tab:
            print(f"    ets window {c['window']//24}d: {s:.3f}")

        t0 = time.perf_counter()
        ar_kw, ar_score, ar_tab = B.tune_configs(
            series, val_o, B.arima_forecast,
            [dict(order=order, K=K, window=d * 24) for d in days_ok], scale_fn)
        t_arw = time.perf_counter() - t0
        print(f"  ARIMA window: {ar_kw['window']//24}d (val {ar_score:.3f}, {t_arw:.0f}s)")
        for c, s in ar_tab:
            print(f"    arima window {c['window']//24}d: {s:.3f}")

        edge = max(days_ok)
        ets_edge = ets_kw["window"] // 24 == edge
        ar_edge = ar_kw["window"] // 24 == edge
        if ets_edge:
            print(f"  NOTE: ETS window is at the grid edge ({edge}d)")
        if ar_edge:
            print(f"  NOTE: ARIMA window is at the grid edge ({edge}d)")

        specs = {
            "ets": dict(
                fn=B.ets_forecast, kw=ets_kw,
                hp=dict(trend="add_damped", seasonal="add", m=SEASON,
                        window=ets_kw["window"], window_grid_days=days_ok,
                        skipped_window_days=skipped, window_at_grid_edge=ets_edge),
                tune=dict(tuning_seconds=round(t_ets, 3),
                          tuning_breakdown={"ets_window": round(t_ets, 3)},
                          tuning_candidates=len(ets_tab))),
            "arima": dict(
                fn=B.arima_forecast, kw=ar_kw,
                hp=dict(order=list(order), fourier_K=K, window=ar_kw["window"],
                        exog="fourier", m=SEASON, window_grid_days=days_ok,
                        skipped_window_days=skipped, window_at_grid_edge=ar_edge,
                        order_grid=[list(o) for o in ORDERS], K_grid=KS),
                tune=dict(tuning_seconds=round(t_order + t_arw, 3),
                          tuning_breakdown={"arima_order_K": round(t_order, 3),
                                            "arima_window": round(t_arw, 3)},
                          tuning_candidates=len(otab) + len(ar_tab))),
        }
        for model, sp in specs.items():
            t0 = time.perf_counter()
            preds, secs, fbs = run_model(series, origins, sp["fn"], **sp["kw"])
            total = time.perf_counter() - t0
            rows = evaluate(series, preds)
            show(model, rows)
            print(f"  {model}: fit {total:.1f}s, tuning {sp['tune']['tuning_seconds']}s, "
                  f"{len(fbs)} fallbacks {fbs}")
            if a.origins:
                print("  (debug run: not written)")
                continue
            before_after(ds, model, rows)
            hp = dict(sp["hp"], per_origin_seconds=secs, n_fallbacks=len(fbs),
                      fallback_origins=fbs, fallback="seasonal_naive")
            meta = dict(model=model, dataset=ds, seed=0, fit_seconds=round(total, 3),
                        device="cpu", hyperparameters=hp,
                        refit_policy="refit at every origin on train_slice(series, origin)",
                        **sp["tune"])
            df = build_frame(series, ds, model, 0, origins, preds)
            write_forecasts(df, meta, series=series)


if __name__ == "__main__":
    main()