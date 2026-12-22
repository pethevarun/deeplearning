import argparse, subprocess, sys
from .m4 import SPEC, load_m4, subset, sample_indices
from .baselines import MODELS, run_model
from .m4_eval import series_scales, per_series, summarize
from .m4_io import build_m4_frame, write_m4_forecasts, PART_G_PATHS

DEFAULT_N = {"Yearly": 500, "Quarterly": 500, "Monthly": 500, "Weekly": None, "Daily": None, "Hourly": None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freqs", nargs="+", default=list(SPEC))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sample", type=int, default=None)
    ap.add_argument("--max-daily", type=int, default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *PART_G_PATHS],
                           capture_output=True, text=True).stdout.strip()
    if dirty and not a.allow_dirty:
        sys.exit("Uncommitted code changes; commit first so git_commit in meta is meaningful.\n" + dirty)
    for fq in a.freqs:
        n = a.n_sample if a.n_sample else DEFAULT_N[fq]
        if fq == "Daily" and a.max_daily:
            n = a.max_daily
        full = load_m4(fq)
        sel = sample_indices(len(full.ids), n, a.seed)
        sampled = n is not None and len(sel) < len(full.ids)
        d = subset(full, [full.ids[i] for i in sel])
        sc = series_scales(d)
        for name in a.models:
            yh, sec = run_model(d, name)
            r = summarize(*per_series(d.test, yh, sc))
            meta = dict(model=name, dataset=f"m4_{fq}", frequency=fq, n_series=len(d.ids), seed=a.seed,
                        fit_seconds=round(sec, 2), device="cpu", horizon=d.horizon, m=d.m,
                        hyperparameters=({"trend": "add_damped", "seasonal": "add" if d.m > 1 else None}
                                         if name == "ets_damped" else {}),
                        sample_ids=list(d.ids) if sampled else "full",
                        sample_n=n if sampled else None, sample_seed=a.seed if sampled else None)
            write_m4_forecasts(build_m4_frame(d, name, a.seed, yh, sc), meta, full)
            print(f"{fq:10s} {name:11s} n={len(d.ids):5d} {sec:7.1f}s sMAPE {r['smape']:.3f} MASE {r['mase']:.3f}")

if __name__ == "__main__":
    main()