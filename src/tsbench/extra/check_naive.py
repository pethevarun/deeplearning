"""Gate: official Naive2 file -> my metrics -> compare with published table."""
import sys
import numpy as np
from .m4 import SPEC, load_m4, load_official_naive2
from .baselines import run_model
from .m4_eval import series_scales, per_series, summarize

# (sMAPE, MASE). Yearly/Monthly/Hourly MASE verified from N-BEATS supplement; rest VERIFY vs M4 paper Table 4.
PUBLISHED = {"Yearly": (16.342, 3.974), "Quarterly": (11.012, 1.371), "Monthly": (14.427, 1.063),
             "Weekly": (9.161, 2.777), "Daily": (3.045, 3.278), "Hourly": (18.145, 2.395)}

def main(freqs=tuple(SPEC), tol=0.005):
    ok = True
    for fq in freqs:
        d = load_m4(fq)
        sc = series_scales(d)
        off = load_official_naive2(d.ids, d.horizon)
        r = summarize(*per_series(d.test, off, sc))
        mine, _ = run_model(d, "naive2")
        diff = np.abs(mine - off).max(axis=1)
        pub = PUBLISHED[fq]
        good = abs(r["smape"] - pub[0]) < tol and abs(r["mase"] - pub[1]) < tol
        ok &= good
        print(f"{fq:10s} official: sMAPE {r['smape']:.3f} MASE {r['mase']:.3f} | published {pub} | "
              f"{'OK' if good else 'MISMATCH'} | own-vs-official Naive2: median |diff| "
              f"{np.median(diff):.2e}, series differing >1e-6: {(diff > 1e-6).mean():.1%}")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()