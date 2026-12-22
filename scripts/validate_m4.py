import json, sys
from pathlib import Path
import pandas as pd
from tsbench.extra.m4 import load_m4
from tsbench.extra.m4_io import validate_m4_forecast

def main(root="results/m4"):
    metas = sorted(Path(root, "meta").glob("m4_*.json"))
    if not metas:
        sys.exit(f"no meta files in {root}/meta")
    fulls, bad = {}, 0
    for j in metas:
        p = Path(root, "forecasts", j.stem + ".parquet")
        try:
            if not p.exists():
                raise ValueError("parquet missing for " + j.name)
            meta = json.loads(j.read_text())
            if j.stem != f"m4_{meta['frequency']}__{meta['model']}__seed{meta['seed']}":
                raise ValueError("file name != m4_{freq}__{model}__seed{k}")
            fq = meta["frequency"]
            fulls.setdefault(fq, load_m4(fq))
            validate_m4_forecast(pd.read_parquet(p), meta, fulls[fq])
            print("OK  ", j.stem)
        except Exception as e:
            bad += 1
            print("FAIL", j.stem, "->", e)
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()