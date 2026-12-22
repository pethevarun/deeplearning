import argparse, sys
import pandas as pd
from tsbench.extra.m4_eval import evaluate_group, MissingNaive2Error
from tsbench.extra.baselines import MODELS

ap = argparse.ArgumentParser()
ap.add_argument("--freqs", nargs="+", required=True)
ap.add_argument("--models", nargs="+", default=list(MODELS))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
try:
    out = pd.concat([evaluate_group(f, a.models, a.seed) for f in a.freqs])
except MissingNaive2Error as e:
    sys.exit(f"ERROR: {e}")
print(out.round(3).to_string(index=False))