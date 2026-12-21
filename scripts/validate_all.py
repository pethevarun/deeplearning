"""Validate every forecast file in results/forecasts. Usage: python scripts/validate_all.py"""
import sys, glob
import pandas as pd
from tsbench.data import load_ett
from tsbench.schema import validate_forecast

bad = 0
for p in sorted(glob.glob("results/forecasts/*.parquet")):
    df = pd.read_parquet(p)
    try:
        validate_forecast(df, load_ett(df["dataset"].iloc[0]))
        print("OK  ", p)
    except ValueError as e:
        bad += 1; print("FAIL", p, "->", e)
sys.exit(1 if bad else 0)
