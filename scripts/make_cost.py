# scripts/make_cost.py
import glob, json
import pandas as pd

rows = [json.load(open(f)) for f in glob.glob("results/meta/*.json")]
df = pd.DataFrame(rows)
df["tuning_seconds"] = df["tuning_seconds"].fillna(0)
cols = ["fit_seconds", "tuning_seconds", "inference_seconds"]
t = (df.groupby(["dataset", "model"])
       .agg(device=("device", "first"), refit_policy=("refit_policy", "first"),
            n_params=("n_parameters", "first"),
            fit_s=("fit_seconds", "mean"), tune_s=("tuning_seconds", "sum"),
            infer_s=("inference_seconds", "mean"), n_seeds=("seed", "nunique"))
       .round(2).reset_index())
t.to_csv("results/cost_table.csv", index=False)
print(t.to_string(index=False))