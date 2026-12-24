# scripts/make_cost.py
import glob, json
import pandas as pd

rows = []
for f in glob.glob("results/meta/*.json"):
    m = json.load(open(f))
    po = (m.get("hyperparameters") or {}).get("per_origin_seconds")
    if isinstance(po, dict):
        po = list(po.values())
    m["per_origin_sum"] = sum(po) if po else None
    rows.append(m)

df = pd.DataFrame(rows)
df["tuning_seconds"] = df["tuning_seconds"].fillna(0)

tune = (df[df.seed == 0].set_index(["dataset", "model"])["tuning_seconds"]
          .rename("tune_s_once"))
t = (df.groupby(["dataset", "model"])
       .agg(device=("device", "first"), refit_policy=("refit_policy", "first"),
            n_params=("n_parameters", "first"),
            fit_s=("fit_seconds", "mean"),
            infer_s=("inference_seconds", "mean"),
            n_seeds=("seed", "nunique"))
       .join(tune).reset_index())
refit = t.refit_policy.str.contains("refit at every origin")
t["fit_s_per_origin_approx"] = (t.fit_s / 10).where(refit)
NOTES = {"patchtst": "RevIN on", "patchtst_norevin": "RevIN off (global train-fit scaler only)"}
t["note"] = t.model.map(NOTES).fillna("")
t = t.round(2)
t.to_csv("results/cost_table.csv", index=False)
print(t.to_string(index=False))