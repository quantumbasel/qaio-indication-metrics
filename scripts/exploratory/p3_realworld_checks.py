"""EXPLORATORY (added 2026-11-22, after the confirmatory analysis; not pre-registered).

The opposite-sign P3 correlation in the real-world family: (1) leave-one-dataset-out Spearman rho of P3
with Delta; (2) which models are selected on each side in the high- vs low-P3 half. Uses the outcomes of
the confirmatory analysis (186 configurations, deviation D1).

Run from the repo root:  python scripts/exploratory/p3_realworld_checks.py"""
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "results" / "exploratory"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(ROOT / "data" / "results" / "analysis" / "outcomes.csv")
    rw = o[o["family"] == "real_world"].copy()
    rho_all = spearmanr(rw["P3"], rw["Delta"]).correlation
    loo = pd.DataFrame([{"left_out": c, "n_configs": int((rw["cluster"] == c).sum()),
                         "rho": spearmanr(rw.loc[rw["cluster"] != c, "P3"], rw.loc[rw["cluster"] != c, "Delta"]).correlation}
                        for c in sorted(rw["cluster"].unique())])
    loo.to_csv(OUT / "p3_realworld_leave_one_dataset_out.csv", index=False)
    med = rw["P3"].median()
    rw["P3_half"] = (rw["P3"] > med).map({True: "high", False: "low"})
    halves = rw.groupby("P3_half").agg(n=("config", "size"), median_Delta=("Delta", "median"),
                                       quantum_wins=("Delta", lambda d: int((d < 0).sum())))
    sel = pd.concat({"C": rw.groupby("P3_half")["model_C"].value_counts().unstack(fill_value=0),
                     "Q": rw.groupby("P3_half")["model_Q"].value_counts().unstack(fill_value=0)}, axis=1)
    sel.columns = [f"{side}:{m}" for side, m in sel.columns]
    halves.join(sel).to_csv(OUT / "p3_realworld_halves.csv")
    print(f"rho all {rho_all:.3f}; leave-one-dataset-out min {loo.rho.min():.3f} max {loo.rho.max():.3f} "
          f"median {loo.rho.median():.3f}")
    print(halves.to_string())
