"""EXPLORATORY E4 (added 2026-11-22, after the confirmatory analysis; not pre-registered).

What do P1 and P2 track? Per family, Spearman correlations of each indicator with Delta, log MASE_Q,
log MASE_C, the log window-mean MASE, the classical gain over the mean (log MASE_C - log MASE_window_mean;
positive = little to learn), log N_train, and the 28 control features (top 3 by |rho| reported; picking the
top 3 of 28 inflates their size). Uses the confirmatory outcomes (186 configurations, deviation D1).

Run from the repo root:  python scripts/exploratory/indicator_meaning.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "results" / "exploratory"


def sp(a, b):
    return spearmanr(a, b, nan_policy="omit").correlation


if __name__ == "__main__":
    o = pd.read_csv(ROOT / "data" / "results" / "analysis" / "outcomes.csv")
    r = pd.read_csv(ROOT / "data" / "results" / "step3" / "results.csv")
    wm = r[r["model"] == "Window_Mean"].set_index("config")["test_MASE"]
    o["log_wm"] = np.log(o["config"].map(wm))
    o["logN"] = np.log(o["N_train"])
    o["gain_C_vs_mean"] = o["logC"] - o["log_wm"]
    ctr = pd.read_csv(ROOT / "data" / "indicators" / "controls.csv")
    feat = [c for c in ctr.columns if c not in o.columns and pd.api.types.is_numeric_dtype(ctr[c])]
    o = o.merge(ctr[["config"] + feat], on="config", how="left")
    rows = []
    for fam, g in o.groupby("family"):
        for k in ("P1", "P2", "P3", "P4"):
            row = {"family": fam, "indicator": k,
                   **{f"rho_{v}": sp(g[k], g[v]) for v in ("Delta", "logQ", "logC", "log_wm", "gain_C_vs_mean", "logN")}}
            cs = sorted(((abs(sp(g[k], g[f])), f, sp(g[k], g[f])) for f in feat
                         if g[f].notna().sum() > 8 and g[f].nunique() > 3), reverse=True)[:3]
            row["top3_controls"] = "; ".join(f"{f} {x:+.2f}" for _, f, x in cs)
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "indicator_meaning.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
