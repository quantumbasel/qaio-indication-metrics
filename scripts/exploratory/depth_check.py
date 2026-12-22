"""EXPLORATORY (added 2026-11-22, after the confirmatory analysis; not pre-registered).

Does more depth help? Per configuration and depth, the best tuning score (validation MSE for M1, blocked
CV MSE for the closed-form models) among that depth's tuning trials (~8 per depth, random draws of the
other hyperparameters). No test data. Configurations excluded by deviation D1 are left out.

Run from the repo root:  python scripts/exploratory/depth_check.py
Writes data/results/exploratory/depth_check_per_config.csv and depth_check_summary.csv."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "data" / "results" / "step3", ROOT / "data" / "results" / "exploratory"
EXCLUDED = {"car_parts/M/short", "covid_deaths/D/short"}          # deviation D1
MODELS = [("M1_reupload_per_qubit", "L"), ("M1_reupload_entangling", "L"), ("M3_qelm", "D"),
          ("integer_grid_tensor_fourier_surrogate", "L"), ("GAM_trained_freq", "degree")]


def per_config() -> pd.DataFrame:
    rows = []
    for model, key in MODELS:
        for p in glob.glob(str(RES / model / "*.json")):
            r = json.load(open(p))
            if r["config"] in EXCLUDED:
                continue
            best, n = {}, {}
            for t in r.get("trials", []):
                s, d = t.get("score"), t["hp"].get(key)
                if s is None or d is None or not np.isfinite(s):
                    continue
                n[d] = n.get(d, 0) + 1
                best[d] = min(best.get(d, np.inf), s)
            rows.append({"model": model, "config": r["config"], "family": r["family"],
                         **{f"best_{d}": best.get(d, np.nan) for d in (1, 2, 3)},
                         **{f"n_{d}": n.get(d, 0) for d in (1, 2, 3)}})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for keys, g in list(df.groupby("model")) + list(df.groupby(["model", "family"])):
        row = {"model": keys if isinstance(keys, str) else keys[0],
               "family": "all" if isinstance(keys, str) else keys[1], "n": len(g)}
        for a, b in [(2, 1), (3, 2), (3, 1)]:
            m = g[[f"best_{a}", f"best_{b}"]].dropna()
            lr = np.log(m[f"best_{a}"] / m[f"best_{b}"])
            row[f"{a}v{b}_median_change_pct"] = float(np.expm1(lr.median()) * 100)
            row[f"{a}v{b}_share_better"] = float((lr < 0).mean())
        best = g[["best_1", "best_2", "best_3"]].idxmin(axis=1).str[-1].value_counts(normalize=True)
        row.update({f"share_best_depth_{d}": float(best.get(str(d), 0.0)) for d in (1, 2, 3)})
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = per_config()
    df.to_csv(OUT / "depth_check_per_config.csv", index=False)
    s = summary(df)
    s.to_csv(OUT / "depth_check_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
