"""EXPLORATORY E5 (added 2026-11-22, after the confirmatory analysis; not pre-registered).

Do P1 and P2 predict the comparison they refer to most directly? P1 and P2 compare kernel ridge regression
with M2's projected quantum kernel against classical (linear/Gaussian) kernels. The closest measured
counterpart in Step 3 is M2 against its matched twin (RBF kernel ridge regression on exactly M2's inputs):
twin_logratio_M2 = log(test MASE of M2 / test MASE of the matched twin). Per family: Spearman rho of P1 and
P2 with this ratio and with Delta of M2 (vs C_cap), 95% cluster-bootstrap intervals (2,000 resamples,
seed 0), and the size of the quantities (median |.|, interquartile range). Uses the confirmatory outcomes
(186 configurations, deviation D1). The twin uses only the Gaussian kernel on the squashed inputs, whereas
the indicators' classical side also includes the linear kernel and unsquashed inputs.

Run from the repo root:  python scripts/exploratory/kernel_comparison.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "results" / "exploratory"
N_BOOT = 2000
TARGETS = {"twin": "twin_logratio_M2_projected_kernel", "Delta_M2": "Delta_M2_projected_kernel"}


def sp(a, b):
    return spearmanr(a, b, nan_policy="omit").correlation


if __name__ == "__main__":
    o = pd.read_csv(ROOT / "data" / "results" / "analysis" / "outcomes.csv")
    rng = np.random.default_rng(0)
    rows = []
    for fam, g in o.groupby("family"):
        idx = {c: np.where(g["cluster"].values == c)[0] for c in g["cluster"].unique()}
        cl = list(idx)
        draws = [np.concatenate([idx[cl[k]] for k in rng.integers(0, len(cl), len(cl))]) for _ in range(N_BOOT)]
        for ind in ("P1", "P2"):
            x = g[ind].values
            for tname, col in TARGETS.items():
                v = g[col].values
                bs = np.array([sp(x[ii], v[ii]) for ii in draws])
                rows.append({"family": fam, "indicator": ind, "target": tname, "n": int(np.isfinite(v).sum()),
                             "rho": sp(x, v), "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5),
                             "median_abs_target": np.nanmedian(np.abs(v)),
                             "iqr_target": np.nanpercentile(v, 75) - np.nanpercentile(v, 25),
                             "share_Q_better": np.nanmean(v < 0), "median_abs_indicator": np.nanmedian(np.abs(x))})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "kernel_comparison.csv", index=False)
    print(res.round(3).to_string(index=False))
