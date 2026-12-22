"""Control features per configuration (paper Sec. "Quantum-Amenability Indicators", Controls).

Controls describe the series themselves and are fixed independently of the indicator review:
  * the six GIFT-Eval features (trend, seasonal_strength, entropy, hurst, lumpiness, stability),
    computed with the same tsfeatures call and period rule as GIFT-Eval
    (gift_eval.analysis.features);
  * catch22 (Lubba et al. 2019) on the z-normalised series;
  * dysts: published largest Lyapunov exponent (dysts metadata, `maximum_lyapunov_estimated`);
  * synthetic: oracle gap = MASE of the best classical model / MASE of the oracle forecast.

Training data only: GIFT-Eval -> series[: len - H*(W+1)]; dysts -> the 150-point fitting window of
the forecast trajectory (noisy variant for noisy configurations); synthetic -> first 936 points.
Raw values (no log1p, no window normalisation), as in GIFT-Eval; missing values filled with
last observation carried forward. To bound cost: at most MAX_SERIES selected series per
configuration (seeded subset) and the last MAX_LEN points of each; features are aggregated by the
median across series.

Run from src/:  python -m qaio.controls      (resumable; writes data/indicators/controls.csv)
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from qaio.selection import config_seed
from qaio.windows import ROOT, _fill, source_dysts, source_gift, source_synthetic

OUT = ROOT / "data" / "indicators" / "controls.csv"
MAX_SERIES = 100
MAX_LEN = 5000
GIFT_FEATURES = ["trend", "seasonal_strength", "entropy", "hurst", "lumpiness", "stability"]
DYSTS_META = ROOT / "data" / "raw" / "dysts-repo" / "dysts" / "data" / "chaotic_attractors.json"


def _period(r) -> int:
    if r["family"] == "dysts":
        return 15
    if r["family"] == "synthetic":
        return 24
    sys.path.insert(0, str(ROOT / "data" / "raw" / "gift-eval-repo" / "src"))
    from gift_eval.analysis.features import infer_period
    return int(infer_period(r["freq"]))


def series_features(x: np.ndarray, period: int) -> dict:
    from tsfeatures import entropy, hurst, lumpiness, stability, stl_features, tsfeatures
    import pycatch22
    x = _fill(np.asarray(x, float))[-MAX_LEN:]
    out = {}
    panel = pd.DataFrame({"ds": pd.date_range("1900-01-01", periods=len(x), freq="h"), "y": x, "unique_id": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = tsfeatures(panel, features=[stl_features, entropy, hurst, lumpiness, stability],
                           freq=period, threads=1)
            for c in GIFT_FEATURES:
                out[c] = float(f[c].iloc[0]) if c in f.columns else np.nan
        except Exception:
            out.update({c: np.nan for c in GIFT_FEATURES})
    sd = x.std()
    if sd > 0:
        res = pycatch22.catch22_all(list((x - x.mean()) / sd))
        out.update({f"c22_{n}": float(v) for n, v in zip(res["names"], res["values"])})
    return out


def config_controls(r, selection) -> dict:
    if r["family"] == "gift_eval":
        src, _ = source_gift(r, selection)
    elif r["family"] == "dysts":
        src, _ = source_dysts(r)
    else:
        src, _ = source_synthetic(r)
    items = [(sid, x, f) for sid, x, f, _ in src()]
    if len(items) > MAX_SERIES:
        rng = np.random.default_rng(config_seed(r["config"]) + 1)
        keep = set(rng.choice(len(items), size=MAX_SERIES, replace=False).tolist())
        items = [it for i, it in enumerate(items) if i in keep]
    period = _period(r)
    feats = pd.DataFrame([series_features(x[:f], period) for _, x, f in items])
    row = {"config": r["config"], "family": r["family"], "n_series_used": len(items), "period": period}
    row.update(feats.median(numeric_only=True).to_dict())
    return row


def main(budget_s: float = 150.0) -> None:
    t0 = time.time()
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool["in_primary_pool"]]
    selection = json.load(open(ROOT / "data" / "manifest" / "series_selection.json"))
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["config"])
    rows = done.to_dict("records")
    have = set(done["config"])
    for _, r in pool.iterrows():
        if r["config"] in have:
            continue
        if time.time() - t0 > budget_s:
            break
        rows.append(config_controls(r, selection))
        print(f"{r['config']:40s} {time.time() - t0:6.0f}s", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    out = pd.DataFrame(rows)
    if len(out) == len(pool):
        out = add_family_controls(out)
        out.to_csv(OUT, index=False)
    print(f"{len(out)}/{len(pool)} configurations")


def add_family_controls(out: pd.DataFrame) -> pd.DataFrame:
    meta = json.load(open(DYSTS_META))
    out["lyapunov_max"] = [meta.get(c.split("/")[0], {}).get("maximum_lyapunov_estimated", np.nan)
                           if f == "dysts" else np.nan for c, f in zip(out.config, out.family)]
    s = pd.read_csv(ROOT / "data" / "baselines" / "synthetic_classical.csv")
    best = s[s.model != "Oracle"].groupby("config").MASE.min()
    orac = s[s.model == "Oracle"].set_index("config").MASE
    gap = (best / orac).rename("oracle_gap")
    out = out.drop(columns=["oracle_gap"], errors="ignore").merge(gap, left_on="config", right_index=True, how="left")
    return out


if __name__ == "__main__":
    main()
