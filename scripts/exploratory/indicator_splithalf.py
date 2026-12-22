"""EXPLORATORY E3 (added 2026-11-22, after the confirmatory analysis; not pre-registered).

How precisely do the indicators rank configurations? Split-half check on the frozen indicator data
(c = 0.3; the same <= 2,000 windows per configuration as the frozen indicators):
  * the windows of each configuration are cut into ~20 contiguous blocks (within series, by origin), and
    each split assigns half of the blocks to half A and the rest to half B (seeded);
  * P1-P4 are recomputed on each half with the frozen code paths: P1/P2 over the same candidate kernels and
    lambda grids; P3/P4 with the hyperparameters selected in the frozen indicator run (no new search, so
    search noise is NOT included and the check is, if anything, optimistic about precision);
  * per family and indicator: split-half Spearman correlation across configurations (agreement of the two
    halves' rankings), Spearman-Brown corrected to full length, and the within-configuration spread.

Run from the repo root:  python scripts/exploratory/indicator_splithalf.py --workers 10 [--splits 5] [--configs ...]
Writes data/results/exploratory/indicator_splithalf_values.csv (resumable) and _summary.csv."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ["QAIO_LGB_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "data" / "results" / "exploratory"
VALUES = OUT / "indicator_splithalf_values.csv"
N_BLOCKS = 20


def _blocks(series: np.ndarray, origin: np.ndarray, n_blocks: int = N_BLOCKS) -> np.ndarray:
    """Block id per window: contiguous runs of origins within each series, ~n_blocks in total."""
    b = np.zeros(len(series), int)
    uniq = np.unique(series)
    per = max(1, int(np.ceil(n_blocks / len(uniq))))
    nxt = 0
    for s in uniq:
        idx = np.where(series == s)[0]
        idx = idx[np.argsort(origin[idx], kind="stable")]
        for part in np.array_split(idx, min(per, len(idx))):
            b[part] = nxt
            nxt += 1
    return b


def kernel_pp(X, Y):
    from qaio.indicators import P1_LAMBDAS, P2_FRACTIONS, P2_LAMBDAS, _candidate_kernels
    from qaio.kernels import Spectrum, min_huang_bound, min_spectral_bias_error
    M = len(X)
    ps = [max(2, int(round(M * f))) for f in P2_FRACTIONS]
    bestB = {"C": np.inf, "Q": np.inf}
    bestE = {"C": [np.inf] * len(ps), "Q": [np.inf] * len(ps)}
    for side, _, K in _candidate_kernels(X):
        sp = Spectrum.of(K, Y)
        bestB[side] = min(bestB[side], min_huang_bound(sp, P1_LAMBDAS)[0])
        for i, p in enumerate(ps):
            bestE[side][i] = min(bestE[side][i], min_spectral_bias_error(sp, p, P2_LAMBDAS)[0])
    return (float(np.log(bestB["C"] / bestB["Q"])),
            float(np.mean([np.log(bestE["C"][i] / bestE["Q"][i]) for i in range(len(ps))])))


def fitted_pp(d, best_hp):
    from qaio.classical_refs import MODELS
    from qaio.step3 import blocked_folds, masked_mse
    X, Y = d["X"].astype(float), d["Y"].astype(float)
    folds = blocked_folds(d["series"], d["origin"], Y.shape[1])
    mse = {}
    for m, hp in best_hp.items():
        fit = MODELS[m][0]
        mse[m] = float(np.mean([masked_mse(fit(X[tr], Y[tr], **hp).predict(X[te]), Y[te]) for tr, te in folds]))
    ga2m, ten, lgb = mse["GA2M_trained_freq"], mse["integer_grid_tensor_fourier_surrogate"], mse["LightGBM"]
    return float(np.log(ga2m / ten)), float(np.log(lgb / min(ga2m, ten)))


def one_config(args):
    cfg, splits = args
    from qaio.indicators import FITTED_DIR, _data
    t0 = time.time()
    d, _ = _data(cfg)
    fj = json.loads((FITTED_DIR / (cfg.replace("/", "__") + ".json")).read_text())
    best_hp = {m: {k: v for k, v in min(tr, key=lambda t: t["cv_mse"])["hp"].items() if not k.startswith("_")}
               for m, tr in fj["trials"].items()}
    blocks = _blocks(np.asarray(d["series"]), np.asarray(d["origin"]))
    ub = np.unique(blocks)
    rows = []
    for s in range(splits):
        rng = np.random.default_rng(20261122 + s)
        A = set(rng.permutation(ub)[: len(ub) // 2].tolist())
        for half, mask in (("A", np.isin(blocks, list(A))), ("B", ~np.isin(blocks, list(A)))):
            h = {k: np.asarray(v)[mask] for k, v in d.items()}
            row = {"config": cfg, "split": s, "half": half, "n_windows": int(mask.sum())}
            try:
                row["P1"], row["P2"] = kernel_pp(h["X"].astype(float), h["Y"].astype(float))
                row["P3"], row["P4"] = fitted_pp(h, best_hp)
            except Exception as e:  # noqa: BLE001 - recorded
                row["error"] = f"{type(e).__name__}: {str(e)[:150]}"
            rows.append(row)
    for r in rows:
        r["secs_config"] = round(time.time() - t0, 1)
    return rows


def summarise(vals: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr
    fam = pd.read_csv(ROOT / "data" / "manifest" / "step3_sample.csv").set_index("config")["family"]
    vals = vals.assign(family=vals["config"].map(fam))
    out = []
    for f, g in vals.groupby("family"):
        for k in ("P1", "P2", "P3", "P4"):
            rs, sd_within = [], []
            for s, gs in g.groupby("split"):
                w = gs.pivot(index="config", columns="half", values=k).dropna()
                if len(w) > 3:
                    rs.append(spearmanr(w["A"], w["B"]).correlation)
                    sd_within.append(float(np.median(np.abs(w["A"] - w["B"]) / np.sqrt(2))))
            r = float(np.nanmean(rs)) if rs else np.nan
            cm = g.groupby("config")[k].mean()
            out.append({"family": f, "indicator": k, "n_configs": g["config"].nunique(), "splits": len(rs),
                        "split_half_spearman": r, "spearman_brown_full": 2 * r / (1 + r) if r > -1 else np.nan,
                        "median_within_sd_half": float(np.mean(sd_within)) if sd_within else np.nan,
                        "between_config_iqr": float(cm.quantile(0.75) - cm.quantile(0.25))})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--out", default=str(VALUES))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfgs = a.configs or pd.read_csv(ROOT / "data" / "manifest" / "step3_sample.csv")["config"].tolist()
    done = set(pd.read_csv(out)["config"]) if out.exists() else set()
    todo = [c for c in cfgs if c not in done]
    print(f"{len(todo)} configurations to do ({len(done)} done), {a.splits} splits, {a.workers} workers", flush=True)
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.workers) as pool:
        for i, rows in enumerate(pool.imap_unordered(one_config, [(c, a.splits) for c in todo]), 1):
            df = pd.DataFrame(rows)
            df.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"[{i}/{len(todo)}] {rows[0]['config']} {rows[0]['secs_config']}s", flush=True)
    vals = pd.read_csv(out)
    if not a.configs:
        s = summarise(vals)
        s.to_csv(OUT / "indicator_splithalf_summary.csv", index=False)
        print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
