"""Training-window arrays per configuration (Step 2 input for indicators; reused by Step 3).

For each primary-pool configuration this writes data/processed/windows/<config with / -> __>.npz:
  Z       (N, D_IN) float32  window-standardised lag inputs (before the arctan squash), floor C_FLOOR
  X       (N, D_IN) float32  encoded inputs 2*arctan(Z) in (-pi, pi)  -> angle phi_j = c * X_j
  Y       (N, H)    float32  window-standardised targets (forecast steps 1..H)
  series  (N,)      int32    series index (univariate view, as in series_selection.json)
  origin  (N,)      int32    index of the first target value in the series
  sigma   (N,)      float32  sigma used = max(sd_win, c_floor * sd_series)
  raw_in, raw_tgt, mu, sd_win, sd_series  float64  un-normalised values (after log1p) and statistics,
                             so that other floor fractions can be applied without reloading (load(cfg, c))
  lags    (D_IN,)   int32;  c_floor  float32
The rows are in a seeded random order, so the first n rows are a uniform subsample of the windows:
kernel indicators (P1, P2) and kernel models use rows[:2000] (design.KERNEL_INDICATOR_WINDOWS =
selection.KERNEL_TRAIN_WINDOW_CAP).

Window rules (paper Sec. "Input Pipeline"):
  * fitting part only: GIFT-Eval -> series[: len - H*(W+1)] (test windows and the validation window
    removed); dysts -> the first 150 points of the forecast trajectory (Gilpin's fitting window);
    synthetic -> the first 960 - 24 points of each realisation (validation window removed);
  * origins t with t >= min(max_lag, ...) and t + H <= fit length, stride 1; history before t
    padded with the first observed value if shorter than the largest lag;
  * missing history: last observation carried forward (first observed value carried backward);
    windows whose targets contain missing values are dropped (targets are never imputed);
  * log1p for LOG1P_DATASETS before standardisation;
  * mean/std over the last max(max_lag, 2H) points of history; std floored at C_FLOOR x the
    std of the series' fitting part (see constants below);
  * at most TRAIN_WINDOW_CAP windows per configuration, equal share per series, seeded.
Validation windows (tuning only): `python -m qaio.windows validation` -> data/processed/windows_val/
(GIFT-Eval: last horizon window of the training part, one per selected series; synthetic: the window
before the first test window, one per realisation; dysts: the separate training trajectory, fit
windows from its first 150 points (keys fit_*) and one validation window on its last 30).

Run from src/:  python -m qaio.windows [config ...]   (resumable: existing files are skipped)
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qaio.pipeline import D_IN, LOG1P_DATASETS, SIGMA_FLOOR
from qaio.selection import TRAIN_WINDOW_CAP, config_seed

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "windows"
DYSTS_DATA = ROOT / "data" / "raw" / "dysts_data" / "dysts_data" / "data"
DYSTS_FIT = 150
SYNTH_DIR = ROOT / "data" / "processed" / "synthetic"


def fname(config: str) -> Path:
    return OUT / (config.replace("/", "__") + ".npz")


def _fill(x: np.ndarray) -> np.ndarray:
    """LOCF, then first observed value carried backward. All-NaN -> zeros."""
    x = np.asarray(x, dtype=float).copy()
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    x = x[idx]
    first = np.argmax(ok)
    x[:first] = x[first]
    return x


# Normalisation (decided 2026-11-02, see paper Sec. "Transformations and normalisation"):
#   statistics over the last max(max_lag, NORM_SPAN_H_MULT * H) points of history;
#   sigma_used = max(sigma_window, C_FLOOR * sigma_series), sigma_series = std of the series'
#   fitting part (training data only; the same value is used when test windows are scaled).
#   C_FLOOR is the smallest value in C_GRID for which < 1% of training windows (pooled over the
#   primary pool, intermittent datasets excluded) have max|z| > 10 -> `python -m qaio.windows rule`.
NORM_SPAN_H_MULT = 2
C_GRID = (0.1, 0.3, 0.5, 1.0)
C_FLOOR = 0.3
Z_EXTREME = 10.0
RULE_MAX_FRAC = 0.01
INTERMITTENT = {"car_parts"}


def _prepare(raw: np.ndarray, fit_len: int, lags: list[int], H: int, log1p: bool):
    """Fitting part (after log1p), filled history and valid window origins of one series."""
    y = np.asarray(raw[:fit_len], dtype=float)
    if log1p:
        y = np.log1p(np.clip(y, 0, None))  # counts are non-negative; NaN stays NaN
    hist = _fill(y)
    t_min = max(2, min(max(lags), fit_len - H))
    origins = np.arange(t_min, fit_len - H + 1)
    if len(origins) == 0:
        return y, hist, origins
    bad = np.r_[0, np.cumsum(~np.isfinite(y))]
    ok = (bad[origins + H] - bad[origins]) == 0  # no missing target in t .. t+H-1
    return y, hist, origins[ok]


def _windows_at(y, hist, origins, lags, H, span_h_mult: int = NORM_SPAN_H_MULT) -> dict:
    """Un-normalised windows at the given origins. Statistics over the last
    S = max(max_lag, span_h_mult*H) observed points (fewer at the start of a series)."""
    L = max(lags)
    S = max(L, span_h_mult * H)
    m = float(np.mean(hist))
    c1 = np.r_[0.0, np.cumsum(hist - m)]
    c2 = np.r_[0.0, np.cumsum((hist - m) ** 2)]
    lo = np.maximum(origins - S, 0)
    cnt = origins - lo
    s1 = (c1[origins] - c1[lo]) / cnt
    var = np.maximum((c2[origins] - c2[lo]) / cnt - s1 ** 2, 0.0)
    pad = np.concatenate([np.full(L, hist[0]), hist])  # left padding for short histories
    raw_in = np.stack([pad[origins + L - l] for l in lags], axis=1)
    raw_tgt = y[origins[:, None] + np.arange(H)[None, :]]
    return {"raw_in": raw_in, "raw_tgt": raw_tgt, "origin": origins, "mu": s1 + m,
            "sd_win": np.sqrt(var), "sd_series": np.full(len(origins), float(np.std(hist)))}


def series_windows(raw, fit_len, lags, H, log1p, span_h_mult: int = NORM_SPAN_H_MULT):
    """All valid windows of one series' fitting part, un-normalised (None if there are none)."""
    y, hist, origins = _prepare(raw, fit_len, lags, H, log1p)
    if len(origins) == 0:
        return None
    return _windows_at(y, hist, origins, lags, H, span_h_mult)


def normalise(d: dict, c: float = C_FLOOR) -> dict:
    """Z (inputs), X = 2 arctan Z, Y (targets), sigma used, for floor fraction c."""
    sd = np.maximum(np.maximum(d["sd_win"], c * d["sd_series"]), SIGMA_FLOOR).astype(np.float64)
    mu = d["mu"].astype(np.float64)
    Z = (d["raw_in"].astype(np.float64) - mu[:, None]) / sd[:, None]
    Y = (d["raw_tgt"].astype(np.float64) - mu[:, None]) / sd[:, None]
    return {"Z": Z, "X": 2 * np.arctan(Z), "Y": Y, "sigma": sd}


def _quotas(sizes: np.ndarray, cap: int) -> np.ndarray:
    """Equal share per series (water-filling)."""
    if sizes.sum() <= cap:
        return sizes.copy()
    quota = np.zeros_like(sizes)
    remaining, active = cap, sizes > 0
    while remaining > 0 and active.any():
        share = max(1, remaining // active.sum())
        for i in np.where(active)[0]:
            take = min(share, sizes[i] - quota[i], remaining)
            quota[i] += take
            remaining -= take
            if quota[i] >= sizes[i]:
                active[i] = False
            if remaining == 0:
                break
    return quota


FMT_VERSION = 2  # bump when the window rules change; older files are rebuilt
RAW_KEYS = ("raw_in", "raw_tgt", "origin", "mu", "sd_win", "sd_series")


def assemble(config: str, source, lags: list[int], H: int) -> dict:
    """source() yields (series_id, raw values, fit_len, log1p); it is iterated twice
    (count valid windows, then build only the sampled ones)."""
    rng = np.random.default_rng(config_seed(config))
    sizes = np.array([len(_prepare(x, f, lags, H, lg)[2]) for _, x, f, lg in source()])
    quota = _quotas(sizes, TRAIN_WINDOW_CAP)
    parts, sids = [], []
    for (sid, x, f, lg), q in zip(source(), quota):
        if q == 0:
            continue
        y, hist, origins = _prepare(x, f, lags, H, lg)
        if q < len(origins):
            origins = np.sort(rng.choice(origins, size=q, replace=False))
        parts.append(_windows_at(y, hist, origins, lags, H))
        sids.append(np.full(len(origins), sid))
    cat = {k: np.concatenate([d[k] for d in parts]) for k in RAW_KEYS}
    cat["series"] = np.concatenate(sids)
    perm = rng.permutation(len(cat["series"]))
    raw = {k: v[perm] for k, v in cat.items()}
    nrm = normalise(raw, C_FLOOR)
    out = {"Z": nrm["Z"].astype(np.float32), "X": nrm["X"].astype(np.float32),
           "Y": nrm["Y"].astype(np.float32), "sigma": nrm["sigma"].astype(np.float32),
           "series": raw["series"].astype(np.int32), "origin": raw["origin"].astype(np.int32),
           "lags": np.asarray(lags, np.int32), "c_floor": np.float32(C_FLOOR),
           "fmt": np.int32(FMT_VERSION)}
    for k in ("raw_in", "raw_tgt", "mu", "sd_win", "sd_series"):
        out[k] = raw[k].astype(np.float64)
    return out


def load(config: str, c: float | None = None) -> dict:
    """Load a configuration's windows; optionally re-normalise with another floor fraction."""
    d = dict(np.load(fname(config)))
    if c is not None and float(c) != float(d["c_floor"]):
        d.update({k: v for k, v in normalise(d, c).items()})
        d["c_floor"] = np.float32(c)
    return d


# ---------------------------------------------------------------------------------------------
def source_gift(r, selection):
    os.environ.setdefault("GIFT_EVAL", str(ROOT / "data" / "raw" / "gift_eval"))
    from gift_eval.data import Dataset
    probe = Dataset(name=r["source_name"], term=r["term"], to_univariate=False)
    ds = Dataset(name=r["source_name"], term=r["term"], to_univariate=probe.target_dim > 1)
    H, W = int(r["prediction_length"]), int(r["test_windows"])
    log1p = r["config"].split("/")[0] in LOG1P_DATASETS
    chosen = set(selection[r["config"]]["selected"])

    def gen():
        for i, e in enumerate(ds.gluonts_dataset):
            if i in chosen:
                x = np.asarray(e["target"], dtype=float)
                yield i, x, len(x) - H * (W + 1), log1p
    return gen, H


_DYSTS_CACHE: dict = {}


def source_dysts(r):
    noisy = r["config"].endswith("/noisy")
    if noisy not in _DYSTS_CACHE:
        if noisy:
            with gzip.open(ROOT / "data" / "processed" / "dysts_noisy" / "test_univariate_ppp15_obsnoise20.json.gz", "rt") as f:
                _DYSTS_CACHE[noisy] = {k: v["values"] for k, v in json.load(f)["systems"].items()}
        else:
            with gzip.open(DYSTS_DATA / "test_univariate__pts_per_period_15__periods_12.json.gz", "rt") as f:
                _DYSTS_CACHE[noisy] = {k: v["values"] for k, v in json.load(f).items()}
    x = np.asarray(_DYSTS_CACHE[noisy][r["source_name"]], dtype=float)
    return (lambda: iter([(0, x, DYSTS_FIT, False)])), int(r["prediction_length"])


def source_synthetic(r):
    man = json.load(open(SYNTH_DIR / "manifest.json"))
    p = man["protocol"]
    s = next(s for s in man["settings"] if s["name"] == r["config"])
    d = np.load(SYNTH_DIR / s["file"])
    fit_len = p["train_len"] - p["horizon"]
    return (lambda: ((k, d["target"][k], fit_len, False) for k in range(d["target"].shape[0]))), p["horizon"]


def main(only: list[str] | None = None, budget_s: float = 150.0) -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool["in_primary_pool"]]
    pipe = pd.read_csv(ROOT / "data" / "manifest" / "input_pipeline.csv").set_index("config")
    selection = json.load(open(ROOT / "data" / "manifest" / "series_selection.json"))
    done = skipped = 0
    for _, r in pool.iterrows():
        cfg = r["config"]
        if only and cfg not in only:
            continue
        if fname(cfg).exists() and int(dict(np.load(fname(cfg))).get("fmt", 0)) == FMT_VERSION:
            skipped += 1
            continue
        if time.time() - t0 > budget_s:
            break
        lags = ast.literal_eval(pipe.loc[cfg, "lags"])
        assert len(lags) == D_IN
        if r["family"] == "gift_eval":
            src, H = source_gift(r, selection)
        elif r["family"] == "dysts":
            src, H = source_dysts(r)
        else:
            src, H = source_synthetic(r)
        arr = assemble(cfg, src, lags, H)
        np.savez_compressed(fname(cfg), **arr)
        done += 1
        print(f"{cfg:40s} N={len(arr['series']):5d} series={len(np.unique(arr['series'])):4d} "
              f"H={arr['Y'].shape[1]} lags={lags}", flush=True)
    n_total = len(pool) if not only else len(only)
    n_have = len(list(OUT.glob("*.npz")))
    print(f"built {done}, skipped {skipped}, files {n_have}/{n_total}, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------
# Validation windows (for tuning only; paper Sec. "Validation Data")
# ---------------------------------------------------------------------------------------------
VAL_OUT = ROOT / "data" / "processed" / "windows_val"
DYSTS_TRAIN_FILE = DYSTS_DATA / "train_univariate__pts_per_period_15__periods_12.json.gz"
DYSTS_NOISE_FRAC, DYSTS_BASE_SEED, DYSTS_VAL_SEED_OFFSET = 0.20, 20261028, 10_000


def _val_window(x, t_val, lags, H, log1p, sd_series_len):
    """One validation window at origin t_val (targets x[t_val:t_val+H]); statistics from history
    before t_val; sd_series from the first sd_series_len points (training/fitting part only)."""
    y = np.asarray(x[: t_val + H], float)
    if log1p:
        y = np.log1p(np.clip(y, 0, None))
    if t_val < 2 or not np.isfinite(y[t_val:]).any():
        return None
    hist = _fill(y)
    origins = np.array([t_val])
    # missing validation targets are kept as NaN and masked when scoring (as GIFT-Eval masks test
    # targets), so that a commonly missing date (e.g. a holiday) does not remove the window
    d = _windows_at(y, hist, origins, lags, H)
    d["sd_series"] = np.full(1, float(np.std(hist[:sd_series_len])))
    return d


def _pack(parts, sids, lags):
    cat = {k: np.concatenate([d[k] for d in parts]) for k in RAW_KEYS}
    nrm = normalise(cat, C_FLOOR)
    out = {"Z": nrm["Z"].astype(np.float32), "X": nrm["X"].astype(np.float32),
           "Y": nrm["Y"].astype(np.float32), "sigma": nrm["sigma"].astype(np.float32),
           "series": np.asarray(sids, np.int32), "origin": cat["origin"].astype(np.int32),
           "lags": np.asarray(lags, np.int32), "c_floor": np.float32(C_FLOOR)}
    for k in ("raw_in", "raw_tgt", "mu", "sd_win", "sd_series"):
        out[k] = cat[k].astype(np.float64)
    return out


_DYSTS_TRAIN: dict = {}


def dysts_train_trajectory(system: str, noisy: bool) -> np.ndarray | None:
    """Separate dysts training trajectory (180 points). For noisy configurations, observational noise
    is added with the same protocol as the test trajectory (0.2 x sd of the clean training trajectory),
    seeded with DYSTS_BASE_SEED + DYSTS_VAL_SEED_OFFSET + index in sorted(system names)."""
    if not _DYSTS_TRAIN:
        with gzip.open(DYSTS_TRAIN_FILE, "rt") as f:
            _DYSTS_TRAIN.update({k: np.asarray(v["values"], float) for k, v in json.load(f).items()})
    x = _DYSTS_TRAIN.get(system)
    if x is None or not np.all(np.isfinite(x)):
        return None
    if noisy:
        i = sorted(_DYSTS_TRAIN).index(system)
        rng = np.random.default_rng(DYSTS_BASE_SEED + DYSTS_VAL_SEED_OFFSET + i)
        x = x + rng.normal(0.0, DYSTS_NOISE_FRAC * np.std(x), size=x.shape)
    return x


def build_validation(r, lags, selection) -> dict | None:
    cfg = r["config"]
    if r["family"] == "gift_eval":
        src, H = source_gift(r, selection)
        W = int(r["test_windows"])
        parts, sids = [], []
        for sid, x, fit_len, lg in src():
            d = _val_window(x, fit_len, lags, H, lg, fit_len)   # fit_len = len - H*(W+1) = validation origin
            if d is not None:
                parts.append(d); sids.append(sid)
        return _pack(parts, sids, lags) if parts else None
    if r["family"] == "synthetic":
        src, H = source_synthetic(r)
        parts, sids = [], []
        for sid, x, fit_len, _ in src():
            d = _val_window(x, fit_len, lags, H, False, fit_len)
            if d is not None:
                parts.append(d); sids.append(sid)
        return _pack(parts, sids, lags) if parts else None
    # dysts: tune on the separate training trajectory: fit on its first 150 points, validate on the last 30
    H = int(r["prediction_length"])
    x = dysts_train_trajectory(r["source_name"], cfg.endswith("/noisy"))
    fit_len, source = DYSTS_FIT, "train_trajectory"
    if x is None:
        # training trajectory unusable (PiecewiseCircuit: NaNs). Fallback: tune inside the fitting
        # window of the forecast trajectory (fit on its first 120 points, validate on 120..150);
        # the 30-point test window is never touched.
        src, _ = source_dysts(r)
        x = next(iter(src()))[1][:DYSTS_FIT]
        fit_len, source = DYSTS_FIT - H, "fitting_window_fallback"
    val = _val_window(x, fit_len, lags, H, False, fit_len)
    if val is None:
        return None
    out = _pack([val], [0], lags)
    out["val_source"] = np.array(source)
    y, hist, origins = _prepare(x, fit_len, lags, H, False)
    fit = _pack([_windows_at(y, hist, origins, lags, H)], [0] * len(origins), lags)
    out.update({f"fit_{k}": v for k, v in fit.items() if k not in ("lags", "c_floor")})
    return out


def main_validation(only: list[str] | None = None) -> None:
    VAL_OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv")
    pool = pool[pool["in_primary_pool"]]
    pipe = pd.read_csv(ROOT / "data" / "manifest" / "input_pipeline.csv").set_index("config")
    selection = json.load(open(ROOT / "data" / "manifest" / "series_selection.json"))
    missing = []
    for _, r in pool.iterrows():
        cfg = r["config"]
        if only and cfg not in only:
            continue
        lags = ast.literal_eval(pipe.loc[cfg, "lags"])
        out = build_validation(r, lags, selection)
        if out is None:
            missing.append(cfg)
            continue
        np.savez_compressed(VAL_OUT / (cfg.replace("/", "__") + ".npz"), **out)
    print(f"validation windows: {len(pool) - len(missing) if not only else len(only) - len(missing)} configs; none for {missing}")


def checksums() -> None:
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}"
             for p in sorted(OUT.glob("*.npz")) + sorted(VAL_OUT.glob("*.npz"))]
    (ROOT / "data" / "manifest" / "windows_sha256.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} checksums written")


def rule() -> pd.DataFrame:
    """Fraction of training windows with max|z| > Z_EXTREME per floor fraction (training data only)."""
    rows = []
    for p in sorted(OUT.glob("*.npz")):
        cfg = p.stem.replace("__", "/")
        d = dict(np.load(p))
        for c in C_GRID:
            a = np.abs(normalise(d, c)["Y"]).max(1)
            rows.append({"config": cfg, "dataset": cfg.split("/")[0], "c": c, "n": len(a),
                         "n_extreme": int((a > Z_EXTREME).sum()), "max_abs_z": float(a.max())})
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "data" / "manifest" / "normalisation_rule.csv", index=False)
    pooled = t[~t.dataset.isin(INTERMITTENT)].groupby("c")[["n_extreme", "n"]].sum()
    pooled["frac"] = pooled.n_extreme / pooled.n
    print(pooled)
    ok = pooled.index[pooled.frac < RULE_MAX_FRAC]
    print(f"rule: smallest c with pooled frac < {RULE_MAX_FRAC}: {min(ok) if len(ok) else None} (C_FLOOR = {C_FLOOR})")
    return t


if __name__ == "__main__":
    if sys.argv[1:2] == ["rule"]:
        rule()
    elif sys.argv[1:2] == ["validation"]:
        main_validation(sys.argv[2:] or None)
    elif sys.argv[1:2] == ["checksums"]:
        checksums()
    else:
        main(sys.argv[1:] or None)
