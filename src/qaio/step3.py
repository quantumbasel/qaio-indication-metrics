"""Step 3 runner: tune, fit and score every model on the pre-registered sample (resumable, parallel).

Protocol (paper Secs. "Input Pipeline", "Validation Data", "Statistical Analysis Plan"; docs/design_proposal.md §4):
  * sample: data/manifest/step3_sample.csv (188 configurations; qaio.step3_sample);
  * every trainable model, quantum or classical, gets N_TRIALS hyperparameter trials (full grid if smaller,
    else a seeded random sample). Selection criterion in standardised units (missing targets masked):
    closed-form models -> blocked 5-fold cross-validation within the tuning windows (contiguous time
    blocks per series, gap H); gradient-trained models (M1, MLP twins, LightGBM) -> validation MSE;
    M1 and the MLP twins early-stop on the most recent 10% of each series' tuning windows (gap H) and are
    then refitted on all windows for the number of epochs found (batch 200; epochs recorded);
  * tuning data: GIFT-Eval / synthetic -> training windows, validated on the validation windows;
    dysts -> windows of the separate training trajectory (fit_*), validated on its last 30 points;
  * validation error for choosing each side's best model (A1): the selected setting fitted on the tuning
    windows only, scored on the validation windows with the GIFT-Eval call (MASE), BEFORE the refit;
  * final fit with the selected setting: GIFT-Eval / synthetic -> validation + training windows (kernel
    models: first 2000 of these, i.e. all validation windows and a uniform subsample of the training
    windows); dysts -> the fitting window of the forecast trajectory;
  * statistical members of C_cap (Seasonal Naive, AutoETS, AutoARIMA): run on the same validation and test
    windows of the selected series (last 1000 points of history);
  * test forecasts are produced window by window from the history before each test origin, with the
    same normalisation rule (sigma floor relative to the series' training std), de-standardised,
    expm1 for log1p datasets (clipped at 0), and scored with exactly the GIFT-Eval evaluation call
    (qaio.classical.evaluate: MASE, CRPS, sMAPE, MSE, MAE; seasonality as in Step 1).
  * each result records the commit, uncommitted changes and the freeze-tag commit (provenance());
    a failure (every trial, final fit or scoring) is recorded and the run moves on;
  * for the hardware models (per-qubit M1, M3) the hardware setting (best trial within 30 two-qubit
    gates) is fitted on the final-fit windows and saved as <cfg>.hw.pkl, for the hardware arm (qaio.qpu).

Guard: only the statistical models may run before the git tag `prereg-frozen` exists; all other models
need the tag, no uncommitted changes to the frozen paths (design.FROZEN_PATHS) and no committed changes to
them since the tag (otherwise --deviation "what and why", recorded). Paper, docs and results may change. `timing` uses random inputs and targets; `dryrun` uses real inputs with
noise targets, classical models only.

Run from src/ (native Mac .venv):
  python -m qaio.step3 check [config ...]                     # pipeline check with the naive forecast
  python -m qaio.step3 timing [model ...]                     # cost estimate on dummy data
  python -m qaio.step3 dryrun linear_on_lags --configs ...    # end-to-end with noise targets
  python -m qaio.step3 run statistical --workers 10           # allowed before the freeze, but redone by
                                                              # `run all` (results without the tag are not "done")
  python -m qaio.step3 run all --workers 10                   # after the freeze
  python -m qaio.step3 collect                                # -> data/results/step3/results.csv
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qaio.classical_refs import MATCHED_TWINS, MODELS as CLASSICAL, sample_trials
from qaio.pipeline import LOG1P_DATASETS, SIGMA_FLOOR
from qaio.quantum_models import MODELS as QUANTUM
from qaio.selection import config_seed
from qaio.windows import C_FLOOR, NORM_SPAN_H_MULT, ROOT, VAL_OUT, _fill, fname, load

N_TRIALS = 24
RESULTS = ROOT / "data" / "results" / "step3"
ALL_MODELS = {**CLASSICAL, **MATCHED_TWINS, **QUANTUM}
FREEZE_TAG = "prereg-frozen"


def frozen() -> bool:
    out = subprocess.run(["git", "-C", str(ROOT), "tag", "-l", FREEZE_TAG], capture_output=True, text=True)
    return out.stdout.strip() == FREEZE_TAG


def trial_seed(config: str, model: str) -> int:
    return (config_seed(config) + int(hashlib.sha256(model.encode()).hexdigest()[:8], 16)) % 2 ** 32


def masked_mse(P: np.ndarray, Y: np.ndarray) -> float:
    m = np.isfinite(Y)
    return float(np.mean((P[m] - Y[m]) ** 2))


# ---------------------------------------------------------------------------------------------
# tuning and final fit
# ---------------------------------------------------------------------------------------------
# Models whose fit is closed-form (a linear solve) or nearly so: tuned by blocked K-fold cross-validation
# within the training windows (decided 2026-11-12), because the validation sets are tiny for some
# families (dysts: 1 window, synthetic: 5). Gradient-trained models (M1, the MLP twins, LightGBM) keep
# the validation split, since K-fold would multiply their cost by K. Each quantum model and its twin
# are tuned the same way.
GRADIENT_TRAINED = {"M1_reupload_per_qubit", "M1_reupload_entangling", "twin_M1_MLP21",
                    "matched_twin_M1_MLP21", "LightGBM"}
CV_FOLDS = 5


def tuning_data(cfg: str, family: str) -> dict:
    """Tuning windows (Xt, Yt with series/origin), validation windows (Xv, Yv) and final-fit windows
    (Xf, Yf with series_f/origin_f).

    Final-fit order (decided 2026-11-19): validation windows first, then the training windows (stored in
    a seeded random order). Kernel models keep the first KERNEL_CAP = 2000 rows, so they always see the
    validation windows, the most recent data, and a uniform subsample of the training windows."""
    tr = load(cfg)
    va = dict(np.load(VAL_OUT / (cfg.replace("/", "__") + ".npz")))
    if family == "dysts":   # tune on the separate training trajectory
        t = {"X": va["fit_X"], "Y": va["fit_Y"], "series": va["fit_series"], "origin": va["fit_origin"]}
        Xf, Yf = tr["X"].astype(float), tr["Y"].astype(float)
        sf, of = tr["series"], tr["origin"]
    else:
        t = {"X": tr["X"], "Y": tr["Y"], "series": tr["series"], "origin": tr["origin"]}
        ok = np.isfinite(va["Y"]).all(1)
        Xf = np.concatenate([va["X"][ok].astype(float), tr["X"].astype(float)])
        Yf = np.concatenate([va["Y"][ok].astype(float), tr["Y"].astype(float)])
        sf = np.concatenate([va["series"][ok], tr["series"]])
        of = np.concatenate([va["origin"][ok], tr["origin"]])
    return {"Xt": t["X"].astype(float), "Yt": t["Y"].astype(float), "series": t["series"], "origin": t["origin"],
            "Xv": va["X"].astype(float), "Yv": va["Y"].astype(float), "Xf": Xf, "Yf": Yf,
            "series_f": sf, "origin_f": of}


# Early stopping of M1 and the MLP twins (decided 2026-11-19): the most recent 10% of each series'
# windows, with a gap of H, instead of a random 10% (neighbouring windows overlap, so a random hold-out
# is nearly a copy of the training set and would rarely stop training). The validation windows are not
# used for stopping, because they select the hyperparameters and each side's best model.
EARLY_STOPPED = {"M1_reupload_per_qubit", "M1_reupload_entangling", "twin_M1_MLP21", "matched_twin_M1_MLP21"}
EARLY_STOP_FRAC = 0.1


def early_stop_split(series: np.ndarray, origin: np.ndarray, H: int, frac: float = EARLY_STOP_FRAC):
    """(fit_idx, stop_idx). Per series, the ceil(frac * n) windows with the latest origins are held out;
    windows whose target range [o, o + H) overlaps the first held-out target range are dropped from
    fitting. Fallback, as for the CV folds: if fewer than half of the windows remain for fitting and there
    are at least 10 series, a seeded 10% of whole series is held out instead (no gap needed)."""
    series, origin = np.asarray(series), np.asarray(origin)
    fit, stop = [], []
    for s in np.unique(series):
        idx = np.where(series == s)[0]
        idx = idx[np.argsort(origin[idx], kind="stable")]
        k = max(1, int(np.ceil(frac * len(idx))))
        held = idx[len(idx) - k:]
        o0 = origin[held].min()
        stop.append(held)
        fit.append(idx[: len(idx) - k][origin[idx[: len(idx) - k]] <= o0 - H])
    fit, stop = np.concatenate(fit), np.concatenate(stop)
    uniq = np.unique(series)
    if len(fit) < 0.5 * len(series) and len(uniq) >= 10:
        held = np.random.default_rng(0).permutation(uniq)[: max(1, int(np.ceil(frac * len(uniq))))]
        m = np.isin(series, held)
        return np.where(~m)[0], np.where(m)[0]
    if len(fit) == 0:
        raise ValueError("early_stop_split: no windows left for fitting")
    return np.sort(fit), np.sort(stop)


def _fit(model: str, X, Y, series, origin, hp: dict, epochs: int | None = None):
    """Fit one setting. Early-stopped models (M1, MLP twins): with epochs=None, train on the windows outside
    the early-stopping split and stop on it (tuning trials); with epochs=k, train exactly k epochs on all
    windows (decided 2026-11-19, third review: the refit after early stopping, so these models are not
    trained on ~10-40% fewer windows than the others)."""
    fit, _ = ALL_MODELS[model]
    if model in EARLY_STOPPED:
        if epochs is not None:
            return fit(X, Y, fixed_epochs=int(epochs), **hp)
        a, b = early_stop_split(series, origin, Y.shape[1])
        return fit(X[a], Y[a], X_val=X[b], Y_val=Y[b], **hp)
    return fit(X, Y, **hp)


def _epochs(m) -> int | None:
    info = getattr(m, "train_info", None)
    return max(1, int(info["best_epoch"])) if info else None


MIN_FOLD_TRAIN_FRAC = 0.1   # fallback trigger, see blocked_folds (decided 2026-11-18)
MIN_FOLD_TRAIN_ABS = 50


def blocked_folds(series: np.ndarray, origin: np.ndarray, H: int, k: int = CV_FOLDS):
    """K folds of contiguous time blocks within each series; training windows whose target range could
    overlap a held-out window's target range (origin within H of the block) are dropped from that fold's
    training set. Returns a list of (train_idx, test_idx).

    Fallback (2026-11-18): when the series are too short for this (some fold keeps fewer than
    max(50, 10% of the windows) for training; e.g. car parts: 300 series x 4 windows, H = 12, so the gap
    removes every other window of a series) and there are at least k series, whole series are held out
    instead (series assigned to k folds in a fixed seeded order). Series are separate time series, so
    holding out whole series needs no gap. With fewer than k series (dysts: one trajectory) the time
    blocks are kept."""
    folds = _time_blocked_folds(series, origin, H, k)
    uniq = np.unique(series)
    need = max(MIN_FOLD_TRAIN_ABS, MIN_FOLD_TRAIN_FRAC * len(origin))
    if (not folds or min(len(tr) for tr, _ in folds) < need) and len(uniq) >= k:
        assign = dict(zip(np.random.default_rng(0).permutation(uniq), np.arange(len(uniq)) % k))
        fold = np.array([assign[s] for s in series])
        return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]
    return folds


def _time_blocked_folds(series: np.ndarray, origin: np.ndarray, H: int, k: int = CV_FOLDS):
    fold = np.empty(len(origin), dtype=int)
    for s in np.unique(series):
        idx = np.where(series == s)[0]
        ranks = np.argsort(np.argsort(origin[idx]))
        fold[idx] = np.minimum(ranks * k // max(len(idx), 1), k - 1)
    out = []
    for f in range(k):
        test = np.where(fold == f)[0]
        if len(test) == 0:
            continue
        keep = np.ones(len(origin), bool)
        keep[test] = False
        for s in np.unique(series[test]):
            m = series == s
            lo, hi = origin[test][series[test] == s].min(), origin[test][series[test] == s].max()
            keep &= ~(m & (origin > lo - H) & (origin < hi + H))
        out.append((np.where(keep)[0], test))
    return out


class AllTrialsFailed(RuntimeError):
    def __init__(self, log):
        super().__init__("every tuning trial failed")
        self.log = log


def tune_and_fit(model: str, d: dict, seed: int, n_trials: int = N_TRIALS):
    """Equal trial budget for every model; selection criterion: blocked K-fold CV MSE within the tuning
    windows (closed-form models) or validation MSE (gradient-trained models).

    Returns (final, tuned, hp, log, secs_final_fit):
      tuned - the selected setting fitted on the tuning windows only. Its error on the validation windows
              selects each side's best model (A1, decided 2026-11-18); it must be computed before the
              refit, because for GIFT-Eval and synthetic data the refit includes the validation windows.
      final - the selected setting refitted on the final-fit windows (scored on the test windows)."""
    _, grid = ALL_MODELS[model]
    use_cv = model not in GRADIENT_TRAINED
    folds = blocked_folds(d["series"], d["origin"], d["Yt"].shape[1]) if use_cv else None
    # closed-form models (decided 2026-11-21): the ridge penalty is not sampled; every trial evaluates all
    # its values in the same folds (features / kernel computed once) and keeps the best, so the 24 trials
    # cover the other hyperparameters
    lams = tuple(grid["lam"]) if use_cv and "lam" in grid else None
    sgrid = {k: v for k, v in grid.items() if k != "lam"} if lams else grid
    log, best_model, best_v = [], None, np.inf
    for i, hp in enumerate(sample_trials(sgrid, n_trials, seed)):
        if model in EARLY_STOPPED and "seed" not in grid:
            # a different initialisation per trial (decided 2026-11-21): the 24 trials then also explore
            # starting points, at no extra cost; the selected trial's seed is reused for the refits
            hp = {**hp, "seed": i}
        t0 = time.time()
        try:
            if use_cv and lams:
                E = np.array([[masked_mse(m.predict(d["Xt"][te]), d["Yt"][te]) for m in
                               _fit(model, d["Xt"][tr], d["Yt"][tr], d["series"][tr], d["origin"][tr],
                                    {**hp, "lam": lams})] for tr, te in folds])       # folds x penalties
                cv = E.mean(0)
                k = int(np.argmin(np.where(np.isfinite(cv), cv, np.inf)))
                v = float(cv[k]) if np.isfinite(cv[k]) else np.inf
                hp = {**hp, "lam": lams[k], "_cv_by_lam": [float(x) for x in cv]}
            elif use_cv:
                errs = [masked_mse(_fit(model, d["Xt"][tr], d["Yt"][tr], d["series"][tr], d["origin"][tr], hp)
                                   .predict(d["Xt"][te]), d["Yt"][te]) for tr, te in folds]
                v = float(np.mean(errs))
            else:
                mdl = _fit(model, d["Xt"], d["Yt"], d["series"], d["origin"], hp)
                v = masked_mse(mdl.predict(d["Xv"]), d["Yv"])
                if getattr(mdl, "train_info", None):
                    hp = {**hp, "_train_info": mdl.train_info}
                if np.isfinite(v) and v < best_v:
                    best_model, best_v = mdl, v
        except Exception as e:  # noqa: BLE001 - a failing setting is recorded and skipped
            v = np.inf
            hp = {**hp, "_error": f"{type(e).__name__}: {str(e)[:200]}"}
        log.append({"hp": hp, "score": v, "criterion": "blocked_cv" if use_cv else "validation",
                    "secs": round(time.time() - t0, 3)})
    ok = [t for t in log if np.isfinite(t["score"])]
    if not ok:
        raise AllTrialsFailed(log)
    best = min(ok, key=lambda t: t["score"])
    hp = {k: v for k, v in best["hp"].items() if not k.startswith("_")}
    if model in EARLY_STOPPED:
        # early stopping (on the selected trial) fixed the number of epochs; refit on all windows
        ep = _epochs(best_model)
        tuned = _fit(model, d["Xt"], d["Yt"], d["series"], d["origin"], hp, epochs=ep)
        tuned.early_stopping_info = best_model.train_info
        t0 = time.time()
        final = _fit(model, d["Xf"], d["Yf"], d["series_f"], d["origin_f"], hp, epochs=ep)
        return final, tuned, hp, log, time.time() - t0
    tuned = best_model if not use_cv else _fit(model, d["Xt"], d["Yt"], d["series"], d["origin"], hp)
    t0 = time.time()
    final = _fit(model, d["Xf"], d["Yf"], d["series_f"], d["origin_f"], hp)
    return final, tuned, hp, log, time.time() - t0


# ---------------------------------------------------------------------------------------------
# test forecasts through the GIFT-Eval evaluation path
# ---------------------------------------------------------------------------------------------
def window_inputs(history: np.ndarray, lags, H, log1p: bool, sd_series: float, c: float = C_FLOOR):
    """Encoded inputs and (mu, sigma) for one forecast from the history before the origin."""
    y = np.asarray(history, float)
    if log1p:
        y = np.log1p(np.clip(y, 0, None))
    hist = _fill(y)
    L, t = max(lags), len(hist)
    S = max(L, NORM_SPAN_H_MULT * H)
    span = hist[max(0, t - S):t]
    mu, sd = float(span.mean()), float(span.std())
    sd = max(sd, c * sd_series, SIGMA_FLOOR)
    pad = np.concatenate([np.full(L, hist[0]), hist])
    z = np.array([(pad[t + L - l] - mu) / sd for l in lags])
    return 2 * np.arctan(z), mu, sd


class WindowPredictor:
    """gluonts-style predictor wrapping a fitted model (point forecast as a single sample)."""

    def __init__(self, model, lags, H, log1p, sd_series: dict, freq_start_key="start"):
        self.model, self.lags, self.H, self.log1p, self.sd_series = model, lags, H, log1p, sd_series
        self.prediction_length = H

    def predict(self, dataset, **kwargs):
        from gluonts.model.forecast import SampleForecast
        entries = list(dataset)
        X, stats = [], []
        for e in entries:
            x, mu, sd = window_inputs(e["target"], self.lags, self.H, self.log1p, self.sd_series[e["item_id"]])
            X.append(x); stats.append((mu, sd))
        P = self.model.predict(np.asarray(X))
        for e, p, (mu, sd) in zip(entries, P, stats):
            f = mu + sd * p
            if self.log1p:
                f = np.clip(np.expm1(f), 0, None)
            yield SampleForecast(samples=f[None, :], start_date=e["start"] + len(e["target"]), item_id=e["item_id"])


_SERIES_CACHE: dict = {}


def _series(r, selection):
    """Full series of one configuration as gluonts entries: (entries, H, W, season_length m, log1p).
    Cached for the last configuration, so a job loads its dataset once (not once per split)."""
    key = r["config"]
    if key not in _SERIES_CACHE:
        _SERIES_CACHE.clear()
        _SERIES_CACHE[key] = _load_series(r, selection)
    return _SERIES_CACHE[key]


def _load_series(r, selection):
    cfg, fam = r["config"], r["family"]
    if fam == "gift_eval":
        os.environ.setdefault("GIFT_EVAL", str(ROOT / "data" / "raw" / "gift_eval"))
        from gift_eval.data import Dataset
        from gluonts.time_feature import get_seasonality
        probe = Dataset(name=r["source_name"], term=r["term"], to_univariate=False)
        ds = Dataset(name=r["source_name"], term=r["term"], to_univariate=probe.target_dim > 1)
        chosen = set(selection[cfg]["selected"])
        entries = [e for i, e in enumerate(ds.gluonts_dataset) if i in chosen]
        return (entries, ds.prediction_length, ds.windows, get_seasonality(ds.freq),
                cfg.split("/")[0] in LOG1P_DATASETS)
    H = int(r["prediction_length"])
    if fam == "synthetic":
        from qaio.windows import SYNTH_DIR
        man = json.load(open(SYNTH_DIR / "manifest.json"))
        p = man["protocol"]
        s = next(s for s in man["settings"] if s["name"] == cfg)
        d = np.load(SYNTH_DIR / s["file"])
        start = pd.Period(p["start"], freq=p["freq"])
        entries = [{"item_id": f"{cfg}_{k}", "start": start, "target": d["target"][k]} for k in range(len(d["target"]))]
        return entries, H, p["n_windows"], 24, False
    from qaio.windows import DYSTS_FIT, source_dysts
    src, _ = source_dysts(r)
    x = next(iter(src()))[1][:DYSTS_FIT + H]
    return [{"item_id": r["config"], "start": pd.Period("2000-01-01 00:00", freq="h"), "target": x}], H, 1, 15, False


def _instances(entries, H, W, fam, fit_len_of, log1p):
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    if fam != "gift_eval":
        entries = ListDataset(entries, freq="h")
    sd_series = {}
    for e in entries:
        x = np.asarray(e["target"], float)
        fit_len = fit_len_of(len(x))
        y = np.log1p(np.clip(x[:fit_len], 0, None)) if log1p else x[:fit_len]
        sd_series[e["item_id"]] = float(np.std(_fill(y)))
    _, tmpl = split(entries, offset=-H * W)
    return tmpl.generate_instances(prediction_length=H, windows=W, distance=H), sd_series


def test_setup(r, selection, lags):
    """(test_data, season_length, sd_series by item_id, log1p, H) for one configuration."""
    entries, H, W, m, log1p = _series(r, selection)
    fam = r["family"]
    # training (fitting) part: everything before the validation and test windows; dysts: first 150 points
    fit_len_of = (lambda n: n - H) if fam == "dysts" else (lambda n: n - H * (W + 1))
    data, sd_series = _instances(entries, H, W, fam, fit_len_of, log1p)
    return data, m, sd_series, log1p, H


def val_setup(r, selection, lags):
    """(validation_data, season_length, sd_series, log1p, H): the validation windows of qaio.windows
    (build_validation) as a gluonts dataset, scored with the same GIFT-Eval call as the test windows.
    GIFT-Eval / synthetic: the series cut before the test windows, one window of length H at its end.
    dysts: the separate training trajectory, fitted on its first 150 points and validated on the next 30
    (fallback for an unusable training trajectory: the fitting window of the forecast trajectory)."""
    entries, H, W, m, log1p = _series(r, selection)
    fam = r["family"]
    if fam == "dysts":
        from qaio.windows import DYSTS_FIT, dysts_train_trajectory
        x = dysts_train_trajectory(r["source_name"], r["config"].endswith("/noisy"))
        fit_len = DYSTS_FIT
        if x is None:
            x, fit_len = np.asarray(entries[0]["target"], float)[:DYSTS_FIT], DYSTS_FIT - H
        cut = [{**entries[0], "target": np.asarray(x, float)[:fit_len + H]}]
        data, sd_series = _instances(cut, H, 1, fam, lambda n: n - H, log1p)
        return data, m, sd_series, log1p, H
    cut = [{**e, "target": np.asarray(e["target"])[: len(e["target"]) - H * W]} for e in entries]
    data, sd_series = _instances(cut, H, 1, fam, lambda n: n - H, log1p)
    return data, m, sd_series, log1p, H


class Recording:
    """Wraps a gluonts predictor and keeps every point forecast (median) it yields, for saving."""

    def __init__(self, inner):
        self.inner, self.prediction_length = inner, inner.prediction_length
        self.items, self.starts, self.forecasts = [], [], []

    def predict(self, dataset, **kwargs):
        for f in self.inner.predict(dataset, **kwargs):
            self.items.append(str(f.item_id))
            self.starts.append(str(f.start_date))
            self.forecasts.append(np.asarray(f.quantile(0.5), float))
            yield f


# ---------------------------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------------------------
SAMPLE = ROOT / "data" / "manifest" / "step3_sample.csv"
FAMILY_OF_POOL = {"gift_eval": "real_world", "dysts": "chaotic", "synthetic": "synthetic"}
# Statistical members of C_cap (design.CLASSICAL_REFERENCE_CAP), run by us on the selected series through
# the GIFT-Eval evaluation code, on the validation and the test windows (decided 2026-11-19). History
# limited to the last 1000 points, as for the GIFT-Eval statistical baselines; AutoARIMA searches seasonal
# models only for season lengths up to 15 (dysts: 15; synthetic and sub-daily GIFT-Eval data: non-seasonal,
# as already for the synthetic baselines; the seasonal search with m >= 24 takes ~10 s or more per window).
STATISTICAL = ("Seasonal_Naive", "Auto_ETS", "Auto_ARIMA")
# Reference forecast, not a member of C_cap (decided 2026-11-19, fourth review): the window mean (zero in
# standardised units, i.e. the normalisation mean of each window), the "mean-forecast floor" of the
# which-side analysis and of the dysts signal filter. No tuning; allowed before the freeze.
REFERENCE = ("Window_Mean",)


class _WindowMean:
    def __init__(self, H):
        self.H = H

    def predict(self, X):
        return np.zeros((len(X), self.H))
STAT_CONTEXT = 1000
ARIMA_MAX_SEASONAL_M = 15
STUDY_MODELS = [*QUANTUM, *CLASSICAL, *MATCHED_TWINS, *STATISTICAL, *REFERENCE]
SAVE_MODELS = set(QUANTUM)     # pickled (final and tuned)
from qaio.quantum_models import HARDWARE_MODELS  # noqa: E402  (M1 per-qubit, M3): hardware setting saved too
GROUPS = {"quantum": list(QUANTUM), "classical": [*CLASSICAL, *STATISTICAL], "twins": list(MATCHED_TWINS),
          "statistical": [*STATISTICAL, *REFERENCE], "all": STUDY_MODELS}
COST_WEIGHT = {"M1_reupload_per_qubit": 100, "M1_reupload_entangling": 100, "twin_M1_MLP21": 10,
               "matched_twin_M1_MLP21": 10, "LightGBM": 10, "Auto_ARIMA": 5, "M2_projected_kernel": 5,
               "twin_M2_rbf_krr": 5, "matched_twin_M2_rbf_krr": 5, "integer_grid_tensor_fourier_surrogate": 5,
               "M4_recurrent_qrc": 3, "M3_qelm": 3}


def verify_data() -> list[str]:
    from qaio.integrity import verify_data as _verify
    return _verify()


def job_cost(model: str, cfg: str) -> float:
    """Rough relative cost for scheduling: trainable models scale with the training windows, statistical
    models with the number of validation + test windows they forecast (one fit each) and the season
    length (AutoETS / AutoARIMA)."""
    if model in REFERENCE:
        return 0.001
    if model in STATISTICAL:
        r = pool_row(cfg)
        sel = _context()["selection"].get(cfg)
        n_series = len(sel["selected"]) if sel else (5 if r["family"] == "synthetic" else 1)
        W = 10 if r["family"] == "synthetic" else (1 if r["family"] == "dysts" else int(r["test_windows"]))
        m = float(r.get("season_length") or 1) if r["family"] == "gift_eval" else 1.0
        per = {"Seasonal_Naive": 0.01, "Auto_ETS": 0.3 + 0.01 * m, "Auto_ARIMA": 0.5}[model]
        return n_series * (W + 1) * per
    return COST_WEIGHT.get(model, 1) * len(np.load(fname(cfg))["series"])


def provenance() -> dict:
    """Code state that produced a result: commit, uncommitted changes and whether the frozen paths
    (design.FROZEN_PATHS: code, configs, manifests, indicators, env) differ from the freeze tag. The paper,
    docs and results may change after the tag without affecting this."""
    from qaio.design import FROZEN_PATHS

    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    dirty = [ln[3:] for ln in git("status", "--porcelain", "--", *FROZEN_PATHS).stdout.rstrip("\n").splitlines()
             if ln[3:]]
    is_frozen = frozen()
    tag = git("rev-list", "-n", "1", FREEZE_TAG).stdout.strip() if is_frozen else None
    changed = (git("diff", "--quiet", FREEZE_TAG, "HEAD", "--", *FROZEN_PATHS).returncode != 0) if is_frozen else None
    return {"commit": git("rev-parse", "HEAD").stdout.strip(), "dirty": dirty, "frozen": is_frozen,
            "tag_commit": tag, "frozen_paths_changed_since_tag": changed, "python": sys.version.split()[0]}


_CACHE: dict = {}


def _context():
    if not _CACHE:
        pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv").set_index("config")
        _CACHE["pool"] = pool
        _CACHE["pipe"] = pd.read_csv(ROOT / "data" / "manifest" / "input_pipeline.csv").set_index("config")
        _CACHE["selection"] = json.load(open(ROOT / "data" / "manifest" / "series_selection.json"))
    return _CACHE


def pool_row(cfg: str) -> pd.Series:
    r = _context()["pool"].loc[cfg].copy()
    r["config"] = cfg
    return r


def sample_configs() -> list[str]:
    """The pre-registered Step-3 sample (qaio.step3_sample): 188 configurations."""
    return pd.read_csv(SAMPLE)["config"].tolist()


def filled(predictor):
    """Missing values in the history filled as in the input pipeline (last observation carried forward,
    leading gaps backward; qaio.windows._fill) before a statistical model sees it: statsforecast returns
    NaN forecasts otherwise, which the GIFT-Eval call rejects. Same rule as for every other model."""
    orig = predictor.predict_item

    def predict_item(entry):
        e = dict(entry)
        e["target"] = _fill(np.asarray(entry["target"], float))
        return orig(e)
    predictor.predict_item = predict_item
    return predictor


def stat_predictor(name: str, H: int, m: int):
    from qaio.classical import MODELS as STAT, truncated
    mm = m if (name != "Auto_ARIMA" or m <= ARIMA_MAX_SEASONAL_M) else 1
    return filled(truncated(STAT[name](H, mm), STAT_CONTEXT)), mm


def save_hardware_model(model: str, cfg: str, d: dict, log: list, hp: dict, final) -> dict:
    """The setting run on hardware (decided 2026-11-12): the best tuning trial whose circuit has at most
    HARDWARE_MAX_2Q two-qubit gates (quantum_models.hardware_setting), fitted on the final-fit windows like
    the selected model. Done here, inside Step 3, so the hardware arm never needs to retrain a model after
    the main run. Saved as <cfg>.hw.pkl; never raises (a failure is recorded)."""
    import cloudpickle
    from qaio.quantum_models import hardware_setting, two_qubit_gates
    try:
        hw_hp = hardware_setting(model, log)
        same = hw_hp == hp
        if same:
            hw = final
        elif model in EARLY_STOPPED:   # as for the selected setting: early stopping on tuning windows, refit
            es = _fit(model, d["Xt"], d["Yt"], d["series"], d["origin"], hw_hp)
            hw = _fit(model, d["Xf"], d["Yf"], d["series_f"], d["origin_f"], hw_hp, epochs=_epochs(es))
        else:
            hw = _fit(model, d["Xf"], d["Yf"], d["series_f"], d["origin_f"], hw_hp)
        with open(result_path(model, cfg, ".hw.pkl"), "wb") as fh:
            cloudpickle.dump({"final": hw, "hp": hw_hp, "same_as_selected": same,
                              "two_qubit_gates": two_qubit_gates(model, hw_hp)}, fh)
        return {"hp": hw_hp, "same_as_selected": same, "two_qubit_gates": two_qubit_gates(model, hw_hp)}
    except Exception as e:  # noqa: BLE001 - recorded; hardware arm reports it
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def result_path(model: str, cfg: str, ext: str = ".json") -> Path:
    return RESULTS / model / (cfg.replace("/", "__") + ext)


def run_one(job) -> dict:
    """Tune, fit and score one model on one configuration; never raises. Writes
    data/results/step3/<model>/<cfg>.json (status ok | all_trials_failed | failed), .npz (validation and
    test point forecasts) and, for quantum models, .pkl (tuned and final model)."""
    import traceback

    import cloudpickle   # models hold closures (feature maps); plain pickle cannot store them
    from qaio.classical import evaluate
    model, cfg, prov = job
    t0 = time.time()
    r = pool_row(cfg)
    ctx = _context()
    rec = {"model": model, "config": cfg, "family": FAMILY_OF_POOL[r["family"]], "provenance": prov}
    try:
        lags = ast.literal_eval(ctx["pipe"].loc[cfg, "lags"])
        vdata, m, sd_v, log1p, H = val_setup(r, ctx["selection"], lags)
        tdata, m_t, sd_t, _, _ = test_setup(r, ctx["selection"], lags)
        assert m == m_t
        if model in REFERENCE:
            rv = Recording(WindowPredictor(_WindowMean(H), lags, H, log1p, sd_v))
            rt = Recording(WindowPredictor(_WindowMean(H), lags, H, log1p, sd_t))
            rec["hp"] = {}
        elif model in STATISTICAL:
            pv, mm = stat_predictor(model, H, m)
            pt, _ = stat_predictor(model, H, m)
            rv, rt = Recording(pv), Recording(pt)
            rec["hp"] = {"season_length": mm, "context": STAT_CONTEXT}
        else:
            d = tuning_data(cfg, r["family"])
            if os.environ.get("QAIO_STEP3_DRY") == "1":      # dry_run: noise targets, nothing learnt
                g = np.random.default_rng(0)
                for k in ("Yt", "Yv", "Yf"):
                    d[k] = g.normal(size=d[k].shape)
            n_tr = int(os.environ.get("QAIO_STEP3_DRY_TRIALS", N_TRIALS)) if os.environ.get("QAIO_STEP3_DRY") == "1" else N_TRIALS
            final, tuned, hp, log, t_fit = tune_and_fit(model, d, trial_seed(cfg, model), n_tr)
            rv = Recording(WindowPredictor(tuned, lags, H, log1p, sd_v))
            rt = Recording(WindowPredictor(final, lags, H, log1p, sd_t))
            if model in EARLY_STOPPED:      # training length (cannot be recovered after the run)
                infos = [t["hp"].get("_train_info") for t in log if isinstance(t["hp"].get("_train_info"), dict)]
                rec["share_trials_at_epoch_cap"] = (float(np.mean([not i["stopped_early"] for i in infos]))
                                                    if infos else None)
                rec["training"] = {"early_stopping": getattr(tuned, "early_stopping_info", None),
                                   "tuned_refit": getattr(tuned, "train_info", None),
                                   "final_refit": getattr(final, "train_info", None)}
            rec.update({"hp": hp, "trials": log, "val_mse_std": masked_mse(tuned.predict(d["Xv"]), d["Yv"]),
                        "n_tune": len(d["Xt"]), "n_val": len(d["Xv"]), "n_final": len(d["Xf"]),
                        "secs_final_fit": round(t_fit, 1)})
            if model in ("M3_qelm", "M4_recurrent_qrc"):
                # concentration diagnostic (decided 2026-11-21): mean over the readout features of their
                # standard deviation across the final-fit windows (Dao et al. 2026: "variability")
                rec["feature_spread"] = float(np.mean(final.feat(d["Xf"][:2000]).std(0)))
            if model in SAVE_MODELS:
                with open(result_path(model, cfg, ".pkl"), "wb") as fh:
                    cloudpickle.dump({"final": final, "tuned": tuned, "hp": hp}, fh)
            if model in HARDWARE_MODELS:
                rec["hardware"] = save_hardware_model(model, cfg, d, log, hp, final)
        rec["val_metrics"] = evaluate(rv, vdata, m)
        rec["test_metrics"] = evaluate(rt, tdata, m)
        np.savez_compressed(result_path(model, cfg, ".npz"),
                            val_items=np.array(rv.items), val_starts=np.array(rv.starts),
                            val_forecast=np.array(rv.forecasts), test_items=np.array(rt.items),
                            test_starts=np.array(rt.starts), test_forecast=np.array(rt.forecasts))
        rec["status"] = "ok"
    except AllTrialsFailed as e:
        rec.update({"status": "all_trials_failed", "trials": e.log})
    except Exception:  # noqa: BLE001 - recorded; the configuration is excluded for this model (paper)
        rec.update({"status": "failed", "error": traceback.format_exc()[-3000:]})
    rec["secs_total"] = round(time.time() - t0, 1)
    out = result_path(model, cfg)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, default=str, indent=1))
    tmp.replace(out)
    return {k: rec.get(k) for k in ("model", "config", "status", "secs_total")} | {
        "val_MASE": (rec.get("val_metrics") or {}).get("MASE"), "test_MASE": (rec.get("test_metrics") or {}).get("MASE")}


def _status(model: str, cfg: str) -> str | None:
    p = result_path(model, cfg)
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    # a result produced before the freeze tag existed (e.g. a pre-freeze statistical run) is not "done":
    # the study's results must all come from the frozen code (ninth review, 2026-11-21)
    if not (rec.get("provenance") or {}).get("tag_commit"):
        return "pre_tag"
    return rec.get("status")


def _worker_init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS", "QAIO_LGB_THREADS"):
        os.environ[v] = "1"


def drive(models: list[str], configs: list[str] | None = None, workers: int = 1, retry_failed: bool = False,
          deviation: str | None = None) -> None:
    """Run (model, configuration) jobs in parallel worker processes (one thread each), resumable.

    Guard: only the statistical models may run before the freeze tag exists; every other model needs the
    tag and a clean working tree (results and runs/ excepted), so each result records the frozen code."""
    unknown = [m for m in models if m not in STUDY_MODELS]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; choose from {STUDY_MODELS} or a group {list(GROUPS)}")
    prov = provenance()
    if any(m not in STATISTICAL and m not in REFERENCE for m in models):
        if not prov["frozen"]:
            raise SystemExit(f"refusing to run on real data: git tag '{FREEZE_TAG}' does not exist "
                             "(only the statistical models and the window-mean reference may run before the freeze)")
    if prov["frozen"]:   # once the tag exists, every model (statistical ones too) runs on the frozen code
        if prov["dirty"]:
            raise SystemExit(f"refusing to run: uncommitted changes to frozen paths {prov['dirty'][:5]}")
        if prov["frozen_paths_changed_since_tag"] and not deviation:
            raise SystemExit(f"refusing to run: code, configs, manifests or indicators differ from the frozen "
                             f"state ({FREEZE_TAG} = {str(prov['tag_commit'])[:10]}). A post-freeze change is a "
                             "deviation: pass --deviation 'what and why' (recorded in every result and to be "
                             "reported in the paper)")
    if deviation:
        prov = {**prov, "deviation": deviation}
    bad = verify_data()
    if bad:
        raise SystemExit(f"refusing to run: data differ from the frozen checksum manifests: {bad[:5]}")
    sample = sample_configs()
    cfgs = [c for c in sample if not configs or c in configs]
    if configs and set(configs) - set(sample):
        raise SystemExit(f"not in the Step-3 sample: {sorted(set(configs) - set(sample))}")
    for m in models:
        (RESULTS / m).mkdir(parents=True, exist_ok=True)
    skip = {"ok", "all_trials_failed"} | (set() if retry_failed else {"failed"})
    jobs = [(m, c, prov) for c in cfgs for m in models if _status(m, c) not in skip]
    jobs.sort(key=lambda j: -job_cost(j[0], j[1]))      # longest first, so no long job starts last
    print(f"{len(jobs)} jobs ({len(models)} models x {len(cfgs)} configurations, done ones skipped), "
          f"{workers} workers; commit {prov['commit'][:10]}", flush=True)
    _worker_init()
    t0, log = time.time(), RESULTS / "run_log.jsonl"
    RESULTS.mkdir(parents=True, exist_ok=True)

    def report(i, res):
        with open(log, "a") as fh:
            fh.write(json.dumps({**res, "t": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        vm, tm = res["val_MASE"], res["test_MASE"]
        print(f"[{i}/{len(jobs)} {(time.time() - t0) / 60:6.1f} min] {res['model']:38s} {res['config']:36s} "
              f"{res['status']:18s} {res['secs_total']:7.1f}s" + (f"  val {vm:.3f}" if vm is not None else ""),
              flush=True)
    if workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(workers, initializer=_worker_init, maxtasksperchild=20) as pool:
            for i, res in enumerate(pool.imap_unordered(run_one, jobs), 1):
                report(i, res)
    else:
        for i, j in enumerate(jobs, 1):
            report(i, run_one(j))


def collect() -> pd.DataFrame:
    """One row per (model, configuration) from the result files -> data/results/step3/results.csv."""
    rows = []
    for p in sorted(RESULTS.glob("*/*.json")):
        rec = json.loads(p.read_text())
        row = {k: rec.get(k) for k in ("model", "config", "family", "status", "secs_total")}
        for split_ in ("val", "test"):
            for k, v in (rec.get(f"{split_}_metrics") or {}).items():
                row[f"{split_}_{k}"] = v
        row["val_mse_std"] = rec.get("val_mse_std")
        row["feature_spread"] = rec.get("feature_spread")
        row["share_trials_at_epoch_cap"] = rec.get("share_trials_at_epoch_cap")
        row["hp"] = json.dumps(rec.get("hp"), default=str)
        prov = rec.get("provenance") or {}
        row["commit"] = prov.get("commit")
        row["dirty"] = bool(prov.get("dirty"))
        row["tag_commit"] = prov.get("tag_commit")
        row["frozen_paths_changed_since_tag"] = prov.get("frozen_paths_changed_since_tag")
        row["deviation"] = prov.get("deviation")
        row["dry_run"] = bool(prov.get("dry_run"))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "results.csv", index=False)
    return df


class _NaiveViaWindows:
    """Pipeline check only (not a study model): forecast the last observed value, computed through the
    encoded inputs (z_1 = tan(X_1 / 2)) and de-standardised like every model's output. Keeps the inputs
    it was given, so they can be compared with the stored windows."""

    def __init__(self, H):
        self._H, self.seen = H, []

    def predict(self, X):
        self.seen.append(np.asarray(X, float))
        z1 = np.tan(X[:, 0] / 2)
        return np.repeat(z1[:, None], self._H, axis=1)


def _same_rows(A: np.ndarray, B: np.ndarray, tol: float = 1e-4) -> bool:
    if A.shape != B.shape:
        return False
    key = lambda M: M[np.lexsort(np.round(M, 3).T[::-1])]   # noqa: E731
    return bool(np.allclose(key(A), key(B), atol=tol))


def pipeline_check(configs: list[str]) -> pd.DataFrame:
    """For each configuration (default: three per family of the Step-3 sample):
      * the naive forecast through windows -> normalisation -> de-standardisation -> GIFT-Eval scoring
        must reproduce gluonts' NaivePredictor (on the filled history, as every model sees it), on the
        test windows and on the validation windows;
      * the inputs built at the validation origins must equal the stored validation windows (the
        tuning data), so that validation errors are computed on the windows the models were tuned on.
    Uses no study model (allowed before the freeze)."""
    from qaio.classical import MODELS as STAT, evaluate
    ctx = _context()
    if not configs:
        s = pd.read_csv(SAMPLE)
        configs = s.groupby("family").head(3)["config"].tolist()
    rows = []
    for cfg in configs:
        r = pool_row(cfg)
        lags = ast.literal_eval(ctx["pipe"].loc[cfg, "lags"])
        assert lags[0] == 1
        row = {"config": cfg, "family": FAMILY_OF_POOL[r["family"]]}
        for name, setup in (("test", test_setup), ("val", val_setup)):
            data, m, sd_series, log1p, H = setup(r, ctx["selection"], lags)
            nv = _NaiveViaWindows(H)
            ours = evaluate(WindowPredictor(nv, lags, H, log1p, sd_series), data, m)
            ref = evaluate(filled(STAT["Naive"](H, m)), data, m)
            row[f"{name}_MASE_pipeline"], row[f"{name}_MASE_gluonts_naive"] = ours["MASE"], ref["MASE"]
            row[f"{name}_rel_diff"] = abs(ours["MASE"] - ref["MASE"]) / ref["MASE"]
            if name == "val":
                va = np.load(VAL_OUT / (cfg.replace("/", "__") + ".npz"))
                # windows whose targets are all missing carry no information (masked when scoring) and were
                # not stored as tuning windows (qaio.windows._val_window); compare the others
                has_label = np.array([np.isfinite(np.asarray(lab["target"], float)).any() for lab in data.label])
                row["val_inputs_match_stored"] = _same_rows(np.concatenate(nv.seen)[has_label], va["X"].astype(float))
                row["val_windows_all_missing"] = int((~has_label).sum())
                row["n_val_windows"] = int(len(va["X"]))
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "data" / "results" / "step3_pipeline_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():   # accumulate over invocations (latest row per configuration)
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("config", keep="last")
    df.to_csv(out, index=False)
    return df


def timing(models: list[str] | None = None, configs_per_family: int = 3, n_trials: int = 2) -> pd.DataFrame:
    """Cost estimate on random data of the real shapes (no targets read, nothing scored)."""
    rng = np.random.default_rng(0)
    pool = pd.read_csv(ROOT / "data" / "manifest" / "candidate_pool.csv").set_index("config")
    pool = pool.loc[sample_configs()].reset_index()
    sample = pool.groupby("family").head(configs_per_family)
    rows = []
    for _, r in sample.iterrows():
        N = len(np.load(fname(r["config"]))["series"])
        H = int(r["prediction_length"])
        Nv = 300 if r["family"] == "gift_eval" else 30
        X, Y = rng.uniform(-3, 3, (N, 6)), rng.normal(size=(N, H))
        Xv, Yv = rng.uniform(-3, 3, (Nv, 6)), rng.normal(size=(Nv, H))
        ser, ori = np.zeros(N, int), np.arange(N)
        for model in (models or ALL_MODELS):
            _, grid = ALL_MODELS[model]
            t0 = time.time()
            for hp in sample_trials(grid, n_trials, 0):
                _fit(model, X, Y, ser, ori, hp).predict(Xv)
            per_trial = (time.time() - t0) / n_trials
            rows.append({"config": r["config"], "family": r["family"], "N": N, "H": H, "model": model,
                         "secs_per_trial": round(per_trial, 2),
                         "est_secs_config": round(per_trial * (N_TRIALS + 1), 1)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "data" / "results" / "timing_dummy.csv", index=False)
    return df


def dry_run(models: list[str], configs: list[str], workers: int = 1, trials: int | None = None) -> pd.DataFrame:
    """End-to-end check of run_one/drive on real configurations with the tuning and final-fit TARGETS
    replaced by noise (so nothing is learnt from the data), results written to data/results/step3_dry/.
    Classical models only: no quantum model touches study data before the freeze."""
    global RESULTS
    bad = [m for m in models if m in QUANTUM]
    models = list(dict.fromkeys(models))
    if bad:
        raise SystemExit(f"dry run is for classical models only, not {bad}")
    RESULTS = ROOT / "data" / "results" / "step3_dry"
    os.environ["QAIO_STEP3_DRY"] = "1"
    if trials:      # fast mode for crash checks: fewer trials per model (recorded in provenance)
        os.environ["QAIO_STEP3_DRY_TRIALS"] = str(trials)
    prov = {**provenance(), "dry_run": True, "dry_trials": trials}
    for m in models:
        (RESULTS / m).mkdir(parents=True, exist_ok=True)
    out = [run_one((m, c, prov)) for c in configs for m in models]
    df = pd.DataFrame(out)
    print(df.to_string())
    return df


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m qaio.step3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="tune, fit and score models on the Step-3 sample (resumable)")
    r.add_argument("models", nargs="+", help=f"model names or groups {list(GROUPS)}")
    r.add_argument("--configs", nargs="*", default=None)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--retry-failed", action="store_true")
    r.add_argument("--deviation", default=None, help="required when running a commit other than the freeze tag")
    c = sub.add_parser("check", help="pipeline check with the naive forecast (no study model)")
    c.add_argument("configs", nargs="*")
    t = sub.add_parser("timing", help="cost estimate on random data of the real shapes")
    t.add_argument("models", nargs="*")
    sub.add_parser("collect", help="gather result files into results.csv")
    dr = sub.add_parser("dryrun", help="end-to-end check with noise targets (classical models only)")
    dr.add_argument("models", nargs="+")
    dr.add_argument("--configs", nargs="+", required=True)
    dr.add_argument("--trials", type=int, default=None, help="fewer trials per model (crash check only)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        models = [m for x in a.models for m in GROUPS.get(x, [x])]
        drive(list(dict.fromkeys(models)), a.configs, a.workers, a.retry_failed, a.deviation)
    elif a.cmd == "check":
        pipeline_check(a.configs)
    elif a.cmd == "dryrun":
        dry_run([m for x in a.models for m in GROUPS.get(x, [x])], a.configs, trials=a.trials)
    elif a.cmd == "timing":
        (ROOT / "data" / "results").mkdir(parents=True, exist_ok=True)
        timing(a.models or None)
    else:
        print(collect().groupby(["model", "status"]).size().to_string())


if __name__ == "__main__":
    main()
