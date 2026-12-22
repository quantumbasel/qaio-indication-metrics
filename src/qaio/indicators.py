"""Primary indicators P1-P4 per configuration (Step 2; training windows only, no quantum model trained).

All four use one seeded subsample of M = min(N_train, 2000) training windows (rows[:M] of
data/processed/windows/<cfg>.npz, stored in a seeded random order). Definitions: qaio.design.INDICATORS
and the paper (Sec. "Quantum-Amenability Indicators"). Decided 2026-11-18 (B1-B3).

  P1  log(min_K B_C / min_K B_Q): Huang et al. 2021 SI Eq. S133, lambda over P1_LAMBDAS (Huang's grid
      extended to 100, decided 2026-11-19; best lambda and edge flag recorded).
  P2  mean over p in {M/32, M/16, M/8} of log(min E_C(p) / min E_Q(p)): spectral-bias predicted error
      (Canatar et al.), lambda over P2_LAMBDAS, no noise term.
      Candidates: quantum = projected kernel of M2, 4 bandwidths c x 9 Gaussian widths (36);
                  classical = linear + 9 Gaussian widths on X and on z (20).
  P3  log(MSE_GA2M / MSE_tensor)                       interaction gain beyond pairs
  P3_any  log(MSE_GAM / min(MSE_GA2M, MSE_tensor))      sensitivity variant (any interaction)
  P4  log(MSE_LightGBM / min(MSE_GA2M, MSE_tensor))     Fourier-over-trees gain
      MSE = best blocked 5-fold CV error (gap H, as in Step-3 tuning) over FITTED_TRIALS random-search
      trials per model, on the same M windows; trials seeded per configuration and model.

Run from src/ (native Mac .venv for the full run):
  python -m qaio.indicators [--workers 10] [--only kernel|fitted] [--trials 24] [configs ...]
  python -m qaio.indicators --only p1 --force --workers 10        # recompute P1 only (grid extension)
  python -m qaio.indicators --floor 0.1 --sample --workers 10     # robustness (floors 0.1 and 0.5)
Writes data/indicators/indicators.csv (one row per configuration) and data/indicators/fitted/<cfg>.json
(all trials, for audit). Already computed configurations are skipped unless --force.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from qaio.design import KERNEL_INDICATOR_WINDOWS
from qaio.windows import OUT as WINDOWS, ROOT

OUT = ROOT / "data" / "indicators" / "indicators.csv"
FITTED_DIR = ROOT / "data" / "indicators" / "fitted"
P2_FRACTIONS = (1 / 32, 1 / 16, 1 / 8)
P2_LAMBDAS = (1e-5, 1e-4, 1e-3, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
# P1 lambda grid (decided 2026-11-19, third review): Huang's grid (SI Eq. S114) ends at 0.1, where the bound
# was still falling for 98.5% (classical side) and 91% (quantum side) of configurations, so P1 mostly
# measured where the grid stops. Extended to 100 (log-spaced as P2's; the bound tends to the target's RMS
# as lambda -> infinity); the share of configurations whose best lambda is at an edge is recorded.
P1_LAMBDAS = (1e-5, 1e-4, 1e-3, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)
FITTED_TRIALS = 24
FITTED_MODELS = ("GAM_trained_freq", "GA2M_trained_freq", "integer_grid_tensor_fourier_surrogate", "LightGBM")


FLOOR: float | None = None   # robustness (paper): windows re-normalised with sigma floor c (None = stored 0.3)


def _data(cfg: str):
    from qaio.windows import load
    d = load(cfg, FLOOR)
    M = min(len(d["X"]), KERNEL_INDICATOR_WINDOWS)
    return {k: d[k][:M] for k in ("X", "Y", "series", "origin")}, len(d["X"])


def out_paths(floor: float | None):
    """Primary outputs, or separate files for the floor robustness check
    (data/results/indicators_floor/indicators_c0.1.csv, fitted_c0.1/)."""
    if floor is None:
        return OUT, FITTED_DIR
    tag = f"_c{floor:g}"
    d = ROOT / "data" / "results" / "indicators_floor"     # results, not frozen inputs: may run after the tag
    return d / f"indicators{tag}.csv", d / f"fitted{tag}"


# ---------------------------------------------------------------------------------------------
# P1, P2: kernel indicators (one eigendecomposition per candidate kernel, kept one at a time)
# ---------------------------------------------------------------------------------------------
def _candidate_kernels(X: np.ndarray):
    """Yield (side, name, K) lazily (2000 x 2000 each), trace-normalised."""
    from qaio.classical_refs import C_GRID as ENC_C_GRID
    from qaio.kernels import gamma_grid, GAMMA_FACTORS, linear_kernel, projected_features, sqdist, trace_normalise
    for inp in ("X", "z"):
        F = np.tan(X / 2) if inp == "z" else X
        sfx = "_z" if inp == "z" else ""
        yield "C", f"linear{sfx}", trace_normalise(linear_kernel(F))
        D2 = sqdist(F)
        for f, g in zip(GAMMA_FACTORS, gamma_grid(F)):
            yield "C", f"gauss{sfx}_{f:g}", trace_normalise(np.exp(-g * D2))
    for c in ENC_C_GRID:
        F = projected_features(X, c)
        D2 = sqdist(F)
        for f, g in zip(GAMMA_FACTORS, gamma_grid(F)):
            yield "Q", f"pq_c{c:g}_{f:g}", trace_normalise(np.exp(-g * D2))


def kernel_indicators(cfg: str, p1_only: bool = False) -> dict:
    from qaio.kernels import Spectrum, min_huang_bound, min_spectral_bias_error
    d, N = _data(cfg)
    X, Y = d["X"].astype(float), d["Y"].astype(float)
    M = len(X)
    ps = [max(2, int(round(M * f))) for f in P2_FRACTIONS]
    best = {"C": {"B": (np.inf, None, None), "E": [(np.inf, None)] * len(ps)},
            "Q": {"B": (np.inf, None, None), "E": [(np.inf, None)] * len(ps)}}
    n_cand = {"C": 0, "Q": 0}
    for side, name, K in _candidate_kernels(X):
        sp = Spectrum.of(K, Y)
        n_cand[side] += 1
        b, lam = min_huang_bound(sp, P1_LAMBDAS)
        if b < best[side]["B"][0]:
            best[side]["B"] = (b, f"{name}@{lam:g}", lam)
        if p1_only:
            continue
        for i, p in enumerate(ps):
            e, lam = min_spectral_bias_error(sp, p, P2_LAMBDAS)
            if e < best[side]["E"][i][0]:
                best[side]["E"][i] = (e, f"{name}@{lam:g}")
    p1 = {"P1": float(np.log(best["C"]["B"][0] / best["Q"]["B"][0])),
          "P1_best_C": best["C"]["B"][1], "P1_best_Q": best["Q"]["B"][1],
          "P1_lam_C": best["C"]["B"][2], "P1_lam_Q": best["Q"]["B"][2],
          "P1_lam_at_edge": bool({best["C"]["B"][2], best["Q"]["B"][2]} & {P1_LAMBDAS[0], P1_LAMBDAS[-1]})}
    if p1_only:
        return {"config": cfg, **p1}
    p2_terms = [np.log(best["C"]["E"][i][0] / best["Q"]["E"][i][0]) for i in range(len(ps))]
    return {"config": cfg, "N_train": N, "M": M, "n_cand_C": n_cand["C"], "n_cand_Q": n_cand["Q"], **p1,
            "P2": float(np.mean(p2_terms)), "P2_terms": json.dumps([round(float(t), 6) for t in p2_terms]),
            "P2_p": json.dumps(ps),
            "P2_best_C": json.dumps([b[1] for b in best["C"]["E"]]),
            "P2_best_Q": json.dumps([b[1] for b in best["Q"]["E"]])}


# ---------------------------------------------------------------------------------------------
# P3, P4: fitted-model indicators (separate tuning on training windows; blocked 5-fold CV)
# ---------------------------------------------------------------------------------------------
def cv_tune(model: str, d: dict, seed: int, n_trials: int) -> tuple[float, dict, list]:
    from qaio.classical_refs import MODELS, sample_trials
    from qaio.step3 import blocked_folds, masked_mse
    fit, grid = MODELS[model]
    X, Y = d["X"].astype(float), d["Y"].astype(float)
    folds = blocked_folds(d["series"], d["origin"], Y.shape[1])
    log = []
    for hp in sample_trials(grid, n_trials, seed):
        t0 = time.time()
        try:
            v = float(np.mean([masked_mse(fit(X[tr], Y[tr], **hp).predict(X[te]), Y[te]) for tr, te in folds]))
        except Exception as e:  # noqa: BLE001 - failing setting recorded and skipped
            v, hp = np.inf, {**hp, "_error": str(e)[:120]}
        log.append({"hp": hp, "cv_mse": v, "secs": round(time.time() - t0, 3)})
    best = min(log, key=lambda t: t["cv_mse"])
    return best["cv_mse"], best["hp"], log


def fitted_indicators(cfg: str, n_trials: int = FITTED_TRIALS) -> dict:
    from qaio.step3 import trial_seed
    d, N = _data(cfg)
    mse, logs = {}, {}
    for m in FITTED_MODELS:
        mse[m], hp, logs[m] = cv_tune(m, d, trial_seed(cfg, "indicator:" + m), n_trials)
    fdir = out_paths(FLOOR)[1]
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / (cfg.replace("/", "__") + ".json")).write_text(json.dumps(
        {"config": cfg, "M": len(d["X"]), "n_trials": n_trials, "cv_mse": mse, "trials": logs}, default=str))
    gam, ga2m, ten, lgb = (mse[m] for m in FITTED_MODELS)
    return {"config": cfg, "fitted_trials": n_trials,
            "mse_GAM": gam, "mse_GA2M": ga2m, "mse_tensor": ten, "mse_LightGBM": lgb,
            "P3": float(np.log(ga2m / ten)),
            "P3_any": float(np.log(gam / min(ga2m, ten))),
            "P4": float(np.log(lgb / min(ga2m, ten)))}


# ---------------------------------------------------------------------------------------------
def _one(args):
    global FLOOR
    cfg, only, trials, floor = args
    FLOOR = floor
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # LightGBM keeps its default of 2 threads (classical_refs) also for the floor reruns, as in the primary
    # indicator run: P4 then differs between floors only through the floor (ninth review, 2026-11-21)
    t0 = time.time()
    row = {"config": cfg}
    if only in (None, "kernel", "p1"):
        row.update(kernel_indicators(cfg, p1_only=only == "p1"))
    t1 = time.time()
    if only in (None, "fitted"):
        row.update(fitted_indicators(cfg, trials))
    if only == "p1":
        row["secs_p1"] = round(t1 - t0, 1)
    else:
        row.update({"secs_kernel": round(t1 - t0, 1), "secs_fitted": round(time.time() - t1, 1)})
    return row


def all_configs() -> list[str]:
    return sorted(p.stem.replace("__", "/") for p in WINDOWS.glob("*.npz"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m qaio.indicators")
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", choices=["kernel", "fitted", "p1"], default=None,
                    help="p1: recompute P1 only (P2 and the fitted indicators unchanged)")
    ap.add_argument("--trials", type=int, default=FITTED_TRIALS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--floor", type=float, default=None,
                    help="robustness: sigma floor c (paper: 0.1 and 0.5); writes indicators_c<c>.csv")
    ap.add_argument("--sample", action="store_true", help="only the 188 Step-3 configurations")
    a = ap.parse_args(argv)
    out, _ = out_paths(a.floor)
    cfgs = a.configs or all_configs()
    if a.sample:
        cfgs = [c for c in cfgs if c in set(pd.read_csv(ROOT / "data" / "manifest" / "step3_sample.csv")["config"])]
    done = pd.read_csv(out) if out.exists() else pd.DataFrame({"config": []})
    need = {"kernel": "P1", "fitted": "P3", "p1": "P1_lam_C"}.get(a.only, "P4")
    if not a.force and need in done.columns:
        cfgs = [c for c in cfgs if c not in set(done.loc[done[need].notna(), "config"])]
    print(f"{len(cfgs)} configurations to compute", flush=True)
    jobs = [(c, a.only, a.trials, a.floor) for c in cfgs]
    rows = []
    if a.workers > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            for r in pool.imap_unordered(_one, jobs):
                rows.append(r)
                print(f"done {r['config']} ({r.get('secs_kernel', r.get('secs_p1'))} s + {r.get('secs_fitted', 0)} s)", flush=True)
                _save(rows, done, out)
    else:
        for j in jobs:
            rows.append(_one(j))
            print(f"done {rows[-1]['config']} ({rows[-1].get('secs_kernel', rows[-1].get('secs_p1'))} s + "
                  f"{rows[-1].get('secs_fitted', 0)} s)", flush=True)
            _save(rows, done, out)
    return _save(rows, done, out)


def _save(rows, done, path=OUT):
    new = pd.DataFrame(rows)
    if new.empty:
        return done
    out = done.set_index("config") if len(done) else pd.DataFrame().rename_axis("config")
    new = new.set_index("config")
    out = new.combine_first(out) if len(out) else new
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")          # atomic: an interrupted run never leaves a broken file
    out.reset_index().to_csv(tmp, index=False)
    tmp.replace(path)
    return out.reset_index()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
