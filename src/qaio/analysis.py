"""Step-3 statistical analysis, exactly as pre-registered (paper Sec. "Statistical Analysis Plan").

Inputs
  data/results/step3/results.csv   one row per (model, configuration): status, val_MASE, test_MASE, hp
                                   (python -m qaio.step3 collect)
  data/indicators/indicators.csv   P1-P4, P3_any, N_train (Step 2)
  data/indicators/controls.csv     28 control features, Lyapunov exponent, oracle gap
  data/manifest/step3_sample.csv   the 188 configurations and their family

Primary outcome (A1): for each configuration, the quantum side is the model among M1 (both variants), M2,
M3, M4 with the lowest validation MASE, the classical side the member of C_cap with the lowest validation
MASE; Delta_c = log(test MASE_Q / test MASE_C). Models with status != ok, or non-finite or non-positive
validation/test MASE, are excluded for that configuration; a configuration without any valid quantum or
classical model is excluded and reported.

Confirmatory tests: per family f (synthetic, chaotic, real_world) and indicator P1-P4, Spearman's rho
between the indicator and Delta. Cluster bootstrap within the family: B = 10,000 resamples of whole
clusters (real-world: GIFT-Eval source dataset; chaotic: dysts system; synthetic: setting), seed SEED;
the same resamples are used for every statistic of a family. 95% CI: percentile interval of the finite
resampled correlations. Two-sided p: twice the share of resampled correlations on the other side of zero
from the estimate (counting zero), as 2 (k + 1) / (B' + 1) with k such resamples and B' finite resamples, capped at 1. Holm
within each family (primary) and over all twelve hypotheses (secondary). Expected sign negative;
significant with the opposite sign = contradiction. Replication count per indicator. Null results: CI
inside (-0.3, 0.3) -> "does not usefully predict Delta in this family".

Partial Spearman (confounding by forecastability): ranks of the indicator and of Delta are each
residualised by ordinary least squares (with intercept) on the ranks of the covariates; the partial rho
is the Pearson correlation of the residuals. Covariates, computed once per family on the analysed
configurations: the first three principal components of the 28 control features (missing values set to
the family median, each feature standardised within the family, features constant in the family
dropped), plus the Lyapunov exponent (chaotic) and log N_train (real-world). Same bootstrap resamples.

Secondary: combined test per indicator (indicator and Delta converted to within-family ranks scaled to
(0, 1]; Pearson correlation of the pooled ranks; bootstrap resampling clusters within each family; Holm
over the four indicators at ALPHA);
variance shares of Delta (Var log MASE_Q, Var log MASE_C, -2 Cov, each over Var Delta); rho of each
indicator with log MASE_Q and log MASE_C; per-quantum-model Delta and correlations (no multiplicity
correction); matched twins (median log MASE ratio, descriptive); medians of Delta; one-sided pattern for
P3/P4 (share of Delta < 0 below and above the family median of the indicator); diagnostics (share of
configurations selecting the largest depth); robustness: Delta with each side selected only among models
NOT tuned on the validation windows (Delta_cv_only; M1, LightGBM and the MLP twins excluded, since their
validation error is optimistic), oracle (test-selected) Delta, P3_any, and alternative indicator files
(normalisation floors 0.1 / 0.5) via --indicators, and their rank stability against c = 0.3 via
--floor-indicators (floor_rank_stability). Rank correlations use the pairs where both values are
finite. Also: which-side verdicts (rule in which_side_verdicts), the window-mean floor check
(floor_check), C_best and the subset-vs-full gap (reference_tables), and the simulation-vs-hardware
agreement (hardware_agreement, --hardware-runs).

Run from src/:  python -m qaio.analysis [--results ...] [--indicators ...] [--out ...] [--B 10000]
Writes CSV tables and summary.json to data/results/analysis/ (or --out).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261119
B_DEFAULT = 10_000
ALPHA = 0.05
SESOI = 0.3
INDICATORS = ("P1", "P2", "P3", "P4")
EXPECTED_SIGN = -1
FAMILIES = ("synthetic", "chaotic", "real_world")
QUANTUM = ("M1_reupload_per_qubit", "M1_reupload_entangling", "M2_projected_kernel", "M3_qelm", "M4_recurrent_qrc")
TWINS = {"M1_reupload_per_qubit": "matched_twin_M1_MLP21", "M1_reupload_entangling": "matched_twin_M1_MLP21",
         "M2_projected_kernel": "matched_twin_M2_rbf_krr", "M3_qelm": "matched_twin_M3_random_features21",
         "M4_recurrent_qrc": "matched_twin_M4_echo_state_network"}
CONTROL_FEATURES_6 = ("trend", "seasonal_strength", "entropy", "hurst", "lumpiness", "stability")
N_PCS = 3
# Models tuned on the validation windows (qaio.step3.GRADIENT_TRAINED): their validation error is
# optimistic, because the same windows chose their hyperparameters. Robustness check (added 2026-11-19):
# each side selected only among the other models (cross-validated or untuned statistical models).
VALIDATION_TUNED = {"M1_reupload_per_qubit", "M1_reupload_entangling", "twin_M1_MLP21", "matched_twin_M1_MLP21",
                    "LightGBM"}
ROBUSTNESS_OUTCOMES = ("Delta_cv_only", "Delta_oracle")
# depth / degree caps (paper "Diagnostics"): quantum depths and the matching classical depths, degrees, widths
DEPTH_KEYS = {"M1_reupload_per_qubit": ("L", 3), "M1_reupload_entangling": ("L", 3), "M3_qelm": ("D", 3),
              "integer_grid_tensor_fourier_surrogate": ("L", 3), "GAM_trained_freq": ("degree", 3),
              "GA2M_trained_freq": ("degree", 3), "twin_M1_MLP21": ("hidden", 42),
              "matched_twin_M1_MLP21": ("hidden", 42)}


def c_cap() -> tuple[str, ...]:
    from qaio.design import CLASSICAL_REFERENCE_CAP
    return tuple(CLASSICAL_REFERENCE_CAP)


def cluster_of(cfg: str, family: str) -> str:
    """Bootstrap cluster: GIFT-Eval source dataset (first path element), dysts system, synthetic setting."""
    return cfg if family == "synthetic" else cfg.split("/")[0]


# ---------------------------------------------------------------------------------------------
# outcome
# ---------------------------------------------------------------------------------------------
def _valid(res: pd.DataFrame) -> pd.DataFrame:
    ok = (res["status"] == "ok")
    for c in ("val_MASE", "test_MASE"):
        ok &= np.isfinite(res[c].astype(float)) & (res[c].astype(float) > 0)
    return res[ok]


def _best(g: pd.DataFrame, by: str) -> pd.Series | None:
    if g.empty:
        return None
    return g.sort_values([by, "model"], kind="stable").iloc[0]


def outcomes(results: pd.DataFrame, sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per configuration: selected models, Delta (A1), oracle Delta, per-quantum-model Delta, twin ratios.
    Returns (outcomes, exclusions)."""
    cap = c_cap()
    valid = _valid(results)
    rows, excl = [], []
    for _, s in sample.iterrows():
        cfg, fam = s["config"], s["family"]
        g = valid[valid["config"] == cfg]
        q, c = g[g["model"].isin(QUANTUM)], g[g["model"].isin(cap)]
        bq, bc = _best(q, "val_MASE"), _best(c, "val_MASE")
        if bq is None or bc is None:
            excl.append({"config": cfg, "family": fam, "reason": "no valid quantum model" if bq is None
                         else "no valid classical model"})
            continue
        oq, oc = _best(q, "test_MASE"), _best(c, "test_MASE")
        cq = _best(q[~q["model"].isin(VALIDATION_TUNED)], "val_MASE")
        cc = _best(c[~c["model"].isin(VALIDATION_TUNED)], "val_MASE")
        row = {"config": cfg, "family": fam, "cluster": cluster_of(cfg, fam),
               "model_Q": bq["model"], "model_C": bc["model"],
               "MASE_Q": bq["test_MASE"], "MASE_C": bc["test_MASE"],
               "logQ": np.log(bq["test_MASE"]), "logC": np.log(bc["test_MASE"]),
               "Delta": np.log(bq["test_MASE"] / bc["test_MASE"]),
               "Delta_oracle": np.log(oq["test_MASE"] / oc["test_MASE"]),
               "Delta_cv_only": (np.log(cq["test_MASE"] / cc["test_MASE"]) if cq is not None and cc is not None
                                 else np.nan),
               "n_valid_Q": len(q), "n_valid_C": len(c)}
        for m in QUANTUM:
            mq = q[q["model"] == m]
            row[f"Delta_{m}"] = np.log(mq["test_MASE"].iloc[0] / bc["test_MASE"]) if len(mq) else np.nan
            tw = g[g["model"] == TWINS[m]]
            row[f"twin_logratio_{m}"] = (np.log(mq["test_MASE"].iloc[0] / tw["test_MASE"].iloc[0])
                                         if len(mq) and len(tw) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(excl, columns=["config", "family", "reason"])


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties get their average rank (as scipy.stats.rankdata(method="average"))."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    xs = x[o]
    edges = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1], True])
    r = np.empty(len(x))
    r[o] = np.repeat((edges[:-1] + edges[1:] - 1) / 2 + 1, np.diff(edges))
    return r


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else np.nan


def spearman(x, y) -> float:
    """Spearman's rho over the pairs where both values are finite (NaN if fewer than 4)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    return _pearson(_rank(x[ok]), _rank(y[ok]))


def partial_spearman(x, y, Z) -> float:
    """Pearson correlation of the residuals of rank(x) and rank(y) after OLS on [1, ranks of Z]."""
    x, y, Z = np.asarray(x, float), np.asarray(y, float), np.asarray(Z, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    if ok.sum() < Z.shape[1] + 4:
        return np.nan
    x, y, Z = x[ok], y[ok], Z[ok]
    A = np.column_stack([np.ones(len(x))] + [_rank(z) for z in Z.T])
    rx, ry = _rank(x), _rank(y)
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return _pearson(ex, ey)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (step-down, monotone, capped at 1); NaN stays NaN."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok], kind="stable")]
    m, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        out[j] = min(1.0, running)
    return out


def cluster_resamples(clusters: np.ndarray, B: int, rng: np.random.Generator) -> list[np.ndarray]:
    """B row-index arrays, each the rows of len(unique) clusters drawn with replacement."""
    uniq = np.unique(clusters)
    members = [np.where(clusters == u)[0] for u in uniq]
    draws = rng.integers(0, len(uniq), size=(B, len(uniq)))
    return [np.concatenate([members[k] for k in d]) for d in draws]


def boot_summary(est: float, boots: np.ndarray) -> dict:
    b = boots[np.isfinite(boots)]
    if not np.isfinite(est) or len(b) == 0:
        return {"rho": est, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "n_boot": len(b)}
    k = int((b <= 0).sum()) if est > 0 else int((b >= 0).sum())
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"rho": est, "ci_lo": float(lo), "ci_hi": float(hi), "p": min(1.0, 2 * (k + 1) / (len(b) + 1)),
            "n_boot": len(b)}


# ---------------------------------------------------------------------------------------------
# covariates
# ---------------------------------------------------------------------------------------------
def covariates(df: pd.DataFrame, controls: pd.DataFrame, family: str) -> tuple[np.ndarray, list[str], dict]:
    """Partial-correlation covariates for one family's analysed configurations (rows of df)."""
    feats = [c for c in controls.columns if c in CONTROL_FEATURES_6 or c.startswith("c22_")]
    C = controls.set_index("config").loc[df["config"], feats].astype(float)
    C = C.fillna(C.median())
    sd = C.std(ddof=0)
    C = C.loc[:, sd > 1e-12]
    Zs = ((C - C.mean()) / C.std(ddof=0)).to_numpy()
    U, S, _ = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
    k = min(N_PCS, len(S))
    pcs = U[:, :k] * S[:k]
    share = float((S[:k] ** 2).sum() / (S ** 2).sum())
    cols, names = [pcs[:, i] for i in range(k)], [f"PC{i + 1}" for i in range(k)]
    if family == "chaotic":
        ly = controls.set_index("config").loc[df["config"], "lyapunov_max"].astype(float)
        cols.append(ly.fillna(ly.median()).to_numpy()); names.append("lyapunov_max")
    if family == "real_world":
        cols.append(np.log(df["N_train"].astype(float).to_numpy())); names.append("log_N_train")
    return np.column_stack(cols), names, {"n_features": C.shape[1], "pc_variance_share": share}


# ---------------------------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------------------------
def analyse(results: pd.DataFrame, indicators: pd.DataFrame, controls: pd.DataFrame, sample: pd.DataFrame,
            B: int = B_DEFAULT, seed: int = SEED, refs: dict | None = None) -> dict:
    out_df, excl = outcomes(results, sample)
    ind = indicators.set_index("config")
    out_df = out_df.join(ind[[*INDICATORS, "P3_any", "N_train"]], on="config")
    rng = np.random.default_rng(seed)
    primary, per_model, which, shares, onesided, covinfo, robust = [], [], [], [], [], {}, []
    fam_ranks = []
    for fam in FAMILIES:
        df = out_df[out_df["family"] == fam].reset_index(drop=True)
        if len(df) < 4:
            continue
        resamples = cluster_resamples(df["cluster"].to_numpy(), B, rng)
        Z, znames, info = covariates(df, controls, fam)
        covinfo[fam] = {"covariates": znames, **info, "n": len(df), "n_clusters": int(df["cluster"].nunique())}
        D, lQ, lC = df["Delta"].to_numpy(), df["logQ"].to_numpy(), df["logC"].to_numpy()
        for k in [*INDICATORS, "P3_any"]:
            x = df[k].to_numpy(float)
            est = spearman(x, D)
            bs = np.array([spearman(x[r], D[r]) for r in resamples])
            row = {"family": fam, "indicator": k, "n": len(df), "n_clusters": int(df["cluster"].nunique()),
                   **boot_summary(est, bs)}
            pe = partial_spearman(x, D, Z)
            pb = np.array([partial_spearman(x[r], D[r], Z[r]) for r in resamples])
            ps = boot_summary(pe, pb)
            row.update({"partial_rho": ps["rho"], "partial_ci_lo": ps["ci_lo"], "partial_ci_hi": ps["ci_hi"],
                        "partial_p": ps["p"],
                        # fixed rule (fifth review): a relation "disappears" under the forecastability control
                        # if the partial correlation's 95% CI includes zero
                        "partial_ci_includes_zero": bool(ps["ci_lo"] <= 0 <= ps["ci_hi"])
                        if np.isfinite(ps["ci_lo"]) else None})
            primary.append(row)
            for side, v in (("logQ", lQ), ("logC", lC)):
                s = boot_summary(spearman(x, v), np.array([spearman(x[r], v[r]) for r in resamples]))
                which.append({"family": fam, "indicator": k, "with": side, **s})
            if k in ("P3", "P4"):
                hi = x > np.median(x)
                onesided.append({"family": fam, "indicator": k,
                                 "share_Delta_neg_low": float((D[~hi] < 0).mean()),
                                 "share_Delta_neg_high": float((D[hi] < 0).mean()),
                                 "n_low": int((~hi).sum()), "n_high": int(hi.sum())})
        for k in INDICATORS:
            x = df[k].to_numpy(float)
            for out_name in ROBUSTNESS_OUTCOMES:
                v = df[out_name].to_numpy(float)
                robust.append({"family": fam, "indicator": k, "outcome": out_name,
                               "n": int(np.isfinite(v).sum()), **boot_summary(
                                   spearman(x, v), np.array([spearman(x[r], v[r]) for r in resamples]))})
        for m in QUANTUM:
            dm = df[f"Delta_{m}"].to_numpy(float)
            ok = np.isfinite(dm)
            for k in INDICATORS:
                x = df[k].to_numpy(float)
                est = spearman(x[ok], dm[ok]) if ok.sum() > 3 else np.nan
                bs = np.array([(lambda r: spearman(x[r], dm[r]) if len(r) > 3 else np.nan)(r[ok[r]])
                               for r in resamples])
                per_model.append({"family": fam, "model": m, "indicator": k, "n": int(ok.sum()),
                                  "median_Delta": float(np.nanmedian(dm)) if ok.any() else np.nan,
                                  **boot_summary(est, bs)})
        vD = np.var(D)
        shares.append({"family": fam, "var_Delta": float(vD),
                       "share_logQ": float(np.var(lQ) / vD) if vD > 0 else np.nan,
                       "share_logC": float(np.var(lC) / vD) if vD > 0 else np.nan,
                       "share_minus2cov": float(-2 * np.cov(lQ, lC, ddof=0)[0, 1] / vD) if vD > 0 else np.nan})
        r = df[["config", "family", "cluster"]].copy()
        r["Delta_r"] = _rank(D) / len(D)
        for k in INDICATORS:
            r[f"{k}_r"] = _rank(df[k].to_numpy(float)) / len(D)
        fam_ranks.append(r)
    prim = pd.DataFrame(primary)
    conf = prim[prim["indicator"].isin(INDICATORS)].copy()
    conf["p_holm_family"] = np.nan
    for fam, g in conf.groupby("family"):
        conf.loc[g.index, "p_holm_family"] = holm(g["p"].to_numpy())
    conf["p_holm_all12"] = holm(conf["p"].to_numpy())
    conf["significant"] = conf["p_holm_family"] < ALPHA
    conf["sign"] = np.sign(conf["rho"])
    conf["verdict"] = np.where(~conf["significant"],
                               np.where((conf["ci_lo"] > -SESOI) & (conf["ci_hi"] < SESOI),
                                        "null: does not usefully predict Delta (CI inside +-0.3)", "inconclusive"),
                               np.where(conf["sign"] == EXPECTED_SIGN, "supported (expected sign)",
                                        "contradicted (opposite sign)"))
    conf["forecastability"] = np.where(conf["significant"] & (conf["partial_ci_includes_zero"] == True),  # noqa: E712
                                       "explained by forecastability or sample size",
                                       np.where(conf["significant"], "survives the control", ""))
    prim = prim.drop(columns=[c for c in ("p_holm_family", "p_holm_all12") if c in prim]).merge(
        conf[["family", "indicator", "p_holm_family", "p_holm_all12", "significant", "verdict", "forecastability"]],
        on=["family", "indicator"], how="left")
    replication = (conf.assign(hit=conf["significant"] & (conf["sign"] == EXPECTED_SIGN))
                   .groupby("indicator")["hit"].sum().astype(int).rename("families_supported").reset_index())
    combined = []
    if fam_ranks:
        R = pd.concat(fam_ranks, ignore_index=True)
        strata = []
        for f in R["family"].unique():
            rows_f = np.where(R["family"] == f)[0]
            cl = R["cluster"].to_numpy()[rows_f]
            strata.append([rows_f[cl == u] for u in np.unique(cl)])
        draws = []
        for _ in range(B):
            idx = []
            for members in strata:
                idx.extend(members[p] for p in rng.integers(0, len(members), len(members)))
            draws.append(np.concatenate(idx))
        for k in INDICATORS:
            x, d = R[f"{k}_r"].to_numpy(), R["Delta_r"].to_numpy()
            combined.append({"indicator": k, "n": len(R), **boot_summary(
                _pearson(x, d), np.array([_pearson(x[r], d[r]) for r in draws]))})
    combined = pd.DataFrame(combined)
    if len(combined):   # Holm over the four indicators at ALPHA (tenth review, 2026-11-21)
        combined["p_holm"] = holm(combined["p"].to_numpy())
        combined["significant"] = combined["p_holm"] < ALPHA
    med = out_df.groupby("family")[["Delta", "Delta_oracle", "Delta_cv_only", *[f"Delta_{m}" for m in QUANTUM],
                                     *[f"twin_logratio_{m}" for m in QUANTUM]]].median()
    extra = {}
    if refs is not None:
        extra = reference_tables(out_df, results, refs)
    if (results["model"] == "Window_Mean").any():
        extra["floor"] = floor_check(out_df, results)
    return {**extra, "outcomes": out_df, "exclusions": excl, "primary": prim, "replication": replication,
            "combined": combined, "which_side": pd.DataFrame(which),
            "which_side_verdict": which_side_verdicts(pd.DataFrame(which)) if which else pd.DataFrame(),
            "variance_shares": pd.DataFrame(shares), "per_model": pd.DataFrame(per_model),
            "medians": med.reset_index(), "one_sided": pd.DataFrame(onesided),
            "robustness": pd.DataFrame(robust), "diagnostics": diagnostics(results),
            "failures": failures(results), "covariates": covinfo,
            "settings": {"B": B, "seed": seed, "alpha": ALPHA, "sesoi": SESOI, "expected_sign": EXPECTED_SIGN}}


# ---------------------------------------------------------------------------------------------
# which side drives Delta, and the mean-forecast floor (decision rules fixed 2026-11-19, fourth review)
# ---------------------------------------------------------------------------------------------
FLOOR_MARGIN = 0.05   # a side is "at the floor" if its test MASE does not beat the window-mean forecast's by more than 5%


def which_side_verdicts(which: pd.DataFrame) -> pd.DataFrame:
    """Per family and indicator, from the 95% CIs of rho(P, log MASE_Q) and rho(P, log MASE_C):
    'classical side only' if the classical CI excludes 0 and the quantum CI includes it; 'quantum side only'
    the reverse; 'both sides' if both exclude 0; 'neither' otherwise. A confirmatory result whose verdict is
    'classical side only' is reported as predicting where classical models are relatively weak."""
    rows = []
    for (fam, k), g in which.groupby(["family", "indicator"]):
        g = g.set_index("with")
        ex = {side: bool(g.loc[side, "ci_lo"] > 0 or g.loc[side, "ci_hi"] < 0) for side in ("logQ", "logC")}
        v = {(True, True): "both sides", (False, True): "classical side only",
             (True, False): "quantum side only", (False, False): "neither"}[(ex["logQ"], ex["logC"])]
        rows.append({"family": fam, "indicator": k, "rho_logQ": g.loc["logQ", "rho"], "rho_logC": g.loc["logC", "rho"],
                     "verdict": v})
    return pd.DataFrame(rows)


def floor_check(out_df: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Per configuration: log(MASE / window-mean MASE) for each side; 'both near floor' if neither side beats
    the window-mean forecast by more than FLOOR_MARGIN; 'quantum better' if Delta < 0."""
    v = _valid(results)
    wm = v[v["model"] == "Window_Mean"].set_index("config")["test_MASE"]
    df = out_df[["config", "family", "Delta", "MASE_Q", "MASE_C"]].copy()
    df["MASE_floor"] = df["config"].map(wm)
    df["Q_vs_floor"] = np.log(df["MASE_Q"] / df["MASE_floor"])
    df["C_vs_floor"] = np.log(df["MASE_C"] / df["MASE_floor"])
    lim = np.log(1 - FLOOR_MARGIN)
    df["both_near_floor"] = (df["Q_vs_floor"] > lim) & (df["C_vs_floor"] > lim)
    df["quantum_better"] = df["Delta"] < 0
    return df


# ---------------------------------------------------------------------------------------------
# state-of-the-art reference C_best and the subset-vs-full-set gap (secondary)
# ---------------------------------------------------------------------------------------------
GIFT_NAMES = {"Seasonal_Naive": "Seasonal_Naive", "Auto_ETS": "Auto_ETS", "Auto_ARIMA": "Auto_Arima"}


def load_references(root: Path = ROOT) -> dict:
    b = root / "data" / "baselines"
    return {"pool": pd.read_csv(root / "data" / "manifest" / "candidate_pool.csv"),
            "gift": pd.read_csv(b / "gift_eval_classical.csv"),
            "dysts_clean": pd.read_csv(b / "dysts_classical_rescored.csv"),
            "dysts_noisy": pd.read_csv(b / "dysts_darts_noisy_scores.csv"),
            "synthetic": pd.read_csv(b / "synthetic_classical.csv")}


def c_best(refs: dict) -> pd.Series:
    """Per configuration, the state-of-the-art classical test MASE selected by test score (paper: C_best):
    real-world - best of the 17 classical leaderboard models (full set, snapshot cfaefe0);
    chaotic    - best of the 16 published dysts models rescored on 30 steps (clean) or re-run on the
                 recreated noisy series (noisy);
    synthetic  - best of the five statistical baselines of Step 1 (no published models exist)."""
    out = {}
    pool = refs["pool"]
    for _, r in pool[pool["family"] == "gift_eval"].iterrows():
        out[r["config"]] = r["best_classical_MASE"]
    dc = refs["dysts_clean"]
    dc = dc[(dc["noise"] == "clean") & (dc["granularity"] == 15)].groupby("system")["mase"].min()
    for sysname, v in dc.items():
        out[f"{sysname}/ppp15/clean"] = v
    for sysname, v in refs["dysts_noisy"].groupby("system")["mase"].min().items():
        out[f"{sysname}/ppp15/noisy"] = v
    sy = refs["synthetic"]
    for cfg, v in sy[sy["model"] != "Oracle"].groupby("config")["MASE"].min().items():
        out[cfg] = v
    return pd.Series(out, name="C_best")


def reference_tables(out_df: pd.DataFrame, results: pd.DataFrame, refs: dict) -> dict:
    """Delta against C_best (and, real-world, against C_best rescaled by Seasonal Naive subset/full), and the
    subset-vs-full gap log(MASE_subset / MASE_full) of the three statistical models we run ourselves.
    AutoARIMA's gap includes our non-seasonal search for season lengths > 15."""
    cb = c_best(refs)
    v = _valid(results)
    sub = v[v["model"].isin(GIFT_NAMES)].pivot_table(index="config", columns="model", values="test_MASE")
    gift = refs["gift"].pivot_table(index="config", columns="model", values="MASE")
    pool = refs["pool"].set_index("config")
    d = out_df[["config", "family", "MASE_Q", "Delta"]].copy()
    d["C_best"] = d["config"].map(cb)
    d["Delta_best"] = np.log(d["MASE_Q"] / d["C_best"])
    sn_ratio = (d["config"].map(sub.get("Seasonal_Naive", pd.Series(dtype=float)))
                / d["config"].map(pool["seasonal_naive_MASE"]))
    d["C_best_rescaled"] = np.where(d["family"] == "real_world", d["C_best"] * sn_ratio, np.nan)
    d["Delta_best_rescaled"] = np.log(d["MASE_Q"] / d["C_best_rescaled"])
    gap = []
    for cfg in out_df.loc[out_df["family"] == "real_world", "config"]:
        for ours, theirs in GIFT_NAMES.items():
            a = sub.loc[cfg, ours] if cfg in sub.index and ours in sub.columns else np.nan
            b_ = gift.loc[cfg, theirs] if cfg in gift.index and theirs in gift.columns else np.nan
            gap.append({"config": cfg, "model": ours, "MASE_subset": a, "MASE_full": b_,
                        "log_gap": np.log(a / b_) if a > 0 and b_ > 0 else np.nan})
    gap = pd.DataFrame(gap)
    summ = gap.groupby("model")["log_gap"].agg(["median", "min", "max", "count"]).reset_index()
    return {"c_best": d, "subset_gap": gap, "subset_gap_summary": summ}


# ---------------------------------------------------------------------------------------------
# simulation vs hardware (secondary): rank agreement of Delta on the hardware windows
# ---------------------------------------------------------------------------------------------
def hardware_agreement(run_dirs: list[Path], out_df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """For each hardware (or noisy-simulator) run: per configuration and model, MASE of the run's forecasts
    and of the exact simulation on the run's windows (qaio.qpu.study_report, study_windows.json), and the
    MASE of the configuration's selected classical model (outcomes model_C, its saved Step-3 test forecasts)
    on the same windows; Delta_run = log(MASE_run / MASE_C), Delta_sim = log(MASE_exact / MASE_C) and their
    Spearman rank agreement across (configuration, model) pairs."""
    from qaio.qpu import study_windows, window_mase
    rows = []
    sel = out_df.set_index("config")["model_C"]
    for rd in run_dirs:
        recs = json.loads((Path(rd) / "study_windows.json").read_text())
        by: dict = {}
        for r in recs:
            by.setdefault((r["config"], r["model"]), []).append(r)
        for (cfg, model), g in by.items():
            if cfg not in sel.index:
                continue
            wins, info = study_windows(cfg)
            wk = {w["k"]: w for w in wins}
            npz = np.load(Path(results_dir) / sel[cfg] / (cfg.replace("/", "__") + ".npz"))
            fc = npz["test_forecast"]
            sc = nc = 0
            for r in g:
                w = wk[r["window"]]
                # forecasts are matched by window index; check it is the same window (series and date)
                if "test_items" in npz.files and "start" in w:
                    k = r["window"]
                    if str(npz["test_items"][k]) != w["item_id"] or str(npz["test_starts"][k]) != w["start"]:
                        raise ValueError(f"{cfg} window {k}: classical forecast is for {npz['test_items'][k]} "
                                         f"{npz['test_starts'][k]}, hardware window is {w['item_id']} {w['start']}")
                a, n = window_mase(w["y"], fc[r["window"]], w["hist"], info["m"])
                sc += a; nc += n
            n = sum(r["n_targets"] for r in g)
            m_run, m_ex = sum(r["mase_sum_run"] for r in g) / n, sum(r["mase_sum_exact"] for r in g) / n
            rows.append({"run": Path(rd).name, "config": cfg, "model": model, "n_windows": len(g),
                         "MASE_run": m_run, "MASE_exact": m_ex, "MASE_C": sc / nc,
                         "Delta_run": np.log(m_run / (sc / nc)), "Delta_sim": np.log(m_ex / (sc / nc))})
    df = pd.DataFrame(rows)
    if len(df) >= 4:
        df.attrs["rank_agreement"] = {run: spearman(g["Delta_run"], g["Delta_sim"]) for run, g in df.groupby("run")}
    return df


def diagnostics(results: pd.DataFrame) -> pd.DataFrame:
    """Share of valid configurations selecting the largest depth (and each coupling graph) per model."""
    rows = []
    if "hp" not in results:
        return pd.DataFrame(rows)
    v = _valid(results)
    for m, (key, cap) in DEPTH_KEYS.items():
        hp = [json.loads(h) if isinstance(h, str) else (h or {}) for h in v.loc[v["model"] == m, "hp"]]
        if hp:
            rows.append({"model": m, "parameter": key, "share_at_cap": float(np.mean([h.get(key) == cap for h in hp])),
                         "n": len(hp), **{f"share_conn_{c}": float(np.mean([h.get("conn") == c for h in hp]))
                                          for c in sorted({h.get("conn") for h in hp if "conn" in h})}})
    # coupling scale of the random reservoirs, their feature spread (concentration) and, for the
    # gradient-trained models, the share of tuning trials that ran to the epoch cap (decided 2026-11-21)
    for m in ("M3_qelm", "M4_recurrent_qrc"):
        g = v[v["model"] == m]
        hp = [json.loads(h) if isinstance(h, str) else (h or {}) for h in g["hp"]]
        if hp:
            rows.append({"model": m, "parameter": "s", "n": len(hp),
                         **{f"share_s_{s}": float(np.mean([h.get("s") == s for h in hp])) for s in (0.1, 0.3, 1.0)},
                         **({"feature_spread_median": float(g["feature_spread"].median())}
                            if "feature_spread" in g else {})})
    if "share_trials_at_epoch_cap" in v:
        for m, g in v[v["share_trials_at_epoch_cap"].notna()].groupby("model"):
            rows.append({"model": m, "parameter": "epochs", "n": len(g),
                         "share_trials_at_epoch_cap_mean": float(g["share_trials_at_epoch_cap"].mean())})
    return pd.DataFrame(rows)


def failures(results: pd.DataFrame) -> pd.DataFrame:
    return results.groupby(["model", "status"]).size().rename("n").reset_index()


def provenance_check(results: pd.DataFrame) -> pd.DataFrame:
    """Rows whose result was not produced by the frozen code: no freeze tag at run time (e.g. a pre-tag
    statistical run), frozen paths changed since the tag, a declared deviation, uncommitted changes, or a
    dry run. These are flagged (and reported), never silently mixed in."""
    cols = {c: results[c] if c in results else pd.Series([None] * len(results), index=results.index)
            for c in ("tag_commit", "frozen_paths_changed_since_tag", "deviation", "dirty", "dry_run", "commit")}
    reasons = []
    for i in results.index:
        r = []
        if not cols["tag_commit"][i] or (isinstance(cols["tag_commit"][i], float) and np.isnan(cols["tag_commit"][i])):
            r.append("no freeze tag at run time")
        if cols["frozen_paths_changed_since_tag"][i] is True or str(cols["frozen_paths_changed_since_tag"][i]) == "True":
            r.append("frozen paths changed since the tag")
        dev = cols["deviation"][i]
        if dev is not None and not (isinstance(dev, float) and np.isnan(dev)) and str(dev):
            r.append(f"deviation: {dev}")
        if str(cols["dirty"][i]) == "True":
            r.append("uncommitted changes")
        if str(cols["dry_run"][i]) == "True":
            r.append("dry run")
        reasons.append("; ".join(r))
    out = results[["model", "config"]].copy()
    out["commit"] = cols["commit"].values
    out["flag"] = reasons
    return out[out["flag"] != ""]


def floor_rank_stability(indicators: pd.DataFrame, alternatives: dict[str, pd.DataFrame],
                         sample: pd.DataFrame) -> pd.DataFrame:
    """Robustness (paper "Floor"): Spearman rank correlation, per family and indicator, between the indicator
    at the primary floor c = 0.3 and at each alternative floor (files from qaio.indicators --floor)."""
    rows = []
    base = sample.merge(indicators[["config", *INDICATORS]], on="config")
    for label, alt in alternatives.items():
        m = base.merge(alt[["config", *INDICATORS]], on="config", suffixes=("", "_alt"))
        for fam, g in m.groupby("family"):
            for k in INDICATORS:
                rows.append({"floor": label, "family": fam, "indicator": k, "n": len(g),
                             "spearman_vs_c0.3": spearman(g[k], g[f"{k}_alt"])})
    return pd.DataFrame(rows)


def _sha256(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / f"{k}.csv", index=False)
    summary = {"settings": res["settings"], "covariates": res["covariates"],
               "inputs": res.get("inputs", {}),
               "n_flagged_result_rows": int(len(res.get("provenance_flags", []))),
               "n_analysed": res["outcomes"].groupby("family").size().to_dict(),
               "n_excluded": len(res["exclusions"]),
               "confirmatory": res["primary"][res["primary"]["indicator"].isin(INDICATORS)][
                   ["family", "indicator", "rho", "ci_lo", "ci_hi", "p", "p_holm_family", "verdict"]
               ].to_dict(orient="records"),
               "replication": res["replication"].to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m qaio.analysis")
    ap.add_argument("--results", default=str(ROOT / "data" / "results" / "step3" / "results.csv"))
    ap.add_argument("--indicators", default=str(ROOT / "data" / "indicators" / "indicators.csv"))
    ap.add_argument("--controls", default=str(ROOT / "data" / "indicators" / "controls.csv"))
    ap.add_argument("--sample", default=str(ROOT / "data" / "manifest" / "step3_sample.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "results" / "analysis"))
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--floor-indicators", nargs="*", default=[],
                    help="indicator files at other normalisation floors (data/results/indicators_floor/*.csv)")
    ap.add_argument("--hardware-runs", nargs="*", default=[],
                    help="run directories (runs/study<s>_qpu, ..._sim_noisy) for the simulation-vs-hardware comparison")
    a = ap.parse_args(argv)
    if Path(a.indicators).resolve() != (ROOT / "data" / "indicators" / "indicators.csv").resolve() \
            and Path(a.out).resolve() == (ROOT / "data" / "results" / "analysis").resolve():
        raise SystemExit("--indicators is not the frozen indicator file: pass --out (e.g. "
                         "../data/results/analysis_floor_c0.1) so the primary results are not overwritten")
    results = pd.read_csv(a.results)
    res = analyse(results, pd.read_csv(a.indicators), pd.read_csv(a.controls),
                  pd.read_csv(a.sample), B=a.B, refs=load_references())
    import subprocess
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, text=True).stdout.strip()  # noqa: E731
    res["inputs"] = {"analysis_commit": git("rev-parse", "HEAD"), "freeze_tag": git("rev-list", "-n", "1", "prereg-frozen"),
                     **{f"sha256:{Path(p).name}": _sha256(p) for p in (a.results, a.indicators, a.controls, a.sample)}}
    res["provenance_flags"] = provenance_check(results)
    if len(res["provenance_flags"]):
        print(f"WARNING: {len(res['provenance_flags'])} result rows were not produced by the frozen code "
              f"(see provenance_flags.csv), e.g. {res['provenance_flags'].iloc[0].to_dict()}")
    if a.floor_indicators:
        res["floor_rank_stability"] = floor_rank_stability(
            pd.read_csv(a.indicators), {Path(p).stem: pd.read_csv(p) for p in a.floor_indicators}, pd.read_csv(a.sample))
    if a.hardware_runs:
        hw = hardware_agreement([Path(x) for x in a.hardware_runs], res["outcomes"], Path(a.results).parent)
        res["hardware"] = hw
        res["hardware_rank_agreement"] = pd.DataFrame(
            [{"run": k, "spearman_Delta_run_vs_sim": v} for k, v in hw.attrs.get("rank_agreement", {}).items()])
    write(res, Path(a.out))
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(res["primary"][res["primary"]["indicator"].isin(INDICATORS)][
            ["family", "indicator", "n", "n_clusters", "rho", "ci_lo", "ci_hi", "p", "p_holm_family",
             "partial_rho", "verdict"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(res["replication"].to_string(index=False))
    return res


if __name__ == "__main__":
    main()
