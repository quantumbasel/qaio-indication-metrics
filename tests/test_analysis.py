"""Analysis script on made-up results with planted correlations (no study data)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio import analysis as A  # noqa: E402


def fake(seed=0, plant=None, confound=False):
    """Fake sample (20 synthetic, 118 chaotic in 59 systems, 50 real-world in 28 datasets), indicators,
    controls and results. plant: {(family, indicator): slope} makes the quantum test MASE depend on the
    indicator. confound: Delta in real_world driven by a control feature that P2 copies."""
    rng = np.random.default_rng(seed)
    plant = plant or {}
    cfgs = [(f"syn{i}", "synthetic") for i in range(20)]
    cfgs += [(f"Sys{i}/ppp15/{v}", "chaotic") for i in range(59) for v in ("clean", "noisy")]
    cfgs += [(f"ds{i % 28}/F{i}/short", "real_world") for i in range(50)]
    sample = pd.DataFrame(cfgs, columns=["config", "family"])
    n = len(sample)
    ind = pd.DataFrame({"config": sample.config, "N_train": rng.integers(500, 5000, n)})
    for k in ("P1", "P2", "P3", "P4", "P3_any"):
        ind[k] = rng.normal(size=n)
    feats = [*A.CONTROL_FEATURES_6, *[f"c22_f{j}" for j in range(22)]]
    ctr = pd.DataFrame(rng.normal(size=(n, 28)), columns=feats)
    ctr.insert(0, "config", sample.config)
    ctr["lyapunov_max"] = rng.exponential(size=n)
    shift = np.zeros(n)
    for (fam, k), slope in plant.items():
        m = (sample.family == fam).to_numpy()
        shift[m] += slope * ind.loc[m, k].to_numpy()
    if confound:   # one latent forecastability factor drives the controls (so it is PC1), P2 and Delta
        m = (sample.family == "real_world").to_numpy()
        lat = rng.normal(size=m.sum())
        ctr.loc[m, feats] = lat[:, None] + 0.3 * rng.normal(size=(m.sum(), 28))
        ind.loc[m, "P2"] = lat + 0.05 * rng.normal(size=m.sum())
        shift[m] += -0.8 * lat
    rows = []
    for i, (cfg, fam) in enumerate(cfgs):
        base = rng.uniform(0.5, 2)
        for mdl in [*A.QUANTUM, *A.c_cap(), *set(A.TWINS.values())]:
            q = mdl in A.QUANTUM
            t = base * np.exp((shift[i] if q else 0) + 0.3 * rng.normal() + (0.2 if q else 0))
            rows.append({"model": mdl, "config": cfg, "status": "ok", "val_MASE": t * np.exp(0.05 * rng.normal()),
                         "test_MASE": t, "hp": '{"L": 3, "D": 3, "degree": 3, "hidden": 42, "conn": "ring"}'})
    res = pd.DataFrame(rows)
    res.loc[(res.config == "syn0") & res.model.isin(A.QUANTUM), "status"] = "failed"   # excluded config
    return res, ind, ctr, sample


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(A.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.isnan(A.holm(np.array([np.nan, 0.01])))[0]


def test_outcome_selects_by_validation_not_test():
    res = pd.DataFrame([
        {"model": "M2_projected_kernel", "config": "c", "status": "ok", "val_MASE": 1.0, "test_MASE": 2.0},
        {"model": "M3_qelm", "config": "c", "status": "ok", "val_MASE": 1.5, "test_MASE": 0.5},
        {"model": "linear_on_lags", "config": "c", "status": "ok", "val_MASE": 1.0, "test_MASE": 1.0},
        {"model": "Auto_ETS", "config": "c", "status": "failed", "val_MASE": 0.1, "test_MASE": 0.1}])
    out, excl = A.outcomes(res, pd.DataFrame({"config": ["c"], "family": ["synthetic"]}))
    r = out.iloc[0]
    assert r.model_Q == "M2_projected_kernel" and r.model_C == "linear_on_lags"
    assert np.isclose(r.Delta, np.log(2.0)) and np.isclose(r.Delta_oracle, np.log(0.5)) and excl.empty


def test_planted_correlation_detected_and_nulls_behave():
    res, ind, ctr, sample = fake(plant={("chaotic", "P1"): -0.8})
    out = A.analyse(res, ind, ctr, sample, B=400, seed=1)
    pr = out["primary"].set_index(["family", "indicator"])
    hit = pr.loc[("chaotic", "P1")]
    assert hit.rho < -0.5 and hit.significant and hit.verdict.startswith("supported")
    assert hit.partial_rho < -0.4                                      # not explained by the controls
    assert hit.forecastability == "survives the control"
    others = pr.drop(index=("chaotic", "P1")).loc[lambda d: d.index.get_level_values(1).isin(A.INDICATORS)]
    assert others.significant.sum() <= 1                               # nulls: at most a chance hit
    assert (out["exclusions"].config == "syn0").all() and len(out["exclusions"]) == 1
    rep = out["replication"].set_index("indicator")["families_supported"]
    assert rep["P1"] == 1
    ws = out["which_side"].set_index(["family", "indicator", "with"])
    assert ws.loc[("chaotic", "P1", "logQ")].rho < -0.3 and abs(ws.loc[("chaotic", "P1", "logC")].rho) < 0.3
    assert out["combined"].set_index("indicator").loc["P1", "rho"] < -0.2
    assert {"p_holm", "significant"} <= set(out["combined"].columns)
    assert (out["combined"]["p_holm"] >= out["combined"]["p"]).all()
    assert (out["diagnostics"].dropna(subset=["share_at_cap"]).share_at_cap == 1).all()


def test_cv_only_robustness_and_nan_handling():
    res, ind, ctr, sample = fake(seed=4, plant={("chaotic", "P2"): -0.8})
    ind.loc[ind.config.str.startswith("Sys0/"), "P2"] = np.nan          # a missing indicator value
    out = A.analyse(res, ind, ctr, sample, B=200, seed=3)
    rb = out["robustness"].set_index(["family", "indicator", "outcome"])
    assert rb.loc[("chaotic", "P2", "Delta_cv_only")].rho < -0.4         # planted effect survives
    pr = out["primary"].set_index(["family", "indicator"]).loc[("chaotic", "P2")]
    assert np.isfinite(pr.rho) and pr.rho < -0.4
    assert np.isclose(A.spearman([1, 2, np.nan, 4, 5], [2, 4, 6, 8, 10]), 1.0)


def test_validation_tuned_matches_runner():
    from qaio.step3 import GRADIENT_TRAINED
    assert A.VALIDATION_TUNED == set(GRADIENT_TRAINED)


def test_partial_removes_confounded_correlation():
    res, ind, ctr, sample = fake(seed=3, confound=True)
    pr = A.analyse(res, ind, ctr, sample, B=300, seed=2)["primary"].set_index(["family", "indicator"])
    r = pr.loc[("real_world", "P2")]
    assert r.rho < -0.4 and abs(r.partial_rho) < abs(r.rho) / 2
    assert r.partial_ci_includes_zero and r.forecastability == "explained by forecastability or sample size"


def test_bootstrap_is_reproducible_and_clustered():
    res, ind, ctr, sample = fake(seed=5)
    a = A.analyse(res, ind, ctr, sample, B=200, seed=7)["primary"]
    b = A.analyse(res, ind, ctr, sample, B=200, seed=7)["primary"]
    assert np.allclose(a[["rho", "ci_lo", "ci_hi", "p"]].to_numpy(), b[["rho", "ci_lo", "ci_hi", "p"]].to_numpy(),
                       equal_nan=True)
    rs = A.cluster_resamples(np.array(["a", "a", "b", "c"]), 50, np.random.default_rng(0))
    assert all(len(r) in (3, 4, 5, 6) for r in rs)                    # whole clusters drawn
    for r in rs:
        assert (r == 0).sum() == (r == 1).sum()                       # the two rows of cluster a together


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all analysis tests passed")


def test_which_side_rule():
    w = pd.DataFrame([
        {"family": "chaotic", "indicator": "P1", "with": "logQ", "rho": 0.05, "ci_lo": -0.2, "ci_hi": 0.3},
        {"family": "chaotic", "indicator": "P1", "with": "logC", "rho": 0.5, "ci_lo": 0.3, "ci_hi": 0.7},
        {"family": "chaotic", "indicator": "P2", "with": "logQ", "rho": -0.5, "ci_lo": -0.7, "ci_hi": -0.3},
        {"family": "chaotic", "indicator": "P2", "with": "logC", "rho": -0.4, "ci_lo": -0.6, "ci_hi": -0.1}])
    v = A.which_side_verdicts(w).set_index("indicator")["verdict"]
    assert v["P1"] == "classical side only" and v["P2"] == "both sides"


def test_floor_check_and_references():
    res, ind, ctr, sample = fake(seed=6)
    wm = res[res.model == "Auto_ETS"].copy()
    wm["model"] = "Window_Mean"
    wm[["val_MASE", "test_MASE"]] *= 1.02
    res = pd.concat([res, wm], ignore_index=True)
    cfgs = sample.config.tolist()
    rw = sample[sample.family == "real_world"].config
    refs = {"pool": pd.DataFrame({"config": rw, "family": "gift_eval", "best_classical_MASE": 0.8,
                                  "seasonal_naive_MASE": 1.0}),
            "gift": pd.DataFrame([{"config": c, "model": m, "MASE": 1.0} for c in rw
                                  for m in ("Seasonal_Naive", "Auto_ETS", "Auto_Arima")]),
            "dysts_clean": pd.DataFrame([{"system": f"Sys{i}", "noise": "clean", "granularity": 15, "mase": 0.5}
                                         for i in range(59)]),
            "dysts_noisy": pd.DataFrame([{"system": f"Sys{i}", "mase": 0.6} for i in range(59)]),
            "synthetic": pd.DataFrame([{"config": c, "model": "Auto_ETS", "MASE": 0.9} for c in cfgs if c.startswith("syn")])}
    out = A.analyse(res, ind, ctr, sample, B=50, seed=1, refs=refs)
    assert out["c_best"]["C_best"].notna().all()
    assert out["c_best"].loc[out["c_best"].family == "real_world", "Delta_best_rescaled"].notna().all()
    assert set(out["subset_gap_summary"]["model"]) == {"Seasonal_Naive", "Auto_ETS", "Auto_ARIMA"}
    f = out["floor"]
    assert f["MASE_floor"].notna().all() and f["both_near_floor"].dtype == bool
    assert set(out["which_side_verdict"]["verdict"]) <= {"both sides", "classical side only", "quantum side only", "neither"}


def test_hardware_agreement(tmp_path, monkeypatch):
    import json as _json
    from qaio import qpu
    rng = np.random.default_rng(0)
    wins = [{"k": k, "item_id": "s", "start": f"2000-01-{k + 1:02d}", "x": np.zeros(6), "mu": 0.0, "sd": 1.0,
             "hist": rng.normal(size=40), "y": rng.normal(size=2)} for k in range(6)]
    monkeypatch.setattr(qpu, "study_windows", lambda cfg: (wins, {"m": 1, "log1p": False, "H": 2}))
    (tmp_path / "res" / "linear_on_lags").mkdir(parents=True)
    np.savez(tmp_path / "res" / "linear_on_lags" / "cfgA.npz", test_forecast=rng.normal(size=(6, 2)),
             test_items=np.array(["s"] * 6), test_starts=np.array([f"2000-01-{k + 1:02d}" for k in range(6)]))
    rd = tmp_path / "study1_qpu"
    rd.mkdir()
    recs = []
    for model, scale in (("M1_reupload_per_qubit", 1.0), ("M3_qelm", 2.0)):
        for k in range(4):
            recs.append({"config": "cfgA", "model": model, "window": k, "mase_sum_run": scale * 1.1,
                         "mase_sum_exact": scale, "n_targets": 2})
    (rd / "study_windows.json").write_text(_json.dumps(recs))
    out = pd.DataFrame({"config": ["cfgA"], "model_C": ["linear_on_lags"]})
    hw = A.hardware_agreement([rd], out, tmp_path / "res")
    assert len(hw) == 2 and np.allclose(hw.Delta_run - hw.Delta_sim, np.log(1.1))
    # a misaligned classical forecast file is refused, not silently compared
    np.savez(tmp_path / "res" / "linear_on_lags" / "cfgA.npz", test_forecast=rng.normal(size=(6, 2)),
             test_items=np.array(["s"] * 6), test_starts=np.array([f"2000-02-{k + 1:02d}" for k in range(6)]))
    with pytest.raises(ValueError, match="classical forecast is for"):
        A.hardware_agreement([rd], out, tmp_path / "res")


def test_provenance_check_flags_non_frozen_rows():
    r = pd.DataFrame({"model": ["a", "b", "c", "d"], "config": ["x"] * 4, "commit": ["t"] * 4,
                      "tag_commit": ["t", None, "t", "t"], "frozen_paths_changed_since_tag": [False, False, True, False],
                      "deviation": [None, None, "fix", None], "dirty": [False, False, False, True],
                      "dry_run": [False] * 4})
    f = A.provenance_check(r)
    assert list(f["model"]) == ["b", "c", "d"]
    assert "no freeze tag" in f.iloc[0]["flag"] and "deviation: fix" in f.iloc[1]["flag"]
    assert "uncommitted" in f.iloc[2]["flag"]
    # results without provenance columns (e.g. an old file) are all flagged, not silently accepted
    assert len(A.provenance_check(r[["model", "config"]])) == 4


def test_floor_rank_stability():
    _, ind, _, sample = fake()
    alt = ind.copy()
    alt["P1"] = -alt["P1"]
    st = A.floor_rank_stability(ind, {"c0.1": alt}, sample)
    assert len(st) == 3 * 4
    assert np.allclose(st[st.indicator == "P2"]["spearman_vs_c0.3"], 1.0)
    assert np.allclose(st[st.indicator == "P1"]["spearman_vs_c0.3"], -1.0)
