"""Checks of the Step-3 tuning machinery on dummy data (no real data, nothing scored)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest  # noqa: E402

from qaio import step3  # noqa: E402
from qaio.step3 import AllTrialsFailed, blocked_folds, early_stop_split, tune_and_fit  # noqa: E402


def test_blocked_folds_partition_and_gap():
    rng = np.random.default_rng(0)
    H = 6
    series = np.repeat([0, 1, 2], 100)
    origin = np.concatenate([np.arange(100) + 10, np.arange(100) + 10, np.arange(100) + 50])
    perm = rng.permutation(len(series))          # window files are stored in shuffled order
    series, origin = series[perm], origin[perm]
    folds = blocked_folds(series, origin, H)
    tests = np.concatenate([te for _, te in folds])
    assert len(folds) == 5 and np.array_equal(np.sort(tests), np.arange(len(series)))
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0
        for s in np.unique(series[te]):
            o_te = origin[te][series[te] == s]
            o_tr = origin[tr][series[tr] == s]
            # contiguous block per series
            assert o_te.max() - o_te.min() + 1 == len(o_te)
            # no training target range [o, o+H) overlaps a held-out target range
            assert not np.any((o_tr > o_te.min() - H) & (o_tr < o_te.max() + H))


def test_blocked_folds_falls_back_to_series_folds_for_short_series():
    # car-parts-like: many series with 4 windows each, gap H = 12 removes all same-series training windows
    series = np.repeat(np.arange(300), 4)
    origin = np.tile(np.arange(12, 16), 300)
    folds = blocked_folds(series, origin, 12)
    assert len(folds) == 5
    for tr, te in folds:
        assert len(tr) > 0 and len(np.intersect1d(series[tr], series[te])) == 0   # whole series held out
    assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(series)))
    # one long series (dysts-like) keeps time blocks even when training folds are small
    f1 = blocked_folds(np.zeros(106, int), np.arange(106) + 15, 30)
    assert all(len(np.intersect1d(tr, te)) == 0 for tr, te in f1)


def test_tune_and_fit_runs_both_criteria():
    rng = np.random.default_rng(1)
    N, H = 400, 4
    X = rng.uniform(-3, 3, (N, 6))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(N, H))
    d = {"Xt": X, "Yt": Y, "series": np.zeros(N, int), "origin": np.arange(N), "Xv": X[:20], "Yv": Y[:20],
         "Xf": X, "Yf": Y, "series_f": np.zeros(N, int), "origin_f": np.arange(N)}
    for model, crit in (("linear_on_lags", "blocked_cv"), ("LightGBM", "validation"), ("twin_M1_MLP21", "validation")):
        final, tuned, hp, log, _ = tune_and_fit(model, d, seed=0, n_trials=2)
        assert all(t["criterion"] == crit for t in log) and final.predict(X[:5]).shape == (5, H)
        assert tuned.predict(X[:5]).shape == (5, H)


def test_early_stop_split_holds_out_latest_windows_with_gap():
    H = 5
    series = np.repeat([0, 1], 100)
    origin = np.tile(np.arange(100), 2)
    perm = np.random.default_rng(0).permutation(200)
    series, origin = series[perm], origin[perm]
    fit, stop = early_stop_split(series, origin, H)
    assert len(stop) == 20 and set(origin[stop]) == set(range(90, 100))
    assert origin[fit].max() <= 90 - H and len(np.intersect1d(fit, stop)) == 0
    # many short series (car parts): whole series held out instead
    s2, o2 = np.repeat(np.arange(300), 4), np.tile(np.arange(4), 300)
    f2, t2 = early_stop_split(s2, o2, 12)
    assert len(np.intersect1d(s2[f2], s2[t2])) == 0 and len(f2) > 0.8 * len(s2)


def test_failures_are_recorded_not_raised():
    d = {"Xt": np.zeros((50, 6)), "Yt": np.full((50, 3), np.nan), "series": np.zeros(50, int),
         "origin": np.arange(50), "Xv": np.zeros((5, 6)), "Yv": np.zeros((5, 3)), "Xf": np.zeros((50, 6)),
         "Yf": np.zeros((50, 3)), "series_f": np.zeros(50, int), "origin_f": np.arange(50)}
    with pytest.raises(AllTrialsFailed):          # all-NaN tuning targets: every trial's score is NaN
        tune_and_fit("linear_on_lags", d, seed=0, n_trials=2)


def test_driver_refuses_without_freeze_tag(monkeypatch, tmp_path):
    monkeypatch.setattr(step3, "RESULTS", tmp_path)          # never touch the real results folder
    monkeypatch.setattr(step3, "verify_data", lambda: [])
    monkeypatch.setattr(step3, "provenance", lambda: {"commit": "x", "dirty": [], "frozen": False, "tag_commit": None})
    monkeypatch.setattr(step3, "sample_configs", lambda: [])
    for models in (["M3_qelm"], ["linear_on_lags"], ["Auto_ETS", "M2_projected_kernel"]):
        with pytest.raises(SystemExit, match="does not exist"):
            step3.drive(models)
    step3.drive(["Auto_ETS"])                      # statistical models only: allowed (no jobs here)
    monkeypatch.setattr(step3, "provenance", lambda: {"commit": "x", "dirty": ["src/a.py"], "frozen": True,
                                                      "tag_commit": "x", "frozen_paths_changed_since_tag": False})
    with pytest.raises(SystemExit, match="uncommitted"):
        step3.drive(["M3_qelm"])
    monkeypatch.setattr(step3, "provenance", lambda: {"commit": "b", "dirty": [], "frozen": True, "tag_commit": "a",
                                                      "frozen_paths_changed_since_tag": True})
    with pytest.raises(SystemExit, match="differ from the frozen"):
        step3.drive(["M3_qelm"])
    step3.drive(["M3_qelm"], deviation="test")      # allowed with a recorded deviation (no jobs here)
    # a later commit that changes only the paper or docs is not a deviation
    monkeypatch.setattr(step3, "provenance", lambda: {"commit": "c", "dirty": [], "frozen": True, "tag_commit": "a",
                                                      "frozen_paths_changed_since_tag": False})
    step3.drive(["M3_qelm"])


def test_run_one_end_to_end_on_made_up_series(monkeypatch, tmp_path):
    """run_one with a quantum and a classical model on random series (no study data): result files,
    validation MASE before refit, forecasts, pickled quantum model."""
    pytest.importorskip("gluonts")
    import json as _json
    import pandas as pd
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    rng = np.random.default_rng(0)
    H, lags = 4, [1, 2, 3, 4, 5, 6]
    entries = [{"item_id": f"s{k}", "start": pd.Period("2000-01-01 00:00", freq="h"),
                "target": np.sin(np.arange(200) / 5 + k) + 0.1 * rng.normal(size=200)} for k in range(3)]

    def setup(r, selection, lags_, W=3):
        ds = ListDataset(entries, freq="h")
        _, tmpl = split(ds, offset=-H * W)
        return tmpl.generate_instances(prediction_length=H, windows=W, distance=H), 1, {e["item_id"]: 1.0 for e in entries}, False, H
    N = 120
    X = rng.uniform(-2, 2, (N, 6))
    Y = rng.normal(size=(N, H))
    d = {"Xt": X, "Yt": Y, "series": np.repeat([0, 1, 2], 40), "origin": np.tile(np.arange(40), 3),
         "Xv": X[:3], "Yv": Y[:3], "Xf": X, "Yf": Y, "series_f": np.repeat([0, 1, 2], 40), "origin_f": np.tile(np.arange(40), 3)}
    monkeypatch.setattr(step3, "RESULTS", tmp_path)
    monkeypatch.setattr(step3, "pool_row", lambda c: pd.Series({"config": c, "family": "synthetic"}))
    monkeypatch.setattr(step3, "_context", lambda: {"pipe": pd.DataFrame({"lags": [str(lags)]}, index=["fake"]),
                                                    "selection": {}})
    monkeypatch.setattr(step3, "val_setup", lambda r, s, l: setup(r, s, l, W=1))
    monkeypatch.setattr(step3, "test_setup", setup)
    monkeypatch.setattr(step3, "tuning_data", lambda c, f: d)
    monkeypatch.setattr(step3, "N_TRIALS", 6)
    models = ["M3_qelm", "M2_projected_kernel", "M4_recurrent_qrc", "linear_on_lags"]
    try:
        import torch  # noqa: F401  (M1 needs torch; runs on the Mac)
        models += ["M1_reupload_per_qubit", "M1_reupload_entangling"]
    except ImportError:
        pass
    for model in models:
        (tmp_path / model).mkdir()
        res = step3.run_one((model, "fake", {"commit": "abc"}))
        assert res["status"] == "ok", _json.loads((tmp_path / model / "fake.json").read_text()).get("error")
        rec = _json.loads((tmp_path / model / "fake.json").read_text())
        assert rec["provenance"]["commit"] == "abc" and np.isfinite(rec["val_metrics"]["MASE"])
        f = np.load(tmp_path / model / "fake.npz")
        assert f["test_forecast"].shape == (9, H) and f["val_forecast"].shape == (3, H)
        assert (tmp_path / model / "fake.pkl").exists() == (model in step3.QUANTUM)
        if model in step3.HARDWARE_MODELS:       # hardware setting fitted and saved inside the Step-3 run
            hw = rec["hardware"]
            assert ("error" in hw and "two-qubit" in hw["error"]) or (
                (tmp_path / model / "fake.hw.pkl").exists() and hw["two_qubit_gates"] <= 30)


if __name__ == "__main__":
    test_blocked_folds_partition_and_gap()
    test_blocked_folds_falls_back_to_series_folds_for_short_series()
    test_tune_and_fit_runs_both_criteria()
    test_early_stop_split_holds_out_latest_windows_with_gap()
    test_failures_are_recorded_not_raised()
    print("step3 tests passed (run pytest for the monkeypatch tests)")


def test_driver_refuses_changed_data(monkeypatch, tmp_path):
    monkeypatch.setattr(step3, "RESULTS", tmp_path)
    monkeypatch.setattr(step3, "provenance", lambda: {"commit": "a", "dirty": [], "frozen": True, "tag_commit": "a",
                                                      "frozen_paths_changed_since_tag": False})
    monkeypatch.setattr(step3, "verify_data", lambda: ["changed data/processed/windows/x.npz"])
    with pytest.raises(SystemExit, match="checksum"):
        step3.drive(["Auto_ETS"])


def test_integrity_check_detects_changes(tmp_path):
    from qaio.integrity import verify_data
    (tmp_path / "data" / "manifest").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "synthetic").mkdir(parents=True)
    f = tmp_path / "data" / "processed" / "synthetic" / "a.npz"
    f.write_bytes(b"abc")
    import hashlib
    h = hashlib.sha256(b"abc").hexdigest()
    (tmp_path / "data" / "manifest" / "processed_sha256.txt").write_text(f"{h}  synthetic/a.npz\n")
    (tmp_path / "data" / "manifest" / "windows_sha256.txt").write_text("")
    assert verify_data(tmp_path) == []
    f.write_bytes(b"abd")
    assert verify_data(tmp_path) == ["changed data/processed/synthetic/a.npz"]


def test_pre_tag_results_are_not_done(tmp_path, monkeypatch):
    """A result produced before the freeze tag (e.g. a pre-freeze statistical run) is redone by `run all`."""
    import json
    monkeypatch.setattr(step3, "RESULTS", tmp_path)
    p = step3.result_path("Auto_ETS", "a/b")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"status": "ok", "provenance": {"commit": "x", "tag_commit": None}}))
    assert step3._status("Auto_ETS", "a/b") == "pre_tag"
    p.write_text(json.dumps({"status": "ok", "provenance": {"commit": "x", "tag_commit": "x"}}))
    assert step3._status("Auto_ETS", "a/b") == "ok"


def test_penalty_chosen_inside_each_trial():
    import numpy as np
    r = np.random.default_rng(0); N = 240
    d = {"Xt": r.uniform(-2, 2, (N, 6)), "Yt": r.normal(size=(N, 3)), "series": np.repeat(np.arange(3), N // 3),
         "origin": np.tile(np.arange(N // 3), 3)}
    d.update(Xv=d["Xt"][:20], Yv=d["Yt"][:20], Xf=d["Xt"], Yf=d["Yt"], series_f=d["series"], origin_f=d["origin"])
    _, _, hp, log, _ = step3.tune_and_fit("twin_M2_rbf_krr", d, 0, 24)
    assert len(log) == 18                       # 2 inputs x 9 widths: the full grid without the penalty
    assert all(len(t["hp"]["_cv_by_lam"]) == 6 and t["hp"]["lam"] in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0) for t in log)
    assert "lam" in hp and "_cv_by_lam" not in hp
