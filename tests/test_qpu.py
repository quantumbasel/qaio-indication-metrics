"""Offline tests of the IonQ circuit export and the two-phase, guarded QPU pipeline (no network)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio import qpu  # noqa: E402
from qaio.circuits import m1_n_params, m1_states, m3_features, z_zz_expectations  # noqa: E402
from qaio.execution import make_variants, remap_counts, z_zz_features  # noqa: E402
from qaio.ionq import FakeIonQ  # noqa: E402
from qaio.qpu_circuits import (gates_m1, gates_m3, probs_to_bitstrings, relabel, simulate_gates,  # noqa: E402
                               two_qubit_count)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_GIT = lambda: {"commit": "abc", "dirty": [], "frozen": False}  # noqa: E731


def _feat(gates, n=6, perm=None):
    p = probs_to_bitstrings(simulate_gates(gates, n), n)
    if perm is not None:
        p = remap_counts(p, perm)
    return z_zz_features(p, n)


# ------------------------------------------------------------------------------- circuit export
@pytest.mark.parametrize("D,conn", [(1, "all"), (2, "ring"), (3, "all")])
def test_m3_gates_match_statevector(D, conn):
    X = np.random.default_rng(0).uniform(-3, 3, (4, 6))
    ref = m3_features(X, 0.5, D, 2, conn)
    got = np.array([_feat(gates_m3(x, 0.5, D, 2, conn)) for x in X])
    assert np.abs(ref - got).max() < 1e-12


@pytest.mark.parametrize("L,conn,variant", [(1, "all", "per_qubit"), (2, "ring", "per_qubit"),
                                            (2, "all", "entangling"), (3, "ring", "entangling")])
def test_m1_gates_match_statevector(L, conn, variant):
    rng = np.random.default_rng(1)
    X = rng.uniform(-3, 3, (4, 6))
    p = rng.normal(size=m1_n_params(6, L, conn))
    ref = z_zz_expectations(m1_states(X, 0.7, p, variant, L, conn), 6)
    got = np.array([_feat(gates_m1(x, 0.7, p, L, conn, variant)) for x in X])
    assert np.abs(ref - got).max() < 1e-12


def test_gate_counts_match_hardware_rule():
    from qaio.quantum_models import two_qubit_gates
    x = np.zeros(6)
    for L in (1, 2, 3):
        for conn in ("all", "ring"):
            p = np.zeros(m1_n_params(6, L, conn))
            assert two_qubit_count(gates_m1(x, 1, p, L, conn)) == two_qubit_gates(
                "M1_reupload_per_qubit", {"L": L, "conn": conn})
            assert two_qubit_count(gates_m3(x, 1, L, 0, conn)) == two_qubit_gates("M3_qelm", {"D": L, "conn": conn})


def test_debias_variants_relabel_and_remap_are_inverse():
    x = np.random.default_rng(2).uniform(-3, 3, 6)
    g = gates_m3(x, 0.5, 2, 0, "ring")
    ref = _feat(g)
    for perm in make_variants(6, 6, seed=0):
        assert np.abs(_feat(relabel(g, perm), perm=perm) - ref).max() < 1e-12


def test_ionq_bit_order_little_endian():
    g = [{"gate": "rx", "target": 0, "rotation": np.pi}]       # flips qubit 0 only
    assert simulate_gates(g, 3) == {"1": pytest.approx(1.0)}     # 2^0 = 1 in IonQ's convention
    assert probs_to_bitstrings({"1": 1.0}, 3) == {"100": 1.0}    # our bitstrings: qubit 0 leftmost


# ------------------------------------------------------------------------------- pipeline
def _spec(name="t_sim", **kw):
    base = qpu.load_spec(ROOT / "configs/qpu/smoke_sim_ideal.yaml")
    d = {**base.__dict__, "name": name, **kw}
    return qpu.RunSpec(**d)


def test_two_phase_flow_on_fake_queue(tmp_path):
    spec, fake = _spec(), FakeIonQ(delay=2)
    rd = qpu.run_dir(spec, root=tmp_path)
    n = qpu.submit(spec, fake, rd, root=tmp_path)
    assert n == fake.created == json.loads((rd / "plan.json").read_text())["n_circuits"]
    assert not list((rd / "results").glob("*.json"))             # submit returns without results
    c1 = qpu.collect(spec, fake, rd)                                # first poll: queued
    assert c1["queued"] == n and not (rd / "report.json").exists()
    qpu.collect(spec, fake, rd)
    c3 = qpu.collect(spec, fake, rd)                                # finished -> post-processing
    assert c3["completed"] == n
    rep = json.loads((rd / "report.json").read_text())
    assert rep["convention_tvd_max"] < 1e-9 and rep["feature_err_max"] < 1e-9
    assert rep["passed"] is True                                    # ideal simulator, not flagged fake here
    # idempotent: a second submit sends nothing
    assert qpu.submit(spec, fake, rd, root=tmp_path) == 0 and fake.created == n


def test_failed_jobs_reported_and_retried(tmp_path):
    spec = _spec()
    fake = FakeIonQ(delay=0, fail_ids=("conv/0",))
    rd = qpu.run_dir(spec, root=tmp_path)
    n = qpu.submit(spec, fake, rd, root=tmp_path)
    c = qpu.collect(spec, fake, rd)
    assert c["failed"] == 1 and not (rd / "report.json").exists()
    fake.fail_ids.clear()
    assert qpu.submit(spec, fake, rd, retry_failed=True, root=tmp_path) == 1
    qpu.collect(spec, fake, rd)
    assert fake.created == n + 1 and (rd / "report.json").exists()


def test_interrupted_submit_blocks_until_reconciled(tmp_path):
    spec, fake = _spec(), FakeIonQ()
    rd = qpu.run_dir(spec, root=tmp_path)
    qpu.load_or_build_plan(spec, rd)
    qpu.append_event(rd, {"event": "submitting", "circuit_id": "conv/0"})   # crash after this line
    with pytest.raises(qpu.GuardError, match="reconcile"):
        qpu.submit(spec, fake, rd, root=tmp_path)
    qpu.reconcile(spec, fake, rd)                                  # job never created -> abandoned
    assert qpu.submit(spec, fake, rd, root=tmp_path) > 0


def test_plan_change_refused(tmp_path):
    spec = _spec()
    rd = qpu.run_dir(spec, root=tmp_path)
    qpu.load_or_build_plan(spec, rd)
    spec2 = _spec(source={**spec.source, "n_test": 3})
    with pytest.raises(qpu.GuardError, match="changed"):
        qpu.load_or_build_plan(spec2, rd)


# ------------------------------------------------------------------------------- QPU guards
def _qpu_spec(**kw):
    s = qpu.load_spec(ROOT / "configs/qpu/probe_qpu.yaml")
    return qpu.RunSpec(**{**s.__dict__, "rehearsal": "t_sim", **kw})


def _probe_sim(name="t_sim", **kw):
    s = qpu.load_spec(ROOT / "configs/qpu/probe_sim_ideal.yaml")
    return qpu.RunSpec(**{**s.__dict__, "name": name, **kw})


def _passed_rehearsal(tmp_path):
    spec = _probe_sim("t_sim")
    rd = qpu.run_dir(spec, root=tmp_path)
    fake = FakeIonQ(delay=0)
    qpu.submit(spec, fake, rd, root=tmp_path)
    qpu.collect(spec, fake, rd)
    return rd


def test_qpu_refused_without_each_guard(tmp_path, monkeypatch):
    _passed_rehearsal(tmp_path)
    spec = _qpu_spec()
    rd = qpu.run_dir(spec, root=tmp_path)
    fake = FakeIonQ()
    yes = lambda phrase: True  # noqa: E731
    monkeypatch.setenv(qpu.ARM_ENV, spec.name)
    kw = dict(root=tmp_path, git=CLEAN_GIT, confirm=yes)
    # all guards satisfied -> submits
    ok_dir = qpu.run_dir(qpu.RunSpec(**{**spec.__dict__, "name": "ok"}), root=tmp_path)
    # G2: no --qpu
    with pytest.raises(qpu.GuardError, match="G2"):
        qpu.submit(spec, fake, rd, qpu_flag=False, **kw)
    # G3: not armed / armed for another run
    monkeypatch.setenv(qpu.ARM_ENV, "other_run")
    with pytest.raises(qpu.GuardError, match="G3"):
        qpu.submit(spec, fake, rd, qpu_flag=True, **kw)
    monkeypatch.setenv(qpu.ARM_ENV, spec.name)
    # G4: QPU key variable
    with pytest.raises(qpu.GuardError, match="G4"):
        qpu.submit(_qpu_spec(api_key_env="IONQ_API_KEY"), fake, rd, qpu_flag=True, **kw)
    # G5: no or mismatching rehearsal
    with pytest.raises(qpu.GuardError, match="G5"):
        qpu.submit(_qpu_spec(rehearsal="missing"), fake, rd, qpu_flag=True, **kw)
    with pytest.raises(qpu.GuardError, match="G5"):
        qpu.submit(_qpu_spec(source={**spec.source, "probes": spec.source["probes"][:3]}), fake,
                   qpu.run_dir(_qpu_spec(name="other"), root=tmp_path), qpu_flag=True, **kw)
    # G6: dirty tree
    with pytest.raises(qpu.GuardError, match="G6"):
        qpu.submit(spec, fake, rd, qpu_flag=True, root=tmp_path, confirm=yes,
                   git=lambda: {"commit": "x", "dirty": ["M src/qaio/qpu.py"], "frozen": True})
    # G7: limits
    with pytest.raises(qpu.GuardError, match="G7"):
        qpu.submit(_qpu_spec(limits={"max_circuits": 5, "max_total_shots": 10 ** 9, "max_estimated_minutes": 60}),
                   fake, rd, qpu_flag=True, **kw)
    with pytest.raises(qpu.GuardError, match="G7 estimated"):
        qpu.submit(_qpu_spec(limits={"max_circuits": 50, "max_total_shots": 10 ** 9, "max_estimated_minutes": 0.5}),
                   fake, rd, qpu_flag=True, **kw)
    # G1: target / hardware flag
    with pytest.raises(qpu.GuardError, match="G1"):
        qpu.submit(_qpu_spec(hardware=False), fake, rd, qpu_flag=True, **kw)
    with pytest.raises(qpu.GuardError, match="G1"):
        qpu.submit(_qpu_spec(target="qpu.forte-1"), fake, rd, qpu_flag=True, **kw)
    # G8: wrong confirmation
    with pytest.raises(qpu.GuardError, match="G8"):
        qpu.submit(spec, fake, rd, qpu_flag=True, root=tmp_path, git=CLEAN_GIT, confirm=lambda p: False)
    assert fake.created == 0                                       # nothing ever reached the backend
    # everything satisfied
    n = qpu.submit(spec, fake, rd, qpu_flag=True, **kw)
    assert n > 0 and fake.created == n
    assert ok_dir.exists()


def test_fake_rehearsal_does_not_unlock_qpu(tmp_path, monkeypatch):
    spec = _probe_sim("t_sim")
    rd = qpu.run_dir(spec, root=tmp_path)
    fake = FakeIonQ(delay=0)
    qpu.submit(spec, fake, rd, root=tmp_path)
    qpu.load_or_build_plan(spec, rd)
    st = qpu.job_state(rd)
    assert st
    plan = qpu.load_or_build_plan(spec, rd)
    qpu.collect(spec, fake, rd, fake=True)
    assert json.loads((rd / "receipt.json").read_text())["passed"] is False
    monkeypatch.setenv(qpu.ARM_ENV, "probe_qpu")
    errs = qpu.qpu_guard_failures(_qpu_spec(), plan, True, tmp_path, CLEAN_GIT())
    assert any(e.startswith("G5") for e in errs)


def test_simulator_run_must_not_claim_hardware(tmp_path):
    with pytest.raises(qpu.GuardError, match="hardware: false"):
        qpu.submit(_spec(hardware=True), FakeIonQ(), qpu.run_dir(_spec(), root=tmp_path), root=tmp_path)


def test_payload_shape():
    spec = _spec(noise_model="forte-enterprise-1", noise_seed=7)
    plan = qpu.build_plan(spec)
    p = qpu.payload(spec, plan, plan["circuits"][0])
    assert p["type"] == "ionq.circuit.v1" and p["backend"] == "simulator"
    assert p["input"]["gateset"] == "qis" and p["noise"] == {"model": "forte-enterprise-1", "seed": 7}
    assert all(isinstance(v, str) for v in p["metadata"].values())
    q = qpu.payload(_qpu_spec(), plan, plan["circuits"][0])
    assert "noise" not in q and q["settings"]["error_mitigation"]["debiasing"] is False


def test_probe_plan_matches_rehearsal_and_excludes_convention_on_qpu():
    sim, q = qpu.build_plan(_probe_sim()), qpu.build_plan(_qpu_spec())
    assert sim["plan_hash"] == q["plan_hash"]
    assert any(c["meta"]["kind"] == "convention" for c in sim["circuits"])
    assert not any(c["meta"]["kind"] == "convention" for c in q["circuits"])
    shots = [c["meta"]["shots"] for c in q["circuits"]]
    assert q["total_shots"] == sum(shots) and len(set(shots)) == 3
    # changing one probe's shots or debiasing changes the hash (rehearsal must match exactly)
    pr = [dict(p) for p in _qpu_spec().source["probes"]]
    pr[3]["ionq_debiasing"] = False
    assert qpu.build_plan(_qpu_spec(source={**_qpu_spec().source, "probes": pr}))["plan_hash"] != q["plan_hash"]


def test_probe_payload_and_report(tmp_path):
    q = qpu.build_plan(_qpu_spec())
    pls = [qpu.payload(_qpu_spec(), q, c) for c in q["circuits"]]
    assert [p["shots"] for p in pls] == [c["meta"]["shots"] for c in q["circuits"]]
    assert [p["settings"]["error_mitigation"]["debiasing"] for p in pls].count(True) == 1
    spec, fake = _probe_sim(), FakeIonQ(delay=0)
    rd = qpu.run_dir(spec, root=tmp_path)
    qpu.submit(spec, fake, rd, root=tmp_path)
    qpu.collect(spec, fake, rd)
    rep = json.loads((rd / "report.json").read_text())
    assert rep["passed"] and len(rep["probes"]["circuits"]) == 7
    assert max(p["feature_err_max"] for p in rep["probes"]["circuits"]) < 1e-9


# ------------------------------------------------------------------------------- study source (toy data)
def _toy_study(tmp_path, monkeypatch, n_windows=4):
    """A saved M3 hardware model and toy windows, standing in for Step-3 artifacts (no study data)."""
    import cloudpickle
    from qaio.quantum_models import fit_m3
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (80, 6))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(80, 1))
    hp = {"c": 0.5, "lam": 0.1, "seed": 0, "D": 1, "conn": "ring"}
    model = fit_m3(X, Y, **hp)
    (tmp_path / "res" / "M3_qelm").mkdir(parents=True)
    with open(tmp_path / "res" / "M3_qelm" / "toy__cfg.hw.pkl", "wb") as fh:
        cloudpickle.dump({"final": model, "hp": hp, "same_as_selected": True, "two_qubit_gates": 6}, fh)
    wins = [{"k": k, "item_id": "s0", "x": rng.uniform(-2, 2, 6), "mu": 10.0, "sd": 2.0,
             "hist": 10 + rng.normal(size=50), "y": 10 + rng.normal(size=1)} for k in range(n_windows)]
    monkeypatch.setattr(qpu, "study_windows", lambda cfg: (wins, {"m": 1, "log1p": False, "H": 1}))
    return {"kind": "study", "configs": ["toy/cfg"], "models": ["M3_qelm"], "windows": [0, 3],
            "results_dir": str(tmp_path / "res")}


def test_study_source_runs_end_to_end_on_fake_queue(tmp_path, monkeypatch):
    src = _toy_study(tmp_path, monkeypatch)
    spec = _spec("t_study", source=src, execution_config="configs/hardware_primary.yaml", n_variants=None,
                 include_convention_circuits=False)
    plan = qpu.build_plan(spec)
    assert plan["n_circuits"] == 3 and all(c["meta"]["ionq_debiasing"] for c in plan["circuits"])
    fake = FakeIonQ(delay=1)
    rd = qpu.run_dir(spec, root=tmp_path)
    qpu.submit(spec, fake, rd, root=tmp_path)
    for _ in range(3):
        qpu.collect(spec, fake, rd)
    rep = json.loads((rd / "report.json").read_text())
    m = rep["models"]["toy/cfg|M3_qelm"]
    assert m["n_windows"] == 3 and m["feature_err_max"] < 1e-9
    assert abs(m["MASE_run"] - m["MASE_exact"]) < 1e-9 and rep["passed"] is True
    # the QPU plan of the same source has the same hash (so an ideal-simulator rehearsal certifies it)
    q = qpu.RunSpec(**{**spec.__dict__, "name": "t_study_qpu", "target": "qpu.forte-enterprise-1", "hardware": True,
                       "api_key_env": qpu.QPU_KEY_ENV})
    assert qpu.build_plan(q)["plan_hash"] == plan["plan_hash"]


def test_study_on_qpu_needs_tagged_commit(tmp_path, monkeypatch):
    src = _toy_study(tmp_path, monkeypatch)
    spec = qpu.RunSpec(name="t_study_qpu", target="qpu.forte-enterprise-1", hardware=True, source=src,
                       api_key_env=qpu.QPU_KEY_ENV, rehearsal="none", include_convention_circuits=False)
    plan = qpu.build_plan(spec)
    monkeypatch.setenv(qpu.ARM_ENV, spec.name)
    untagged = {"commit": "a", "dirty": [], "frozen": False, "tag_commit": None}
    later = {"commit": "b", "dirty": [], "frozen": True, "tag_commit": "a", "frozen_paths_changed_since_tag": True}
    paper_only = {"commit": "c", "dirty": [], "frozen": True, "tag_commit": "a", "frozen_paths_changed_since_tag": False}
    tagged = {"commit": "a", "dirty": [], "frozen": True, "tag_commit": "a", "frozen_paths_changed_since_tag": False}
    import qaio.integrity
    monkeypatch.setattr(qaio.integrity, "verify_data", lambda: [])
    g6 = lambda git, s=spec: [e for e in qpu.qpu_guard_failures(s, plan, True, tmp_path, git) if e.startswith("G6")]  # noqa: E731
    assert g6(untagged) and g6(later) and not g6(tagged) and not g6(paper_only)
    assert not g6(later, qpu.RunSpec(**{**spec.__dict__, "deviation": "bug fix X, reported"}))


def test_frozen_paths_exclude_paper_docs_results():
    from qaio.design import FROZEN_PATHS
    assert "src/" in FROZEN_PATHS and not any(p.startswith(("paper", "docs", "data/results", "runs")) for p in FROZEN_PATHS)


def test_probe_outcomes_are_command_line_choices_not_config_edits(tmp_path, monkeypatch):
    src = _toy_study(tmp_path, monkeypatch)
    base = dict(source=src, execution_config="configs/hardware_primary.yaml", n_variants=None,
                include_convention_circuits=False)
    h = lambda **ov: qpu.build_plan(qpu.apply_overrides(_spec("t_ov", **base), **ov))  # noqa: E731
    p0 = h()
    assert all(c["meta"]["ionq_debiasing"] for c in p0["circuits"])
    p500, pnd = h(shots=500), h(execution_config="configs/hardware_nodebias.yaml")
    assert p500["plan_hash"] != p0["plan_hash"] and p500["total_shots"] == p0["total_shots"] // 2
    assert pnd["plan_hash"] != p0["plan_hash"] and not any(c["meta"]["ionq_debiasing"] for c in pnd["circuits"])
    assert p500["overrides"] == {"shots": 500}
    with pytest.raises(ValueError):
        qpu.apply_overrides(_spec("t_ov2", **base), shots=100)
    # DNL is not used (dropped 2026-11-20): not among the pre-registered execution files
    assert "configs/hardware_dnl.yaml" not in qpu.PREREGISTERED_EXECUTION_CONFIGS


def test_receipt_accepts_ionq_rounding_but_not_a_wrong_convention(tmp_path, monkeypatch):
    """IonQ's ideal simulator returns probabilities rounded to four decimals and omits states below 5e-5
    (first contact, 2026-11-20; plus deviations up to ~7e-4): rounding must pass; a flipped bit order not."""
    from qaio import ionq as ionq_mod
    orig = ionq_mod.FakeIonQ.get_probabilities

    def rounded(self, job_id):
        return {k: float(np.float32(round(v, 4))) for k, v in orig(self, job_id).items() if round(v, 4) > 0}

    def reversed_bits(self, job_id):     # wrong bit order: reinterpret each key with the bits reversed
        return {str(int(format(int(k), "06b")[::-1], 2)): v for k, v in orig(self, job_id).items()}
    for patch, ok in ((rounded, True), (reversed_bits, False)):
        monkeypatch.setattr(ionq_mod.FakeIonQ, "get_probabilities", patch)
        spec, fake = _spec(f"t_round_{ok}"), FakeIonQ(delay=0)
        rd = qpu.run_dir(spec, root=tmp_path)
        qpu.submit(spec, fake, rd, root=tmp_path)
        qpu.collect(spec, fake, rd)
        rep = json.loads((rd / "report.json").read_text())
        assert rep["passed"] is ok, rep["prob_err_max"]


def test_plan_hash_ignores_last_bit_float_differences():
    from qaio.qpu_circuits import circuit_hash
    c = [{"id": "a", "qubits": 6, "gates": [{"gate": "ry", "target": 0, "rotation": 0.19707466073752553}]}]
    d = [{"id": "a", "qubits": 6, "gates": [{"gate": "ry", "target": 0, "rotation": 0.19707466073752555}]}]
    e = [{"id": "a", "qubits": 6, "gates": [{"gate": "ry", "target": 0, "rotation": 0.1970747}]}]
    assert circuit_hash(c) == circuit_hash(d) != circuit_hash(e)


def test_probe_decision_rules():
    base = {"two_qubit_gates": 6, "feature_err_max": 0.0}
    out = [dict(base, model="M3_qelm", shots=100, ionq_debiasing=False, execution_s=2.0),
           dict(base, model="M3_qelm", shots=1000, ionq_debiasing=False, execution_s=10.0),
           dict(base, model="M3_qelm", shots=1000, ionq_debiasing=True, execution_s=12.0),
           dict(base, model="M1_reupload_per_qubit", shots=1000, ionq_debiasing=False, execution_s=14.0)]
    fits = {"M3_qelm": {"overhead_s": 1.111, "seconds_per_shot": 8.889e-3}}
    d = qpu.probe_decision(out, fits)
    assert abs(d["debias_extra"] - 0.2) < 1e-12 and d["use_builtin_debiasing"] is True
    # 180 x 1.2 x (10 + 14) s = 86.4 min at 1000 shots: fits the 192-minute budget
    assert abs(d["predicted_minutes"][1000] - 86.4) < 0.1 and d["shots"] == 1000 and d["command_line"] == ""
    out[2]["execution_s"] = 13.0                     # +30%: no debiasing
    d = qpu.probe_decision(out, fits)
    assert d["use_builtin_debiasing"] is False and "hardware_nodebias" in d["command_line"]
    slow = [dict(o, execution_s=o["execution_s"] * 3) for o in out]
    d = qpu.probe_decision(slow, {"M3_qelm": {"overhead_s": 3.33, "seconds_per_shot": 0.0267}})
    assert d["predicted_minutes"][1000] > 192 and d["predicted_minutes"][500] <= 192 and d["shots"] == 500
    assert qpu.probe_decision(out[:1], {})["shots"] is None      # simulator: no times, no decision


def test_study_source_with_a_trained_m1(tmp_path, monkeypatch):
    """A trained M1 hardware model (saved as Step 3 saves it) -> IonQ gate lists -> fake queue -> features
    equal to the model's own exact features. Needs torch (runs on the Mac)."""
    pytest.importorskip("torch")
    import cloudpickle
    from qaio.quantum_models import fit_m1
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, (60, 6))
    Y = np.sin(X[:, :1]) + 0.1 * rng.normal(size=(60, 1))
    hp = {"c": 0.5, "learning_rate": 0.03, "L": 1, "conn": "ring"}
    model = fit_m1(X, Y, fixed_epochs=3, **hp)
    (tmp_path / "res" / "M1_reupload_per_qubit").mkdir(parents=True)
    with open(tmp_path / "res" / "M1_reupload_per_qubit" / "toy__cfg.hw.pkl", "wb") as fh:
        cloudpickle.dump({"final": model, "hp": hp, "same_as_selected": True, "two_qubit_gates": 6}, fh)
    wins = [{"k": k, "item_id": "s0", "start": "x", "x": rng.uniform(-2, 2, 6), "mu": 0.0, "sd": 1.0,
             "hist": rng.normal(size=50), "y": rng.normal(size=1)} for k in range(3)]
    monkeypatch.setattr(qpu, "study_windows", lambda cfg: (wins, {"m": 1, "log1p": False, "H": 1}))
    src = {"kind": "study", "configs": ["toy/cfg"], "models": ["M1_reupload_per_qubit"], "windows": [0, 3],
           "results_dir": str(tmp_path / "res")}
    spec = _spec("t_study_m1", source=src, execution_config="configs/hardware_primary.yaml", n_variants=None,
                 include_convention_circuits=False)
    fake = FakeIonQ(delay=0)
    rd = qpu.run_dir(spec, root=tmp_path)
    qpu.submit(spec, fake, rd, root=tmp_path)
    qpu.collect(spec, fake, rd)
    m = json.loads((rd / "report.json").read_text())["models"]["toy/cfg|M1_reupload_per_qubit"]
    assert m["n_windows"] == 3 and m["feature_err_max"] < 1e-9 and abs(m["MASE_run"] - m["MASE_exact"]) < 1e-9
