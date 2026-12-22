"""Two-phase IonQ pipeline: submit jobs and exit; collect results later; guarded QPU access.

QPU queues can take hours, so nothing here waits for a job:

  python -m qaio.qpu plan    configs/qpu/<run>.yaml   # build circuits, print size; no network
  python -m qaio.qpu submit  configs/qpu/<run>.yaml   # phase 1: send jobs, record job ids, exit
  python -m qaio.qpu collect configs/qpu/<run>.yaml   # phase 2: poll each job ONCE, download the
                                                      #   finished ones; when all are in, post-process
  python -m qaio.qpu status  configs/qpu/<run>.yaml   # like collect, without downloading
  python -m qaio.qpu cancel  configs/qpu/<run>.yaml   # cancel every unfinished job of the run
  python -m qaio.qpu reconcile configs/qpu/<run>.yaml # after a crash during submit: match jobs by name
  add --fake to run against an offline fake IonQ with a simulated queue (state kept in the run dir)

Everything about a run lives in runs/<run>/: plan.json (circuits + hash), jobs.jsonl (append-only
event log: every job id is written the moment IonQ returns it), results/ (one JSON per circuit),
report.json, receipt.json (simulator rehearsal certificate) and audit.log. `submit` and `collect`
are idempotent: re-running submit never resubmits a circuit that already has a job.

Order of runs (docs/LEARNINGS.md 1.0b):
  1. <run>_sim_ideal  on IonQ's ideal simulator. Post-processing checks that the convention circuits
     and every model circuit reproduce our exact simulation (every probability within 2e-3, every readout
     feature within 1.5e-2; RunSpec.receipt_tolerance); only then it writes a PASSED receipt. This also exercises the two-phase flow end to end.
  2. optionally <run>_sim_noisy (noise model forte-enterprise-1) for a realistic preview.
  3. <run>_qpu with the SAME circuits (same plan hash) on qpu.forte-enterprise-1, behind the guards.
     Convention circuits run on the simulator only. Before the study: probe_sim_ideal -> probe_qpu, 7 small
     circuits that measure overhead, time per shot, debiasing cost and noise (device time is the budget).

QPU guards (all must pass; each failure is reported, nothing is sent):
  G1 target is on the QPU allow-list and the run file says `hardware: true`
     (and conversely a simulator run must say `hardware: false`);
  G2 the command line has --qpu;
  G3 environment variable QAIO_QPU_ARM equals the run name (arms exactly one run);
  G4 the API key is read from IONQ_QPU_API_KEY (the simulator uses IONQ_API_KEY), so the QPU key
     is only present in a shell where it was deliberately exported;
  G5 a PASSED ideal-simulator receipt exists for a run with the identical plan hash;
  G6 no uncommitted changes to the frozen paths (design.FROZEN_PATHS: src, configs, data/manifest,
     data/indicators, env); runs on study data additionally need the pre-registration tag `prereg-frozen`,
     and no committed change to those paths since the tag unless the run file states a `deviation`;
  G7 circuit count, shots and the rough device-time estimate are within the run file's limits;
  G8 interactive confirmation on a terminal: type the exact phrase that is printed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import itertools
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qaio.execution import AggregationConfig, aggregate, load_config, make_variants, remap_counts, z_zz_features
from qaio.ionq import TERMINAL, FakeIonQ, IonQClient, IonQError
from qaio.qpu_circuits import (GATESET, circuit_hash, convention_circuits, model_gates, probs_to_bitstrings,
                               relabel, simulate_gates, two_qubit_count)

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("QAIO_RUNS_DIR", ROOT / "runs"))
QPU_TARGETS = ("qpu.forte-enterprise-1",)
SIM_TARGET = "simulator"
QPU_KEY_ENV = "IONQ_QPU_API_KEY"
SIM_KEY_ENV = "IONQ_API_KEY"
ARM_ENV = "QAIO_QPU_ARM"
FREEZE_TAG = "prereg-frozen"
N_QUBITS = 6


class GuardError(RuntimeError):
    pass


# =============================================================================================
# run specification
# =============================================================================================
@dataclass
class RunSpec:
    name: str
    target: str
    hardware: bool
    source: dict
    shots: int = 1000
    noise_model: str | None = None
    noise_seed: int = 1
    api_base: str = "https://api.ionq.co/v0.4"
    api_key_env: str = SIM_KEY_ENV
    execution_config: str = "configs/hardware_primary.yaml"
    n_variants: int | None = None            # overrides the execution config (smoke runs)
    include_convention_circuits: bool = True
    limits: dict = field(default_factory=lambda: {"max_circuits": 200, "max_total_shots": 200_000,
                                                  "max_estimated_minutes": 60})
    rehearsal: str | None = None
    # Rehearsal receipt tolerances (decided 2026-11-20 from the first contact, runs/smoke_sim_ideal): IonQ's
    # ideal simulator returns probabilities rounded to four decimals (float32; states below 5e-5 omitted)
    # that deviate from exact by up to 7.1e-4 per probability (median 1.1e-4 per circuit; consistent with
    # angles resolved to ~1e-4 relative) and 5.2e-3 per readout feature. Every convention error we tried
    # on the same 52 circuits is far outside: bit order reversed 4e-2..0.36, angles in turns 0.13..0.53, ZZ
    # angle negated or halved and RZ negated up to 0.09..0.19 (max over circuits). Tolerances: 2e-3 per
    # probability, 1.5e-2 per feature (about 3x the observed maxima), maxima taken over all circuits.
    receipt_tolerance: float = 2e-3
    receipt_feature_tolerance: float = 1.5e-2
    deviation: str | None = None             # study runs on a commit other than the freeze tag (G6)
    overrides: dict = field(default_factory=dict)   # command-line choices (pre-registered options), recorded

    @property
    def is_qpu(self) -> bool:
        return self.target != SIM_TARGET


def load_spec(path: str | Path) -> RunSpec:
    import yaml
    d = yaml.safe_load(Path(path).read_text())
    spec = RunSpec(**d)
    if spec.target != SIM_TARGET and not spec.target.startswith("qpu."):
        raise ValueError(f"unknown target {spec.target}")
    if spec.noise_model and spec.is_qpu:
        raise ValueError("noise_model is for simulator runs only")
    return spec


PREREGISTERED_EXECUTION_CONFIGS = {"configs/hardware_primary.yaml", "configs/hardware_nodebias.yaml"}
# Probe-based rules (paper "Hardware runs"; fixed 2026-11-20): computed by probe_decision from probe_qpu
DEBIAS_MAX_EXTRA = 0.25          # built-in debiasing if it adds at most 25% device time (M3, 1000 shots)
DEVICE_BUDGET_MIN = 0.8 * 240    # 80% of four device hours; 20% reserve
FULL_DESIGN_WINDOWS = 6 * 30     # six configurations x 30 windows, each run by M1 and M3
PREREGISTERED_SHOTS = (1000, 500)


def apply_overrides(spec: RunSpec, **kw) -> RunSpec:
    """Apply command-line choices among pre-registered options and record them in spec.overrides."""
    for k, v in kw.items():
        if v is None or v is False:
            continue
        if k == "execution_config":
            spec.execution_config = v
        elif k == "shots":
            if v not in PREREGISTERED_SHOTS:
                raise ValueError(f"shots must be one of {PREREGISTERED_SHOTS}")
            spec.shots = int(v)
        elif k == "max_estimated_minutes":
            spec.limits = {**spec.limits, "max_estimated_minutes": float(v)}
            v = float(v)
        elif k == "api_base":
            spec.api_base = v
        elif k != "per_variant_counts":
            raise ValueError(k)
        spec.overrides = {**spec.overrides, k: v}
    return spec


def _mitigation(spec: RunSpec):
    cfg = load_config(ROOT / spec.execution_config, per_variant_counts=bool(spec.overrides.get("per_variant_counts")))
    n_var = spec.n_variants or cfg.mitigation.debias.n_variants
    if cfg.mitigation.debias.mode != "manual":
        n_var = 1
    return cfg, n_var


# =============================================================================================
# circuit sources
# =============================================================================================
def smoke_data(src: dict):
    """Toy forecasting windows (not study data): two incommensurate sines plus noise, 6 lags, H = 1."""
    rng = np.random.default_rng(src.get("seed", 0))
    n_tr, n_te = src.get("n_train", 60), src.get("n_test", 8)
    t = np.arange(n_tr + n_te + N_QUBITS + 1)
    y = np.sin(2 * np.pi * t / 12) + 0.5 * np.sin(2 * np.pi * t / 7.3) + 0.1 * rng.normal(size=len(t))
    y = (y - y.mean()) / y.std()
    W = np.lib.stride_tricks.sliding_window_view(y, N_QUBITS + 1)
    X = 2 * np.arctan(W[:, :N_QUBITS][:, ::-1])            # columns: lag 1 ... lag 6
    Y = W[:, N_QUBITS:]
    return X[:n_tr], Y[:n_tr], X[n_tr:n_tr + n_te], Y[n_tr:n_tr + n_te]


def smoke_params(model: str, hp: dict, seed: int) -> np.ndarray | None:
    if not model.startswith("M1"):
        return None
    from qaio.circuits import m1_n_params
    rng = np.random.default_rng(seed + 1)
    L, conn = hp.get("L", 2), hp.get("conn", "all")
    p = rng.normal(scale=0.5, size=m1_n_params(N_QUBITS, L, conn))
    per_layer = m1_n_params(N_QUBITS, 1, conn)
    for layer in range(L):
        p[layer * per_layer: layer * per_layer + N_QUBITS] = 1.0   # unit encoding frequencies
    return p


def exact_features(model: str, X: np.ndarray, hp: dict, params) -> np.ndarray:
    """Independent path through qaio.circuits (not through the exported gate lists)."""
    from qaio.circuits import m1_states, m3_features, z_zz_expectations
    if model == "M3_qelm":
        return m3_features(X, hp["c"], hp.get("D", 2), hp.get("seed", 0), hp.get("conn", "all"), hp.get("s", 1.0))
    variant = "entangling" if model.endswith("entangling") else "per_qubit"
    return z_zz_expectations(m1_states(X, hp["c"], params, variant, hp.get("L", 2), hp.get("conn", "all")),
                             N_QUBITS)


# ---------------------------------------------------------------------------------------------
# study source (hardware arm, after the freeze): Step-3 hardware models on the frozen configurations
# ---------------------------------------------------------------------------------------------
HARDWARE_CONFIGS = ROOT / "data" / "manifest" / "hardware_configs.csv"
STEP3_RESULTS = ROOT / "data" / "results" / "step3"
_STUDY_CACHE: dict = {}


def study_windows(cfg: str) -> tuple[list[dict], dict]:
    """All test windows of a configuration in a seeded order (seed = selection.config_seed(cfg)): encoded
    inputs x, normalisation (mu, sd), history and targets on the original scale. Built through the same
    qaio.step3 path as the simulated test forecasts."""
    if cfg in _STUDY_CACHE:
        return _STUDY_CACHE[cfg]
    import ast
    from qaio import step3
    from qaio.selection import config_seed
    r, ctx = step3.pool_row(cfg), step3._context()
    lags = ast.literal_eval(ctx["pipe"].loc[cfg, "lags"])
    data, m, sd_series, log1p, H = step3.test_setup(r, ctx["selection"], lags)
    rows = []
    for k, (inp, lab) in enumerate(data):
        x, mu, sd = step3.window_inputs(inp["target"], lags, H, log1p, sd_series[inp["item_id"]])
        rows.append({"k": k, "item_id": str(inp["item_id"]), "start": str(inp["start"] + len(inp["target"])),
                     "x": np.asarray(x, float), "mu": mu, "sd": sd,
                     "hist": np.asarray(inp["target"], float), "y": np.asarray(lab["target"], float)})
    order = np.random.default_rng(config_seed(cfg)).permutation(len(rows))
    _STUDY_CACHE[cfg] = ([rows[i] for i in order], {"m": int(m), "log1p": bool(log1p), "H": int(H)})
    return _STUDY_CACHE[cfg]


def load_hardware_model(model: str, cfg: str, results_dir: Path) -> dict:
    import pickle
    p = results_dir / model / (cfg.replace("/", "__") + ".hw.pkl")
    if not p.exists():
        raise FileNotFoundError(f"no hardware model {p} (Step 3 saves it for {model})")
    with open(p, "rb") as fh:
        return pickle.load(fh)


def study_items(src: dict):
    """(config, model, window, hardware model) in a fixed order: configurations as listed (default: the
    frozen data/manifest/hardware_configs.csv), models as listed, windows [start, stop) of each
    configuration's seeded order (stages: e.g. [0, 10] first, then [10, 30])."""
    import pandas as pd
    cfgs = src.get("configs") or pd.read_csv(HARDWARE_CONFIGS)["config"].tolist()
    start, stop = src.get("windows", [0, 10])
    rdir = ROOT / src["results_dir"] if src.get("results_dir") else STEP3_RESULTS
    for cfg in cfgs:
        wins, _ = study_windows(cfg)
        for model in src.get("models", ["M1_reupload_per_qubit", "M3_qelm"]):
            hwm = load_hardware_model(model, cfg, rdir)
            for w in wins[start:stop]:
                yield cfg, model, w, hwm


def hw_features(model: str, hwm: dict, X: np.ndarray) -> np.ndarray:
    """Exact (noiseless) readout features of the saved hardware model."""
    f = hwm["final"]
    return f.features(X) if model.startswith("M1") else f.feat(X)


def window_mase(y: np.ndarray, f: np.ndarray, hist: np.ndarray, m: int) -> tuple[float, int]:
    """(sum of |y - f| / seasonal error, number of valid targets) for one window, as gluonts' MASE with
    axis=None (missing targets masked; seasonal error = mean |y_t - y_{t-m}| over the history, lag 1 if
    the history is not longer than m). Summing both over windows and dividing gives the MASE."""
    h = np.asarray(hist, float)
    lag = m if m < len(h) else 1
    d = np.abs(h[lag:] - h[:-lag])
    se = float(np.nanmean(d))
    ok = np.isfinite(y)
    return float((np.abs(y[ok] - f[ok]) / se).sum()), int(ok.sum())


def study_report(spec: RunSpec, plan: dict, rd: Path) -> dict:
    """Per configuration and model: hardware (or simulator) features vs the exact features of the same
    model, forecasts de-standardised as in Step 3, and MASE on the run's windows for both."""
    cfg_mit, _ = _mitigation(spec)
    agg = cfg_mit.mitigation.aggregation if cfg_mit.mitigation.aggregation.method != "sharpen" else AggregationConfig()
    src = spec.source
    rdir = ROOT / src["results_dir"] if src.get("results_dir") else STEP3_RESULTS
    by = {}
    for c in plan["circuits"]:
        if c["meta"]["kind"] == "study":
            by.setdefault((c["meta"]["config"], c["meta"]["model"], c["meta"]["window"]), []).append(c)
    out, rows = {}, []
    for (cfg, model, k), cs in by.items():
        wins, info = study_windows(cfg)
        w = next(x for x in wins if x["k"] == k)
        hwm = load_hardware_model(model, cfg, rdir)
        sh = circuit_shots(spec, cs[0])
        per_var = [remap_counts({b: p * sh for b, p in probs_to_bitstrings(_load_probs(rd, c["id"]), N_QUBITS).items()},
                                tuple(c["meta"]["perm"])) for c in cs]
        F = z_zz_features(aggregate(per_var, agg), N_QUBITS)
        Fex = hw_features(model, hwm, w["x"][None])[0]
        W, b = hwm["final"].W, hwm["final"].b
        fc = {}
        for name, feat in (("run", F), ("exact", Fex)):
            f = w["mu"] + w["sd"] * (feat @ W + b)
            fc[name] = np.clip(np.expm1(f), 0, None) if info["log1p"] else f
        mr, n = window_mase(w["y"], fc["run"], w["hist"], info["m"])
        me, _ = window_mase(w["y"], fc["exact"], w["hist"], info["m"])
        rows.append({"config": cfg, "model": model, "window": k, "item_id": w["item_id"],
                     "feature_err_max": float(np.abs(F - Fex).max()),
                     "feature_err_rms": float(np.sqrt(np.mean((F - Fex) ** 2))),
                     "mase_sum_run": mr, "mase_sum_exact": me, "n_targets": n,
                     "forecast_run": fc["run"].tolist(), "forecast_exact": fc["exact"].tolist()})
    for (cfg, model), g in _groupby(rows, ("config", "model")).items():
        n = sum(r["n_targets"] for r in g)
        out[f"{cfg}|{model}"] = {"n_windows": len(g), "feature_err_max": max(r["feature_err_max"] for r in g),
                                 "feature_err_rms": float(np.sqrt(np.mean([r["feature_err_rms"] ** 2 for r in g]))),
                                 "MASE_run": sum(r["mase_sum_run"] for r in g) / n,
                                 "MASE_exact": sum(r["mase_sum_exact"] for r in g) / n}
    (rd / "study_windows.json").write_text(json.dumps(rows))
    return out


def _groupby(rows, keys):
    g: dict = {}
    for r in rows:
        g.setdefault(tuple(r[k] for k in keys), []).append(r)
    return g


# Rough QPU time model, used only for the G7 time limit and the confirmation prompt (replace by the
# probe-run measurements): public Forte figures (arXiv 2308.05071) ~3 ms cooling + readout per shot,
# ~110 us per 1q gate, ~900 us per 2q gate; per-circuit overhead (compilation, loading) unknown -> 10 s.
T_SHOT_BASE_S, T_1Q_S, T_2Q_S, T_CIRCUIT_OVERHEAD_S = 5e-3, 110e-6, 900e-6, 10.0


def estimated_seconds(c: dict, shots: int) -> float:
    n2 = two_qubit_count(c["gates"])
    n1 = len(c["gates"]) - n2
    return T_CIRCUIT_OVERHEAD_S + shots * (T_SHOT_BASE_S + n1 * T_1Q_S + n2 * T_2Q_S)


def circuit_shots(spec: RunSpec, c: dict) -> int:
    return int(c["meta"].get("shots") or spec.shots)


def build_plan(spec: RunSpec) -> dict:
    cfg, n_var = _mitigation(spec)
    perms = make_variants(N_QUBITS, n_var, cfg.mitigation.debias.seed)
    circuits = []
    # convention circuits only check our conventions against IonQ's ideal simulator; never on the QPU
    if spec.include_convention_circuits and not spec.is_qpu:
        for cid, g in convention_circuits(N_QUBITS):
            circuits.append({"id": cid, "qubits": N_QUBITS, "gates": g, "meta": {"kind": "convention"}})
    src = spec.source
    if src["kind"] == "smoke":
        _, _, Xte, _ = smoke_data(src)
        for model, hp in src["models"].items():
            params = smoke_params(model, hp, src.get("seed", 0))
            for w, x in enumerate(Xte):
                base = model_gates(model, x, hp, params)
                for v, perm in enumerate(perms):
                    circuits.append({"id": f"{model}/w{w:04d}/v{v:02d}", "qubits": N_QUBITS,
                                     "gates": relabel(base, perm),
                                     "meta": {"kind": "model", "model": model, "window": w, "variant": v,
                                              "perm": list(perm)}})
    elif src["kind"] == "probes":
        # a few circuits with different sizes, shot counts and debiasing modes, to measure on the QPU the
        # per-circuit overhead, the time per shot and the noise level at minimal device time
        _, _, Xte, _ = smoke_data(src)
        perms = make_variants(N_QUBITS, max(25, 1 + max(pr.get("variant", 0) for pr in src["probes"])),
                              cfg.mitigation.debias.seed)
        for i, pr in enumerate(src["probes"]):
            model, w, v = pr["model"], pr.get("window", 0), pr.get("variant", 0)
            hp = src["models"][model]
            base = model_gates(model, Xte[w], hp, smoke_params(model, hp, src.get("seed", 0)))
            db = bool(pr.get("ionq_debiasing", False))
            circuits.append({"id": f"probe{i:02d}/{model}/w{w:04d}/v{v:02d}/s{pr['shots']}" + ("/ionqdb" if db else ""),
                             "qubits": N_QUBITS, "gates": relabel(base, perms[v]),
                             "meta": {"kind": "probe", "model": model, "window": w, "variant": v,
                                      "perm": list(perms[v]), "shots": int(pr["shots"]), "ionq_debiasing": db}})
    elif src["kind"] == "study":
        db = cfg.mitigation.debias.mode == "ionq_builtin"
        for cfg_name, model, w, hwm in study_items(src):
            params = hwm["final"].params if model.startswith("M1") else None
            base = model_gates(model, w["x"], hwm["hp"], params)
            for v, perm in enumerate(perms):
                circuits.append({"id": f"{cfg_name}/{model}/w{w['k']:05d}/v{v:02d}", "qubits": N_QUBITS,
                                 "gates": relabel(base, perm),
                                 "meta": {"kind": "study", "config": cfg_name, "model": model, "window": int(w["k"]),
                                          "variant": v, "perm": list(perm), "ionq_debiasing": db}})
    else:
        raise ValueError(src["kind"])
    # the hash covers what would run on the QPU (convention circuits excluded), including per-circuit
    # shots and debiasing settings, so a simulator rehearsal certifies exactly the QPU plan
    qpu_part = [{**c, "gates": c["gates"] + [{"shots": circuit_shots(spec, c),
                                              "ionq_debiasing": c["meta"].get("ionq_debiasing", False)}]}
                for c in circuits if c["meta"]["kind"] != "convention"]
    h = circuit_hash(qpu_part)
    est = sum(estimated_seconds(c, circuit_shots(spec, c)) for c in circuits if c["meta"]["kind"] != "convention")
    return {"run": spec.name, "plan_hash": h, "target": spec.target, "noise_model": spec.noise_model,
            "execution_config": spec.execution_config, "overrides": spec.overrides,
            "shots": spec.shots, "n_circuits": len(circuits), "n_variants": len(perms),
            "max_two_qubit_gates": max(two_qubit_count(c["gates"]) for c in circuits),
            "total_shots": sum(circuit_shots(spec, c) for c in circuits),
            "estimated_qpu_minutes": round(est / 60, 1), "circuits": circuits}


# =============================================================================================
# run directory: plan, event log, results
# =============================================================================================
def run_dir(spec: RunSpec, fake: bool = False, root: Path | None = None) -> Path:
    d = (root or RUNS) / (spec.name + ("__fake" if fake else ""))
    (d / "results").mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_or_build_plan(spec: RunSpec, rd: Path) -> dict:
    plan = build_plan(spec)
    f = rd / "plan.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old["plan_hash"] != plan["plan_hash"]:
            raise GuardError(f"plan of run {spec.name} changed since it was first built "
                             f"({old['plan_hash'][:12]} -> {plan['plan_hash'][:12]}); use a new run name")
    else:
        f.write_text(json.dumps({**plan, "created": _now()}, indent=1))
    return plan


def append_event(rd: Path, ev: dict) -> None:
    with open(rd / "jobs.jsonl", "a") as fh:
        fh.write(json.dumps({"t": _now(), **ev}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def job_state(rd: Path) -> dict[str, dict]:
    """circuit_id -> {'job_id', 'status'} from the last relevant event."""
    st: dict[str, dict] = {}
    f = rd / "jobs.jsonl"
    if not f.exists():
        return st
    for line in f.read_text().splitlines():
        e = json.loads(line)
        cid = e["circuit_id"]
        if e["event"] == "submitting":
            st[cid] = {"job_id": None, "status": "pending_submit"}
        elif e["event"] == "submitted":
            st[cid] = {"job_id": e["job_id"], "status": "submitted"}
        elif e["event"] in ("failed", "canceled", "completed"):
            st.setdefault(cid, {})["status"] = e["event"]
            st[cid]["job_id"] = e.get("job_id", st[cid].get("job_id"))
        elif e["event"] == "abandoned":
            st.pop(cid, None)
    return st


def _result_path(rd: Path, cid: str) -> Path:
    return rd / "results" / (cid.replace("/", "__") + ".json")


def audit(rd: Path, action: str, **kw) -> None:
    with open(rd / "audit.log", "a") as fh:
        fh.write(json.dumps({"t": _now(), "user": getpass.getuser(), "action": action, **kw}) + "\n")


# =============================================================================================
# guards
# =============================================================================================
def git_state() -> dict:
    def run(*a):
        # rstrip only: porcelain lines start with a status column that may be a space
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.rstrip("\n")
    # only the frozen paths count (code, configs, manifests, indicators, env; design.FROZEN_PATHS), as in
    # qaio.step3.provenance: paper, docs, Step-3 results and runs/ may change after the tag
    from qaio.design import FROZEN_PATHS
    dirty = [ln for ln in run("status", "--porcelain", "--", *FROZEN_PATHS).splitlines() if ln[3:]]
    frozen = run("tag", "-l", FREEZE_TAG) == FREEZE_TAG
    changed = None
    if frozen:
        changed = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", FREEZE_TAG, "HEAD", "--", *FROZEN_PATHS],
                                 capture_output=True).returncode != 0
    return {"commit": run("rev-parse", "HEAD"), "dirty": dirty, "frozen": frozen,
            "tag_commit": run("rev-list", "-n", "1", FREEZE_TAG) if frozen else None,
            "frozen_paths_changed_since_tag": changed}


def check_target(spec: RunSpec) -> list[str]:
    if spec.is_qpu:
        errs = []
        if spec.target not in QPU_TARGETS:
            errs.append(f"G1 target {spec.target} is not on the QPU allow-list {QPU_TARGETS}")
        if spec.hardware is not True:
            errs.append("G1 a QPU target needs `hardware: true` in the run file")
        return errs
    return [] if spec.hardware is False else ["a simulator run must say `hardware: false`"]


def qpu_guard_failures(spec: RunSpec, plan: dict, qpu_flag: bool, root: Path, git: dict) -> list[str]:
    errs = check_target(spec)
    if not qpu_flag:
        errs.append("G2 --qpu flag missing")
    if os.environ.get(ARM_ENV) != spec.name:
        errs.append(f"G3 environment variable {ARM_ENV} must equal the run name ({spec.name})")
    if spec.api_key_env != QPU_KEY_ENV:
        errs.append(f"G4 QPU runs must read the key from {QPU_KEY_ENV} (run file has {spec.api_key_env})")
    rec = (root / (spec.rehearsal or "<none>") / "receipt.json")
    if not spec.rehearsal or not rec.exists():
        errs.append(f"G5 no rehearsal receipt (runs/{spec.rehearsal}/receipt.json)")
    else:
        r = json.loads(rec.read_text())
        if not r.get("passed"):
            errs.append(f"G5 rehearsal {spec.rehearsal} did not pass")
        if r.get("plan_hash") != plan["plan_hash"]:
            errs.append(f"G5 rehearsal {spec.rehearsal} ran different circuits (plan hash differs)")
        if r.get("target") != SIM_TARGET or r.get("noise_model") or r.get("fake"):
            errs.append("G5 the rehearsal must be a real (not --fake) run on IonQ's ideal simulator")
    if not git.get("commit"):
        errs.append("G6 not inside a git repository (cannot verify that the code is committed)")
    if git["dirty"]:
        errs.append(f"G6 git working tree not clean outside runs/: {git['dirty'][:5]}")
    if spec.source.get("kind") == "study" and not git["frozen"]:
        errs.append(f"G6 study data on the QPU needs the pre-registration tag {FREEZE_TAG}")
    if spec.source.get("kind") == "study":
        from qaio.integrity import verify_data
        bad = verify_data()
        if bad:
            errs.append(f"G6 data differ from the frozen checksum manifests: {bad[:3]}")
    if spec.source.get("kind") == "study" and git["frozen"] and git.get("frozen_paths_changed_since_tag") \
            and not spec.deviation:
        errs.append(f"G6 code, configs, manifests or indicators changed since {FREEZE_TAG}; a post-freeze change "
                    "needs `deviation: <what and why>` in the run file (reported in the paper)")
    lim = spec.limits
    if plan["n_circuits"] > lim.get("max_circuits", 0):
        errs.append(f"G7 {plan['n_circuits']} circuits exceed max_circuits {lim.get('max_circuits')}")
    if plan["total_shots"] > lim.get("max_total_shots", 0):
        errs.append(f"G7 {plan['total_shots']} shots exceed max_total_shots {lim.get('max_total_shots')}")
    if plan["estimated_qpu_minutes"] > lim.get("max_estimated_minutes", 0):
        errs.append(f"G7 estimated {plan['estimated_qpu_minutes']} QPU minutes exceed max_estimated_minutes "
                    f"{lim.get('max_estimated_minutes')}")
    return errs


def confirm_phrase(n: int, spec: RunSpec) -> str:
    return f"SUBMIT {n} CIRCUITS TO {spec.target}"



def terminal_confirm(phrase: str) -> bool:
    if not sys.stdin.isatty():
        print("G8 refusing: QPU submission needs an interactive terminal")
        return False
    return input(f"Type exactly:  {phrase}\n> ").strip() == phrase


# =============================================================================================
# phase 1: submit
# =============================================================================================
def payload(spec: RunSpec, plan: dict, c: dict) -> dict:
    p = {"type": "ionq.circuit.v1", "name": f"{spec.name}/{c['id']}", "backend": spec.target,
         "shots": circuit_shots(spec, c),
         "metadata": {"run": spec.name, "circuit_id": c["id"], "plan_hash": plan["plan_hash"][:16]},
         "input": {"qubits": c["qubits"], "gateset": GATESET, "circuit": c["gates"]}}
    if not spec.is_qpu and spec.noise_model:
        p["noise"] = {"model": spec.noise_model, "seed": int(spec.noise_seed)}
    if spec.is_qpu:
        # manual variants unless the circuit asks for IonQ's built-in debiasing (needs >= 500 shots)
        p["settings"] = {"error_mitigation": {"debiasing": bool(c["meta"].get("ionq_debiasing", False))}}
    return p


def submit(spec: RunSpec, client, rd: Path, qpu_flag: bool = False, limit: int | None = None,
           retry_failed: bool = False, confirm=terminal_confirm, git=git_state, root: Path | None = None) -> int:
    plan = load_or_build_plan(spec, rd)
    st = job_state(rd)
    stuck = [k for k, v in st.items() if v["status"] == "pending_submit"]
    if stuck:
        raise GuardError(f"{len(stuck)} circuits were being submitted when a previous run stopped "
                         f"(e.g. {stuck[0]}); run `reconcile` first so nothing is sent twice")
    redo = ("failed", "canceled") if retry_failed else ()
    todo = [c for c in plan["circuits"] if c["id"] not in st or st[c["id"]]["status"] in redo]
    if limit is not None:
        todo = todo[:limit]
    errs = (qpu_guard_failures(spec, plan, qpu_flag, root or RUNS, git()) if spec.is_qpu else check_target(spec))
    if errs:
        raise GuardError("refused:\n  " + "\n  ".join(errs))
    if not todo:
        print(f"{spec.name}: nothing to submit ({len(st)} circuits already have jobs). Run `collect`.")
        return 0
    if spec.is_qpu:
        est = sum(estimated_seconds(c, circuit_shots(spec, c)) for c in todo) / 60
        print(f"QPU submission: {len(todo)} circuits, {sum(circuit_shots(spec, c) for c in todo)} shots on "
              f"{spec.target} (plan {plan['plan_hash'][:12]}, max {plan['max_two_qubit_gates']} two-qubit gates, "
              f"rough estimate {est:.1f} min of device time)")
        if not confirm(confirm_phrase(len(todo), spec)):
            raise GuardError("G8 confirmation failed; nothing submitted")
    lock = rd / ".submit.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise GuardError(f"another submit holds {lock}; if none is running, delete the file") from None
    os.close(fd)
    audit(rd, "submit_start", target=spec.target, n=len(todo), plan_hash=plan["plan_hash"],
          commit=git().get("commit") if spec.is_qpu else None, overrides=spec.overrides,
          execution_config=spec.execution_config, shots=spec.shots)
    n_ok = 0
    try:
        for c in todo:
            append_event(rd, {"event": "submitting", "circuit_id": c["id"]})
            r = client.create_job(payload(spec, plan, c))
            append_event(rd, {"event": "submitted", "circuit_id": c["id"], "job_id": r["id"],
                              "status": r.get("status")})
            n_ok += 1
    finally:
        audit(rd, "submit_end", n_submitted=n_ok)
        try:
            os.remove(lock)
        except OSError:
            print(f"note: could not remove {lock}; delete it before the next submit")
    print(f"{spec.name}: submitted {n_ok} jobs to {spec.target}. Jobs are queued; run `collect` later.")
    return n_ok


# =============================================================================================
# phase 2: collect
# =============================================================================================
def collect(spec: RunSpec, client, rd: Path, download: bool = True, fake: bool = False) -> dict:
    plan = load_or_build_plan(spec, rd)
    st = job_state(rd)
    counts = {s: 0 for s in ("not_submitted", "pending_submit", "queued", "completed", "failed", "canceled")}
    for c in plan["circuits"]:
        cid = c["id"]
        s = st.get(cid)
        if s is None:
            counts["not_submitted"] += 1
            continue
        if s["status"] == "pending_submit":
            counts["pending_submit"] += 1
            continue
        if _result_path(rd, cid).exists():
            counts["completed"] += 1
            continue
        if s["status"] in ("failed", "canceled"):
            counts[s["status"]] += 1
            continue
        j = client.get_job(s["job_id"])
        status = j.get("status")
        if status == "completed" and download:
            probs = client.get_probabilities(s["job_id"])
            keep = {k: j.get(k) for k in ("id", "backend", "submitted_at", "started_at", "completed_at",
                                          "execution_duration_ms", "predicted_execution_duration_ms",
                                          "predicted_wait_time_ms", "noise", "stats", "shots", "settings")}
            _result_path(rd, cid).write_text(json.dumps({"circuit_id": cid, "job": keep, "probabilities": probs}))
            append_event(rd, {"event": "completed", "circuit_id": cid, "job_id": s["job_id"]})
            counts["completed"] += 1
        elif status in ("failed", "canceled"):
            append_event(rd, {"event": status, "circuit_id": cid, "job_id": s["job_id"],
                              "failure": j.get("failure")})
            counts[status] += 1
        else:
            counts["queued"] += 1
    print(f"{spec.name}: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    done = counts["completed"] == plan["n_circuits"]
    if done and download:
        rep = postprocess(spec, plan, rd, fake=fake)
        print(json.dumps({k: rep[k] for k in ("passed", "prob_err_max", "convention_tvd_max", "feature_err_max")}, indent=1))
    elif counts["failed"] or counts["canceled"]:
        print("some jobs failed or were canceled: `submit --retry-failed` resubmits them")
    elif not done:
        print("not finished: run `collect` again later")
    return counts


# =============================================================================================
# post-processing
# =============================================================================================
def _load_probs(rd: Path, cid: str) -> dict:
    return json.loads(_result_path(rd, cid).read_text())["probabilities"]


def _tvd(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(float(p.get(k, 0)) - float(q.get(k, 0))) for k in keys)


def _seconds_between(a, b):
    try:
        ta = dt.datetime.fromisoformat(str(a).replace("Z", "+00:00"))
        tb = dt.datetime.fromisoformat(str(b).replace("Z", "+00:00"))
        return (tb - ta).total_seconds()
    except (TypeError, ValueError):
        return None


def probe_report(spec: RunSpec, plan: dict, rd: Path) -> dict:
    """Per probe: feature error against exact simulation (single variant, remapped), shots, device time,
    queue time; plus a fit device_time = overhead + shots * t_shot over the plain (no IonQ debiasing)
    probes of each model, to plan the study's shots and variants."""
    src, out = spec.source, []
    _, _, Xte, _ = smoke_data(src)
    for c in plan["circuits"]:
        if c["meta"]["kind"] != "probe":
            continue
        m, w = c["meta"]["model"], c["meta"]["window"]
        hp = src["models"][m]
        res = json.loads(_result_path(rd, c["id"]).read_text())
        sh = circuit_shots(spec, c)
        counts = remap_counts({b: p * sh for b, p in probs_to_bitstrings(res["probabilities"], N_QUBITS).items()},
                              tuple(c["meta"]["perm"]))
        F = z_zz_features({b: v / sh for b, v in counts.items()}, N_QUBITS)
        Fex = exact_features(m, Xte[[w]], hp, smoke_params(m, hp, src.get("seed", 0)))[0]
        job = res.get("job", {})
        out.append({"id": c["id"], "model": m, "shots": sh, "two_qubit_gates": two_qubit_count(c["gates"]),
                    "ionq_debiasing": c["meta"]["ionq_debiasing"],
                    "feature_err_max": float(np.abs(F - Fex).max()),
                    "feature_err_rms": float(np.sqrt(np.mean((F - Fex) ** 2))),
                    "shot_noise_rms_expected": float(1 / np.sqrt(sh)),
                    "execution_s": (job.get("execution_duration_ms") or 0) / 1000 or None,
                    "queue_s": _seconds_between(job.get("submitted_at"), job.get("started_at")),
                    "wall_s": _seconds_between(job.get("submitted_at"), job.get("completed_at")),
                    "estimated_s": estimated_seconds(c, sh)})
    fits = {}
    for m in {o["model"] for o in out}:
        pts = [(o["shots"], o["execution_s"]) for o in out
               if o["model"] == m and not o["ionq_debiasing"] and o["execution_s"]]
        if len({s for s, _ in pts}) >= 2:
            slope, icpt = np.polyfit(*zip(*pts), 1)
            fits[m] = {"overhead_s": float(icpt), "seconds_per_shot": float(slope)}
    return {"circuits": out, "time_fits": fits, "decision": probe_decision(out, fits)}


def probe_decision(out: list[dict], fits: dict) -> dict:
    """The two pre-registered probe rules (paper "Hardware runs"), from the QPU probe's execution times:
    (1) built-in debiasing if the 1000-shot M3 probe with it takes at most (1 + DEBIAS_MAX_EXTRA) x the plain
        1000-shot M3 probe; otherwise run with --execution-config configs/hardware_nodebias.yaml;
    (2) 1000 shots unless the full design (FULL_DESIGN_WINDOWS windows x {M1, M3}) is predicted to exceed
        DEVICE_BUDGET_MIN at 1000 shots but fit at 500 (then --shots 500). Per-circuit time: M3 from its fit
        (overhead + shots x time per shot); M1 from its 1000-shot probe, shifted by M3's time per shot.
    Returns None-valued decisions when the times are missing (simulator runs report no execution time)."""
    def t(model, shots, db):
        v = [o["execution_s"] for o in out if o["model"] == model and o["shots"] == shots
             and o["ionq_debiasing"] == db and o["execution_s"]]
        return float(np.mean(v)) if v else None
    plain, deb = t("M3_qelm", 1000, False), t("M3_qelm", 1000, True)
    m1 = t("M1_reupload_per_qubit", 1000, False)
    fit = fits.get("M3_qelm")
    d: dict = {"debias_extra": None, "use_builtin_debiasing": None, "predicted_minutes": None, "shots": None,
               "budget_minutes": DEVICE_BUDGET_MIN}
    if plain and deb:
        d["debias_extra"] = deb / plain - 1
        d["use_builtin_debiasing"] = bool(d["debias_extra"] <= DEBIAS_MAX_EXTRA)
    if fit and m1 and d["use_builtin_debiasing"] is not None:
        factor = (1 + d["debias_extra"]) if d["use_builtin_debiasing"] else 1.0
        per = {s: factor * ((fit["overhead_s"] + s * fit["seconds_per_shot"])
                            + (m1 + (s - 1000) * fit["seconds_per_shot"])) for s in (1000, 500)}
        mins = {s: FULL_DESIGN_WINDOWS * v / 60 for s, v in per.items()}
        d["predicted_minutes"] = mins
        d["shots"] = 500 if (mins[1000] > DEVICE_BUDGET_MIN and mins[500] <= DEVICE_BUDGET_MIN) else 1000
    d["command_line"] = (None if d["shots"] is None else
                         ("" if d["use_builtin_debiasing"] else "--execution-config configs/hardware_nodebias.yaml ")
                         + ("--shots 500" if d["shots"] == 500 else "").strip())
    return d


def postprocess(spec: RunSpec, plan: dict, rd: Path, fake: bool = False) -> dict:
    cfg, _ = _mitigation(spec)
    agg = cfg.mitigation.aggregation if cfg.mitigation.aggregation.method != "sharpen" else AggregationConfig()
    rep: dict = {"run": spec.name, "plan_hash": plan["plan_hash"], "target": spec.target,
                 "noise_model": spec.noise_model, "fake": fake, "finished": _now()}
    conv = [c for c in plan["circuits"] if c["meta"]["kind"] == "convention"]
    rep["convention_tvd"] = {c["id"]: _tvd(_load_probs(rd, c["id"]), simulate_gates(c["gates"], c["qubits"]))
                             for c in conv}
    rep["convention_tvd_max"] = max(rep["convention_tvd"].values(), default=0.0)
    # every circuit (convention and model): largest deviation of a returned probability from ours
    perr = {}
    for c in plan["circuits"]:
        p, q = _load_probs(rd, c["id"]), simulate_gates(c["gates"], c["qubits"])
        perr[c["id"]] = max(abs(float(p.get(k, 0)) - float(q.get(k, 0))) for k in set(p) | set(q))
    rep["prob_err_max"] = max(perr.values(), default=0.0)
    rep["prob_err_worst_circuit"] = max(perr, key=perr.get) if perr else None
    feats, rep["models"] = {}, {}
    if spec.source["kind"] == "smoke":
        Xtr, Ytr, Xte, Yte = smoke_data(spec.source)
        for model, hp in spec.source["models"].items():
            params = smoke_params(model, hp, spec.source.get("seed", 0))
            rows = []
            for w in range(len(Xte)):
                cs = [c for c in plan["circuits"] if c["meta"].get("model") == model and c["meta"]["window"] == w]
                per_var = [remap_counts({b: p * spec.shots for b, p in
                                         probs_to_bitstrings(_load_probs(rd, c["id"]), N_QUBITS).items()},
                                        tuple(c["meta"]["perm"])) for c in cs]
                rows.append(z_zz_features(aggregate(per_var, agg), N_QUBITS))
            F = np.array(rows)
            Fex = exact_features(model, Xte, hp, params)
            Ftr = exact_features(model, Xtr, hp, params)
            A = np.c_[Ftr, np.ones(len(Ftr))]
            coef = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ Ytr)
            pred_q = np.c_[F, np.ones(len(F))] @ coef
            pred_ex = np.c_[Fex, np.ones(len(Fex))] @ coef
            feats[model] = F
            rep["models"][model] = {
                "feature_err_max": float(np.abs(F - Fex).max()),
                "prediction_rmse_vs_exact_model": float(np.sqrt(np.mean((pred_q - pred_ex) ** 2))),
                "rmse_target_run": float(np.sqrt(np.mean((pred_q - Yte) ** 2))),
                "rmse_target_exact": float(np.sqrt(np.mean((pred_ex - Yte) ** 2))),
            }
    elif spec.source["kind"] == "study":
        rep["models"] = study_report(spec, plan, rd)
    elif spec.source["kind"] == "probes":
        rep["probes"] = probe_report(spec, plan, rd)
        rep["models"] = {p["id"]: {"feature_err_max": p["feature_err_max"]} for p in rep["probes"]["circuits"]}
    rep["feature_err_max"] = max((m["feature_err_max"] for m in rep["models"].values()), default=0.0)
    np.savez(rd / "features.npz", **{k.replace("/", "_"): v for k, v in feats.items()})
    durations = [json.loads(p.read_text())["job"].get("execution_duration_ms") for p in (rd / "results").glob("*.json")]
    durations = [d for d in durations if d]
    rep["execution_ms_total"] = float(sum(durations)) if durations else None
    ideal = spec.target == SIM_TARGET and not spec.noise_model
    tol = spec.receipt_tolerance
    ftol = spec.receipt_feature_tolerance
    rep["receipt_rule"] = {"prob_err_max_le": tol, "feature_err_max_le": ftol}
    rep["passed"] = bool(ideal and not fake and rep["prob_err_max"] <= tol and rep["feature_err_max"] <= ftol)
    if ideal and fake:
        rep["note"] = "fake backend: mechanics only; no receipt for the QPU guard"
    (rd / "report.json").write_text(json.dumps(rep, indent=1))
    if ideal:
        (rd / "receipt.json").write_text(json.dumps({k: rep[k] for k in (
            "run", "plan_hash", "target", "noise_model", "fake", "finished", "passed",
            "convention_tvd_max", "prob_err_max", "feature_err_max", "receipt_rule")}, indent=1))
    audit(rd, "postprocess", passed=rep["passed"], feature_err_max=rep["feature_err_max"])
    return rep


# =============================================================================================
# cancel / reconcile
# =============================================================================================
def cancel(spec: RunSpec, client, rd: Path) -> int:
    st, n = job_state(rd), 0
    for cid, s in st.items():
        if s.get("job_id") and s["status"] not in TERMINAL and not _result_path(rd, cid).exists():
            r = client.cancel_job(s["job_id"])
            append_event(rd, {"event": "canceled", "circuit_id": cid, "job_id": s["job_id"], "reply": r.get("status")})
            n += 1
    audit(rd, "cancel", n=n)
    print(f"{spec.name}: cancel requested for {n} jobs")
    return n


def reconcile(spec: RunSpec, client, rd: Path) -> dict:
    st = job_state(rd)
    stuck = [k for k, v in st.items() if v["status"] == "pending_submit"]
    if not stuck:
        print("nothing to reconcile")
        return {}
    by_name = {j.get("name"): j for j in client.list_jobs()}
    out = {}
    for cid in stuck:
        j = by_name.get(f"{spec.name}/{cid}")
        if j:
            append_event(rd, {"event": "submitted", "circuit_id": cid, "job_id": j["id"], "status": j.get("status"),
                              "via": "reconcile"})
            out[cid] = j["id"]
        else:
            append_event(rd, {"event": "abandoned", "circuit_id": cid})
            out[cid] = None
    print(f"reconciled {sum(v is not None for v in out.values())} jobs; "
          f"{sum(v is None for v in out.values())} circuits were never created and can be resubmitted")
    return out


# =============================================================================================
# CLI
# =============================================================================================
class _PersistentFake(FakeIonQ):
    """FakeIonQ whose queue survives between commands (stored in the run directory)."""

    def __init__(self, path: Path):
        super().__init__(delay=1)
        self.path = path
        if path.exists():
            d = json.loads(path.read_text())
            self.jobs, self.polls = d["jobs"], d["polls"]
            self._ids = itertools.count(len(self.jobs))

    def save(self):
        self.path.write_text(json.dumps({"jobs": self.jobs, "polls": self.polls}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m qaio.qpu", description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["plan", "submit", "collect", "status", "cancel", "reconcile", "report"])
    ap.add_argument("spec")
    ap.add_argument("--qpu", action="store_true", help="required for QPU targets (guard G2)")
    ap.add_argument("--limit", type=int, default=None, help="submit at most this many circuits")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--fake", action="store_true", help="offline fake IonQ with a simulated queue")
    # Outcomes of the QPU probe are applied as choices among options fixed before the freeze (decided
    # 2026-11-19, fourth review), never by editing configs/ (a frozen path): every choice is recorded in
    # plan.json ("overrides") and in the audit log, and shots and debiasing enter the plan hash, so the
    # ideal-simulator rehearsal must be run with the same choices.
    ap.add_argument("--execution-config", default=None, choices=sorted(PREREGISTERED_EXECUTION_CONFIGS),
                    help="D2 fallback if built-in debiasing costs > 25%% device time: configs/hardware_nodebias.yaml")
    ap.add_argument("--shots", type=int, default=None, choices=PREREGISTERED_SHOTS,
                    help="D2: 1000 (default); 500 only if six configurations x 30 windows would not fit")
    ap.add_argument("--max-estimated-minutes", type=float, default=None,
                    help="safety limit G7 (device-time estimate), set from the probe's measured time per shot")
    ap.add_argument("--api-base", default=None, help="IonQ API base URL, if the rehearsal shows another one")
    a = ap.parse_args(argv)
    spec = load_spec(a.spec)
    apply_overrides(spec, execution_config=a.execution_config, shots=a.shots,
                    max_estimated_minutes=a.max_estimated_minutes, api_base=a.api_base)
    if a.fake and spec.is_qpu:
        sys.exit("--fake is for simulator run files only")
    rd = run_dir(spec, fake=a.fake)
    if a.command == "plan":
        plan = load_or_build_plan(spec, rd)
        print(json.dumps({k: v for k, v in plan.items() if k != "circuits"}, indent=1))
        return
    if a.command == "report":     # re-run post-processing offline (e.g. DNL on the same shots); no network
        stored = rd / "plan.json"     # the circuits actually submitted
        plan = json.loads(stored.read_text()) if stored.exists() else load_or_build_plan(spec, rd)
        rep = postprocess(spec, plan, rd, fake=a.fake)
        print(json.dumps({k: rep.get(k) for k in ("passed", "feature_err_max", "models")}, indent=1, default=str))
        return
    client = _PersistentFake(rd / "fake_ionq.json") if a.fake else IonQClient(spec.api_base, spec.api_key_env)
    try:
        if a.command == "submit":
            submit(spec, client, rd, qpu_flag=a.qpu, limit=a.limit, retry_failed=a.retry_failed)
        elif a.command in ("collect", "status"):
            collect(spec, client, rd, download=a.command == "collect", fake=a.fake)
        elif a.command == "cancel":
            cancel(spec, client, rd)
        elif a.command == "reconcile":
            reconcile(spec, client, rd)
    except (GuardError, IonQError) as e:
        sys.exit(str(e))
    finally:
        if a.fake:
            client.save()


if __name__ == "__main__":
    main()
