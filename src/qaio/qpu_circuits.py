"""Export of the hardware models' circuits (M1 per-qubit / entangling, M3) to IonQ gate lists.

One circuit per (window, model, debiasing variant). Gates use IonQ's "qis" gate set
(rx, ry, rz with "rotation"; zz with "targets" and "rotation"), angles in radians, so that IonQ's
compiler maps them to native gates. The units and sign conventions are an ASSUMPTION about IonQ's
API until the convention circuits (below) have been run on IonQ's ideal simulator and matched; the
rehearsal run (qaio.qpu) does exactly that and refuses to certify otherwise.

Conventions
  * Our statevectors (qaio.circuits, qaio.kernels): qubit 0 is the MOST significant bit.
  * IonQ results: keys are little-endian integers, qubit i carries the bit with value 2^i.
  * Bitstrings handed to qaio.execution (remap_counts, z_zz_features): qubit 0 is the leftmost char.
  * rz(a) = diag(e^{-ia/2}, e^{ia/2}), ry/rx standard; zz(theta) = exp(-i theta/2 Z_j Z_k).
Every gate list is checked against qaio.circuits by tests/test_qpu.py (simulate_gates).
"""
from __future__ import annotations

import hashlib
import itertools
import json

import numpy as np

from qaio.circuits import (READOUT_RY, apply_1q, apply_zz_pairs, coupling_pairs, m3_reservoir, rx, ry, rz)
from qaio.kernels import zero_state

GATESET = "qis"


# ---------------------------------------------------------------------------------------------
# gate helpers
# ---------------------------------------------------------------------------------------------
def _g1(name: str, q: int, a: float) -> dict:
    return {"gate": name, "target": int(q), "rotation": float(a)}


def _zz(a: int, b: int, theta: float) -> dict:
    return {"gate": "zz", "targets": [int(a), int(b)], "rotation": float(theta)}


def zyz_angles(U: np.ndarray) -> tuple[float, float, float]:
    """(a, b, c) with U = e^{i delta} rz(a) ry(b) rz(c) (circuit order: rz(c), then ry(b), then rz(a))."""
    U = U / np.sqrt(np.linalg.det(U))
    b = 2 * np.arctan2(abs(U[1, 0]), abs(U[0, 0]))
    s = np.angle(U[1, 1]) if abs(U[0, 0]) > 1e-12 else 0.0     # (a + c) / 2
    d = np.angle(U[1, 0]) if abs(U[1, 0]) > 1e-12 else 0.0     # (a - c) / 2
    return float(s + d), float(b), float(s - d)


def two_qubit_count(gates: list[dict]) -> int:
    return sum(g["gate"] == "zz" for g in gates)


# ---------------------------------------------------------------------------------------------
# model circuits (one window x: shape (n,), angles phi = c * x)
# ---------------------------------------------------------------------------------------------
def gates_m1(x: np.ndarray, c: float, params: np.ndarray, L: int, conn: str = "all",
             variant: str = "per_qubit") -> list[dict]:
    """Mirror of qaio.circuits.m1_states for one window."""
    n = len(x)
    pairs = list(itertools.combinations(range(n), 2))
    cpairs = coupling_pairs(n, conn)
    g, k = [], 0
    for _ in range(L):
        w = params[k:k + n]; k += n
        phi = c * x * w
        g += [_g1("ry", q, phi[q]) for q in range(n)]
        if variant == "entangling":
            g += [_zz(a, b, phi[a] * phi[b]) for a, b in pairs]
        for q in range(n):
            g += [_g1("rx", q, params[k]), _g1("ry", q, params[k + 1]), _g1("rz", q, params[k + 2])]
            k += 3
        g += [_zz(a, b, params[k + p]) for p, (a, b) in enumerate(cpairs)]
        k += len(cpairs)
    return g + [_g1("ry", q, READOUT_RY) for q in range(n)]      # X-basis readout


def gates_m3(x: np.ndarray, c: float, D: int, seed: int, conn: str = "all", s: float = 1.0) -> list[dict]:
    """Mirror of qaio.circuits.m3_features for one window."""
    n = len(x)
    pairs = coupling_pairs(n, conn)
    g = [_g1("ry", q, c * x[q]) for q in range(n)]
    for us, th in m3_reservoir(n, D, seed, conn, s):
        for q, U in enumerate(us):
            a, b, cc = zyz_angles(U)
            g += [_g1("rz", q, cc), _g1("ry", q, b), _g1("rz", q, a)]
        g += [_zz(a, b, th[p]) for p, (a, b) in enumerate(pairs)]
    return g + [_g1("ry", q, READOUT_RY) for q in range(n)]      # X-basis readout


def model_gates(model: str, x: np.ndarray, hp: dict, params: np.ndarray | None = None) -> list[dict]:
    if model == "M3_qelm":
        return gates_m3(x, hp["c"], hp.get("D", 2), hp.get("seed", 0), hp.get("conn", "all"), hp.get("s", 1.0))
    if model.startswith("M1_reupload"):
        variant = "entangling" if model.endswith("entangling") else "per_qubit"
        return gates_m1(x, hp["c"], params, hp.get("L", 2), hp.get("conn", "all"), variant)
    raise ValueError(f"{model} has no hardware circuit")


# ---------------------------------------------------------------------------------------------
# debiasing variants: relabel logical -> physical qubits
# ---------------------------------------------------------------------------------------------
def relabel(gates: list[dict], perm: tuple[int, ...]) -> list[dict]:
    """perm[logical] = physical (as in qaio.execution.make_variants / remap_counts)."""
    out = []
    for g in gates:
        h = dict(g)
        if "target" in h:
            h["target"] = int(perm[h["target"]])
        if "targets" in h:
            h["targets"] = [int(perm[t]) for t in h["targets"]]
        out.append(h)
    return out


# ---------------------------------------------------------------------------------------------
# local simulation in IonQ's result convention
# ---------------------------------------------------------------------------------------------
_MATS = {"rx": rx, "ry": ry, "rz": rz}


def simulate_gates(gates: list[dict], n: int) -> dict[str, float]:
    """Exact probabilities keyed like IonQ results (string of a little-endian integer)."""
    psi = zero_state(1, n)
    for g in gates:
        if g["gate"] in _MATS:
            psi = apply_1q(psi, g["target"], _MATS[g["gate"]](g["rotation"]), n)
        elif g["gate"] == "zz":
            a, b = sorted(g["targets"])
            psi = apply_zz_pairs(psi, [(a, b)], np.array([g["rotation"]]), n)
        else:
            raise ValueError(f"gate {g['gate']} not supported by the local check")
    p = np.abs(psi[0]) ** 2
    out = {}
    for i, pr in enumerate(p):
        if pr > 1e-15:
            key = sum(((i >> (n - 1 - q)) & 1) << q for q in range(n))
            out[str(key)] = float(pr)
    return out


def key_to_bitstring(key: str | int, n: int) -> str:
    """IonQ little-endian integer key -> bitstring with qubit 0 leftmost."""
    k = int(key)
    return "".join(str((k >> q) & 1) for q in range(n))


def probs_to_bitstrings(probs: dict, n: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, p in probs.items():
        b = key_to_bitstring(k, n)
        out[b] = out.get(b, 0.0) + float(p)
    return out


# ---------------------------------------------------------------------------------------------
# convention circuits: random small circuits using every gate type; the expected distribution is
# computed locally. A mismatch on IonQ's IDEAL simulator reveals wrong units, signs or bit order.
# ---------------------------------------------------------------------------------------------
def convention_circuits(n: int = 6, k: int = 4, seed: int = 20261118) -> list[tuple[str, list[dict]]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(k):
        g = [_g1("ry", q, rng.uniform(-np.pi, np.pi)) for q in range(n)]
        for _ in range(2):
            for q in rng.permutation(n)[:3]:
                g.append(_g1(str(rng.choice(["rx", "ry", "rz"])), q, rng.uniform(-np.pi, np.pi)))
            a, b = rng.choice(n, 2, replace=False)
            g.append(_zz(a, b, rng.uniform(-np.pi, np.pi)))
            g += [_g1("rx", q, rng.uniform(-np.pi, np.pi)) for q in range(n)]
        # asymmetric marker: only qubit 0 flipped half-way -> detects bit order directly
        g.append(_g1("rx", 0, np.pi / 3))
        out.append((f"conv/{i}", g))
    return out


def _rounded(x, digits: int = 10):
    """Floats rounded to `digits` decimals, recursively: angles computed on different machines (macOS
    Accelerate vs Linux OpenBLAS numpy) differ in the last bit (found 2026-11-20), which must not change the
    plan hash; 1e-10 rad is far below anything a simulator or device resolves."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: _rounded(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rounded(v, digits) for v in x]
    return x


def circuit_hash(circuits: list[dict]) -> str:
    """Hash of the circuit content (ids, qubit counts, gates; angles to 1e-10), independent of backend."""
    blob = json.dumps(_rounded([[c["id"], c["qubits"], c["gates"]] for c in circuits]), sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()
