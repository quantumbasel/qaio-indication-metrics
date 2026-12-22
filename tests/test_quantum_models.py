"""Checks of qaio.quantum_models: the PyTorch M1 equals the NumPy simulator at every tuned depth;
depth hyperparameters are wired through."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio.circuits import CONNECTIVITY, coupling_pairs, m1_n_params, m1_states, m3_features, z_zz_expectations  # noqa: E402
from qaio.classical_refs import DEPTH_GRID  # noqa: E402
from qaio.quantum_models import MODELS, _torch_m1_features, fit_m1, fit_m3  # noqa: E402


def test_torch_m1_matches_numpy_all_depths():
    import torch
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (5, 6))
    for L in DEPTH_GRID:
        for conn in CONNECTIVITY:
            p = rng.uniform(-1, 1, m1_n_params(6, L, conn))
            for v in ("per_qubit", "entangling"):
                ref = z_zz_expectations(m1_states(X, 0.6, p, v, layers=L, conn=conn), 6)
                got = _torch_m1_features(torch.tensor(X), torch.tensor(p), 0.6, 6, L, v, conn).numpy()
                assert np.allclose(ref, got), (L, conn, v)


def test_depth_hyperparameters_wired():
    rng = np.random.default_rng(1)
    X, Y = rng.uniform(-3, 3, (120, 6)), rng.normal(size=(120, 3))
    m = fit_m1(X, Y, c=0.5, learning_rate=0.01, L=3, epochs=2)
    assert m.L == 3 and len(m.params) == m1_n_params(6, 3) and m.predict(X[:4]).shape == (4, 3)
    f1, f3 = m3_features(X[:4], 0.5, depth=1), m3_features(X[:4], 0.5, depth=3)
    assert not np.allclose(f1, f3)
    assert fit_m3(X, Y, c=0.5, lam=0.1, seed=0, D=3).predict(X[:4]).shape == (4, 3)
    assert MODELS["M1_reupload_per_qubit"][1]["L"] == DEPTH_GRID and MODELS["M3_qelm"][1]["D"] == DEPTH_GRID
    assert sorted(coupling_pairs(6, "ring")) == [(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert len(coupling_pairs(6, "all")) == 15 and m1_n_params(6, 2, "ring") == 2 * (6 + 18 + 6)
    m = fit_m1(X, Y, c=0.5, learning_rate=0.01, L=2, conn="ring", epochs=2)
    assert m.conn == "ring" and m.predict(X[:4]).shape == (4, 3)
    assert not np.allclose(m3_features(X[:4], 0.5, conn="ring"), m3_features(X[:4], 0.5, conn="all"))


def test_gate_counts_and_hardware_rule():
    from qaio.quantum_models import hardware_setting, two_qubit_gates
    g = two_qubit_gates
    assert [g("M1_reupload_per_qubit", {"L": L, "conn": "all"}) for L in (1, 2, 3)] == [15, 30, 45]
    assert [g("M1_reupload_per_qubit", {"L": L, "conn": "ring"}) for L in (1, 2, 3)] == [6, 12, 18]
    assert [g("M1_reupload_entangling", {"L": L, "conn": "all"}) for L in (1, 2, 3)] == [30, 60, 90]
    assert g("M2_projected_kernel", {}) == 30 and g("M4_recurrent_qrc", {}) == 60
    assert [g("M3_qelm", {"D": D, "conn": "all"}) for D in (1, 2, 3)] == [15, 30, 45]
    trials = [{"hp": {"L": 3, "conn": "all", "c": 1.0}, "score": 0.5},     # best, but 45 gates
              {"hp": {"L": 2, "conn": "all", "c": 0.5}, "score": 0.6},     # 30 gates
              {"hp": {"L": 1, "conn": "ring", "c": 0.5}, "score": 0.7}]
    assert hardware_setting("M1_reupload_per_qubit", trials) == {"L": 2, "conn": "all", "c": 0.5}


if __name__ == "__main__":
    test_torch_m1_matches_numpy_all_depths()
    test_depth_hyperparameters_wired()
    test_gate_counts_and_hardware_rule()
    print("all quantum-model tests passed")
