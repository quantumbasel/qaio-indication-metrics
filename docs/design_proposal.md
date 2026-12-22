# Proposal: circuit details and tuning protocol (for approval before the freeze)

Status: APPROVED (decisions D1–D6 taken 2026-11-12; see the notes below). Originally proposed 2026-11-03. Once approved, the values go into `src/qaio/design.py`,
`src/qaio/circuits.py` / `kernels.py` and the paper (Sec. "Quantum Models and Classical Twins"),
replacing the TODO there. Guiding constraints: (i) 6 qubits (10 for M4), 15–45 two-qubit gates per
circuit (hardware budget for M1/M3); (ii) native operations on the Forte (single-qubit rotations,
ZZ/MS); (iii) every model, quantum or classical, gets the same number of tuning trials; (iv) no
choice may be tuned on test data or after seeing quantum results.

## 1. Shared input encoding (used by all quantum models)

How the data enter the circuits; the same for M1–M4, so that differences between them come from the
models, not from the input preparation.

- Angle φ_j = c · X_j, X_j = 2 arctan z_j ∈ (−π, π); one lag per qubit (lag j → qubit j, gate R_Y(φ_j)).
  z_j is the window-standardised lag; the squash keeps extreme values from wrapping around (rotation
  angles are periodic) and is approximately linear near zero.
- **Bandwidth grid c ∈ {0.125, 0.25, 0.5, 1.0}** (factor-2 spacing). c = 1 uses the full angle range;
  small c keeps the model near its linear regime. Bandwidth controls the kernel spectrum (Canatar et
  al. 2023), so it is the single most important quantum hyperparameter and is tuned for every model.

### 1b. Input representation of the classical models (decided 2026-11-12)

The squash into (−π, π) is a constraint of the quantum encoding, not of the data, and the classical
reference set C_cap should not inherit it (e.g. a linear model on z can extrapolate trends; on the
saturating 2 arctan z it cannot). Therefore:
- every trainable C_cap model tunes its input, **z or X = 2 arctan z**, as a hyperparameter within the
  same 24-trial budget;
- exceptions: LightGBM (invariant to monotone transforms — the choice is void) and the integer-grid
  tensor Fourier surrogate (by construction M1's function class in angle space — stays on X);
- **matched twins** (the four twins on exactly the quantum inputs X) are run in addition, for the
  controlled quantum-vs-twin comparison (secondary analysis);
- the kernel indicators follow the same rule: the classical side of P1/P2 takes the best kernel over
  both representations.

## 2. Models

| | Structure | Two-qubit gates | Trained / tuned |
|---|---|---|---|
| **M1** re-uploading | L × [R_Y(w_j φ_j) per qubit (trainable frequencies w, init 1) → (entangling variant: ZZ(w_j w_k φ_j φ_k) all pairs) → trainable R_X R_Y R_Z per qubit → trainable ZZ(θ_jk) all pairs]; readout ⟨X⟩, ⟨XX⟩ (21; X basis since 2026-11-21) → linear map to H steps | 15·L or 6·L (ring) per-qubit; +15·L data ZZ (entangling) | 24·L + couplings circuit parameters + readout, Adam; tuned: c, learning rate ∈ {0.01, 0.03}, **L ∈ {1, 2, 3}**, **couplings all-to-all / ring** |
| **M2** projected kernel | L = 2 × [R_Y(φ_j) → ZZ(φ_j φ_k) all pairs]; features ⟨X_j⟩, ⟨Y_j⟩, ⟨Z_j⟩; Gaussian kernel on them | 30 (3 settings) | closed-form KRR; tuned: c, kernel width γ (Huang grid), ridge λ |
| **M3** QELM | R_Y(φ_j) → D × [random SU(2) per qubit → ZZ(random angles × s) all pairs]; readout ⟨X⟩, ⟨XX⟩ (21) | 15·D or 6·D (ring) | ridge readout; tuned: c, ridge λ, reservoir seed ∈ {0, 1, 2}, **D ∈ {1, 2, 3}**, **couplings all-to-all / ring**, coupling scale s ∈ {0.1, 0.3, 1} (2026-11-21) |
| **M4** recurrent QRC | 4 memory + 6 input qubits; lags injected oldest first: R_Y(φ) on fresh input qubit → 1 × [random SU(2) on memory + input → ZZ(random angles) on the 10 pairs of memory + input]; readout ⟨X⟩, ⟨XX⟩ on memory (10) | 60 | ridge readout; tuned: c, ridge λ, reservoir seed ∈ {0, 1, 2}, coupling scale s ∈ {0.1, 0.3, 1} (2026-11-21) |

Notes and reasons:
- **Decisions 2026-11-12:** D1 depth tuned (below); D2 coupling graph tuned for M1's trainable couplings
  and M3's reservoir, {all-to-all, ring} — barren plateaus worsen with scrambling and wide light cones
  (McClean 2018; Cerezo 2021; Larocca 2025), local couplings impose an arbitrary lag adjacency; at 6
  qubits neither is decisive, so the data decide; M1 learning rates trimmed to {0.01, 0.03} to keep
  24 trials covering half of the 48-point grid; M2 stays all-to-all (untrained; the kernel indicators
  P1/P2 use its kernel), M4 unchanged (5-qubit coupling block). D3 data-ZZ angle = plain product φ_j φ_k.
  D4 reservoir seed tuned in {0, 1, 2} (M3, M4; the random-feature twin and ESN get the same seeds).
  D5 M4 reads only the memory register (⟨Z⟩, ⟨ZZ⟩, 10 features). D6 two-qubit gates range 6–90 in
  simulation; hardware runs (per-qubit M1, M3) use the best simulation setting with ≤ 30 two-qubit
  gates, chosen from the existing trials (`quantum_models.hardware_setting`).
- **Depth is tuned, not fixed (decided 2026-11-12).** L (M1) and D (M3) ∈ {1, 2, 3}. More layers widen
  the reachable frequencies (Schuld et al. 2021) but generalisation bounds grow with encoding gates and
  parameters (Caro et al. 2021, 2022) and high-order coefficients are hard to train (Barthe &
  Pérez-Salinas 2024; Mhiri et al. 2025) — so the data decide. Cap at 3: grid stays covered by 24 trials
  (M1: 48 combinations in the final grid, paper Table tab:grids); the circuit has 117 parameters at L = 3,
  plus 22 per forecast step in the readout (660 for dysts, H = 30), against 106 × 30 training targets
  for dysts. Matching classical models tune the
  same range (tensor surrogate L, GAM/GA2M harmonics), the MLP twin tunes width {21, 42}. Diagnostic:
  share of configurations selecting the cap; > 1/2 → stated limitation. Hardware runs use the best trial
  within 30 two-qubit gates, which allows L = 3 on the ring graph (18 gates) but not all-to-all (45).
- **M1 entangling variant doubles the two-qubit count (60).** Over the 45-gate guide; acceptable in
  simulation, but only the per-qubit variant is a hardware candidate. Alternative: entangling
  variant with L = 1 (30 gates) — weaker. Recommendation: keep L = 2 for both in simulation.
- **M1 frequencies**: trainable w_j per layer and qubit (12 of the 78 parameters), as decided
  (Jaderberg et al. 2024).
- **M2**: R_Y re-uploaded between ZZ layers so the two layers do not commute (two pure ZZ layers
  would merge into one). The projected features need three measurement settings.
- **M3/M4 seeds as a tuned hyperparameter** (3 values): reservoir quality varies with the random
  draw; treating the seed like any other hyperparameter, within the same trial budget, is fairer
  than fixing seed 0. The classical random-feature twins get the same 3 seeds.
- **M4 depth 1 per injection** keeps 60 two-qubit gates; M4 is simulation-first (hardware optional).

## 3. Kernel indicators (P1–P2) and the bandwidth grid

(2026-11-18: kernel concentration, formerly P3, dropped — see `design.INDICATORS["not_tested"]`.)

The quantum side of P1/P2 takes the best over c × γ = 4 × 9 = 36 projected kernels, the classical side
over (1 linear + 9 Gaussian) × 2 input representations = 20 kernels. Taking a minimum over more candidates slightly favours the
quantum side. Two options: (a) accept and report (the bound/predicted error are deterministic
training-data quantities, not noisy fits); (b) fix c for the indicators at the value that P1 selects
and use it for P2 as well. **Decided 2026-11-18: (a)** for P1/P2 (counts reported in the paper). Recommendation was: (a) for P1/P2, and report the number of candidates per side.

## 4. Tuning protocol (all trainable models, quantum and classical)

> Superseded in details by the code and the paper's Table tab:grids (2026-11-18): M1 learning rate {0.01, 0.03},
> batch 200 (2026-11-19); LightGBM 300 fixed rounds, grid leaves x learning rate; GAM/GA2M degree and tensor L tuned in {1, 2, 3}.

- **Same budget for every model: 24 trials**, random search over the model's grid (or the full grid
  when it has ≤ 24 points), seeded per configuration and model; then refit on training + validation
  windows with the selected setting.
- **Selection criterion (decided 2026-11-12):** closed-form models (M2, M3, M4, kernel ridge, tensor
  Fourier surrogate, random features, GAM/GA2M, linear, ESN) → blocked 5-fold cross-validation within
  the tuning windows (contiguous time blocks per series, windows within H of a held-out block dropped),
  because validation sets are tiny for dysts (1 window) and synthetic (5). Gradient-trained models
  (M1, MLP twins, LightGBM) → validation MSE (K-fold would multiply their cost by K). Each quantum
  model is tuned the same way as its twin. MSE in standardised units, missing targets masked.
- Ridge λ grid (readouts, KRR): {1e-4, 1e-3, 1e-2, 1e-1, 1, 10} (wider than Huang's indicator grid,
  because this is model tuning, not the indicator definition).
- M1 / MLP twin: Adam, learning rate ∈ {0.01, 0.03} for M1 and {0.003, 0.01, 0.03} for the MLP twin, at most 300 epochs on ≤ 5,000 windows,
  early stopping (patience 30) — revised 2026-11-19: on the most recent 10% of each series' tuning
  windows with a gap of H (qaio.step3.early_stop_split), not on the validation windows (they select
  hyperparameters and each side's best model) and not on a random 10% (overlapping windows); then a refit
  on all windows for the epochs found (third review); batch 200 for both (third review).
- Refit (2026-11-19): validation windows first, then training windows, so kernel models capped at
  2,000 windows always include the validation windows.
- Best model per side (A1, metric decided 2026-11-19): validation MASE of the selected setting fitted on
  the tuning windows only, computed before the refit; statistical members of C_cap run by us on the
  selected series (validation + test windows).
- **Multi-step strategy** (DECIDED 2026-11-18: direct only for every model; text below kept as the rationale):
  the paper made direct vs recursive a hyperparameter of every model. Recursive forecasting needs re-normalised rolling inputs and H sequential model calls per
  forecast (H up to 60), which multiplies simulation cost by up to 60 for quantum models.
  **Recommendation: direct only in Step 3** (multi-output readout; also what the hardware uses), and
  change the paper accordingly. Recursive remains available for the statistical models, which do it
  natively.

## 4b. Qubit count and scaling (decided 2026-11-12)

n = 6 for M1–M3 (one lag per qubit, d_in = 6 for every configuration: a budget-driven constant that
fits the main seasonal lags plus recent lags and avoids confounding indicators with circuit size), 10
for M4. **No scaling experiment**: underpowered with ~10 configurations, no space under the 12-page
limit, and ~2 days on the critical path. The paper's Discussion explains what would change with n
(spectrum, concentration/trainability, cost) and how a scaling study should be designed; a small M2/M3
check may follow after the submission (extended version / follow-up).

## 5. Classical references (C_cap) — same windows, same 24-trial budget; input z or X tuned (§1b)

> Outdated table (2026-11-21): the final C_cap and grids are in the paper (Section "Classical
> References" and Table tab:grids) and in `src/qaio/classical_refs.py`.

| Model | Function class covered | Tuned |
|---|---|---|
| linear on lags | linear | ridge λ |
| GAM, trained frequencies | additive Fourier (per-input sin/cos up to degree 2, trainable per-input frequency scale) | c, λ |
| GA2M, trained frequencies | additive + pairwise Fourier products | c, λ |
| integer-grid tensor Fourier surrogate | all products of per-input frequencies −L..L (L = 2): exactly M1's per-qubit spectrum, as kernel ridge regression with a product Dirichlet kernel | c, λ |
| random Fourier features | Gaussian-kernel approximation, D = 200 features | γ, λ, seed |
| LightGBM | trees (interactions, thresholds) | leaves, learning rate, rounds (early stopping) |
| twin M1: MLP 21 hidden | smooth nonlinear, same readout width | learning rate, weight decay |
| twin M2: RBF kernel ridge | Gaussian kernel on X | γ, λ |
| twin M3: 21 random features | random projection + tanh, ridge readout | scale, λ, seed |
| twin M4: echo state network, 10 units | classical reservoir with sequential injection | spectral radius, input scale, λ, seed |
| Seasonal Naive, AutoETS, AutoARIMA | statistical (already computed in Step 1) | — |
| matched twins (secondary) | the four twins on exactly the quantum inputs X | as the twins, without the input choice |

"Tuned" columns above are in addition to the input representation (z or X), except for LightGBM and
the tensor Fourier surrogate.
