# Indicators — long-form notes

Companion to the paper's Section "Quantum-Amenability Indicators". The paper keeps a compact
version (page limit: 12 pages incl. references); this file keeps the full derivations, caveats,
checks and the decisions taken, so nothing is lost when trimming. Candidate material for a supplement
or an extended arXiv version after review. Code: `src/qaio/kernels.py`, tests in
`tests/test_kernels.py`.

Notation: N training windows, targets Y (N × H), kernel matrix K trace-normalised (tr K = N),
eigenvalues μ_1 ≥ … ≥ μ_N ≥ 0 of K, orthonormal eigenvectors u_k (columns of U),
target coefficients c_k = Yᵀu_k (one H-vector per mode; scalar for one output).
Function scale: η_k = μ_k / N (Mercer eigenvalues, Σ η_k = 1), v_k² = ‖c_k‖² / (N H).

---

## 1. The spectral view (shared by P1 and P2)

**Eigenvectors and eigenfunctions.** The kernel defines an integral operator
(T f)(x) = ∫ k(x, x′) f(x′) p(x′) dx′ with eigenfunctions e_k, orthonormal under the data
distribution. Replacing the integral by the average over the N training windows turns
T e_k = η_k e_k into the matrix equation (K/N) e_k(x_·) = η_k e_k(x_·). Hence
u_k ≈ (e_k(x_1), …, e_k(x_N)) / √N and μ_k ≈ N η_k. The matrix decomposition is the
sampled version of the function decomposition (like the DFT versus the Fourier series), and
only N modes can be resolved; small eigenvalues are poorly estimated.

Matrix U: column k = pattern k over all windows (eigenvector); row i = window i in
eigen-coordinates.

**Power.** Y = Σ_k u_k c_kᵀ exactly (U is an orthonormal basis), and by Pythagoras/Parseval
Σ_k ‖c_k‖² = ‖Y‖²_F. ‖c_k‖² is the target's power on mode k; v_k² sums to the mean square of the
targets. Power is a property of the target *relative to a kernel*: another kernel has other
eigenvectors and hence another power distribution for the same target. c_k is one number per
mode (the same for all windows) but depends on the targets (dataset, forecast step) and on the
kernel.

**Two expansions of the same model.**
- Representer form (used to compute predictions): f̂(x) = Σ_i α_i k(x, x_i), α = (K + λI)⁻¹ y.
- Eigen form (used to understand what is learned): with b_k = u_kᵀα (the weights in
  eigen-coordinates), f̂ = Σ_k b_k g_k with g_k(x) = Σ_i u_k[i] k(x, x_i). At the training windows
  g_k = μ_k u_k, so the kernel acts as a filter that multiplies pattern k by μ_k.

**Weights and cost.** To output the target's amount c_k of pattern k the model needs
μ_k b_k = c_k (λ = 0), i.e. b_k = c_k / μ_k; with regularisation b_k = c_k / (μ_k + λ) and the
output coefficient is â_k = μ_k b_k = [μ_k / (μ_k + λ)] c_k. The weight norm the regulariser
charges is αᵀKα = Σ_k μ_k b_k² → Σ_k c_k² / μ_k (λ → 0) = Huang's model complexity s.
Per mode, kernel ridge regression solves min_a (c_k − a)² + λ a² / μ_k, whose solution is the
shrink factor above. Power on low-eigenvalue modes is expensive.

**Why large weights generalise badly (finite data).** At a new window the output of mode k is
b_k g_k(x). For a small-μ pattern the kernel bumps nearly cancel at the training windows, and at
new windows the cancellation is imperfect: g_k(x) deviates by an amount ε that does not shrink
with μ_k. The output ≈ c_k × (intended pattern value) + b_k ε, so the error scales like
c_k ε / μ_k. Two routes to test error:
- bias: with λ > 0 the mode is shrunk, the unlearned part (c_k − â_k) is error;
- variance: if the mode is fitted, noise in c_k and the uncertainty ε are amplified by b_k.
With infinite data the eigenfunctions are known everywhere and only the product b_k μ_k would
matter; the distinction exists because of finite data.

**Toy example** (two windows at x = 0 and 0.1, Gaussian kernel with k(0, 0.1) = 0.99, truth 1.1
everywhere, targets 1.0 and 1.2): u_big = (1,1)/√2 with μ = 1.99 carries the level (c = 1.56);
u_small = (−1,1)/√2 with μ = 0.01 carries only the noise (c = 0.14).

| λ | b_big | b_small | prediction at x = −0.3 / 0.2 / 0.5 (truth 1.1) |
|---|---|---|---|
| 0 | 0.78 | 14.1 | 0.36 / 1.37 / 1.64 |
| 0.05 | 0.76 | 2.4 | 0.85 / 1.10 / 1.00 |

Contributions at x = 0.5, λ = 0: big pattern 0.90 (g_big 1.41 → 1.15, ×0.8), small pattern
+0.74 (g_small ±0.007 → 0.052, ×7, multiplied by weight 14). Regularisation shrinks the noise
pattern sixfold and the signal pattern by 3% (shrink factors 0.98 vs 0.17).

---

## 2. P1 — label-aware kernel bound ratio (Huang et al. 2021)

**Bound.** Supplementary Theorem 1 of Huang et al. (2021), for tr K = N and labels in [−1, 1]:
E|h(x) − y(x)| ≤ O(√(λ² yᵀ(K+λI)⁻²y / N) + √(s/N) + √(log(1/δ)/N)),
s = yᵀ(K+λI)⁻¹K(K+λI)⁻¹y. Hidden constants: 1 on the training term (S21), up to 8⌈√s⌉/√N on the
generalisation term (S33), and a δ term identical for both kernels. We use the unit-weight form
they evaluate numerically (Eq. S133), extended to H outputs:

B_{K,λ} = √(r/(NH)) + √(s/(NH)), r = Σ_k λ² ‖c_k‖² / (μ_k+λ)², s = Σ_k μ_k ‖c_k‖² / (μ_k+λ)².

r/N is the mean squared training residual (residuals = λ(K+λI)⁻¹Y). Huang et al. show (SI Fig. 4)
that the bound, though loose, follows the trend of the best classical model's error.

**Choices.** λ minimises B (SI 6A: "choose λ such that training error plus generalisation error is
minimised") — training data only. Huang's grid {1e-5, …, 0.1} (S114) is extended to 100 (decided
2026-11-19, third review): at 0.1 the bound was still falling in 98.5% (classical) / 91% (quantum) of
configurations. With the extension the minimum is inside the grid in 93.5%; at the upper edge in 22 of
337 (|P1| < 0.02 there: no kernel beats the trivial forecast by much). Classical side: linear kernel and Gaussian kernels with γ ∈ {0.25, …, 64}/(n Var[x]) (S115),
best taken, each on the squashed inputs X and on the unsquashed z (the classical side is not bound
to the angle range; decided 2026-11-12). Quantum side: projected quantum kernel of M2, best over its
bandwidth grid.
P1 = log(min B_C / min B_Q); positive favours quantum. Same windows for both sides: one seeded
subsample of min(N_train, 2000) training windows, shared with P2 (decided 2026-11-18; was ≤ 500). 2000 =
the kernel models' training cap, so the spectrum describes what they see; cost ~N³ per eigendecomposition
(~3 s at 2000 vs ~40 s at 5000 per kernel, one core). All dysts (106) and 6/55 GIFT configurations use
every window; synthetic (4,445) and the other GIFT ones are subsampled.

**Properties.** Both terms are linear in |Y|, so the ratio is invariant to target scale (the
[−1, 1] assumption is irrelevant for a ratio; absolute B values are not interpretable). The
omitted constants are common to both kernels.

**Why not the geometric difference.** g_CQ = √‖√K_Q K_C⁻¹ √K_Q‖_∞ satisfies s_C ≤ g² s_Q for
*every* labelling: a label-free worst case. Small g rules out an advantage for any target; large g
shows only that some target could favour the quantum kernel. In Huang et al.'s procedure g is the
first screen when labels are not used, followed by comparing model complexities on the labels;
their SI defines and evaluates the label-aware bound. Our targets are known, so we compute what g
bounds. Shen (2026): g did not predict out-of-sample gains on stock returns (ρ = −0.20).
**Decision 2026-11-16: g is not computed at all**, not even as exploratory (Rajiv): for predicting
relative performance on a labelled task it carries no information beyond the label-aware ratio it
bounds (a small g implies a small label-aware ratio; a large g only says *some* target could favour
quantum). The paper states the argument (P1 paragraph + one Discussion sentence), crediting Huang et
al.'s own flowchart (g as label-free first screen, then complexities on the labels) and noting that
follow-up work uses g alone. Scope of the claim: g is redundant *for a labelled task*; it remains
meaningful without labels, or to construct tasks that maximise kernel separation (Huang's engineered
datasets). For reference, the regularised form used in Huang's experiments is
g_gen = √‖√K_Q √K_C (K_C+λI)⁻² √K_C √K_Q‖_∞ at the largest λ with g_tra < 0.045 (S112–S113);
`kernels.geometric_difference` implements and tests it but the study does not call it.

**Caveats.** For M2 itself P1 is close to a description of its own training fit (still
training-only); the informative test is whether it predicts M1, M3 and M4. P1 and P2 are expected
to be correlated; report the correlation.

**History.** g was first pre-selected as P1 because it is the most cited screen; redefined
2026-11-02 before the freeze and before any quantum model was run (see LEARNINGS §4).

---

## 3. P2 — spectral-bias predicted error ratio

**Theory** (Bordelon, Canatar & Pehlevan 2020; Canatar et al. 2021): for kernel ridge regression
with p samples and ridge λ, the typical generalisation error is

- κ = λ + κ Σ_k η_k / (p η_k + κ)  (solved self-consistently; κ ≥ λ)
- γ = Σ_k p η_k² / (p η_k + κ)²  (= (1/p) Σ_k f_k², f_k = p η_k / (p η_k + κ))
- E_g = [Σ_k v_k² (κ / (p η_k + κ))²] / (1 − γ) = [Σ_k v_k² (1 − f_k)²] / (1 − γ)

Readings:
- f_k: fraction of mode k learned. Out of sample the shrink factor μ/(μ+λ) becomes
  p η / (p η + κ): more samples make each mode p times cheaper; κ replaces λ.
- κ ≈ (λ + Σ_{unlearnable} η_k) / (1 − #learned / p): the tail the data cannot resolve acts as
  extra regularisation, amplified when the number of fitted modes approaches p.
- γ ≈ #learned modes / p: degrees of freedom used; 1/(1 − γ) is the variance amplification
  (γ → 1: double-descent peak).
- Numerator: unlearned power (bias). Noise in the targets appears as flat power over all modes and
  ends up mostly in the unlearned tail (no separate noise term in the current implementation).
- In theory the sum runs over all eigenfunctions (infinitely many for Gaussian and projected
  kernels, 6 for the linear kernel, ≤ 4⁶ for a 6-qubit fidelity kernel); we estimate N of them,
  so the spectrum sample must be ≫ p.

Quantum literature: Kübler et al. (2021) — fidelity kernels on many qubits have flat spectra, no
inductive bias; Canatar et al. (2023) — bandwidth restores spectral decay; Sakhnenko et al.
(2025) — the spectral-bias metric predicts measured errors of quantum kernels on classical data.

**Implementation** (`kernels.spectral_bias_error`, `min_spectral_bias_error`): η_k = μ_k/N,
v_k² = ‖c_k‖²/(NH), κ by root finding, λ minimising E_g; P2 = log(min E_C / min E_Q) over the same
kernels as P1.

**Infrastructure check (2026-11-02; classical kernels only, synthetic settings, spectrum from
2,000 windows).** Predicted vs measured KRR error (8 random splits):
- within ~0–20% at λ = 0.05–0.1 and p ≤ 250;
- optimistic for small λ (variance underestimated), for p approaching the spectrum size, for
  flexible narrow-bandwidth kernels, and for white noise (without a noise term the predicted error
  falls with p while the measured error rises);
- predicted log-ratios between two classical kernels had the right sign in 10/12 cases, with the
  error favouring the more flexible kernel (risk: biased towards a flexible quantum kernel);
- the λ minimising E_g often sits at Huang's grid maximum 0.1.
Overlapping windows from few series make even the measured errors optimistic.

**Decisions (all taken before the freeze, 2026-11-18).**
1. Spectrum sample M = min(N_train, 2,000) for P1 and P2 (and P3/P4); P2 averages over
   p in {M/32, M/16, M/8} (option c), validated by `qaio.p2_check`.
2. Noise term: none (caveat in the paper).
3. λ grids: P2 1e-5 … 10 (`P2_LAMBDAS`); P1 Huang's grid extended to 100 (`P1_LAMBDAS`, 2026-11-19).
4. Kernel choice: per-side minimum over the candidate kernels (36 quantum vs 20 classical,
   asymmetry accepted and reported).

---

## 4. Indicators not tested (decided 2026-11-17)

The exploratory tier was dropped (page limit; an exploratory correlation with no hypothesis or
follow-up mostly invites over-reading; ~48 configurations make chance associations likely).

**Kernel–target alignment and effective rank are covered by P1/P2.** For one output,
A = ⟨K, yyᵀ⟩/(‖K‖_F ‖yyᵀ‖_F) = Σ_k μ_k c_k² / (‖K‖_F Σ_k c_k²) — a power-weighted mean eigenvalue
(using yᵀKy = Σ μ_k c_k², ‖yyᵀ‖_F = ‖y‖² = Σ c_k²). It rewards power on top modes but gives almost
zero weight to power on low-eigenvalue modes, which is exactly what drives the error (P1's
s = Σ c_k²/μ_k, P2's unlearned power), and it involves neither p nor λ. Effective rank
exp(−Σ μ̄ log μ̄) depends on eigenvalues only (label-free, like g). Both are coarser summaries of
the same (μ_k, c_k²) that P1/P2 use in full.

**Other reasons** (Discussion, "Indicators not tested"): need trained models (surrogate fidelity,
effective dimension, RFF gap); reservoir properties, not data properties (IPC, Krylov
observability); need discretisation (C_q/C_μ); need new regression definitions (off-grid ratio,
tree-breaking frequency, Mhiri's redundancy match); superseded given labels (g).

**P4 decided (2026-11-18; renumbered P3 the same day): primary = gain beyond pairs**, log(MSE_GA2M / min(MSE_tensor, MSE_trees));
sensitivity = any-interaction gain, log(MSE_GAM / min(MSE_GA2M, MSE_trees)). Reasoning: any-interaction
≈ pairwise gain + beyond-pairs gain (log ratios add when the flexible model is the same), so it is a
superset; it can be large while beyond-pairs is zero when interactions are only pairwise — and pairwise
structure is classically easy (6 lags → 15 pairs, all fitted by GA2M; trees too; both in C_cap). So
beyond-pairs isolates what the pairwise classical model cannot capture, which is where Mancilla &
Tagliani's order-≥3 condition says a quantum edge must come from. Caveats: GA2M's frequency range
(trained frequencies, ≤ 3 harmonics) bounds "captured" — pairwise structure at higher frequencies
would escape it; pairwise models stay polynomial (d²) as inputs grow, dense high-order structure does not.

**Final indicator set (decided 2026-11-18): P1–P4.** Admission test for a primary: (i) its authors
proposed it as an indicator of whether *data* admit a (potential) quantum advantage, and (ii) it uses the
training labels (same reason g was dropped). Verdicts:

| former | indicator | (i) proposed as data indicator? | (ii) labels? | decision |
|---|---|---|---|---|
| P1 | Huang bound ratio | yes (Huang 2021 flowchart: compare complexities on the labels) | yes | keep (P1) |
| P2 | spectral-bias predicted error | yes (Sakhnenko 2025; Canatar 2023, Kübler 2021) | yes | keep (P2) |
| P3 | kernel concentration | no — Thanasilp 2024 frame it as a finite-shot *barrier* driven by the encoding | no | drop |
| P4 | interaction beyond pairs | yes (Mancilla & Tagliani C2, order ≥ 3) | yes | keep, renumbered **P3** |
| P5 | input dependence | no — near-independence is a precondition of their test (whitened), no graded metric | no | drop |
| P6 | high-frequency share | no — Xu 2025, Barthe 2024, Duffy 2025 study training dynamics | yes | replaced by **P4** |

Concentration under exact simulation: no shot noise, so the mechanism that makes it harmful is absent; what
a concentrated kernel still costs (a flat, uninformative spectrum) appears in P1/P2 on the labels.

**P3 revised (2026-11-18, after reading Mancilla & Tagliani in full): log(MSE_GA2M / MSE_tensor)** —
trees removed from the denominator. Reasons: (i) the smooth GA2M (≤ 3 harmonics) can lose to trees on
sharp *pairwise* thresholds, which the old definition counted as structure beyond pairs; (ii) in the
paper trees are in the bar because they capture slow structure of any order, a smoothness/frequency
matter that P4 handles. Their own "beyond pairs" gate is g4 = JOINT − GA2M (JOINT = GA2M plus a few
k-way terms found by a supervised periodogram scan); our tensor surrogate contains all joint terms on
its grid (also dense high-order structure). Their "any interaction" gate is g3 = trees − GAM; our
sensitivity variant is log(MSE_GAM / min(MSE_GA2M, MSE_tensor)) = pairwise gain + P3 when tensor wins.
Their gates are built to *refuse* datasets (tier 1 only outputs refuse/candidate); a graded use is ours.
Their C4 has no statistic in Algorithm 1 (checked 2026-11-18).

**P4 = Fourier-over-trees gain**, log(MSE_LightGBM / min(MSE_GA2M, MSE_tensor)), same blocked 5-fold CV fits
as P3 (no extra compute). Operationalises Mancilla & Tagliani's condition C4 (tree-breaking frequency):
trees approximate with axis-aligned steps, so oscillating (especially joint) structure needs leaves growing
with frequency (~ frequency^d jointly) and finite data run out; Fourier models (the function class of
angle-encoded circuits) are compact there. Status: **our** regression operationalisation, like P3 (they
state a condition for their screening test, not a statistic for real regression data — check the exact C4
wording before submission). Caveats: (1) smoothness in general, not only high frequency, favours Fourier
models over steps when data are scarce → P4 = "gain of a Fourier inductive bias over trees"; (2) trees need
more data → P4 larger for small configurations (dysts ~100 windows vs 5,000) → log(#training windows) added
as a separate covariate in every partial correlation; (3) P3 and P4 share the Fourier fits; when trees are best,
P4 is negative whatever P3 → report their rank correlation (training data only, before freeze);
if |ρ| > 0.8 the pair is near-redundant (say so).

Expected signs: negative for all four. Holm over four: strictest level 0.0125; 80% power for |ρ| ≈ 0.50 at
40 configurations (0.45 at 50, 0.57 at 30), before clustering. Sensitivity variant: P3 any-interaction only.



**P2 training size p (decided 2026-11-18, B1 option c):** P2 = mean over p ∈ {M/32, M/16, M/8} of
log(min E_C(p)/min E_Q(p)), spectrum from M = min(N, 2000). Validation (`python -m qaio.p2_check`, classical
kernels, training data only; data/indicators/p2_check*.csv), 9 configurations × 12 kernels:
- predicted error is optimistic by 1–8% (median) at p ≤ M/8, growing with p; 5–18% at M/4; saugeen/D
  26–37% at all p (noise-dominated: best kernel ≈ target mean square; theory without noise term);
- where kernels differ (measured spread > 40%: m4_hourly, solar, electricity, sines) the predicted
  kernel ranking matches (Spearman 0.83–1.0 for p ≤ M/8); at M/4 it collapses in 3/9 (kdd −0.78,
  saugeen −0.81, electricity 0.15) → M/4 excluded;
- where kernels barely differ (spread ≲ 15%: dysts at p = 3–13, white noise, kdd) neither theory nor
  measurement separates them → P2 ≈ 0, little information (stated in the paper);
- the X-vs-z "two sides" log ratios were all tiny (|·| < 0.06), so their sign agreement is not informative;
  the kernel rank correlation is the useful summary.
