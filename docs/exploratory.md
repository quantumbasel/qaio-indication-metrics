# Exploratory analyses (not pre-registered)

Added after the confirmatory analysis of 2026-11-22. Each entry: date, question, why it was asked,
script and outputs, result. None of these changes a registered verdict; all are reported as exploratory.

## E1 (2026-11-22): does more circuit depth help? (`scripts/exploratory/depth_check.py`)
**Why:** to qualify the statement that larger versions of the same quantum models would not change
the comparison. **How:** per configuration and depth, the best tuning score among that depth's ~8
trials (validation MSE for M1, blocked-CV MSE otherwise); no test data; 186 configurations.
**Result:** M1: 1 -> 2 layers lowers the validation error (median -2.1% per-qubit, -1.5% entangling;
better on 61%; chaotic -5 to -7%), 2 -> 3 does not (median +0.2%, better on 48%; chaotic +1 to +3%).
M3 and the classical references (tensor surrogate, GAM) show no depth effect. Capacity helps at the
first step and saturates within the tested range. Caveat: each depth's best is over different random
draws of the other hyperparameters (search noise, the same for every depth).
Outputs: data/results/exploratory/depth_check_{per_config,summary}.csv.

## E2 (2026-11-22): P3 with the opposite sign in the real-world family (`scripts/exploratory/p3_realworld_checks.py`)
**Why:** confirmatory rho(P3, Delta) = +0.37 [0.05, 0.61], Holm p = 0.12 (inconclusive), opposite to
the expected sign and consistent across all five quantum models. **Result:** (1) leaving out one dataset
at a time, rho stays between +0.32 and +0.43 (median +0.38), so no single dataset carries it. (2) The
first proposed mechanism (the classical tensor surrogate capturing higher-order structure) is refuted:
it is never selected in the high-P3 half; the classical winners are mostly statistical models in both
halves. The difference is on the quantum side (high-P3 half: median Delta 0.13, 2/24 quantum wins; low:
0.02, 7/24). Alternative reading: real-world P3 values are tiny; low P3 marks noisier series, high P3 some learnable
structure that the classical (mostly seasonal statistical) models exploit better. E3: real-world P3 has a
split-half reliability of only 0.37 (0.54 corrected to full length), so its correlation with Delta (+0.37)
is large for so noisy an indicator (roughly +0.5 after correcting for attenuation; rough). The lead stands as
exploratory. Outputs: data/results/exploratory/p3_realworld_*.csv.

## E3 (2026-11-22): how reliably do the indicators rank configurations? (`scripts/exploratory/indicator_splithalf.py`)
**Why:** the planned statement was that on real-world and synthetic data the indicators, being close to
zero, cannot rank configurations. **How:** split-half reliability on the frozen indicator windows (c = 0.3):
~20 contiguous blocks per configuration, 5 seeded splits into halves, P1-P4 recomputed on each half with the
frozen code (P3/P4 with the frozen selected settings, so search noise is not included and their
reliability is, if anything, overestimated). **Result** (split-half Spearman across configurations;
Spearman-Brown corrected in brackets):

| | synthetic | chaotic | real-world |
|---|---|---|---|
| P1 | 0.97 (0.98) | 0.59 (0.74) | 0.86 (0.93) |
| P2 | 0.85 (0.92) | 0.80 (0.89) | 0.82 (0.90) |
| P3 | 0.78 (0.88) | 0.45 (0.62) | 0.37 (0.54) |
| P4 | 0.53 (0.69) | 0.76 (0.87) | 0.67 (0.80) |

**Consequence:** the planned statement is wrong for P1 and P2: despite their tiny values they rank
real-world and synthetic configurations reliably. Their failure to predict Delta is therefore not due to
measurement noise (reliable but not valid for this purpose). P3 is the noisiest indicator everywhere.
Outputs: data/results/exploratory/indicator_splithalf_{values,summary}.csv.

## E4 (2026-11-22): what do P1 and P2 track? (`scripts/exploratory/indicator_meaning.py`)
**Why:** E3 shows that P1 and P2 rank reliably, so what are they ranking by? **Result:** in every family
they correlate with the predictability of the series (top control features: entropy, local predictability,
spectral concentration, trend, lumpiness; |rho| up to 0.84, but these are the top 3 of 28, which inflates
them) and with how little the best classical model gains over the mean forecast (rho +0.20 to +0.60), and
they move the quantum and classical errors in the same direction (same signs), which cancels in Delta.
Reading: in this regime P1 and P2 are proxies for forecastability (how much easily learnable structure a
configuration has), not for relative quantum performance. Outputs: data/results/exploratory/indicator_meaning.csv.

## E5 (2026-11-22): do P1 and P2 predict the comparison they refer to? (`scripts/exploratory/kernel_comparison.py`)
**Why:** mathematically, P1 and P2 are narrow statements: P1 compares upper bounds (up to constants), P2
predicted typical errors (at p <= M/8, no noise term), of kernel ridge regression with M2's projected
quantum kernel against linear/Gaussian kernels on the training windows. Delta_c compares the best of five
quantum models with the broad classical set on test windows. E5 separates the theory from that leap.
**How:** rank correlation of P1/P2 with the closest measured counterpart, M2 against its matched twin (RBF
kernel ridge regression on exactly M2's inputs; log test-MASE ratio), cluster bootstrap. The twin has only
the Gaussian kernel on squashed inputs, the indicators' classical side also linear and unsquashed. **Result:**

| | synthetic | chaotic | real-world |
|---|---|---|---|
| P1 vs M2/twin | 0.01 [-0.48, 0.51] | 0.01 [-0.19, 0.22] | -0.28 [-0.55, 0.07] |
| P2 vs M2/twin | -0.21 [-0.65, 0.31] | 0.04 [-0.17, 0.25] | -0.25 [-0.51, 0.04] |
| median abs(M2/twin log ratio) | 0.001 | 0.040 | 0.003 |
| median abs(P2) | 0.003 | 0.053 | 0.009 |

**Consequence:** the magnitudes agree: where P1/P2 are near zero (real-world, synthetic), the quantum and
the Gaussian kernel indeed perform almost identically (median difference 0.1-0.3%), so "no meaningful
difference between the kernels" is a correct statement there. But the ranking fails: in the chaotic family,
where the kernels do differ (median 4%), neither indicator ranks the differences; in the real-world family
the sign is the expected one but the intervals include zero and there is almost nothing to rank. The step
from the kernel comparison to Delta_c (other quantum models, a broad classical set, test windows) is not
supported either (per-model rho of P1/P2 with Delta of M2: -0.06 to -0.15). Outputs:
data/results/exploratory/kernel_comparison.csv.
