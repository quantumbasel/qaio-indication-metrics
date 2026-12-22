"""Frozen study design for Steps 2-3: quantum model families, encodings, classical references,
and candidate indicators. Single source of truth for the paper sections "Quantum Models and
Classical Twins" and "Quantum-Amenability Indicators". Implementation lives elsewhere; this
module only records the decisions so that code and paper cannot drift apart.

Status (2026-11-19): everything decided, nothing open before the freeze: models, grids, indicators P1-P4,
Step-3 sample (all eligible, dysts signal filter), analysis plan (qaio.analysis), hardware design (D1 list in
data/manifest/hardware_configs.csv, D2 shots/debiasing). Multi-step: direct only for every model (2026-11-18).
Grids: classical_refs / quantum_models MODELS (paper Table tab:grids).
"""
from __future__ import annotations

D_IN = 6  # lag inputs per forecast (qaio.pipeline.D_IN)

ENCODING = {
    "phase": "phi_j = c * 2*arctan(z_j), z_j window-normalised lag input",
    "bandwidth_c": "tuned in {0.125, 0.25, 0.5, 1} (classical_refs.C_GRID; decided 2026-11-03/12)",
    "base": "R_Y(phi_j) on qubit j (one lag per qubit)",
    "readout": "<Z_j> (6) and <Z_j Z_k> (15) from one computational-basis setting -> linear map to H steps",
    "two_qubit_gate": "ZZ rotation (native via Molmer-Sorensen on trapped ions; all-to-all connectivity)",
}

QUANTUM_MODELS = {
    "M1_reupload": {
        "family": "variational (data re-uploading)",
        "layers": "tuned L in {1, 2, 3} (decided 2026-11-12); share selecting L=3 reported",
        "coupling_graph": "tuned in {all-to-all, ring} for the trainable ZZ couplings (decided 2026-11-12); "
                          "the entangling variant's data ZZ uses all pairs",
        "data_zz_angle": "phi_j * phi_k (plain product; decided 2026-11-12)",
        "trainable_frequencies": True,
        "encoding_variants": ["per_qubit", "entangling (data-dependent ZZ: exp(-i/2 phi_j phi_k ZjZk), phi_j = c f_j x_j already scaled by the trainable frequency, so the pair frequency is f_j f_k; no separate parameter)"],
        "trained": "circuit parameters + linear readout",
        "circuits_per_forecast": 1,
        "qubits": D_IN,
    },
    "M2_projected_kernel": {
        "family": "quantum kernel (projected, Huang et al. 2021)",
        "feature_map": "base encoding + 2 layers of data-dependent ZZ",
        "features": "<X_j>, <Y_j>, <Z_j> (3 measurement settings)",
        "trained": "multi-output kernel ridge regression (closed form)",
        "circuits_per_forecast": 3,
        "qubits": D_IN,
    },
    "M3_qelm": {
        "family": "quantum extreme learning machine (memoryless reservoir)",
        "circuit": "base encoding + D fixed random layers (random SU(2) per qubit + all-to-all ZZ), "
                   "D in {1, 2, 3}, coupling graph {all-to-all, ring} and seed in {0, 1, 2} tuned (decided 2026-11-12)",
        "trained": "ridge readout",
        "circuits_per_forecast": 1,
        "qubits": D_IN,
    },
    "M4_recurrent_qrc": {
        "family": "recurrent quantum reservoir",
        "injection": "lags injected sequentially, oldest first, each on a fresh input qubit",
        "memory_qubits": 4,
        "coupling": "fixed random SU(2) + ZZ evolution on memory + input qubit after each injection, depth 1",
        "readout": "Z / ZZ on memory register only (10 features; decided 2026-11-12: input qubits would bypass the "
                   "memory, more bases would need 3 circuits per forecast)",
        "seed": "tuned in {0, 1, 2}",
        "trained": "ridge readout",
        "circuits_per_forecast": 1,
        "qubits": 4 + D_IN,
    },
}

CLASSICAL_REFERENCE_CAP = [  # C_cap: best of these, same inputs/splits/tuning budget
    "Seasonal_Naive", "Auto_ETS", "Auto_ARIMA",
    "linear_on_lags",
    "GAM_trained_freq", "GA2M_trained_freq",
    "integer_grid_tensor_fourier_surrogate", "random_fourier_features",
    "LightGBM",
    "twin_M1_MLP21", "twin_M2_rbf_krr", "twin_M3_random_features21", "twin_M4_echo_state_network",
]

INPUT_REPRESENTATION = {  # decided 2026-11-12
    "quantum": "phi = c * 2 arctan z (angle range needed by the encoding)",
    "C_cap": "trainable models tune input in {z, 2 arctan z}; LightGBM (invariant) and the tensor Fourier "
             "surrogate (M1's class in angle space) excepted",
    "matched_twins": "the four twins on exactly the quantum inputs (secondary, controlled comparison)",
    "kernel_indicators": "classical side of P1/P2 = best over kernels on both representations; candidates "
                         "36 quantum (4 c x 9 gamma) vs 20 classical (linear + 9 gamma, x2 inputs): asymmetry "
                         "accepted and reported (decided 2026-11-18, B2)",
}

INDICATORS = {
    # Pre-registered confirmatory hypotheses (Holm-Bonferroni across these four only); expected sign of rho with Delta: negative for all
    "primary": {
        # P1 redefined 2026-11-02 (before freeze, no quantum model run): label-aware instead of g_CQ.
        # g_CQ bounds s_C/s_Q over ALL labellings; we always have training labels, so use s directly.
        "P1": "label_aware_kernel_bound_ratio (Huang 2021 SI Thm 1, Eq. S133): "
              "B_K,l = sqrt(l^2 tr[Y'(K+lI)^-2 Y]/(NH)) + sqrt(tr[Y'(K+lI)^-1 K (K+lI)^-1 Y]/(NH)); "
              "tr K = N; l minimises B over {1e-5,...,0.1} (Huang's grid, SI Sec. 6A; training only) extended to 100 "
              "(decided 2026-11-19, third review: the bound was still falling at 0.1 in 91-98% of configurations; "
              "best lambda and edge flag recorded, edge share 6.5%); "
              "K_Q = projected kernel of M2 (min over M2 bandwidth grid); K_C = min over linear + Gaussian "
              "gamma in {.25,...,64}/(n Var[x]) (SI Eq. S115); P1 = log(min B_C / min B_Q); <= 2000 train windows (same subsample as P2)",
        "P2": "spectral_bias_predicted_error_ratio (quantum vs classical kernel; Canatar 2023, Kubler 2021, Sakhnenko 2025); "
              "decided 2026-11-18 (B1, option c): spectrum from the same M = min(N, 2000) windows as P1; "
              "P2 = mean over p in {M/32, M/16, M/8} of log(min E_C(p) / min E_Q(p)); validated by qaio.p2_check; "
              "lambda grid 1e-5..10 (qaio.indicators.P2_LAMBDAS), no noise term (caveat in the paper) (decided 2026-11-18)",
        # Indicator set decided 2026-11-18: only indicators their authors proposed for data amenability to a
        # (potential) quantum advantage, and label-aware. Dropped: kernel concentration (old P3), input
        # dependence (old P5), high-frequency share (old P6); see "not_tested". Old P4 renumbered P3.
        "P3": "interaction gain beyond pairs (decided 2026-11-18; trees removed same day): log(MSE_GA2M / MSE_tensor_fourier), "
              "blocked 5-fold CV within training windows (Mancilla & Tagliani 2026, order >= 3 condition). Fourier models "
              "only: trees could beat the smooth GA2M on sharp pairwise thresholds (miscounted as beyond pairs)",
        "P4": "Fourier-over-trees gain (decided 2026-11-18; operationalises Mancilla & Tagliani 2026 tree-breaking "
              "condition C4): log(MSE_LightGBM / min(MSE_GA2M, MSE_tensor_fourier)), same CV fits as P3 plus trees",
    },
    # Exploratory tier dropped (decided 2026-11-17): page limit, low added value, "half work". Not computed.
    # Reasons per indicator are given in the paper's Discussion ("Indicators not tested").
    "exploratory": [],
    "not_tested": {
        "kernel_target_alignment": "coarser summary of P1/P2 (power-weighted mean eigenvalue; ignores tail power, p, lambda)",
        "kernel_effective_rank": "eigenvalues only, label-free",
        "geometric_difference_g_CQ": "superseded given labels (P1)",
        "effective_dimension_M1, rff_gap_M1, classical_surrogate_fidelity": "need trained quantum models (diagnostics)",
        "reservoir_ipc, krylov_observability": "characterise reservoirs, not data",
        "quantum_memory_ratio_Cq_over_Cmu": "requires discretised series",
        "off_grid_ratio": "not meaningful with a tuned encoding bandwidth",
        "frequency_redundancy_match": "needs a new definition for regression",
        "kernel_concentration (Thanasilp 2024)": "finite-shot barrier driven by the encoding, label-free; under exact "
                                                 "simulation its effect appears in P1/P2",
        "input_dependence": "Mancilla & Tagliani's near-independence is a precondition of their test (whitening), not a "
                            "graded indicator; its effect is measured by P3/P4 on labels",
        "high_frequency_share": "Xu 2025 / Barthe 2024 / Duffy 2025 study training dynamics, not data indicators; the "
                                "published frequency condition is tested as P4",
    },
    "sensitivity_variants": {"P3": "any-interaction gain log(MSE_GAM / min(MSE_GA2M, MSE_tensor_fourier)) (superset of beyond-pairs)"},
    "reported_checks": ["rank correlation of P3 and P4 across selected configurations (training data only, before freeze)",
                        "which side drives Delta (Pere 2026): variance shares of Delta from log MASE_Q, log MASE_C and "
                        "their covariance; each indicator's Spearman rho with log MASE_Q and log MASE_C separately"],
    "post_hoc_step3": [],  # surrogate fidelity dropped with the exploratory tier (2026-11-17)
    "controls": [
        "trend", "seasonal_strength", "spectral_entropy", "hurst", "stability", "lumpiness",
        "catch22", "largest_lyapunov_exponent (dysts)", "oracle_gap (synthetic)",
    ],
    # Partial correlations control for the first 3 PCs of (GIFT-Eval features + catch22) AND, as a separate
    # covariate, log(number of training windows) (added 2026-11-18: P3/P4 and Delta both depend on sample size).
    "partial_covariates": {  # decided 2026-11-19: within family
        "all_families": "PC1-PC3 of the 28 standardised controls (GIFT-Eval 6 + catch22), PCA within the family; "
                        "undefined values (M4 yearly: seasonal strength; bizitobs_l2c/H: Hurst) set to the family median",
        "chaotic": "+ largest Lyapunov exponent (dysts maximum_lyapunov_estimated)",
        "real_world": "+ log(number of training windows) (constant in the other families)",
        "not_used": "synthetic oracle gap (built from classical test errors; reported descriptively)",
    },
}
ANALYSIS = {
    "primary_outcome": "Delta_c = log(MASE_Q / MASE_C); Q = best of M1-M4, C = best of C_cap, each selected by "
                       "validation MASE (GIFT-Eval call) of the selected setting fitted on the tuning windows only, "
                       "before the refit; same rule for every model (A1, decided 2026-11-18; metric MASE decided "
                       "2026-11-19); statistical members of C_cap run by us on the selected series (validation and "
                       "test windows; history filled as in the pipeline, last 1000 points, AutoARIMA seasonal only "
                       "for m <= 15); per-quantum-model Delta and correlations are secondary; implementation "
                       "qaio.step3 + qaio.analysis",
    "families": "decided 2026-11-19: three parallel sub-studies (synthetic, chaotic = dysts, real-world = GIFT-Eval); "
                "H_{f,k} per family and indicator (12); Holm within each family; cluster bootstrap within family; "
                "replication count per indicator; combined within-family-rank test and Holm over all 12 as secondary; "
                "bootstrap clusters: GIFT source dataset (28), dysts system (59), synthetic setting (20, independent seeds)",
    "null_results": "smallest correlation of interest |rho| = 0.3 (decided 2026-11-19): CI excluding |rho| >= 0.3 -> "
                    "'does not usefully predict Delta in this family'; justified by convention (Cohen 1988; Gignac & "
                    "Szodorai 2016), screening hit rate (33% vs 20% chance for top fifth), resources (+-0.25 CI, chaotic)",
    "which_side_rule": "classical-only correlation -> 'predicts where classical models are relatively weak'; confirmatory "
                       "result stands; Delta<0 vs both-near-floor reported separately (decided 2026-11-19). Criterion "
                       "(fourth review): classical only if the 95% CI of rho(P, log MASE_C) excludes 0 and that of "
                       "rho(P, log MASE_Q) does not; near floor = test MASE within 5% of the window-mean reference "
                       "(Window_Mean, not in C_cap); qaio.analysis.which_side_verdicts / floor_check",
    "c_best": "real-world: best of 17 leaderboard classical models (full set) and rescaled by Seasonal Naive subset/full; "
              "chaotic: best of 16 published dysts models (clean rescored, noisy re-run); synthetic: best of the five "
              "Step-1 statistical baselines; subset-vs-full gap of SN/ETS/ARIMA; qaio.analysis.reference_tables",
    "hardware_vs_simulation": "Delta on the hardware windows vs the selected classical model's saved forecasts on the same "
                              "windows; Spearman of Delta_hardware vs Delta_simulation; qaio.analysis.hardware_agreement",
    "secondary_added": "Delta vs matched twin per quantum model, descriptive (2026-11-19)",
    "expected_signs": "negative for P1-P4 (decided 2026-11-19, option a): direction of each indicator's rationale; "
                      "for P3/P4 a weaker expectation (necessary conditions; C_cap captures part of the structure), "
                      "stated in the paper; tests two-sided; opposite sign = contradiction, not support",
    "step3_sample": "all eligible: 50 GIFT-Eval (>= 20 test windows), 20 synthetic, dysts systems whose best indicator "
                    "model beats the window-mean forecast by > 10% in blocked CV in both clean and noisy (59 systems, "
                    "118 configurations); no selection on indicator VALUES, but the dysts filter uses the same CV fits "
                    "as P3/P4 and the selected chaotic configurations have higher P4 (median 0.48 vs 0.06) and lower "
                    "P1/P2 than the excluded ones (disclosed in the paper); cost check 2026-11-19: ~5-14 h on 10 cores",
    "aggregation": "no fev-bench clipped skill scores (A2, decided 2026-11-18): Spearman uses ranks, cluster bootstrap "
                   "handles dependence; secondary summaries of Delta are medians",
    "robustness_cv_only": "added 2026-11-19 (second review): Delta with each side selected only among models NOT tuned "
                          "on the validation windows (M1, LightGBM, MLP twins excluded: their validation error is "
                          "optimistic); qaio.analysis.VALIDATION_TUNED",
    "registration": "git tag prereg-frozen + embargoed OSF registration (plan PDF + tag hash) on the same day, before "
                    "Step 3; deviations reported (A4, decided 2026-11-18)",
}
TUNING = {  # decided 2026-11-12
    "trials_per_model": 24,
    "criterion_closed_form": "blocked 5-fold CV within tuning windows (contiguous blocks per series, gap H)",
    "criterion_gradient_trained": "validation MSE (M1, MLP twins, LightGBM)",
    "refit": "validation + training windows (validation first, so kernel models capped at 2000 see them; 2026-11-19)",
    "early_stopping": "M1 and MLP twins: most recent 10% of each series' tuning windows, gap H; at most 300 epochs, "
                      "patience 30 (decided 2026-11-19; replaces a random 10%)",
    "depth_grid": "M1 L, M3 D, tensor-surrogate L, GAM/GA2M harmonics in {1, 2, 3}; MLP twin width {21, 42}; "
                  "diagnostic: share selecting the cap, limitation if > 1/2",
}
SERIES_SELECTION = "see qaio.selection (global model per configuration; S_c=min(N,max(50,ceil(300/W))); "\
                   "train-window cap 5000 / 2000 kernels; configs with <20 test windows not eligible for Step 3)"
# Kernel indicators P1/P2 (decided 2026-11-18): one seeded subsample of min(N_train, 2000) windows, the same
# cap as the kernel models (selection.KERNEL_TRAIN_WINDOW_CAP), so the spectrum describes the data they see;
# cost-driven (eigendecomposition ~N^3: ~3 s per kernel at 2000 vs ~40 s at 5000, one core; 56 kernels x 337
# configurations). Previously 500. P3/P4 use the same M windows (decided 2026-11-18, B3).
KERNEL_INDICATOR_WINDOWS = 2000
MAX_TRAIN_WINDOWS_FOR_INDICATORS = KERNEL_INDICATOR_WINDOWS
# Step-3 selection, dysts (2026-11-18): share decided after the indicator run, from training data only
# (indicator models' blocked-CV errors vs the window-mean forecast); see paper "Selecting configurations".
DYSTS_STEP3_RULE = "best indicator-model CV MSE < 0.9 x window-mean-forecast CV MSE in both clean and noisy (59 systems)"
DYSTS_SIGNAL_MARGIN = 0.10

# Freeze guard scope (decided 2026-11-19, third review): only these paths define the frozen study (code,
# run files, manifests, Step-2 indicators, environment pins). Changes elsewhere (paper, docs, results, runs/)
# never block Step 3 or the hardware runs; changes here after the tag need a declared deviation.
FROZEN_PATHS = ("src/", "configs/", "data/manifest/", "data/indicators/", "env/",
                "data/processed/synthetic/", "data/processed/dysts_noisy/")   # + checksums: qaio.integrity

QUBITS = {
    "regime": "6 qubits (10 for M4), exactly simulable: differences reflect inductive bias, not computational complexity",
    "why_6": "d_in = 6 lags for every configuration: budget-driven constant (main seasonal lags + recent lags; cheap "
             "simulation/training/hardware; same width everywhere so indicators are not confounded with circuit size)",
    "primary": {"M1": 6, "M2": 6, "M3": 6, "M4": 4 + D_IN},  # one qubit per lag input
    "scaling": "not run (decided 2026-11-12): underpowered, no space, critical path; discussed in the paper "
               "(redundant encoding k, bandwidth ~1/sqrt(n), closed-form models first); possible post-submission",
    "hardware_selection": "D1, revised 2026-11-19: within families; real-world: 2 highest + 2 lowest by mean rank over "
                          "P1-P4, at most one per GIFT dataset; synthetic: highest + lowest; chaotic not on hardware "
                          "(one test window per config); list frozen in data/manifest/hardware_configs.csv "
                          "(qaio.hardware_selection; recomputed 2026-11-19 after the P1 grid extension): jena_weather/D, "
                          "temperature_rain/D (high), bizitobs_l2c/5T, m4_weekly/W (low); garch_b (high), ar1_phi0.99 "
                          "(low); same windows per configuration and model, seeded order",
    "hardware_probe_outcome": "applied by choosing among pre-registered options on the command line (qaio.qpu: "
                              "--execution-config hardware_primary|hardware_nodebias, --shots 1000|500, "
                              "--max-estimated-minutes, --api-base; decisions computed by probe_report: debiasing if M3 "
                              "1000-shot probe with built-in debiasing <= 1.25x the plain one; 1000 shots unless 360 "
                              "circuits exceed 192 min (80% of 4 h) at 1000 but fit at 500), recorded in plan.json and the "
                              "audit log; configs/ is never edited after the freeze (fourth review, 2026-11-19)",
    "hardware_shots_debiasing": "D2, decided 2026-11-19: 1000 shots per circuit (500 only if 6 configs x 30 windows "
                                "would not fit); IonQ built-in debiasing if the probe shows <= 25% extra device time, "
                                "else none (limitation); manual 25-variant debiasing dropped; DNL dropped 2026-11-20; "
                                "exact rules in hardware_probe_outcome / qaio.qpu.probe_decision",
    "hardware_staging": "fixed order: 4 real-world configs x ~10 windows x 2 models (first hour) -> 30 windows each -> "
                        "2 synthetic configs at 30 windows; ~20% device time reserved for failures, else next item",
    "noisy_simulation": "IonQ simulator, noise model forte-enterprise-1, fixed seed, same pipeline; no debiasing on the "
                        "simulator (limitation if hardware is debiased) (decided 2026-11-19)",
    "hardware": "n=6; per-qubit M1 and M3; best simulation setting with <= 30 two-qubit gates "
                "(quantum_models.hardware_setting; decided 2026-11-12)",
}

HARDWARE_MITIGATION = {
    "execution_layer": "qaio.execution + configs/*.yaml (backend, shots, mitigation plug-ins)",
    # revised 2026-11-19 (D2): manual 25-variant debiasing dropped (25x device time)
    "primary": "configs/hardware_primary.yaml: 1000 shots; IonQ built-in debiasing if the QPU probe shows <= 25% "
               "extra device time, else none; averaging",
    "secondary": "none: DNL and the validation-window bias correction dropped 2026-11-20 (fifth review): choosing (p, t) "
                 "without test information would need validation windows on the device (no device time); "
                 "configs/hardware_dnl.yaml kept for later work",
    "not_used": "sharpening (plurality vote): distorts broad distributions needed for <Z>, <ZZ> readouts",
    "noisy_sim": "configs/qpu/study{1,2,3}_sim_noisy.yaml (execution file hardware_primary; the simulator never gets the "
                 "debiasing request; configs/sim_noisy_debiased.yaml is superseded, used by no run): IonQ simulator, noise model "
                 "forte-enterprise-1, fixed seed, NO debiasing (not available on the simulator; limitation)",
    "mechanics_only": "configs/qpu_mechanics.yaml: 3 manual variants, used only by the smoke runs",
    "reserved_for_later": ["readout_correction", "zero_noise_extrapolation"],
}
