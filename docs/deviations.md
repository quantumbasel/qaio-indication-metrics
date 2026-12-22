# Deviations from the registered plan (OSF osf.io/3xnpf, frozen commit 2ae770c)

Each entry: date, what, why, how it was decided, and where the original version is reported.

## D1 (2026-11-21, during Step 3, before any analysis): exclude two configurations with undefined scale

**Flaw.** In some series the training part is constant (zero demand, zero cumulative deaths). For their
windows the window and series standard deviations are both zero, so the normalisation uses the absolute
floor 1e-6 (`pipeline.SIGMA_FLOOR`). When such a window's target is not constant, its standardised targets
reach ~2e6. Every window-based model, quantum and classical alike, refitted on these windows produces
meaningless test forecasts (test MASE 1e17 to 1e304; validation MASE and model selection unaffected, as
the tuning windows contain no such target). The statistical models (raw series) are unaffected.

**How it was found (in this order).** (1) While monitoring the Step-3 run we saw that on
covid_deaths/D/short every window-based model, quantum and classical, had an exploding test MASE, while
the statistical models scored normally. (2) Investigating this on the frozen data, we found final-fit
targets up to 2.1e6 versus at most 41 in the tuning windows, and traced them to the undefined scale.
(3) We then wrote the rule below by this cause, not by the errors, and (4) applied it to all 188
configurations, which identified car_parts/M/short as well (it shows the same exploding errors). So the
exclusion was prompted by seeing results, but by results that fail for every model alike and carry no
information on the hypotheses; no indicator had been correlated with any outcome.

**Rule (stated by the cause, applied to training data only).** A configuration is excluded if any of its fitting windows
(tuning or final-fit) has an undefined scale (sigma at the absolute floor) and a non-constant target.
A scan of the frozen training and validation windows of all 188 configurations finds exactly two:
covid_deaths/D/short (39 such validation windows, |z| up to 2.1e6) and car_parts/M/short (23, up to
2.2e6), both real-world. Three BitBrains configurations also have windows at the floor, but all with
constant targets (standardised target 0), which are harmless; they stay in.

**Decision.** The confirmatory and secondary analyses use 186 configurations (real-world: 48
configurations in 26 clusters). The analysis exactly as registered (all 188) is reported as a sensitivity
analysis. Alternative considered: repairing the two configurations (excluding the undefined-scale windows
from fitting and retraining); not chosen, to avoid new code after the freeze shortly before the QPU runs.
No indicator had been correlated with any outcome when this was decided; the decision is filed as an
update of the OSF registration.

**Why the pre-freeze checks missed it.** The pipeline check fed the naive forecast through the chain; a
naive forecast reproduces itself whatever the scale, so a degenerate scale cannot show up there.

### D1, revised rule (2026-11-21, ~19:45 UTC, while Step 3 is still running; replaces the rule above)

At the time of writing, 9 of 23 models had finished on covid_deaths/D/short (all 9 with exploding test
errors) and 2 of 23 on car_parts/M/short (both exploding); the other models' results did not exist yet.
Decided now, before those results and before any analysis:

**Exclusion rule.** A configuration is excluded from the confirmatory and secondary analyses if
(1) every trained model failed on it, i.e. all quantum models (M1 per-qubit, M1 entangling, M2, M3, M4)
and all trained classical models (linear, GAM, GA2M, tensor surrogate, random Fourier features,
LightGBM, the twins and the matched twins); the statistical models and the window-mean reference are
not part of this check, since they do not use the windows. A model counts as failed if its test MASE
exceeds 100 times the test MASE of the window-mean forecast on the same configuration (or is not
finite). And (2) a shared cause in the pipeline has been identified and is reported.

**Rationale.** A configuration on which every trained model fails, quantum and classical alike, is in a
different regime (comparable to a lost sample): no quantum-classical comparison is possible there, and
the failure carries no information on the hypotheses. Requiring all models on both sides to fail makes
the rule symmetric. The factor 100 separates genuinely poor models (typically a few times the window
mean) from numerical failure (here 1e10 to 1e304 times). If any trained model forecasts sensibly, the
configuration stays in. Failures of individual models are results and stay in the analysis.

**Reporting.** The rule is applied once after the run; the configurations it excludes, the counts per
model and the identified cause are reported; the analysis with all 188 configurations is reported as a
sensitivity analysis. The OSF registration is updated with this rule and the final counts after the run
and before any analysis.

### D1, application of the rule (2026-11-22, after Step 3, before any analysis)

Step 3 finished at 00:20 UTC on 2026-11-22: 4,324 of 4,324 jobs `ok`, all with the freeze tag, no
deviation, no uncommitted changes. The rule was applied to all 188 configurations:
- Every trained model (all 19) failed on exactly two configurations: car_parts/M/short (test MASE
  7.5e10 to 1.2e305; window mean 1.03) and covid_deaths/D/short (4.7e38 to 1.1e304; window mean 93).
  Their validation errors were ordinary (car parts 1.1-1.3; covid deaths 61-94), as the tuning windows
  contain no undefined-scale targets.
- The statistical models and the window-mean reference were unaffected (car parts 1.03-1.22; covid
  deaths 28-93).
- On the other 186 configurations no trained model exceeded 100 times the window-mean error, so no
  other configuration and no single model is affected.
- Cause, as identified: undefined normalisation scale (series constant over its training part, sigma at
  the absolute floor 1e-6) with non-constant targets in the final-fit windows (|z| up to 2.2e6); the
  cause-based scan of the frozen data identifies the same two configurations.
Consequence: the confirmatory and secondary analyses use 186 configurations (real-world: 48 in 26
clusters); the analysis with all 188 is reported as a sensitivity analysis.

## D3 (2026-11-27, during the hardware runs): hardware arm stopped after stage 2 of 3

**Registered.** The hardware arm runs the per-qubit M1 and M3 on six configurations (four real-world,
two synthetic) with 30 test windows each (360 circuits), using one device hour, extendable to four, in a
fixed order so that stopping early still yields a planned subset: stage 1, the four real-world
configurations with 10 windows; stage 2, 20 further windows each; stage 3, the two synthetic
configurations with 30 windows.

**What happened.** Stages 1 and 2 were run in full (240 circuits, 25-28 Nov 2026); stage 3 was not run.

**Why.** Device time. The device was unavailable from 1 to 20 November; the first QPU jobs (24 Nov) were
rejected because no budget had yet been assigned to the project; on 26 Nov the organisation's IT indicated
that the full extension to four hours was not available, and on 27 Nov one additional hour was approved
(two hours in total). Probe and stages 1-2 used 127.4 min of device time (the last 15 circuits of stage 2
ran on credits from another project of the same organisation). Stage 3 would have needed ~71 min more.

**How it was decided.** By the available device time and the registered order; nothing else was chosen.
Running stage 3 instead of stage 2 (it would have fitted in the extra hour) was considered and rejected,
because choosing stages after seeing stage-1 results would depart from the registered order. Stage-1
hardware results had been inspected descriptively at that point; they did not enter the decision.
No confirmatory result depends on the hardware arm.

**Not deviations (applied as registered).** The probe-based rules: built-in debiasing took +552% device
time (rule: at most +25%), so all circuits ran without debiasing (hardware_nodebias.yaml); 1,000 shots.

**Reported.** Main text 8.3 (hardware results on the four real-world configurations), supplement S6
(execution record), S8 (table, registered per-run statistics, this deviation) and the noisy simulation
of stage 3, labelled as simulation only.

**Filed** as an update of the OSF registration on 28 Nov 2026 (text in the update's justification).
