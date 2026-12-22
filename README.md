# Do Quantum-Amenability Indicators Predict Quantum Forecasting Performance?

*A Pre-Registered Study on Time-Series Benchmarks*: code, data products, results and run records.

Rajiv Krishnakumar (QuantumBasel; Center for Quantum Computing and Quantum Coherence (QC2), University of Basel).
Regular paper, QAIO workshop at ICAART 2027 (Valletta, Malta, 26 February 2027); proceedings by SCITEPRESS.

- **Pre-registration:** OSF, [osf.io/3xnpf](https://osf.io/3xnpf), registered 21 Nov 2026 (before any quantum model was run on real data), with its updates (deviations).
- **Paper and supplement:** proceedings and arXiv links to follow.

## Abstract
Quantum-amenability indicators are proposed to judge, before training, whether a dataset suits quantum machine learning, but they are rarely tested as predictors. In a pre-registered study, we test whether four such indicators, each using the training labels, predict how well quantum models forecast time series relative to classical ones. The indicators are computed on 337 configurations from three families: real-world series (GIFT-Eval), chaotic systems (dysts) and synthetic processes. Five quantum models (circuit, kernel and reservoir models, six to ten qubits, simulated exactly) are compared on 186 of them, selected by pre-registered rules, with an equally tuned, broad set of classical models. No indicator predicts the quantum-to-classical error ratio within any family: two are ruled out as useful predictors for chaotic systems, and the largest rank correlation, in real-world data, has the opposite of the expected sign and depends on preprocessing. The kernel indicators rank configurations reliably, but by forecastability, which affects both sides alike and cancels in their ratio. Without error mitigation, on an IonQ Forte Enterprise, device noise rather than inductive bias determined how the quantum models compared with classical ones, largely as a noisy simulation predicted. These results call for validating indicators against measured relative performance before use.

## About this repository
This is a cleaned snapshot of the private repository in which the study was carried out. Compared with it:

- the IonQ Cloud project ID is replaced by `REDACTED-IONQ-PROJECT-ID` (in two configs and the job logs of the hardware runs);
- internal working notes are not included (a lab notebook of practical lessons, the draft text of the OSF form, editing checklists, old drafts of the paper); a few code comments still refer to the lab notebook (`docs/LEARNINGS.md`), and are left as frozen;
- one line of the hardware run log is reworded to leave out internal correspondence.

Apart from this README and two build conveniences (`.gitignore`, a pre-converted ORCID icon for the paper), nothing else is changed. The full history of the private repository is available from the author on request.

## Pre-registration freeze: how to check it
The OSF registration states that code and data were frozen at commit `2ae770c` (tag `prereg-frozen`, 21 Nov 2026) of the private repository.
[`PREREG_FREEZE.sha256`](PREREG_FREEZE.sha256) lists the SHA-256 checksum of every file at that commit that is published here (1,961 of 1,964; the three not
published are the lab notebook, the OSF draft text and the plan PDF, which is attached to the OSF registration itself). From the repository root:
```
shasum -a 256 -c PREREG_FREEZE.sha256 | grep -v ': OK$'      # Linux: sha256sum -c
```
lists the 9 files that differ from the frozen commit:

| Files | Why they differ |
|---|---|
| `configs/hardware_primary.yaml`, `configs/hardware_dnl.yaml` | project ID redacted (the only change) |
| `README.md`, `.gitignore`, `paper/main.tex`, `paper/references.bib` | documentation and the paper, written after the freeze |
| `runs/probe_sim_ideal/` (3 files) | run records: the simulator probe was rerun with the first hardware probe (24 Nov) |

All code in `src/` and all configs are otherwise unchanged since the freeze. Code added afterwards is in `scripts/` only
(exploratory analyses, figures, hardware tables). Deviations from the registered plan are listed in
[`docs/deviations.md`](docs/deviations.md) and were filed as OSF updates; analyses that were not pre-registered are in
[`docs/exploratory.md`](docs/exploratory.md).

Other milestones of the private repository: `step1-data-v1` (`a05fa9a`) and `step1-data-v2` (`93a5b48`), end of Step 1 data
assembly, 28 Oct 2026; `qaio-submitted` (`4a93467`), the submitted paper, 1 Dec 2026.

## Study order (bias control)
1. **Benchmarks:** assemble datasets and published classical baselines.
2. **Indication metrics:** compute indicators on training data only; choose configurations for Step 3; freeze the plan.
3. **Quantum evaluation:** only after 1–2 and the analysis plan were frozen in a tagged commit (the Step-3 runner refuses real-data runs before the `prereg-frozen` tag exists).

The freeze tag lives in the private repository and is not part of this snapshot. To rerun Step 3 from a clone of this
repository, first check the freeze (`shasum -a 256 -c PREREG_FREEZE.sha256`, see above), then create the tag locally
with `git tag prereg-frozen`; the runner then also refuses any later change to the frozen paths unless it is recorded
as a deviation.

## Hardware runs
Stages 1–2 ran on an IonQ Forte Enterprise (25–28 Nov 2026; 240 circuits, 127.4 min device time); stage 3 was not run (deviation D3).
Plans, job logs, results and receipts are in `runs/`; the run log is [`runs/hardware_log.md`](runs/hardware_log.md).
Jobs are submitted with `src/qaio/qpu.py`, which runs on the QPU only behind guards G1–G8 (see its docstring). To rerun, use
your own IonQ project: put its ID in the configs and the API keys in the environment variables `IONQ_API_KEY` (simulator) and
`IONQ_QPU_API_KEY` (QPU), never in files.

## Licence
- **Code** (`src/`, `scripts/`, `tests/`, `paper/build.sh`, `paper/figsrc/`): MIT licence, see [`LICENSE`](LICENSE).
- **Data products, results, run records, configs and documentation** (`data/`, `runs/`, `configs/`, `docs/`, `PREREG_FREEZE.sha256`): CC BY 4.0, © 2026 QuantumBasel, see [`LICENSE-DATA`](LICENSE-DATA).
- **Third-party material keeps its own licence:** results and metadata taken from GIFT-Eval (`data/baselines/gift_eval_*.csv`; [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval)) and from dysts ([dysts](https://github.com/williamgilpin/dysts), [dysts_data](https://github.com/williamgilpin/dysts_data)), and the SCITEPRESS template files in `paper/` (`SCITEPRESS.sty`, `apalike.*`, `article.cls`, `orcid.eps`).
- **The paper** (`paper/main.tex`, `paper/supplementary.tex`, `paper/references.bib`, figures) is included for reproducibility; its copyright is governed by the publisher's agreement (SCITEPRESS).

If you use this work, please cite the paper.

## Quick check from a fresh clone (no data download, about 5 minutes)
The committed Step-3 results are enough to reproduce every number of the confirmatory and secondary analyses,
both figures and the unit tests (checked on 24 Nov 2026 on Linux x86-64 with Python 3.11: all analysis tables
identical to `data/results/analysis` up to 4e-15, bootstrap intervals included; Figure 2 pixel-identical):
```
uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -r env/requirements-lock.txt pytest
cd src
../.venv/bin/python -m qaio.analysis --sample ../data/results/analysis_inputs/step3_sample_D1.csv --out /tmp/analysis_check
cd .. && .venv/bin/python -m pytest -q tests && for t in kernels circuits classical_refs quantum_models; do .venv/bin/python tests/test_$t.py; done
```
`--sample` selects the 186 configurations of the confirmatory analysis (deviation D1); without it the analysis uses all
188 (the registered sensitivity analysis). `pytest` is needed only for the tests and is not in the lock file.

## Reproducing the paper's figures
From the repo root, with the project environment (`env/requirements-lock.txt`) active:
```
python scripts/figures/forest_plot.py                # Figure 2 -> paper/fig_forest.pdf (from data/results/analysis*/primary.csv)
cd paper/figsrc && pdflatex fig_pipeline.tex && cp fig_pipeline.pdf ..   # Figure 1 (TikZ diagram, no data)
```
Figure 2 reads only committed result files, so it needs no rerun of the study. Fonts: Liberation Serif
(Times metrics) if installed, otherwise Times New Roman or DejaVu Serif; only the typeface changes.

## Layout
```
paper/              SCITEPRESS LaTeX sources of the paper and supplement (build.sh; figsrc/ TikZ sources)
scripts/figures/    scripts that produce the paper's data figures
src/qaio/
  synthetic.py      20 controlled stochastic-process settings + oracle forecasts
  manifest.py       candidate pool + published classical baselines
  classical.py      statistical baselines through the GIFT-Eval evaluation code; reproduction check
  dysts_rescore.py  rescore published dysts forecasts on the full 30-step horizon (MASE)
  dysts_noisy.py    seeded recreation of the 20% observational-noise dysts variant + baselines
  dysts_darts.py    re-run of the 16 published dysts models on the noisy series (separate env)
  pipeline.py       input pipeline: lags, log1p, normalisation, missing values, eligibility
  selection.py      series selection per configuration and Step-3 eligibility
  windows.py        training and validation window arrays per configuration (normalisation floor rule)
  controls.py       control features (GIFT-Eval features, catch22, Lyapunov, oracle gap)
  kernels.py        kernel infrastructure: M2 projected kernel, classical kernels, spectra, P1/P2 formulas
  circuits.py       statevector simulation of M1, M3, M4
  qpu_circuits.py   export of M1/M3 circuits as IonQ gate lists; local simulation in IonQ's conventions
  ionq.py           IonQ API client (v0.4) and an offline fake with a simulated queue
  qpu.py            two-phase IonQ pipeline (plan/submit/collect/report), rehearsal receipts, guards G1-G8
  execution.py      execution layer: backends, debiasing variants, averaging/DNL aggregation, bias correction
  design.py         frozen design record: models, references, indicators, analysis plan, hardware rules
  classical_refs.py classical reference models of C_cap (linear, GAM/GA2M, tensor Fourier, RFF, LightGBM, twins)
  quantum_models.py M1 (PyTorch, trained) and M2-M4 behind the same fit/predict interface
  step3.py          Step-3 runner: equal-budget tuning, final fit, test forecasts, GIFT-Eval scoring;
                    refuses real-data runs before the git tag prereg-frozen
  step3_sample.py   the 188-configuration Step-3 sample (dysts signal filter)
  indicators.py     indicator values per configuration -> data/indicators/indicators.csv
  p2_check.py       validation of the P2 settings on classical kernels
  hardware_selection.py  frozen hardware configurations (D1) -> data/manifest/hardware_configs.csv
  analysis.py       pre-registered statistical analysis (per-family Spearman, cluster bootstrap, Holm, ...)
  status_figures.py figures for status reports
tests/              unit tests (kernels, circuits, models, Step 3, analysis, QPU pipeline)
docs/indicators.md  long-form notes on the indicators (derivations, checks, decisions)
docs/design_proposal.md  circuit details and tuning protocol (decided; later revisions marked in place)
docs/deviations.md  deviations from the registered plan
docs/exploratory.md analyses that were not pre-registered
configs/            execution configs (hardware_primary, hardware_nodebias, hardware_dnl, qpu_mechanics, ...)
configs/qpu/        IonQ run files: smoke and probe rehearsals, study stages 1-3 (sim_ideal, qpu, sim_noisy)
runs/               IonQ run records (plans, job logs, results, receipts)
data/raw/           downloads (git-ignored)
data/processed/     generated data (synthetic, dysts_noisy are tracked as canonical versions)
data/baselines/     classical results (tracked)
data/manifest/      pool, pipeline, selection, eligibility, checksums, source versions (tracked)
env/                pinned package versions (main env and Darts env)
```

## Compute

Long runs (Step 3) use the native macOS environment on an Apple M2 Max (12 cores, 32 GB):
```bash
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r env/requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e data/raw/gift-eval-repo
uv pip install --python .venv/bin/python torch==2.5.1
```

## Reproduce
```bash
# data (Hugging Face may be blocked on managed networks: run this in a normal terminal)
hf download Salesforce/GiftEval --repo-type=dataset --local-dir data/raw/gift_eval
git clone https://github.com/SalesforceAIResearch/gift-eval.git data/raw/gift-eval-repo
git clone --depth 1 https://github.com/williamgilpin/dysts_data.git data/raw/dysts_data

# main env (Python 3.11); see env/requirements-lock.txt
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -e data/raw/gift-eval-repo dysts statsforecast "pyarrow<17" statsmodels arch sdeint

# Step 1
python src/qaio/synthetic.py data/processed/synthetic
cd src
python -m qaio.manifest          # candidate pool + published baselines
python -m qaio.dysts_rescore     # 30-step MASE for published dysts forecasts
python -m qaio.classical check   # reproduce leaderboard numbers
python -m qaio.classical synthetic
python -m qaio.dysts_noisy generate && python -m qaio.dysts_noisy baselines
python -m qaio.pipeline          # lag sets per configuration
python -m qaio.selection         # series selection + Step-3 eligibility
python -m qaio.windows && python -m qaio.windows rule && python -m qaio.windows validation && python -m qaio.windows checksums
python -m qaio.controls && python -m qaio.indicators
python ../tests/test_kernels.py && python ../tests/test_circuits.py && python ../tests/test_classical_refs.py
# IonQ jobs (two phases; QPU behind guards G1-G8, see src/qaio/qpu.py)
python -m qaio.qpu submit ../configs/qpu/smoke_sim_ideal.yaml && python -m qaio.qpu collect ../configs/qpu/smoke_sim_ideal.yaml
# Darts re-run (separate env, see env/requirements-darts-lock.txt; ~2 h on 2 cores)
python -m qaio.dysts_darts --variant noisy --workers 8
```
