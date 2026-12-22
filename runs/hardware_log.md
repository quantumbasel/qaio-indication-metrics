# Hardware run log (IonQ Forte Enterprise, qpu.forte-enterprise-1)

Record per run: UTC time of submit and collect, job IDs (in jobs.jsonl), device status shown in IonQ Cloud
(characterisation / fidelities if displayed), any vendor notice, and anything unusual (queue, failed jobs, retries).

## Device status before the runs

- Device unavailable 1-20 Nov 2026 (vendor status page; planned maintenance / major outage; screenshot of
  1 Nov in device_status/ionq_status_2026-11-24.png, 90-day uptime shown as 59.9%). Status on 24 Nov: "Degraded Performance".
- Vendor update received 24 Nov 2026: system online and available; two-qubit gate performance below the
  vendor's target level; an engineering improvement planned "later this week"; vendor advised running now
  rather than waiting. Next vendor update expected by Wed 25 Nov.
- Decision (24 Nov): run now on the device as is. Reasons: the hardware runs could not start earlier, since they
  use the models trained in Step 3 and the hardware design frozen with the pre-registration (21 Nov); the device time
  was allocated for November; the vendor's improvement has no firm date; the submission deadline is 3 Dec 2026; the hardware arm is secondary (inference only, no confirmatory test
  depends on it).
- Consequence for the analysis: the noisy simulation uses IonQ's noise model of the device (nominal), so a gap
  between hardware and noisy simulation may partly reflect the below-target two-qubit gates. Report this in the
  paper (main 8.4, supplement S6/S8).
- QPU allocation: 1 h granted, 3 more hours tentatively approved. On 26 Nov the organisation indicated that not all of it was available; on 27 Nov 1 additional hour was approved. Plan: complete stage 2 (real-world, ~84 min), no stage 3 (synthetic), per the pre-registered fixed order (deviation D3).

## Runs

| Run | Submit (UTC) | Collect done (UTC) | Circuits / shots | Device status at submit | Notes |
|---|---|---|---|---|---|
| probe_qpu | 24 Nov 13:43 (attempt 1) | 24 Nov ~13:50 | 7 / 3,220 | Degraded Performance | Attempt 1: all 7 jobs failed before execution, IonQ `QuotaExhaustedError: Budget exhausted for contract` (no device time used; budget not yet assigned to the ts-qaio project, IT asked 24 Nov). Attempt 2 (24 Nov 22:12 UTC, `--retry-failed`): all 7 failed again with the same error (no device time used); IonQ contacted. Attempt 3 (25 Nov 14:19 UTC): queued ~11 min, completed 14:32 UTC. Device time 270 s. Per-circuit time ~20.7 s (M3, independent of shots 40-1000) and 31.4 s (M1, 15 two-qubit gates); built-in debiasing 135 s (+552%, rule <= +25%) -> no debiasing (hardware_nodebias.yaml), 1000 shots. Feature error rms at 1000 shots: M3 0.053, M1 0.039 (shot noise 0.032); with debiasing M3 0.040. Predicted study time 156 min (360 circuits). |
| study1_qpu | 25 Nov 14:40 UTC (+4 retries) | 25 Nov ~17:00 UTC | 80 / 80,000 | Degraded Performance | Completed 80/80. Device time 41.9 min (billed = execution). Project budget cap admitted ~10 min of jobs per round: 57, 41, 23(14), 8 failed with QuotaExhaustedError and were resubmitted with --retry-failed (no device time). One submit interrupted by a network drop; resolved with `reconcile` (temporary page-size fix, reverted for G6). Time per circuit by two-qubit gates: 6: 20.7 s, 12: 29.1 s, 15: 30.9 s, 18: 38.9 s, 30: 50.9 s. Feature error rms 0.034-0.051 per configuration-model. |
| study2_qpu | 27 Nov 11:13 UTC (+ many retries) | 28 Nov 17:33 UTC | 160 / 160,000 | Degraded Performance | Completed 160/160, 81.0 min device time; ~15 rounds of budget-cap retries on 27-28 Nov. 145 circuits under project ts-qaio (exhausting its 120-min / 1,720-credit budget); the last 15 (M3, m4_weekly) ran under the key of project quantum-fine-tuning-ionq on 28 Nov 17:19-17:30 UTC: 7.8 min, ~112 credits (14.33 credits/min) -> tell IT. |
| study3_qpu | not run | | 0 / 120 | | Not run: device time limited to 2 h (approved 27 Nov); stopped after stage 2 per the fixed order. Noisy simulation done. |

## Agreed paper wording (main 8.4 / supplement S6; fill in dates after the runs)

> The device time allocated to the study was in November 2026. The device was unavailable from 1 to 20 November,
> and when our runs took place (25-27 November), the vendor reported two-qubit gate performance below its target
> level; the runs were therefore made on the device in this state.


Totals: probe 4.5 + stage 1 41.9 + stage 2 81.0 = 127.4 min device time (billed = execution; 14.33 credits/min, 1,720 credits = 120 min).
