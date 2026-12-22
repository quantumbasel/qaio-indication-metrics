Rehearsals (sim_ideal) and noisy simulations (sim_noisy) of the three hardware stages, built before the QPU probe with
the primary execution config (configs/hardware_primary.yaml, IonQ built-in debiasing on). The probe of 25 Nov 2026
(runs/probe_qpu) found that built-in debiasing takes 6.5x the device time of the plain circuit (rule: at most +25%),
so the pre-registered fallback configs/hardware_nodebias.yaml is used for all runs of every stage (D2). The plan hash
covers the debiasing flag, so these runs were superseded and are kept here unchanged.
