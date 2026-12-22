"""End-to-end check of step3.run_one on a pool configuration OUTSIDE the Step-3 sample (no study data),
before the freeze (2026-11-21). Results go to the folder given, never to data/results/step3.

Run from src/:  ../.venv/bin/python ../scripts/e2e_outside_sample.py Arneodo/ppp15/clean \
                    M1_reupload_per_qubit,M1_reupload_entangling ../data/results/e2e_outside_sample"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qaio import step3
cfg, models, out = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])
assert cfg not in set(step3.sample_configs()), "must not be a study configuration"
step3.RESULTS = out
prov = {**step3.provenance(), "e2e_check_outside_sample": True}
for m in models:
    (out / m).mkdir(parents=True, exist_ok=True)
    t = time.time(); r = step3.run_one((m, cfg, prov))
    rec = json.loads(step3.result_path(m, cfg).read_text())
    print(m, r["status"], "val", r["val_MASE"], "test", r["test_MASE"], f"{time.time()-t:.0f}s",
          "hp", rec.get("hp"), "spread", rec.get("feature_spread"), "epochcap", rec.get("share_trials_at_epoch_cap"),
          "hw", rec.get("hardware"), (rec.get("error") or "")[-600:])
