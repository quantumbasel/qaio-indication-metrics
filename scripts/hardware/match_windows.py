"""Restrict noisy-simulation runs to the windows that actually ran on the QPU (partial stages).

If a hardware stage is incomplete (device time, budget limits), its QPU run covers fewer windows than the noisy
simulation of the same stage. For a like-for-like comparison, this writes copies of the noisy runs'
study_windows.json restricted to the (configuration, model, window) triples present in the matching QPU run:

    python scripts/hardware/match_windows.py runs <out_dir>
    python -m qaio.analysis ... --hardware-runs runs/study<s>_qpu ... <out_dir>/study<s>_sim_noisy ...

Stages without a QPU run are skipped. Complete stages are copied unchanged (all windows match).
"""
import json
import sys
from pathlib import Path


def main(runs: Path, out: Path) -> None:
    for qpu in sorted(runs.glob("study*_qpu")):
        stage = qpu.name.split("_")[0]
        noisy = runs / f"{stage}_sim_noisy"
        if not (qpu / "study_windows.json").exists() or not (noisy / "study_windows.json").exists():
            continue
        keep = {(r["config"], r["model"], r["window"]) for r in json.loads((qpu / "study_windows.json").read_text())}
        recs = json.loads((noisy / "study_windows.json").read_text())
        sel = [r for r in recs if (r["config"], r["model"], r["window"]) in keep]
        d = out / noisy.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "study_windows.json").write_text(json.dumps(sel))
        print(f"{noisy.name}: kept {len(sel)} of {len(recs)} window records (QPU run has {len(keep)})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
