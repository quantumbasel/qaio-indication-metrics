"""Check the data a run depends on against the frozen checksum manifests (fifth review, 2026-11-20).

The window files (data/processed/windows, windows_val) are git-ignored and the synthetic series are not
bitwise reproducible across machines, so the freeze guard alone cannot vouch for them: Step 3 (qaio.step3)
and study runs on the QPU (qaio.qpu, guard G6) refuse to start if any file listed in
data/manifest/windows_sha256.txt or data/manifest/processed_sha256.txt is missing or differs.
The raw downloads (raw_data_sha256.txt, ~3 GB) are not re-hashed at every run.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = {"windows_sha256.txt": ROOT, "processed_sha256.txt": ROOT / "data" / "processed"}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_data(root: Path = ROOT) -> list[str]:
    """Problems found (empty list = every listed file present and identical)."""
    problems = []
    for name, base in MANIFESTS.items():
        base = root if base == ROOT else root / base.relative_to(ROOT)
        man = root / "data" / "manifest" / name
        if not man.exists():
            problems.append(f"missing manifest {man.relative_to(root)}")
            continue
        for line in man.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(maxsplit=1)
            p = base / rel.strip()
            if not p.exists():
                problems.append(f"missing {p.relative_to(root)}")
            elif _sha256(p) != digest:
                problems.append(f"changed {p.relative_to(root)}")
    return problems


if __name__ == "__main__":
    out = verify_data()
    print("all data files match their manifests" if not out else "\n".join(out[:50]))
