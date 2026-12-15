"""Reproduce the HYDRA training data end to end.

    python scripts/reproduce.py

Runs the full pipeline from a fixed seed (42) and writes every intermediate
file into data/. The final stage verifies the result against committed
content hashes, so a successful run proves you regenerated the exact dataset
the released adapter was trained on.

Stages:
    1. simulator.py    regime-switching price simulator  -> raw_simulated_bars.csv
    2. features.py     10 indicator features, .shift(1)  -> features_labeled.csv
    3. split.py        episode-level split, no leakage   -> train/val/test_A.csv
    4. format_seed.py  prompt/completion pairs           -> train_seed.jsonl
    5. check_seed.py   schema and grounding gate         -> report on stdout
    6. verify          content hashes                    -> PASS / FAIL

On reproducibility: the pipeline is deterministic in CONTENT, not in bytes.
Prompts, completions and labels are identical on any platform. The raw float
columns in the CSVs differ at roughly the 13th decimal between Windows and
Linux numpy builds, because floating-point accumulation order differs; the
.1f/.2f rounding used to build every prompt absorbs this entirely. Line
endings also differ (CRLF on Windows, LF elsewhere). The verification below
therefore hashes prompt and label text, which is what the model actually
sees, rather than raw file bytes.
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    ("simulator.py", []),
    ("features.py", []),
    ("split.py", []),
    ("format_seed.py", []),
    ("check_seed.py", ["data/train_seed.jsonl"]),
]

SEED_CONTENT_SHA256 = "9c50c9dcd76e810cd74f3d347309a7cf6c3e7e57571f65e873e270a14b3baa41"
TEST_CONTENT_SHA256 = "8ed76cca88fbfdc9818b4136ecc590d4a64e68d4a167c2a79c13cc83c9b5ced8"


def seed_content_hash(path):
    h = hashlib.sha256()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            h.update((r["prompt"] + "\x00" + r["completion"] + "\x01").encode())
    return h.hexdigest()


def test_content_hash(path):
    h = hashlib.sha256()
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            h.update((r["prompt"] + "\x00" + r["target_regime_30"] + "\x01").encode())
    return h.hexdigest()


def main():
    for script, args in STAGES:
        print(f"\n{'=' * 70}\n  {script}\n{'=' * 70}", flush=True)
        r = subprocess.run([sys.executable, f"src/{script}", *args], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"FAILED: {script} exited {r.returncode}")

    print(f"\n{'=' * 70}\n  verify\n{'=' * 70}")
    ok = True
    for label, path, fn, want in [
        ("train_seed.jsonl",        "data/train_seed.jsonl",        seed_content_hash, SEED_CONTENT_SHA256),
        ("test_A_ground_truth.csv", "data/test_A_ground_truth.csv", test_content_hash, TEST_CONTENT_SHA256),
    ]:
        got = fn(ROOT / path)
        mark = "PASS" if got == want else "FAIL"
        ok &= got == want
        print(f"  [{mark}] {label}")
        print(f"         expected {want}")
        print(f"         got      {got}")

    if not ok:
        sys.exit("\nContent hashes do not match. The regenerated dataset differs "
                 "from the one the released adapter was trained on.")
    print("\nAll content hashes match. Dataset reproduced exactly.")


if __name__ == "__main__":
    main()
