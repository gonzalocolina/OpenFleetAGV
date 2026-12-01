"""Re-run every benchmark whose numbers appear in the README.

    uv run --group train python scripts/reproduce_all.py            # evaluate the committed models (≈1.5 h)
    uv run --group train python scripts/reproduce_all.py --retrain  # also regenerate data and retrain (≈3 h)

Each step is an ordinary script that can also be run on its own; see docs/benchmarks.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN = [
    ("SLAM map (commissioning run)", ["run_mapping.py"]),
    ("vision dataset", ["gen_vision_dataset.py"]),
    ("vision detector training", ["train_detector.py", "--minutes", "60"]),
    ("telemetry dataset", ["gen_telemetry.py"]),
    ("predictive models", ["train_predictive.py"]),
    ("dispatcher training", ["train_dispatch.py", "--max-minutes", "30"]),
]
EVAL = [
    ("SLAM + localisation", ["eval_slam.py"]),
    ("vision", ["eval_vision.py"]),
    ("predictive maintenance & battery", ["eval_predictive.py"]),
    ("dispatch benchmark", ["bench_dispatch.py"]),
    ("fleet sizing", ["fleet_sizing.py"]),
    ("docking ablation", ["bench_docking.py", "--trials", "20"]),
    ("full system", ["bench_fullsim.py", "--duration", "3600", "--seeds", "0", "1", "2"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="regenerate datasets and retrain all models first")
    ap.add_argument("--only", nargs="*", help="run only steps whose name contains one of these words")
    a = ap.parse_args()
    steps = (TRAIN if a.retrain else []) + EVAL
    if a.only:
        steps = [s for s in steps if any(w in s[0] for w in a.only)]
    for name, cmd in steps:
        t0 = time.time()
        print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]], cwd=ROOT, check=True)
        print(f"=== {name} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
