"""Run every notebook source in smoke mode (SMOKE=1): a few real frames, one epoch, CPU.

Each source runs in its own process from the repository root. The run fails on the
first source that exits with an error.

Usage: python tools/run_smoke.py [name ...]   (names such as 01_data_checks; all by default)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(names):
    sources = sorted((ROOT / "notebooks" / "src").glob("*.py"))
    if names:
        sources = [s for s in sources if s.stem in names]
    env = dict(os.environ, SMOKE="1", PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    for src in sources:
        start = time.time()
        print(f"--- {src.stem} (smoke)", flush=True)
        done = subprocess.run([sys.executable, str(src)], cwd=ROOT, env=env)
        if done.returncode != 0:
            print(f"FAILED: {src.stem} (exit {done.returncode})")
            return done.returncode
        print(f"ok: {src.stem} in {time.time() - start:.0f} s", flush=True)
    print(f"all {len(sources)} smoke runs passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
