#!/usr/bin/env python3
"""Check every reference solution reaches its family's pass threshold (in-process, fast).

  python scripts/validate_refs.py                # all test/test_ood variants + 10 generated per family
  python scripts/validate_refs.py --generated 50 --episodes 16
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from exuctrl.scenario import run_episode  # noqa: E402
from exuctrl.tasks import load_tasks  # noqa: E402


class InProcess:
    def __init__(self, src):
        self.ns = {"__name__": "ref"}
        exec(compile(src, "ref.py", "exec"), self.ns)

    def start(self, p):
        self.f = self.ns["make_controller"](p)

    def act(self, obs, t):
        return float(self.f(np.asarray(obs, float), t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--families", default=None)
    a = ap.parse_args()
    fams = a.families.split(",") if a.families else None
    bad = 0
    for t in load_tasks(families=fams, n_generated=a.generated):
        rs = [run_episode(t.scenario, InProcess(t.ref_source), 1000 + i) for i in range(a.episodes)]
        sc = float(np.mean([r.score for r in rs]))
        ok = sc >= t.pass_threshold and all(r.survived for r in rs)
        bad += not ok
        if not ok or t.split != "train":
            print(f"{'OK ' if ok else 'BAD'} {t.id:22s} {t.split:9s} score={sc:.3f} min={min(r.score for r in rs):.3f} "
                  f"thr={t.pass_threshold} reasons={sorted(set(r.reason for r in rs))}")
    print(f"failures: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
