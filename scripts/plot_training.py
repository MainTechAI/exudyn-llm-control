#!/usr/bin/env python3
"""Plot reward and environment-status curves from a GRPO run.

  python scripts/plot_training.py outputs/grpo
Reads trainer_state.json (or the newest checkpoint's) and train_rollouts.jsonl; writes training.png.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def find_state(run: Path) -> Path | None:
    if (run / "trainer_state.json").exists():
        return run / "trainer_state.json"
    cps = sorted(run.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    return cps[-1] if cps else None


def smooth(xs, w=10):
    out, acc = [], []
    for x in xs:
        acc.append(x)
        acc = acc[-w:]
        out.append(sum(acc) / len(acc))
    return out


def main():
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/grpo")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    state = find_state(run)
    if state:
        hist = [h for h in json.loads(state.read_text())["log_history"] if "reward" in h]
        steps = [h["step"] for h in hist]
        rew = [h["reward"] for h in hist]
        axes[0].plot(steps, rew, color="#9ab", lw=1, label="mean reward (per step)")
        axes[0].plot(steps, smooth(rew), color="#246", lw=2, label="smoothed")
        if hist and "reward_std" in hist[0]:
            axes[0].plot(steps, smooth([h["reward_std"] for h in hist]), color="#c63", lw=1.5, label="within-group std")
        axes[0].set_xlabel("step"); axes[0].set_ylabel("reward"); axes[0].set_ylim(0, 1)
        axes[0].set_title("GRPO reward (train split)"); axes[0].legend(frameon=False)

    rl = run / "train_rollouts.jsonl"
    if rl.exists():
        by_step = defaultdict(Counter)
        for line in rl.open(encoding="utf-8"):
            r = json.loads(line)
            by_step[r["step"] or 0][r["status"]] += 1
        steps = sorted(by_step)
        for s, c in [("pass", "#2a7"), ("partial", "#9b5"), ("fail", "#c63"), ("runtime_error", "#e90"),
                     ("violation", "#a3a"), ("no_code", "#888"), ("timeout", "#36c")]:
            ys = [by_step[k][s] / max(1, sum(by_step[k].values())) for k in steps]
            if any(ys):
                axes[1].plot(steps, smooth(ys), label=s, color=c, lw=1.8)
        axes[1].set_xlabel("step"); axes[1].set_ylabel("share of completions"); axes[1].set_ylim(0, 1)
        axes[1].set_title("Outcome mix during training"); axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run / "training.png", dpi=150)
    print(f"plot -> {run / 'training.png'}")


if __name__ == "__main__":
    main()
