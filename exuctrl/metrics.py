"""Benchmark metrics over graded rollouts."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import comb

RAN = ("pass", "partial", "fail", "runtime_error", "invalid_action", "init_error")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def summarize(rows: list[dict], ks=(1, 4)) -> dict:
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    def block(ids):
        rs = [r for t in ids for r in by_task[t]]
        if not rs:
            return {}
        eps = [e for r in rs for e in r.get("episodes", [])]
        out = {
            "tasks": len(ids), "samples": len(rs),
            "mean_reward": sum(r["reward"] for r in rs) / len(rs),
            "ran_rate": sum(r["status"] in RAN for r in rs) / len(rs),
            "violation_rate": sum(r["status"] == "violation" for r in rs) / len(rs),
            "episode_survival": (sum(bool(e.get("survived")) for e in eps) / len(eps)) if eps else 0.0,
            "status": dict(Counter(r["status"] for r in rs)),
            "episode_end": dict(Counter(e.get("reason") for e in eps)),
        }
        n_min = min(len(by_task[t]) for t in ids)
        for k in ks:
            if k <= n_min:
                vals = [pass_at_k(len(by_task[t]), sum(r["status"] == "pass" for r in by_task[t]), k) for t in ids]
                out[f"pass@{k}"] = sum(vals) / len(vals)
        return out

    split_ids, fam_ids = defaultdict(list), defaultdict(list)
    for t, rs in by_task.items():
        split_ids[rs[0]["split"]].append(t)
        fam_ids[rs[0]["family"]].append(t)
    return {"overall": block(list(by_task)),
            "by_split": {s: block(v) for s, v in sorted(split_ids.items())},
            "by_family": {f: block(v) for f, v in sorted(fam_ids.items())}}


def format_summary(summary: dict) -> str:
    def row(name, b):
        return (f"{name:<22} tasks={b['tasks']:>3} n={b['samples']:>4} reward={b['mean_reward']:.3f} "
                f"pass@1={b.get('pass@1', float('nan')):.3f} pass@4={b.get('pass@4', float('nan')):.3f} "
                f"ran={b['ran_rate']:.2f} survive={b['episode_survival']:.2f} viol={b['violation_rate']:.2f}")
    lines = [row("OVERALL", summary["overall"])]
    lines += [row(f"split:{s}", b) for s, b in summary["by_split"].items()]
    lines.append("")
    lines += [row(f, b) for f, b in summary["by_family"].items()]
    return "\n".join(lines)
