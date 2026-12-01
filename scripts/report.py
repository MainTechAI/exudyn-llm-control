#!/usr/bin/env python3
"""Markdown report from one run (failure analysis) or several runs (model comparison / before-after).

  python scripts/report.py runs/qwen0.5b.jsonl runs/qwen1.5b.jsonl runs/qwen7b.jsonl --out runs/sizes.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exuctrl.extract import extract_code  # noqa: E402
from exuctrl.metrics import summarize  # noqa: E402


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def f3(v):
    return "-" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--examples", type=int, default=3)
    a = ap.parse_args()
    runs = [load(p) for p in a.runs]
    names = [Path(p).stem for p in a.runs]
    sums = [summarize(r) for r in runs]
    md = ["# Exudyn control benchmark report\n", "Runs: " + ", ".join(f"`{n}`" for n in names) + "\n"]

    keys = ["mean_reward", "pass@1", "pass@4", "episode_survival", "ran_rate", "violation_rate"]
    md.append("## Headline\n")
    md.append("| run | split | " + " | ".join(keys) + " |")
    md.append("|---|---|" + "---|" * len(keys))
    for n, s in zip(names, sums):
        for split, b in [("overall", s["overall"])] + list(s["by_split"].items()):
            md.append(f"| {n} | {split} | " + " | ".join(f3(b.get(k)) for k in keys) + " |")
    md.append("")

    md.append("## Mean reward per family\n")
    fams = sorted(set().union(*[s["by_family"] for s in sums]))
    md.append("| family | " + " | ".join(names) + " |")
    md.append("|---|" + "---|" * len(names))
    for f in fams:
        md.append(f"| {f} | " + " | ".join(f3(s["by_family"].get(f, {}).get("mean_reward")) for s in sums) + " |")
    md.append("")

    rows = runs[-1]
    md.append(f"## Failure analysis (`{names[-1]}`)\n")
    st = Counter(r["status"] for r in rows)
    md.append("Submission status:\n\n| status | share |\n|---|---|")
    for k, v in st.most_common():
        md.append(f"| {k} | {100 * v / len(rows):.1f}% |")
    ep = Counter(e.get("reason") for r in rows for e in r.get("episodes", []))
    tot = sum(ep.values()) or 1
    md.append("\nHow episodes ended (`horizon` = survived):\n\n| end | share |\n|---|---|")
    for k, v in ep.most_common():
        md.append(f"| {k} | {100 * v / tot:.1f}% |")
    errs = Counter(f"{r['status']}: {re.sub(r'[0-9]+(?:[.][0-9]+)?', 'N', r.get('detail') or '')[:120]}"
                   for r in rows if r["status"] in ("load_error", "init_error", "runtime_error", "invalid_action",
                                                    "timeout", "crash") and r.get("detail"))
    if errs:
        md.append("\nMost common controller errors (numbers replaced by N):\n\n| error | count |\n|---|---|")
        for k, v in errs.most_common(12):
            md.append(f"| `{k.replace('|', '/')}` | {v} |")
    md.append("\nReading guide: `angle_limit` within the first second usually means a sign error in the "
              "angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the "
              "intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.\n")

    viol = [r for r in rows if r["status"] == "violation"]
    md.append(f"## Rule violations ({len(viol)})\n")
    vc = Counter(v for r in viol for v in r["violations"])
    if vc:
        md.append("| rule | count |\n|---|---|")
        md += [f"| `{k}` | {v} |" for k, v in vc.most_common()]
        for r in viol[: a.examples]:
            code = extract_code(r["completion"]) or r["completion"]
            md.append(f"\n**{r['task_id']}** #{r['sample']}: {', '.join(r['violations'])}\n\n```python\n{code[:1000]}\n```")
    else:
        md.append("None.")
    md.append("")

    md.append("## Audit: best-scoring rollouts\n")
    md.append("High rewards deserve a read too: exploits hide in successes.\n")
    for r in sorted(rows, key=lambda r: -r["reward"])[: a.examples]:
        code = extract_code(r["completion"]) or ""
        md.append(f"**{r['task_id']}** #{r['sample']} reward {r['reward']:.3f}\n\n```python\n{code[:1200]}\n```\n")

    out = Path(a.out) if a.out else Path(a.runs[-1]).with_suffix(".report.md")
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
