"""Multi-turn evaluation: the model writes a controller, gets simulation feedback, and may revise it.

  turn 1    messages = build_messages(task)              (identical to the single-turn benchmark)
            -> completion 1
  turn k>1  + assistant(completion k-1) + user(feedback on completion k-1)  -> completion k

Every turn's controller is graded on the hidden, randomised episodes (never shown to the model), with the same
seed for all turns of one conversation (common random numbers), so a turn-to-turn change is the controller's,
not the episodes'. The answer of a turn without a code block falls back to the latest earlier turn with code
(the model may say "the controller is fine"); `code_from_turn` records which turn's code was graded.

Fair comparison (Olausson et al., ICLR 2024, "Is Self-Repair a Silver Bullet for Code Generation?"):
pass@1 after K turns must be compared with pass@K of K independent single-turn samples, i.e. the same number of
attempts. Turn-1 answers ARE independent single-turn samples, so summarize_turns() reports both.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable

from .extract import extract_code, strip_reasoning
from .feedback import FEEDBACK_SEED, FEEDBACK_VERSION, format_feedback
from .metrics import pass_at_k
from .prompts import FEEDBACK_PROMPT_VERSION, PROMPT_VERSION, build_messages, feedback_message
from .tasks import Task

# chat(list of message lists, turn index) -> list of completions (same order)
ChatFn = Callable[[list[list[dict]], int], list[str]]


@dataclass
class Conversation:
    task: Task
    sample: int
    messages: list[dict]
    turns: list[dict] = field(default_factory=list)


def conversation_seed(base: int, task_id: str, sample: int) -> int:
    """Scoring seed shared by all turns of one conversation (deterministic, independent of FEEDBACK_SEED)."""
    return zlib.crc32(f"score:{base}:{task_id}:{sample}".encode()) & 0x7FFFFFFF


def run_multiturn(tasks: list[Task], samples: int, chat: ChatFn, grader, turns: int = 3,
                  feedback_episodes: int = 1, episodes: int | None = None, seed: int = 0,
                  log: Callable[[str], None] = lambda s: None) -> list[Conversation]:
    if turns < 1:
        raise ValueError("turns must be >= 1")
    convs = [Conversation(t, i, build_messages(t)) for t in tasks for i in range(samples)]

    for k in range(turns):
        texts = chat([c.messages for c in convs], k)
        for c, text in zip(convs, texts):
            text = text or ""
            c.turns.append({"turn": k + 1, "completion": text})
            # reasoning is not carried over (it would fill the context); the answer itself is
            c.messages.append({"role": "assistant", "content": strip_reasoning(text).strip()})
        log(f"turn {k + 1}/{turns}: generated {len(texts)} answers")
        if k == turns - 1:
            break
        fbs = grader.feedback([(c.task, c.turns[-1]["completion"]) for c in convs], episodes=feedback_episodes,
                              seed=FEEDBACK_SEED)
        for c, fb in zip(convs, fbs):
            text = format_feedback(c.task, fb)
            c.turns[-1]["feedback_status"] = fb["status"]
            c.turns[-1]["feedback"] = text
            c.messages.append({"role": "user", "content": feedback_message(text)})
        log(f"turn {k + 1}/{turns}: feedback " + ", ".join(
            f"{s}={sum(f['status'] == s for f in fbs)}" for s in sorted({f['status'] for f in fbs})))

    # grade every turn on the hidden episodes
    items, where = [], []
    for ci, c in enumerate(convs):
        s = conversation_seed(seed, c.task.id, c.sample)
        last_with_code, prev_code = None, None
        for k, tn in enumerate(c.turns):
            code = extract_code(tn["completion"])
            if code is not None:
                last_with_code = k
            src = k if last_with_code is None else last_with_code
            tn["code_from_turn"] = src + 1
            graded = extract_code(c.turns[src]["completion"])
            tn["code_changed"] = k > 0 and graded is not None and _norm(graded) != _norm(prev_code)
            prev_code = graded
            items.append((c.task, c.turns[src]["completion"], {"episodes": episodes, "seed": s}))
            where.append((ci, k))
    results = grader.grade_each(items)
    for (ci, k), r in zip(where, results):
        convs[ci].turns[k]["result"] = r.to_dict()
    log(f"graded {len(items)} turn answers")
    return convs


def _norm(code: str | None) -> str:
    """Code without blank lines and trailing spaces, to tell real changes from re-formatting."""
    return "\n".join(l.rstrip() for l in (code or "").splitlines() if l.strip())


def conversation_rows(convs: list[Conversation], base: dict) -> list[dict]:
    """One row per conversation, in the single-turn row format (final turn = the answer), plus per-turn data."""
    rows = []
    for c in convs:
        final = c.turns[-1]
        rows.append({**base, "task_id": c.task.id, "family": c.task.family, "split": c.task.split,
                     "difficulty": c.task.difficulty, "sample": c.sample,
                     "completion": c.turns[final["code_from_turn"] - 1]["completion"],
                     **final["result"],
                     "turns": [{k: v for k, v in tn.items() if k != "result"}
                               | {"reward": tn["result"]["reward"], "status": tn["result"]["status"],
                                  "survived_frac": _survived_frac(tn["result"])} for tn in c.turns]})
    return rows


def _survived_frac(res: dict) -> float:
    eps = res.get("episodes") or []
    return sum(bool(e.get("survived")) for e in eps) / len(eps) if eps else 0.0


def summarize_turns(rows: list[dict]) -> dict:
    """Per-turn metrics, and the equal-attempts baseline: pass@k of independent turn-1 samples."""
    if not rows or "turns" not in rows[0]:
        return {}
    n_turns = max(len(r["turns"]) for r in rows)
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    out = {"turns": n_turns, "feedback_version": FEEDBACK_VERSION,
           "feedback_prompt_version": FEEDBACK_PROMPT_VERSION, "prompt_version": PROMPT_VERSION, "by_turn": []}
    for k in range(n_turns):
        tk = [r["turns"][k] for r in rows if len(r["turns"]) > k]
        pass1 = [sum(r["turns"][k]["status"] == "pass" for r in rs) / len(rs) for rs in by_task.values()]
        out["by_turn"].append({
            "turn": k + 1,
            "mean_reward": sum(t["reward"] for t in tk) / len(tk),
            "pass@1": sum(pass1) / len(pass1),
            "episode_survival": sum(t["survived_frac"] for t in tk) / len(tk),
            "status": _count(t["status"] for t in tk),
            "has_code": sum(t["code_from_turn"] == k + 1 for t in tk) / len(tk),        # answered with code
            "code_changed": sum(bool(t.get("code_changed")) for t in tk) / len(tk),   # differs from previous turn
        })
    n_min = min(len(rs) for rs in by_task.values())
    for kk in range(1, n_turns + 1):   # independent attempts with the same count, from turn-1 samples
        if kk <= n_min:
            vals = [pass_at_k(len(rs), sum(r["turns"][0]["status"] == "pass" for r in rs), kk)
                    for rs in by_task.values()]
            out[f"turn1_iid_pass@{kk}"] = sum(vals) / len(vals)
    return out


def _count(xs) -> dict:
    d: dict = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def format_turns(t: dict) -> str:
    if not t:
        return ""
    lines = [f"Multi-turn ({t['turns']} turns, feedback v{t['feedback_version']}):"]
    for b in t["by_turn"]:
        lines.append(f"  turn {b['turn']}: reward={b['mean_reward']:.3f} pass@1={b['pass@1']:.3f} "
                     f"survive={b['episode_survival']:.2f} has_code={b['has_code']:.2f} "
                     f"changed={b['code_changed']:.2f}")
    k = t["turns"]
    if f"turn1_iid_pass@{k}" in t:
        lines.append(f"  same number of attempts without feedback: pass@{k} of independent turn-1 samples = "
                     f"{t[f'turn1_iid_pass@{k}']:.3f}  (compare with turn {k} pass@1 = {t['by_turn'][-1]['pass@1']:.3f})")
    return "\n".join(lines)
