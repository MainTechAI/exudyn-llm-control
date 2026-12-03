"""Tests for simulation feedback and multi-turn evaluation (exuctrl/feedback.py, exuctrl/multiturn.py)."""
from __future__ import annotations

import os

import pytest

from exuctrl import ParallelGrader, build_messages, get_task, make_sandbox
from exuctrl.feedback import FEEDBACK_SEED, feedback_scenario, format_feedback, run_feedback
from exuctrl.metrics import pass_at_k
from exuctrl.multiturn import conversation_rows, conversation_seed, run_multiturn, summarize_turns
from exuctrl.prompts import feedback_message
from exuctrl.scenario import run_episode

from test_env import InProcess

BAL = "balance/t0"

WRONG_SIGN = """import numpy as np
def make_controller(p):
    def control(obs, t):
        x, th, xd, thd = obs
        return float(np.clip(40 * th + 8 * thd, -p['max_force'], p['max_force']))
    return control
"""
LQR_TYPO = """import numpy as np
import scipy.linalg
def make_controller(p):
    K, _, _ = scipy.linalg.lqr(np.eye(4), np.ones((4, 1)), np.eye(4), np.eye(1))
    return lambda obs, t: 0.0
"""
NO_NONLOCAL = """def make_controller(p):
    integral = 0.0
    def control(obs, t):
        integral += obs[1]
        return -integral
    return control
"""


def fence(code: str) -> str:
    return f"```python\n{code}```"


@pytest.fixture(scope="module")
def sandbox():
    return make_sandbox(os.environ.get("EXUCTRL_SANDBOX", "subprocess"))


# ----------------------------------------------------------------------------- recording and the test plant

@pytest.mark.parametrize("src", ["ref", WRONG_SIGN])
def test_recording_does_not_change_the_episode(src):
    t = get_task(BAL)
    code = t.ref_source if src == "ref" else src
    a = run_episode(t.scenario, InProcess(code), 42)
    b = run_episode(t.scenario, InProcess(code), 42, record=True)
    assert (a.score, a.reason, a.steps) == (b.score, b.reason, b.steps)
    assert a.trace is None and len(b.trace["t"]) == b.steps


def test_test_plant_is_the_nominal_plant():
    t = get_task("robust_balance/t0")
    sc = feedback_scenario(t)
    assert sc.randomize == 0.0 and t.scenario.randomize > 0
    # everything else (noise, delay, pushes, friction) stays as in the task
    assert (sc.latency_steps, sc.push_prob, sc.noise_angle) == (t.scenario.latency_steps, t.scenario.push_prob,
                                                                t.scenario.noise_angle)


def test_feedback_and_scoring_seeds_are_separate():
    seeds = {conversation_seed(0, f"balance/g{i}", s) for i in range(50) for s in range(8)}
    assert FEEDBACK_SEED not in seeds and FEEDBACK_SEED + 1 not in seeds


# ----------------------------------------------------------------------------- feedback content

def test_feedback_for_a_good_controller(sandbox):
    t = get_task(BAL)
    fb = run_feedback(t, t.ref_source, sandbox)
    text = format_feedback(t, fb)
    assert fb["status"] == "survived"
    assert "survived the full 10 s" in text and "cart score" in text and "Trajectory" in text


def test_feedback_shows_a_fall_and_its_timing(sandbox):
    t = get_task(BAL)
    fb = run_feedback(t, WRONG_SIGN, sandbox)
    text = format_feedback(t, fb)
    assert fb["status"] == "failed"
    assert "FAILED at t = " in text and "angle exceeded" in text and "At the end:" in text


@pytest.mark.parametrize("code,expect", [
    (LQR_TYPO, "make_controller(p) raised AttributeError"),
    (NO_NONLOCAL, "control(obs, t) raised at t = 0.00 s: UnboundLocalError"),
])
def test_feedback_reports_errors(sandbox, code, expect):
    t = get_task(BAL)
    text = format_feedback(t, run_feedback(t, code, sandbox))
    assert expect in text


def test_feedback_for_missing_code_and_rule_violations(sandbox):
    t = get_task(BAL)
    assert "No ```python code block" in format_feedback(t, run_feedback(t, None, sandbox))
    text = format_feedback(t, run_feedback(t, "def make_controller(p):\n    return lambda o, t: eval('0')\n", sandbox))
    assert "not run" in text and "'eval'" in text
    assert "syntax error" in format_feedback(t, run_feedback(t, "def make_controller(p)\n  pass\n", sandbox))


def test_feedback_gives_facts_not_fixes(sandbox):
    t = get_task(BAL)
    text = format_feedback(t, run_feedback(t, WRONG_SIGN, sandbox)).lower()
    for advice in ("you should", "try ", "sign is wrong", "flip", "increase the gain", "lqr"):
        assert advice not in text


def test_feedback_size_is_bounded(sandbox):
    t = get_task("triple_balance/t0")
    text = format_feedback(t, run_feedback(t, t.ref_source, sandbox, episodes=2))
    assert len(text) < 3000


# ----------------------------------------------------------------------------- multi-turn loop

class ScriptedChat:
    """Answers from a script, one entry per turn; records what the model was shown."""

    def __init__(self, script):
        self.script, self.seen = script, []

    def __call__(self, message_lists, turn):
        self.seen.append([list(m) for m in message_lists])
        return [self.script[turn]] * len(message_lists)


def test_multiturn_repair_is_graded_per_turn(sandbox):
    t = get_task(BAL)
    chat = ScriptedChat([fence(WRONG_SIGN), "Fixed the sign:\n" + fence(t.ref_source)])
    with ParallelGrader(sandbox, workers=1) as g:
        convs = run_multiturn([t], 1, chat, g, turns=2, episodes=2, seed=7)
    turns = convs[0].turns
    assert turns[0]["result"]["status"] == "fail" and turns[1]["result"]["status"] == "pass"
    assert turns[1]["result"]["reward"] > turns[0]["result"]["reward"]
    assert turns[0]["feedback_status"] == "failed" and turns[1]["code_changed"]
    rows = conversation_rows(convs, {"run": "x"})
    assert rows[0]["status"] == "pass" and [x["status"] for x in rows[0]["turns"]] == ["fail", "pass"]


def test_turn_one_is_the_single_turn_prompt_and_roles_alternate(sandbox):
    t = get_task(BAL)
    chat = ScriptedChat([fence(WRONG_SIGN), fence(WRONG_SIGN), fence(t.ref_source)])
    with ParallelGrader(sandbox, workers=1) as g:
        run_multiturn([t], 1, chat, g, turns=3, episodes=1)
    assert chat.seen[0][0] == build_messages(t)
    final = chat.seen[2][0]
    assert [m["role"] for m in final] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert final[3]["content"].startswith(feedback_message("")[:40]) and "FAILED at t =" in final[3]["content"]


def test_answer_without_code_keeps_the_previous_controller(sandbox):
    t = get_task(BAL)
    chat = ScriptedChat([fence(t.ref_source), "The controller already works, no changes needed."])
    with ParallelGrader(sandbox, workers=1) as g:
        convs = run_multiturn([t], 1, chat, g, turns=2, episodes=2, seed=3)
    t1, t2 = convs[0].turns
    assert t2["code_from_turn"] == 1 and not t2["code_changed"]
    assert t1["result"]["reward"] == t2["result"]["reward"]      # same code, same seed -> same score


def test_turn_summary_and_equal_attempts_baseline():
    def row(task, statuses):
        return {"task_id": task, "turns": [{"status": s, "reward": float(s == "pass"), "survived_frac": 0.0,
                                            "code_from_turn": i + 1, "code_changed": True}
                                           for i, s in enumerate(statuses)]}
    rows = [row("a", ["fail", "pass"]), row("a", ["pass", "pass"]), row("a", ["fail", "fail"]),
            row("b", ["fail", "fail"]), row("b", ["fail", "pass"]), row("b", ["fail", "fail"])]
    s = summarize_turns(rows)
    assert s["by_turn"][0]["pass@1"] == pytest.approx((1 / 3 + 0) / 2)
    assert s["by_turn"][1]["pass@1"] == pytest.approx((2 / 3 + 1 / 3) / 2)
    assert s["turn1_iid_pass@2"] == pytest.approx((pass_at_k(3, 1, 2) + pass_at_k(3, 0, 2)) / 2)
