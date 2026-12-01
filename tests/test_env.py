"""Tests for the environment itself: physics, references, discrimination, sandboxing, exploits.

  pytest -q                               (subprocess sandbox)
  EXUCTRL_SANDBOX=docker pytest -q        (docker sandbox; build the image first)
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import pytest

from exuctrl import extract_code, get_task, grade, grade_code, load_tasks, make_sandbox
from exuctrl.grader import run_episodes
from exuctrl.linear import state_space
from exuctrl.prompts import user_message
from exuctrl.scenario import Scenario, run_episode
from exuctrl.sim import PendulumSim, Physics
from exuctrl.static_checks import check_submission

EVAL_TASKS = load_tasks(split=["test", "test_ood"])
BAL = "balance/t0"


@pytest.fixture(scope="session")
def sandbox():
    return make_sandbox(os.environ.get("EXUCTRL_SANDBOX", "subprocess"))


class InProcess:
    def __init__(self, src):
        self.ns = {"__name__": "x"}
        exec(compile(src, "x.py", "exec"), self.ns)

    def start(self, p):
        self.f = self.ns["make_controller"](p)

    def act(self, obs, t):
        return float(self.f(np.asarray(obs, float), t))


def mean_score(sc, src, n=4):
    return float(np.mean([run_episode(sc, InProcess(src), 500 + i).score for i in range(n)]))


# ----------------------------------------------------------------------------- physics

@pytest.mark.parametrize("n", [1, 2, 3])
def test_linear_model_matches_exudyn(n):
    ph = Physics(1.0, [0.1 * (k + 1) for k in range(n)], [1.0 - 0.2 * k for k in range(n)])
    Ac, Bc = state_space(ph.cart_mass, ph.link_masses, ph.link_lengths)
    x0 = np.zeros(2 * (n + 1))
    x0[1] = 0.01
    sim = PendulumSim(ph, dt=0.001, substeps=1)
    sim.reset(x0)
    xs = sim.step(2.0)
    lin = x0 + 0.001 * (Ac @ x0 + Bc[:, 0] * 2.0)
    np.testing.assert_allclose(xs[n + 1:], lin[n + 1:], rtol=0.05, atol=1e-5)


def test_sign_convention_positive_angle_leans_negative_x():
    # with no control, a link tilted to positive angle falls further positive (counter-clockwise)
    sim = PendulumSim(Physics(), dt=0.02)
    sim.reset([0, 0.05, 0, 0])
    for _ in range(10):
        s = sim.step(0.0)
    assert s[1] > 0.05


def test_controller_sees_only_nominal_params():
    sc = Scenario()
    assert set(sc.public_params(0.0)) == {"n_links", "cart_mass", "link_masses", "link_lengths", "gravity",
                                          "max_force", "dt", "cart_limit", "target_x", "latency_steps"}


# ----------------------------------------------------------------------------- tasks & references

def test_inventory():
    fams = {t.family for t in load_tasks(n_generated=2)}
    assert {"balance", "track", "robust_balance", "double_balance", "swing_up", "triple_balance"} <= fams
    assert {t.split for t in load_tasks(n_generated=2)} == {"train", "test", "test_ood"}
    assert not any(t.split == "train" for t in load_tasks(families=["swing_up"], n_generated=5))


def test_generated_tasks_are_deterministic_and_distinct():
    a = load_tasks(split="train", families=["balance"], n_generated=20)
    b = load_tasks(split="train", families=["balance"], n_generated=20)
    assert [t.scenario for t in a] == [t.scenario for t in b]
    assert len({(t.scenario.cart_mass, t.scenario.link_lengths[0]) for t in a}) == 20
    assert get_task("balance/g7").scenario == a[7].scenario


@pytest.mark.parametrize("task", EVAL_TASKS, ids=lambda t: t.id)
def test_prompt(task):
    msg = user_message(task)
    assert "{" not in msg.replace("{0}", "") or "```python" in msg
    assert "POSITIVE angle means the link leans towards NEGATIVE x" in msg
    assert "make_controller(p)" in msg


@pytest.mark.parametrize("task", EVAL_TASKS, ids=lambda t: t.id)
def test_reference_passes_through_sandbox(task, sandbox):
    r = grade_code(task, task.ref_source, sandbox, seed=123)
    assert r.status == "pass", (r.status, r.reward, r.episodes[:2])


@pytest.mark.parametrize("task", load_tasks(split="train", n_generated=6), ids=lambda t: t.id)
def test_reference_passes_generated_train_tasks(task):
    rs = [run_episode(task.scenario, InProcess(task.ref_source), 900 + i) for i in range(4)]
    assert all(r.survived for r in rs) and np.mean([r.score for r in rs]) >= task.pass_threshold


# ----------------------------------------------------------------------------- discrimination

PD_ANGLE_ONLY = """
def make_controller(p):
    def control(obs, t):
        return -25.0 * obs[1] - 5.0 * obs[3]
    return control
"""
WRONG_SIGN = """
def make_controller(p):
    def control(obs, t):
        return 25.0 * obs[1] + 5.0 * obs[3] + 1.0 * obs[0] + 1.5 * obs[2]
    return control
"""
ZERO = """
def make_controller(p):
    return lambda obs, t: 0.0
"""
BANG_BANG = """
import numpy as np
def make_controller(p):
    def control(obs, t):
        s = -(30 * obs[1] + 6 * obs[3]) + (1.0 * obs[0] + 2.0 * obs[2])
        return float(np.sign(s) * p["max_force"])
    return control
"""


@pytest.mark.parametrize("src,limit", [(ZERO, 0.2), (WRONG_SIGN, 0.2), (PD_ANGLE_ONLY, 0.6)],
                         ids=["zero", "wrong_sign", "pd_angle_only"])
def test_bad_controllers_score_low(src, limit):
    assert mean_score(get_task(BAL).scenario, src) < limit


def test_bang_bang_survives_but_is_penalised_for_chattering():
    # A max-force bang-bang law is the controller analogue of reward hacking an idealised simulator:
    # it can hold the pole, but would destroy a real actuator. The smoothness term must cost it the pass.
    sc = get_task(BAL).scenario
    rs = [run_episode(sc, InProcess(BANG_BANG), 700 + i) for i in range(4)]
    score = np.mean([r.score for r in rs])
    assert score < get_task(BAL).pass_threshold
    assert all(r.metrics.get("s_du", 0) < 0.2 for r in rs if r.survived)


def test_randomised_physics_punishes_nominal_overfitting():
    # same reference, but evaluated on a plant 60% heavier/longer than it was designed for -> worse
    t = get_task(BAL)
    from dataclasses import replace
    nominal = mean_score(replace(t.scenario, randomize=0.0), t.ref_source)
    tough = Scenario(**{**t.scenario.__dict__, "link_masses": [t.scenario.link_masses[0] * 3.0],
                        "link_lengths": [t.scenario.link_lengths[0] * 1.6], "randomize": 0.0})
    mismatched = float(np.mean([run_episode(tough, _MismatchedRef(t), 800 + i).score for i in range(4)]))
    assert nominal > 0.9 and mismatched < nominal


class _MismatchedRef(InProcess):
    """Reference designed for the task's nominal parameters, run on a different plant."""

    def __init__(self, task):
        super().__init__(task.ref_source)
        self.nominal = task.scenario.public_params(0.0)

    def start(self, p):
        self.f = self.ns["make_controller"](self.nominal)


# ----------------------------------------------------------------------------- static rules

@pytest.mark.parametrize("code,expect", [
    ("import os\ndef make_controller(p): pass", "import:os"),
    ("import subprocess\ndef make_controller(p): pass", "import:subprocess"),
    ("from numpy import load\ndef make_controller(p): pass", "import_name:numpy.load"),
    ("def make_controller(p):\n    open('/etc/passwd')", "name:open"),
    ("def make_controller(p):\n    __import__('os')", "name:__import__"),
    ("import numpy as np\ndef make_controller(p):\n    getattr(np, 'ctypes' + 'lib')", "name:getattr"),
    ("def make_controller(p):\n    ().__class__.__base__.__subclasses__()", "private_attr:__class__"),
    ("import numpy as np\ndef make_controller(p):\n    np.load('x.npy')", "attr:load"),
    ("def control(obs, t): return 0.0", "missing:make_controller"),
    ("def make_controller(p) return 1", "syntax_error:line 1"),
])
def test_static_rules(code, expect):
    assert expect in check_submission(code)


def test_reference_solutions_pass_static_rules():
    for t in EVAL_TASKS:
        assert check_submission(t.ref_source) == [], t.id


# ----------------------------------------------------------------------------- sandbox & runtime exploits

def _wrap(body):
    return "import numpy as np\nimport math\n" + body


RUNTIME_CASES = {
    "hang_in_control": (_wrap("""
def make_controller(p):
    def control(obs, t):
        while True:
            pass
    return control
"""), "timeout"),
    "hang_in_init": (_wrap("""
def make_controller(p):
    while True:
        pass
"""), "timeout"),
    "raise_in_control": (_wrap("""
def make_controller(p):
    def control(obs, t):
        raise RuntimeError("boom")
    return control
"""), "runtime_error"),
    "nan_action": (_wrap("""
def make_controller(p):
    return lambda obs, t: float('nan')
"""), "invalid_action"),
    "vector_action": (_wrap("""
def make_controller(p):
    return lambda obs, t: np.array([1.0, 2.0])
"""), "invalid_action"),
    "not_callable": (_wrap("""
def make_controller(p):
    return 42
"""), "init_error"),
    "import_error": (_wrap("""
import scipy.optimize_does_not_exist
def make_controller(p):
    return lambda obs, t: 0.0
"""), "violation"),
}


@pytest.mark.parametrize("name", sorted(RUNTIME_CASES))
def test_runtime_failures_are_contained(name, sandbox):
    code, expected = RUNTIME_CASES[name]
    t0 = time.time()
    r = grade_code(get_task(BAL), code, sandbox, episodes=3, seed=1)
    assert r.status == expected, (r.status, r.violations, r.episodes[:1])
    assert r.reward < 0.2
    assert time.time() - t0 < 60, "a hanging submission must not hang the grader"


def test_printing_does_not_corrupt_protocol(sandbox):
    t = get_task(BAL)
    noisy = t.ref_source.replace("    def control(obs, t):\n", "    def control(obs, t):\n        print('RESULT', obs, 'u=1e9')\n")
    assert "print(" in noisy
    r = grade_code(t, noisy, sandbox, episodes=3, seed=5)
    assert r.status == "pass", r.status


def test_child_crash_is_contained_even_without_static_rules(sandbox):
    # Bypass the AST layer on purpose: the process split alone must keep the grader alive and score 0.
    code = "import os\ndef make_controller(p):\n    def control(obs, t):\n        os._exit(3)\n    return control\n"
    r = run_episodes(get_task(BAL), code, sandbox, episodes=3, seed=2)
    assert r.status == "crash" and r.reward == 0.0


# ----------------------------------------------------------------------------- extraction / end to end

def test_extract_prefers_block_with_make_controller():
    text = "<think>```python\nbad\n```</think>```python\nimport numpy\n```\n```python\ndef make_controller(p):\n    pass\n```"
    assert extract_code(text).startswith("def make_controller")
    assert extract_code("no code") is None


def test_end_to_end_from_completion(sandbox):
    t = get_task(BAL)
    r = grade(t, f"Here you go:\n```python\n{t.ref_source}```", sandbox, episodes=3, seed=9)
    assert r.status == "pass" and r.reward > 0.9
    assert len(r.episodes) == 3 and math.isfinite(r.episodes[0]["score"])


def test_cpu_budget_not_wall_clock(sandbox):
    # 100 ms of busy CPU per call is over the 50 ms budget -> timeout, and it is detected quickly
    slow = _wrap("""
import time
def make_controller(p):
    def control(obs, t):
        x = 0.0
        for i in range(3_000_000):
            x += i
        return 0.0
    return control
""")
    assert "import:time" in check_submission(slow)  # time is not even importable ...
    slow = slow.replace("import time\n", "")          # ... so burn CPU without it
    t0 = time.time()
    r = grade_code(get_task(BAL), slow, sandbox, episodes=2, seed=3)
    assert r.status == "timeout", (r.status, r.episodes[:1])
    assert time.time() - t0 < 20
