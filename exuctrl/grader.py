"""Grade one completion: extract -> AST rules -> load in sandbox -> run K randomised episodes -> reward.

reward = mean episode score in [0, 1].
status (first match wins):
  no_code, violation                      before anything runs
  load_error, timeout, crash              the submission could not run (reward 0 for remaining episodes)
  init_error, runtime_error, invalid_action  the controller raised / returned garbage in some episode
  fail                                    some episode ended early (fell over, left the rail, non-finite)
  pass                                    reward >= task.pass_threshold and every episode survived
  partial                                 otherwise
"""
from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass, field

import numpy as np

from .extract import extract_code
from .sandbox import Sandbox
from .scenario import ControllerError, run_episode
from .static_checks import check_submission
from .tasks import Task

FATAL = ("load_error", "timeout", "crash")
CODE_ERRORS = ("init_error", "runtime_error", "invalid_action")


@dataclass
class GradeResult:
    task_id: str
    reward: float
    status: str
    episodes: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def grade_code(task: Task, code: str | None, sandbox: Sandbox, episodes: int | None = None,
               seed: int | None = None) -> GradeResult:
    if code is None:
        return GradeResult(task.id, 0.0, "no_code", detail="no ```python block found")
    violations = check_submission(code)
    if violations:
        return GradeResult(task.id, 0.0, "violation", violations=violations)
    return run_episodes(task, code, sandbox, episodes, seed)


def run_episodes(task: Task, code: str, sandbox: Sandbox, episodes: int | None = None,
                 seed: int | None = None) -> GradeResult:
    k = episodes or task.episodes
    base = secrets.randbelow(2**31) if seed is None else seed
    eps: list[dict] = []
    try:
        ctrl = sandbox.open(code)
    except ControllerError as e:
        return GradeResult(task.id, 0.0, e.kind, detail=e.detail)
    fatal = None
    with ctrl:
        for i in range(k):
            if fatal:
                eps.append({"score": 0.0, "survived": False, "reason": fatal, "steps": 0})
                continue
            r = run_episode(task.scenario, ctrl, base + i)
            ep = {"score": r.score, "survived": r.survived, "reason": r.reason, "steps": r.steps,
                  **{k_: v for k_, v in r.metrics.items() if isinstance(v, (int, float))}}
            if r.error:
                ep["error"] = r.error
            eps.append(ep)
            if r.reason in FATAL:
                fatal = r.reason
    reward = float(np.mean([e["score"] for e in eps]))
    reasons = [e["reason"] for e in eps]
    status = next((s for s in FATAL + CODE_ERRORS if s in reasons), None)
    if status is not None:  # surface the first controller error message at the top level too
        detail = next((e["error"] for e in eps if e.get("error")), "")
        return GradeResult(task.id, reward, status, episodes=eps, detail=detail)
    if not all(e["survived"] for e in eps):
        status = "fail"
    else:
        status = "pass" if reward >= task.pass_threshold else "partial"
    return GradeResult(task.id, reward, status, episodes=eps)


def grade(task: Task, completion: str, sandbox: Sandbox, **kw) -> GradeResult:
    return grade_code(task, extract_code(completion), sandbox, **kw)


def _grade_job(args):
    task, completion, sandbox, kw = args
    return grade(task, completion, sandbox, **kw)


class ParallelGrader:
    """Grades in a pool of worker PROCESSES (Exudyn systems must not be shared between threads).

    Keep one instance alive (e.g. for the whole RL run): workers are spawned once and reused.
    """

    def __init__(self, sandbox: Sandbox, workers: int = 8):
        self.sandbox = sandbox
        self.workers = workers
        self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _ensure(self):
        if self._pool is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=mp.get_context("spawn"))
        return self._pool

    def grade(self, pairs, **kw) -> list[GradeResult]:
        if self.workers <= 1:
            return [grade(t, c, self.sandbox, **kw) for t, c in pairs]
        return list(self._ensure().map(_grade_job, [(t, c, self.sandbox, kw) for t, c in pairs]))

    def grade_each(self, items) -> list[GradeResult]:
        """items: (task, completion, kwargs) with per-item options, e.g. a seed per conversation."""
        jobs = [(t, c, self.sandbox, kw) for t, c, kw in items]
        if self.workers <= 1:
            return [_grade_job(j) for j in jobs]
        return list(self._ensure().map(_grade_job, jobs))

    def feedback(self, pairs, **kw) -> list[dict]:
        """Simulation feedback (see feedback.py) for (task, completion) pairs, in the same worker pool."""
        from .feedback import feedback_job
        jobs = [(t, c, self.sandbox, kw) for t, c in pairs]
        if self.workers <= 1:
            return [feedback_job(j) for j in jobs]
        return list(self._ensure().map(feedback_job, jobs))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None


def grade_many(pairs, sandbox: Sandbox, workers: int = 8, **kw) -> list[GradeResult]:
    with ParallelGrader(sandbox, workers) as g:
        return g.grade(pairs, **kw)
