"""Task families and splits.

tasks/<family>/task.json:
  family, difficulty, holdout_family, pass_threshold, episodes
  base:           Scenario fields shared by every instance of the family
  generator:      ranges for procedurally generated TRAIN instances
                    "field": [lo, hi]           uniform float (rounded)
                    "field": [[lo, hi], ...]    per-link list
                    "field": {"int": [lo, hi]}  uniform integer
  test_variants:  hand-picked overrides of `base` (held out; outside or at the edge of the generator)
tasks/<family>/ref.py: reference solution; must reach pass_threshold on every instance.

Splits:
  train     generated instances of non-holdout families   id: <family>/g<seed>
  test      test_variants of non-holdout families           id: <family>/t<i>
  test_ood  test_variants of holdout families (never trained on)
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .scenario import Scenario

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "tasks"
_SC_FIELDS = {f.name for f in fields(Scenario)}


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    split: str
    difficulty: int
    scenario: Scenario
    pass_threshold: float
    episodes: int
    ref_source: str


def _scenario(base: dict, overrides: dict) -> Scenario:
    d = {**base, **overrides}
    unknown = set(d) - _SC_FIELDS
    if unknown:
        raise KeyError(f"unknown scenario fields: {unknown}")
    return Scenario(**d)


def _sample(spec, rng: random.Random):
    if isinstance(spec, dict) and "int" in spec:
        lo, hi = spec["int"]
        return rng.randint(lo, hi)
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return [_sample(s, rng) for s in spec]
    lo, hi = spec
    return round(rng.uniform(lo, hi), 2)


def _meta(fam_dir: Path) -> dict:
    return json.loads((fam_dir / "task.json").read_text(encoding="utf-8"))


def family_tasks(fam_dir: Path, n_generated: int = 100, gen_seed: int = 0) -> list[Task]:
    meta = _meta(fam_dir)
    ref = (fam_dir / "ref.py").read_text(encoding="utf-8")
    fam = meta["family"]
    common = dict(family=fam, difficulty=int(meta.get("difficulty", 1)),
                  pass_threshold=float(meta.get("pass_threshold", 0.85)), episodes=int(meta.get("episodes", 8)),
                  ref_source=ref)
    holdout = bool(meta.get("holdout_family", False))
    out = []
    for i, ov in enumerate(meta.get("test_variants", [])):
        out.append(Task(id=f"{fam}/t{i}", split="test_ood" if holdout else "test",
                        scenario=_scenario(meta["base"], ov), **common))
    if not holdout and meta.get("generator"):
        for g in range(n_generated):
            rng = random.Random(f"{fam}:{gen_seed}:{g}")
            ov = {k: _sample(spec, rng) for k, spec in meta["generator"].items()}
            out.append(Task(id=f"{fam}/g{g}", split="train", scenario=_scenario(meta["base"], ov), **common))
    return out


def load_tasks(split=None, families=None, n_generated: int = 100, gen_seed: int = 0,
               tasks_dir: Path = TASKS_DIR) -> list[Task]:
    if isinstance(split, str):
        split = [split]
    out = []
    for d in sorted(p for p in tasks_dir.iterdir() if (p / "task.json").exists()):
        for t in family_tasks(d, n_generated, gen_seed):
            if split and t.split not in split:
                continue
            if families and t.family not in families:
                continue
            out.append(t)
    return out


def get_task(task_id: str, n_generated: int = 100, gen_seed: int = 0, tasks_dir: Path = TASKS_DIR) -> Task:
    fam = task_id.split("/")[0]
    for t in family_tasks(tasks_dir / fam, max(n_generated, int(task_id.split("/g")[-1]) + 1)
                          if "/g" in task_id else 0, gen_seed):
        if t.id == task_id:
            return t
    raise KeyError(task_id)


def with_overrides(task: Task, **kw) -> Task:
    return replace(task, scenario=replace(task.scenario, **kw))
