"""Simulation feedback for multi-turn evaluation (TRUSTED grader code).

A submission is run on a TEST plant and the outcome is summarised as text the model can act on, the way an
engineer would look at a simulation run before handing in a controller.

Design rules
  * Facts, not advice. The feedback reports what happened (outcome, when and why an episode ended, error
    messages, the score components with their tolerances, a short trajectory table). It never says how to fix
    the controller: diagnosing the cause is the model's job, and the benchmark measures that.
  * No leak of the scored episodes. The test plant is the NOMINAL plant from the prompt (no mass/length
    randomisation) with its own fixed seeds; scored episodes randomise the physics and use other seeds, and
    their results are never shown to the model.
  * Same untrusted-code boundary as grading: the controller runs in the sandboxed child process.
  * Bounded size: about 1-2 KB of text, so several turns fit into the context.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .scenario import ControllerError, Scenario, run_episode
from .static_checks import check_submission
from .tasks import Task

FEEDBACK_VERSION = "1"
FEEDBACK_SEED = 1_000_003       # test-episode seeds: FEEDBACK_SEED + i, never used for scoring
TABLE_ROWS = 11                 # rows in the trajectory table
_FATAL = ("load_error", "timeout", "crash")


def feedback_scenario(task: Task) -> Scenario:
    """The test plant: as stated in the prompt (randomize = 0); noise, delay, friction, pushes unchanged."""
    return replace(task.scenario, randomize=0.0)


# ----------------------------------------------------------------------------- running

def run_feedback(task: Task, code: str | None, sandbox, episodes: int = 1, seed: int = FEEDBACK_SEED) -> dict:
    """Run `code` on the test plant. Returns a JSON-serialisable dict (status, error, per-episode summaries)."""
    if code is None:
        return {"status": "no_code", "episodes": []}
    violations = check_submission(code)
    if violations:
        return {"status": "violation", "violations": violations, "episodes": []}
    sc = feedback_scenario(task)
    try:
        ctrl = sandbox.open(code)
    except ControllerError as e:
        return {"status": e.kind, "error": str(e.detail)[:400], "episodes": []}
    eps = []
    with ctrl:
        for i in range(episodes):
            r = run_episode(sc, ctrl, seed + i, record=True)
            eps.append(_episode_summary(sc, r))
            if r.reason in _FATAL:
                break
    reasons = [e["reason"] for e in eps]
    status = next((s for s in _FATAL + ("init_error", "runtime_error", "invalid_action") if s in reasons), None)
    if status is None:
        status = "survived" if all(e["survived"] for e in eps) else "failed"
    return {"status": status, "episodes": eps}


def _episode_summary(sc: Scenario, r) -> dict:
    tr = r.trace or {"t": [], "x": [], "angles_deg": [], "u": []}
    u = np.asarray(tr["u"], float)
    out = {
        "reason": r.reason, "survived": bool(r.survived), "steps": int(r.steps),
        "t_end": round(r.steps * sc.dt, 3), "score": round(float(r.score), 4),
        "target_x": float(r.metrics.get("target_x", 0.0)), "error": r.error,
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.metrics.items()
                    if k not in ("steps", "target_x")},
    }
    if sc.kind == "swing_up" and "height" not in out["metrics"] and tr["angles_deg"]:
        # the scorer only stores the height for episodes that ran to the end; recompute it from the trajectory
        th1 = np.radians([a[0] for a in tr["angles_deg"]])
        out["metrics"]["height"] = round(float(np.max((1.0 + np.cos(th1)) / 2.0)), 4)
    if len(u):
        out["force"] = {"rms": round(float(np.sqrt(np.mean(u ** 2))), 3),
                        "saturated_frac": round(float(np.mean(np.abs(u) >= 0.999 * sc.max_force)), 3)}
        if r.reason in ("angle_limit", "cart_limit"):
            out["at_end"] = {"x": round(tr["x"][-1], 4), "angles_deg": [round(a, 2) for a in tr["angles_deg"][-1]],
                             "u": round(float(u[-1]), 3)}
    out["table"] = _table(tr)
    return out


def _table(tr: dict) -> list[list[float]]:
    """About TABLE_ROWS rows evenly spread over the simulated time (dense when the episode ended early)."""
    n = len(tr["t"])
    if n == 0:
        return []
    idx = sorted(set(np.linspace(0, n - 1, min(TABLE_ROWS, n)).round().astype(int).tolist()))
    return [[round(tr["t"][i], 2), round(tr["x"][i], 3), *[round(a, 2) for a in tr["angles_deg"][i]],
             round(tr["u"][i], 2)] for i in idx]


# ----------------------------------------------------------------------------- formatting

_END = {
    "angle_limit": "a link angle exceeded the {lim:g} deg limit",
    "cart_limit": "the cart left the rail (|x| > {cart:g} m)",
    "non_finite": "the simulation state became non-finite",
}


def format_feedback(task: Task, fb: dict) -> str:
    """Plain-text summary of a feedback run (facts only)."""
    sc = feedback_scenario(task)
    st = fb["status"]
    if st == "no_code":
        return "No ```python code block defining make_controller(p) was found in your answer, so nothing was run."
    if st == "violation":
        return "The code was not run: " + "; ".join(_violation_text(v) for v in fb.get("violations", [])) + "."
    if st in ("load_error", "timeout", "crash") and not fb["episodes"]:
        return f"The code could not be loaded or started ({st}): {fb.get('error', '')}"

    lines = [f"Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the "
             f"evaluation plants differ by up to +-{round(100 * task.scenario.randomize)}%), with the task's sensor "
             f"noise{', actuator delay' if sc.latency_steps else ''}{', pushes' if sc.push_prob > 0 else ''}. "
             f"{len(fb['episodes'])} episode{'s' if len(fb['episodes']) != 1 else ''} of {sc.horizon:g} s."]
    for i, e in enumerate(fb["episodes"]):
        lines.append("")
        head = f"Episode {i + 1}" + (f" (target x = {e['target_x']:+.2f} m)" if sc.kind == "track" else "") + ": "
        lines.append(head + _outcome(sc, e))
        if e.get("force"):
            lines.append(f"Force u: RMS {e['force']['rms']:.2f} N, at the +-{sc.max_force:g} N limit "
                         f"{100 * e['force']['saturated_frac']:.0f}% of the time.")
        if e.get("at_end"):
            a = e["at_end"]
            lines.append(f"At the end: x = {a['x']:+.3f} m, angles = "
                         f"{', '.join(f'{v:+.1f}' for v in a['angles_deg'])} deg, last u = {a['u']:+.2f} N.")
        if e.get("table"):
            lines.append(_format_table(sc, e["table"]))
    return "\n".join(lines)


def _outcome(sc: Scenario, e: dict) -> str:
    reason, m = e["reason"], e["metrics"]
    if reason in ("init_error",):
        return f"make_controller(p) raised {e['error'] or 'an error'}"
    if reason == "runtime_error":
        return f"control(obs, t) raised at t = {e['t_end']:.2f} s: {e['error'] or 'an error'}"
    if reason == "invalid_action":
        return f"control(obs, t) returned an invalid value at t = {e['t_end']:.2f} s: {e['error']}"
    if reason in ("timeout", "crash", "load_error"):
        return f"stopped ({reason}) at t = {e['t_end']:.2f} s: {e['error']}"

    if sc.kind == "swing_up":
        s = (f"{'kept running for' if reason == 'horizon' else 'ended early at'} t = {e['t_end']:.2f} s"
             + ("" if reason == "horizon" else f" because {_END.get(reason, reason).format(lim=sc.angle_limit_deg, cart=sc.cart_limit)}")
             + f". Best height of link 1 tip: {m.get('height', 0):.2f} (0 = hanging, 1 = upright)")
        if "up_frac" in m:
            s += (f"; upright (every link within {sc.upright_deg:g} deg) during {100 * m['up_frac']:.0f}% of the last "
                  f"40% of the episode; cart score {m.get('s_x', 0):.2f}, smoothness score {m.get('s_du', 0):.2f}")
        return s + f". Episode score {e['score']:.2f}."

    if reason != "horizon":
        return (f"FAILED at t = {e['t_end']:.2f} s: "
                f"{_END.get(reason, reason).format(lim=sc.angle_limit_deg, cart=sc.cart_limit)}. "
                f"Episode score {e['score']:.2f} (a failed episode scores 0.3 x the fraction of time survived).")
    du_tol = sc.du_tol * sc.max_force
    return (f"survived the full {sc.horizon:g} s. Episode score {e['score']:.2f}. Over the second half: "
            f"RMS cart position error {m['rms_x']:.3f} m (tolerance {sc.x_tol:g} m) -> cart score {m['s_x']:.2f}; "
            f"RMS link angle {m['rms_angle_deg']:.2f} deg (tolerance {sc.angle_tol_deg:g} deg) -> angle score "
            f"{m['s_angle']:.2f}; RMS change of u between steps {m['rms_du']:.2f} N (tolerance {du_tol:g} N) -> "
            f"smoothness score {m['s_du']:.2f}.")


def _format_table(sc: Scenario, rows: list[list[float]]) -> str:
    n = sc.n_links
    head = ["t [s]", "x [m]", *[f"th_{i + 1} [deg]" for i in range(n)], "u [N]"]
    fmt = lambda r: [f"{r[0]:.2f}", f"{r[1]:+.3f}", *[f"{v:+.2f}" for v in r[2:2 + n]], f"{r[-1]:+.2f}"]
    body = [fmt(r) for r in rows]
    w = [max(len(head[j]), *(len(b[j]) for b in body)) for j in range(len(head))]
    angles = ("th_1 from the vertical" if n == 1 else "th_1 from the vertical, th_i relative to link i-1")
    out = [f"Trajectory (true state, u = commanded force; {angles}; positive angle = leaning towards -x):",
           "  " + "  ".join(h.rjust(w[j]) for j, h in enumerate(head))]
    out += ["  " + "  ".join(c.rjust(w[j]) for j, c in enumerate(b)) for b in body]
    return "\n".join(out)


def _violation_text(v: str) -> str:
    kind, _, what = v.partition(":")
    return {
        "syntax_error": f"syntax error ({what})",
        "missing": "no top-level function make_controller(p) is defined",
        "import": f"import of '{what}' is not allowed (allowed: numpy, scipy.linalg, scipy.signal, math)",
        "import_name": f"importing '{what}' is not allowed",
        "name": f"use of '{what}' is not allowed",
        "attr": f"use of the attribute '.{what}' is not allowed",
        "private_attr": f"access to the private attribute '.{what}' is not allowed",
    }.get(kind, v)


def feedback_job(args):
    """Process-pool entry point: (task, completion, sandbox, kwargs) -> feedback dict."""
    from .extract import extract_code
    task, completion, sandbox, kw = args
    return run_feedback(task, extract_code(completion), sandbox, **kw)
