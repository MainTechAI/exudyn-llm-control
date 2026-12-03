"""Scenario definition, episode simulation and scoring (TRUSTED grader code).

An episode:
  1. sample true physics (nominal scaled by U(1-r, 1+r)), initial state, target, disturbances
  2. controller = make_controller(nominal_params)      <- submission code, sees NOMINAL params only
  3. every control period: obs = true state + sensor noise -> u = controller(obs, t)
     u is clipped to +-max_force, optionally delayed by `latency_steps`, then held for dt
  4. terminate on non-finite state, cart limit, or (balance/track) angle limit
  5. score in [0, 1] (see score_episode)

`Controller` is any object with  .start(params) -> None  and  .act(obs, t) -> float.
The grader passes a proxy to a sandboxed child process; tests may pass an in-process object.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .sim import PendulumSim, Physics


class ControllerError(Exception):
    """Raised by a controller proxy: kind in {init_error, runtime_error, timeout, invalid_action}."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass
class Scenario:
    kind: str = "balance"              # balance | track | swing_up
    cart_mass: float = 1.0
    link_masses: list = field(default_factory=lambda: [0.1])
    link_lengths: list = field(default_factory=lambda: [1.0])
    gravity: float = 9.81
    max_force: float = 12.0
    dt: float = 0.02
    substeps: int = 4
    horizon: float = 10.0
    cart_limit: float = 1.8
    angle_limit_deg: float = 30.0      # balance/track only
    randomize: float = 0.2             # relative mass/length randomisation of the TRUE plant
    cart_friction: float = 0.0         # true plant, unmodelled in the prompt unless stated
    joint_friction: float = 0.0
    ic_x: float = 0.1                  # initial state ranges: U(-v, v)
    ic_angle: float = 0.1
    ic_xd: float = 0.1
    ic_angd: float = 0.1
    ic_hanging: bool = False           # swing-up: first link starts near pi
    target_range: list = field(default_factory=lambda: [0.0, 0.0])  # target x ~ U(lo, hi) per episode
    noise_x: float = 0.001
    noise_angle: float = 0.002
    noise_xd: float = 0.01
    noise_angd: float = 0.02
    latency_steps: int = 0
    push_prob: float = 0.0             # per control step probability of a tip push
    push_force: float = 0.0            # |push| ~ U(0.5, 1) * push_force, random sign, one step long
    x_tol: float = 0.1                 # scoring tolerances
    angle_tol_deg: float = 2.0
    du_tol: float = 0.1                # fraction of max_force
    upright_deg: float = 10.0          # swing-up: "up" means every absolute link angle within this

    @property
    def n_links(self) -> int:
        return len(self.link_masses)

    def nominal_physics(self) -> Physics:
        return Physics(self.cart_mass, list(self.link_masses), list(self.link_lengths), self.gravity,
                       self.cart_friction, self.joint_friction)

    def public_params(self, target_x: float) -> dict:
        """What the controller is told (nominal values only)."""
        return {
            "n_links": self.n_links, "cart_mass": self.cart_mass, "link_masses": list(self.link_masses),
            "link_lengths": list(self.link_lengths), "gravity": self.gravity, "max_force": self.max_force,
            "dt": self.dt, "cart_limit": self.cart_limit, "target_x": float(target_x),
            "latency_steps": int(self.latency_steps),
        }


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class EpisodeResult:
    score: float
    survived: bool
    reason: str               # horizon | cart_limit | angle_limit | non_finite | <controller error kind>
    steps: int
    metrics: dict
    error: str = ""           # controller exception text when reason is a controller error kind
    trace: dict | None = None  # only with run_episode(record=True): per control step t, x, link angles (deg), u


def run_episode(sc: Scenario, controller, seed: int, record: bool = False) -> EpisodeResult:
    """Simulate one episode. record=True also returns the trajectory (for feedback); it does not change the
    simulation, the random draws or the score."""
    rng = np.random.default_rng(seed)
    n, nq = sc.n_links, sc.n_links + 1
    phys = sc.nominal_physics().scaled(rng, sc.randomize)
    sim = PendulumSim(phys, sc.dt, sc.substeps)

    q = np.concatenate(([rng.uniform(-sc.ic_x, sc.ic_x)], rng.uniform(-sc.ic_angle, sc.ic_angle, n)))
    if sc.ic_hanging:
        q[1] += math.pi
    qt = np.concatenate(([rng.uniform(-sc.ic_xd, sc.ic_xd)], rng.uniform(-sc.ic_angd, sc.ic_angd, n)))
    state = sim.reset(np.concatenate((q, qt)))
    target = float(rng.uniform(*sc.target_range))
    noise = np.array([sc.noise_x] + [sc.noise_angle] * n + [sc.noise_xd] + [sc.noise_angd] * n)

    steps = int(round(sc.horizon / sc.dt))
    log_x, log_ang, log_absang, log_u = [], [], [], []
    trace = {"t": [], "x": [], "angles_deg": [], "u": []} if record else None
    queue = [0.0] * sc.latency_steps
    reason = "horizon"
    try:
        controller.start(sc.public_params(target))
        for k in range(steps):
            obs = state + noise * rng.standard_normal(state.shape)
            u = controller.act(obs, k * sc.dt)
            if not isinstance(u, float) or not math.isfinite(u):
                raise ControllerError("invalid_action", repr(u))
            u = float(np.clip(u, -sc.max_force, sc.max_force))
            queue.append(u)
            u_applied = queue.pop(0)
            push = 0.0
            if sc.push_prob > 0 and rng.random() < sc.push_prob:
                push = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0) * sc.push_force)
            state = sim.step(u_applied, push)
            log_u.append(u)
            if not np.all(np.isfinite(state)):
                reason = "non_finite"
                break
            x, ang = state[0], state[1:nq]
            absang = wrap(np.cumsum(ang))
            if trace is not None:   # state at the end of this control period, and the force commanded for it
                trace["t"].append(round((k + 1) * sc.dt, 6))
                trace["x"].append(float(x))
                trace["angles_deg"].append([float(v) for v in np.degrees(wrap(ang))])
                trace["u"].append(u)
            log_x.append(x)
            log_ang.append(float(np.max(np.abs(wrap(ang)))))
            log_absang.append(float(np.max(np.abs(absang))))
            if abs(x) > sc.cart_limit:
                reason = "cart_limit"
                break
            if sc.kind != "swing_up" and np.max(np.abs(ang)) > math.radians(sc.angle_limit_deg):
                reason = "angle_limit"
                break
    except ControllerError as e:
        reason = e.kind
        error = str(e.detail)[:300]   # the exception text, e.g. "UnboundLocalError: ..." (kept for reports)
    else:
        error = ""
    res = score_episode(sc, reason, steps, np.array(log_x), np.array(log_ang), np.array(log_absang),
                        np.array(log_u), target)
    res.error = error
    res.trace = trace
    return res


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def score_episode(sc, reason, steps, xs, angs, absangs, us, target) -> EpisodeResult:
    done = len(xs)
    survived = reason == "horizon"
    m = {"steps": done, "target_x": target}
    if done == 0:
        return EpisodeResult(0.0, False, reason, 0, m)

    if sc.kind == "swing_up":
        # partial credit for energy: best height of the first link tip (0 hanging, 1 upright)
        height = float(np.max((1.0 + np.cos(absangs)) / 2.0)) if done else 0.0
        if reason not in ("horizon",):
            return EpisodeResult(0.2 * height * done / steps, False, reason, done, m)
        win = slice(int(0.6 * steps), steps)
        up = absangs[win] < math.radians(sc.upright_deg)
        up_frac = float(np.mean(up))
        s_x = _clip01(1 - np.sqrt(np.mean((xs[win] - target) ** 2)) / (3 * sc.x_tol))
        s_du = _clip01(1 - np.sqrt(np.mean(np.diff(us[win]) ** 2)) / (sc.du_tol * sc.max_force))
        score = 0.2 * height + 0.8 * up_frac * (0.75 + 0.125 * s_x + 0.125 * s_du)
        m.update(height=height, up_frac=up_frac, s_x=s_x, s_du=s_du)
        return EpisodeResult(_clip01(score), up_frac > 0.95, reason, done, m)

    if not survived:
        return EpisodeResult(0.3 * done / steps, False, reason, done, m)
    win = slice(steps // 2, steps)
    rms_x = float(np.sqrt(np.mean((xs[win] - target) ** 2)))
    rms_a = float(np.sqrt(np.mean(angs[win] ** 2)))
    rms_du = float(np.sqrt(np.mean(np.diff(us[win]) ** 2)))
    s_x = _clip01(1 - rms_x / sc.x_tol)
    s_a = _clip01(1 - rms_a / math.radians(sc.angle_tol_deg))
    s_du = _clip01(1 - rms_du / (sc.du_tol * sc.max_force))
    quality = 0.4 * s_x + 0.4 * s_a + 0.2 * s_du
    m.update(rms_x=rms_x, rms_angle_deg=math.degrees(rms_a), rms_du=rms_du, s_x=s_x, s_angle=s_a, s_du=s_du)
    return EpisodeResult(0.5 + 0.5 * quality, True, reason, done, m)
