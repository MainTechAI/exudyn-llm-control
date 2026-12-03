"""Prompt construction from a Scenario. Changing wording changes the benchmark: version it."""
from __future__ import annotations

import math

from .tasks import Task

PROMPT_VERSION = "1"

SYSTEM_PROMPT = (
    "You are an expert control engineer. You write controllers in Python for physical systems that are "
    "simulated with a multibody dynamics engine. Think about the physics, the sign conventions and the "
    "robustness to model error before writing code. Answer with exactly one ```python code block that "
    "defines make_controller(p)."
)

_N_WORD = {1: "single", 2: "double", 3: "triple"}


def _fmt(v: float) -> str:
    return f"{v:g}"


def user_message(task: Task) -> str:
    s = task.scenario
    n = s.n_links
    links = "\n".join(f"  - link {i + 1}: mass {_fmt(m)} kg, length {_fmt(L)} m"
                      for i, (m, L) in enumerate(zip(s.link_masses, s.link_lengths)))
    friction = (", and there is small unmodelled viscous friction in the cart and the joints"
                if (s.cart_friction or s.joint_friction) else "")
    latency = (f". The actuator has a delay: the force you return is applied {s.latency_steps} control "
               f"period{'s' if s.latency_steps > 1 else ''} later" if s.latency_steps else "")
    pushes = (f"\nDisturbances: random short horizontal pushes of up to {_fmt(s.push_force)} N hit the tip of "
              f"the last link." if s.push_prob > 0 and s.push_force > 0 else "")
    ic = (f"near upright: angles within +-{_fmt(round(math.degrees(s.ic_angle), 1))} deg, cart within "
          f"+-{_fmt(s.ic_x)} m, small velocities")

    if s.kind == "swing_up":
        objective = (f"The pendulum starts hanging straight down (th_1 close to +-pi, almost at rest, cart near 0). "
                     f"Swing it up and balance it upright with the cart near x = p['target_x']. Angles are not "
                     f"wrapped: th_1 keeps counting full turns.")
        failure = f"|x| > {_fmt(s.cart_limit)} m or a non-finite state"
        scoring = (f"during the last 40% of the {_fmt(s.horizon)} s episode every link must stay within "
                   f"+-{_fmt(s.upright_deg)} deg of upright; the cart should be near the target and the force "
                   f"smooth (chattering is penalised). Partial credit for swinging high.")
    else:
        if s.kind == "track":
            lo, hi = s.target_range
            objective = (f"Starting {ic}, keep every link upright and move the cart to x = p['target_x']. The target "
                         f"is different in every episode, between {_fmt(lo)} and {_fmt(hi)} m.")
        else:
            objective = f"Starting {ic}, keep every link upright and hold the cart at x = p['target_x'] (0 here)."
        failure = (f"|x| > {_fmt(s.cart_limit)} m, any |th_i| > {_fmt(s.angle_limit_deg)} deg, "
                   f"or a non-finite state")
        scoring = (f"survive the full {_fmt(s.horizon)} s. Over the second half, the score uses the RMS cart "
                   f"position error (tolerance {_fmt(s.x_tol)} m), the RMS link angle (tolerance "
                   f"{_fmt(s.angle_tol_deg)} deg) and the smoothness of u (chattering is penalised).")

    return f"""Write a feedback controller for a cart with an inverted {_N_WORD.get(n, f'{n}-link')} pendulum, simulated in the Exudyn multibody framework.

Plant (nominal values; in every episode each real mass and length differs randomly by up to +-{_fmt(round(100 * s.randomize))}%{friction}):
- cart: mass {_fmt(s.cart_mass)} kg on a horizontal rail, driven by a horizontal force u in N, |u| <= {_fmt(s.max_force)} N (larger commands are clipped)
- {n} link{'s' if n > 1 else ''}: uniform slender rods (centre of mass at mid-length), joined in series by revolute joints, link 1 hinged on the cart:
{links}
- gravity {_fmt(s.gravity)} m/s^2, downwards{pushes}

Observation obs (numpy array of length {2 * n + 2}, with small sensor noise): [x, {', '.join(f'th_{i + 1}' for i in range(n))}, x_dot, {', '.join(f'th_dot_{i + 1}' for i in range(n))}]
- x: cart position in m, positive to the right
- th_1: angle of link 1 from the vertical{'; th_i: angle of link i relative to link i-1' if n > 1 else ''} (radians)
- 0 means upright. Angles are positive counter-clockwise, so a POSITIVE angle means the link leans towards NEGATIVE x.

Control loop: control(obs, t) is called every dt = {_fmt(s.dt)} s and its output is held constant for dt{latency}.

Task: {objective}
The episode fails on {failure}.
Scoring: {scoring} Each answer is tested on several episodes with randomised physics, initial states and sensor noise.

Implement:
```python
def make_controller(p):
    # p: dict of NOMINAL parameters: n_links, cart_mass, link_masses (list), link_lengths (list),
    #    gravity, max_force, dt, cart_limit, target_x, latency_steps
    ...
    return control  # control(obs: numpy array, t: float) -> float, the cart force in N
```
Rules: you may import only numpy, scipy (linalg, signal) and math. No file, network or process access. make_controller may take up to 2 s; each control call must return within a few milliseconds."""


FEEDBACK_PROMPT_VERSION = "1"   # wording of the multi-turn feedback message (see feedback_message)


def feedback_message(feedback_text: str) -> str:
    """User turn that returns simulation feedback in multi-turn evaluation. The first turn of a multi-turn
    conversation is exactly build_messages(task), so turn 1 is the single-turn benchmark."""
    return ("Your controller was run in the simulator on a test episode:\n\n" + feedback_text + "\n\n"
            "The final evaluation uses new episodes with randomised physics, initial states, noise and disturbances, "
            "so the controller has to be robust, not tuned to this single run. Improve it if needed. Answer with "
            "exactly one complete ```python code block that defines make_controller(p).")


def build_messages(task: Task) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(task)}]
