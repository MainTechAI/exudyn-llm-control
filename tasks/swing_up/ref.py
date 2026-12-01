import math

import numpy as np
from scipy.linalg import solve_continuous_are


def make_controller(p):
    mc, m, L, g = p["cart_mass"], p["link_masses"][0], p["link_lengths"][0], p["gravity"]
    fmax, target, xlim = p["max_force"], p["target_x"], p["cart_limit"]
    lc = 0.5 * L
    J = m * L * L / 3.0  # rod about the pivot

    # LQR for the catch phase (single uniform rod, positive angle leans towards -x)
    M = np.array([[mc + m, -m * lc], [-m * lc, J]])
    Kg = np.array([[0.0, 0.0], [0.0, m * g * lc]])
    Mi = np.linalg.inv(M)
    Ac = np.block([[np.zeros((2, 2)), np.eye(2)], [Mi @ Kg, np.zeros((2, 2))]])
    Bc = np.vstack([np.zeros((2, 1)), Mi[:, :1]])
    Q = np.diag([10.0, 100.0, 1.0, 1.0])
    R = np.array([[0.5]])
    K = np.linalg.solve(R, Bc.T @ solve_continuous_are(Ac, Bc, Q, R))[0]

    state = {"catch": False}

    def control(obs, t):
        x, th, xd, thd = obs
        phi = (th + math.pi) % (2 * math.pi) - math.pi
        if abs(phi) < 0.5 and abs(thd) < 5.0:
            state["catch"] = True
        if state["catch"] and abs(phi) > 0.8:
            state["catch"] = False
        if state["catch"]:
            e = np.array([x - target, phi, xd, thd])
            return float(np.clip(-K @ e, -fmax, fmax))
        # energy pumping: E = 0 upright, -2 m g lc hanging.  dE/dt = m lc a thd cos(phi)
        # aim slightly above the nominal upright energy: the real masses/lengths are uncertain
        E = 0.5 * J * thd * thd + m * g * lc * (math.cos(phi) - 1.0)
        s = thd * math.cos(phi)
        a = 1.0 * (0.25 * m * g * lc - E) / (m * g * lc) * (1.0 if s >= 0 else -1.0) * g
        a = max(-5.0, min(5.0, a))
        a -= 1.0 * (x - target) + 1.0 * xd          # keep the cart near the centre
        return float(np.clip((mc + m) * a, -fmax, fmax))

    return control
