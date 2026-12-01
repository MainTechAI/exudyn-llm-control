import numpy as np
from scipy.linalg import expm, solve_discrete_are


def _upright_model(p):
    m = np.asarray(p["link_masses"], float)
    L = np.asarray(p["link_lengths"], float)
    n = len(m)
    nq = n + 1
    A = np.tril(np.ones((n, n)))
    M = np.zeros((nq, nq))
    M[0, 0] = p["cart_mass"]
    for k in range(n):
        jphi = np.zeros(n)
        jphi[:k] = -L[:k]          # positive angle = counter-clockwise = leaning towards -x
        jphi[k] = -0.5 * L[k]
        row = np.concatenate(([1.0], jphi @ A))
        M += m[k] * np.outer(row, row)
        rot = np.concatenate(([0.0], A[k]))
        M += (m[k] * L[k] ** 2 / 12.0) * np.outer(rot, rot)
    K = np.zeros((nq, nq))
    down = 0.0
    for s in range(n - 1, -1, -1):
        a = np.concatenate(([0.0], A[s]))
        K += p["gravity"] * L[s] * (0.5 * m[s] + down) * np.outer(a, a)
        down += m[s]
    Mi = np.linalg.inv(M)
    Ac = np.block([[np.zeros((nq, nq)), np.eye(nq)], [Mi @ K, np.zeros((nq, nq))]])
    Bc = np.vstack([np.zeros((nq, 1)), Mi[:, :1]])
    return Ac, Bc


def make_controller(p):
    n, dt, d = p["n_links"], p["dt"], int(p.get("latency_steps", 0))
    Ac, Bc = _upright_model(p)
    nx = Ac.shape[0]
    E = expm(np.block([[Ac, Bc], [np.zeros((1, nx + 1))]]) * dt)   # zero-order-hold discretisation
    Ad, Bd = E[:nx, :nx], E[:nx, nx:]
    Q = np.diag([10.0] + [100.0] * n + [1.0] + [1.0] * n) * dt
    R = np.array([[1.0]]) * dt
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)[0]
    target, fmax = p["target_x"], p["max_force"]
    pending = [0.0] * d          # commands already sent but not yet applied
    filt = {"v": None}

    def control(obs, t):
        e = np.array(obs, float)
        e[0] -= target
        e[1:n + 1] = (e[1:n + 1] + np.pi) % (2 * np.pi) - np.pi
        # light low-pass on the measured velocities (sensor noise)
        if filt["v"] is None:
            filt["v"] = e[n + 1:].copy()
        filt["v"] = 0.6 * filt["v"] + 0.4 * e[n + 1:]
        e[n + 1:] = filt["v"]
        # predict the state at the time our command takes effect (Smith-predictor idea)
        for u_old in pending:
            e = Ad @ e + Bd[:, 0] * u_old
        u = float(np.clip(-K @ e, -fmax, fmax))
        if d:
            pending.append(u)
            pending.pop(0)
        return u

    return control
