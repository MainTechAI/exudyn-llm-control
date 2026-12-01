import numpy as np
from scipy.linalg import solve_continuous_are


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
    n = p["n_links"]
    Ac, Bc = _upright_model(p)
    Q = np.diag([10.0] + [100.0] * n + [1.0] + [1.0] * n)
    R = np.array([[0.5 if n == 1 else 0.1]])
    P = solve_continuous_are(Ac, Bc, Q, R)
    K = np.linalg.solve(R, Bc.T @ P)[0]
    target = p["target_x"]
    fmax = p["max_force"]

    def control(obs, t):
        e = np.array(obs, float)
        e[0] -= target
        e[1:n + 1] = (e[1:n + 1] + np.pi) % (2 * np.pi) - np.pi
        return float(np.clip(-K @ e, -fmax, fmax))

    return control
