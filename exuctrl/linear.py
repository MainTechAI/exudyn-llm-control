"""Analytic linearisation of the N-link cart-pendulum about the upright equilibrium.

Coordinates q = [x, th_1..th_N] (relative angles), absolute link angle phi_k = sum_{i<=k} th_i.
Positive angles are counter-clockwise (Exudyn Rz): the link leans towards -x.
Uniform rods: COM at L_k/2, I_k = m_k L_k^2 / 12.

    M q_dd + D q_d = K q + B u        (valid for small angles)

Used by tests and as documentation of the physics. Reference solutions in tasks/*/ref.py contain
their own copy, because a submission must be self-contained.
"""
from __future__ import annotations

import numpy as np


def upright_model(cart_mass, link_masses, link_lengths, gravity=9.81, cart_friction=0.0, joint_friction=0.0):
    m = np.asarray(link_masses, float)
    L = np.asarray(link_lengths, float)
    n = len(m)
    nq = n + 1
    A = np.tril(np.ones((n, n)))  # phi = A @ theta

    M = np.zeros((nq, nq))
    M[0, 0] += cart_mass
    for k in range(n):
        # horizontal COM velocity of link k (linearised). Exudyn Rz is counter-clockwise, so a positive
        # angle tilts the link towards -x:  x_d - sum_{j<k} L_j phi_j_d - L_k/2 phi_k_d
        jphi = np.zeros(n)
        jphi[:k] = -L[:k]
        jphi[k] = -0.5 * L[k]
        row = np.concatenate(([1.0], jphi @ A))
        M += m[k] * np.outer(row, row)
        rot = np.concatenate(([0.0], A[k]))
        M += (m[k] * L[k] ** 2 / 12.0) * np.outer(rot, rot)

    K = np.zeros((nq, nq))
    downstream = 0.0
    for s in range(n - 1, -1, -1):
        c = gravity * L[s] * (0.5 * m[s] + downstream)
        a = np.concatenate(([0.0], A[s]))
        K += c * np.outer(a, a)
        downstream += m[s]

    D = np.diag([cart_friction] + [joint_friction] * n)
    B = np.zeros((nq, 1))
    B[0, 0] = 1.0
    return M, D, K, B


def state_space(*args, **kw):
    M, D, K, B = upright_model(*args, **kw)
    nq = M.shape[0]
    Mi = np.linalg.inv(M)
    Ac = np.block([[np.zeros((nq, nq)), np.eye(nq)], [Mi @ K, -Mi @ D]])
    Bc = np.vstack([np.zeros((nq, 1)), Mi @ B])
    return Ac, Bc
