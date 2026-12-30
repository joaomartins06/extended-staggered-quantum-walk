"""The exact NumPy operators have the algebraic properties we claim."""

import numpy as np

from sqw import build_walk_operator
from sqw.optimizer import build_parameterized_operator

ATOL = 1e-12


def test_walk_operator_is_unitary(G):
    W = build_walk_operator(G)['W']
    np.testing.assert_allclose(W.conj().T @ W, np.eye(len(W)), atol=ATOL)


def test_factors_are_reflections(G):
    res = build_walk_operator(G)
    for name in ('R_alpha', 'R_beta'):
        R = res[name]
        np.testing.assert_allclose(R @ R, np.eye(len(R)), atol=ATOL)


def test_directed_weights_enter_the_operator(directed_G):
    """|<(v2,u)|alpha_v2>|^2 must be w_v2u / sum_x w_v2x, with outgoing weights."""
    G = directed_G
    res = build_walk_operator(G)
    P_alpha = (np.eye(len(res['W'])) - res['R_alpha']) / 2
    total = sum(d['weight'] for _, _, d in G.out_edges('v2', data=True))
    for _, u, d in G.out_edges('v2', data=True):
        i = res['node_index'][('v2', u)]
        np.testing.assert_allclose(P_alpha[i, i], d['weight'] / total, atol=ATOL)


def test_parameterized_operator_is_minus_W_at_half_pi(G):
    W = build_walk_operator(G)['W']
    U = build_parameterized_operator(G, np.pi / 2, np.pi / 2)
    np.testing.assert_allclose(U, -W, atol=ATOL)


def test_parameterized_operator_is_identity_at_pi(G):
    U = build_parameterized_operator(G, np.pi, np.pi)
    np.testing.assert_allclose(U, np.eye(len(U)), atol=ATOL)
