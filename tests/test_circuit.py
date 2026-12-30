"""The quimb circuit reproduces the exact NumPy walk."""

import numpy as np
import pytest

from sqw import (build_gate_list, build_walk_operator, run_walk_numpy,
                 run_walk_quimb)


@pytest.mark.parametrize('steps', [1, 10])
def test_circuit_matches_exact_operator(G, steps):
    res = build_walk_operator(G)
    nodes, index = res['node_list'], res['node_index']
    layout = build_gate_list(G)
    assert layout['num_qubits'] == len(nodes) == 8

    # every basis state is populated, with different moduli and phases
    k = np.arange(len(nodes))
    psi0 = (k + 1) * np.exp(1j * k)
    psi0 /= np.linalg.norm(psi0)

    exact, _ = run_walk_numpy(res['W'], res['clique_map'], index, psi0,
                              steps=steps, plot_cliques=False)
    amps, _ = run_walk_quimb(layout['gates'], layout['num_qubits'],
                             layout['index_of'], res['clique_map'],
                             dict(zip(nodes, psi0)), steps=steps,
                             plot_cliques=False)
    circuit = np.array([amps[n] for n in nodes])

    # the SWAP form of W_beta is -R_beta, so each step adds a factor -1
    np.testing.assert_allclose((-1) ** steps * circuit, exact, rtol=0, atol=1e-10)
