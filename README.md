# Extended Staggered Quantum Walk

This repository implements a discrete-time quantum walk on weighted and directed graphs, as an exact NumPy operator and as a quantum circuit simulated with quimb. It applies the walk to community detection and to node embedding. Paper in preparation.

## What is new

The standard staggered walk [1] has one basis state per vertex. Here we first apply **clique insertion**: each vertex $v$ is replaced by a clique with one node per neighbour. Each directed edge $v \to u$ then becomes its own basis state $|v,u\rangle$. So $w_{ij}$ and $w_{ji}$ can differ, and the walk can use asymmetric weights.

## The operators

Each vertex $v$ has one state, built from its outgoing weights:

$$|\alpha_v\rangle = \frac{1}{\sqrt{\sum_x w_{vx}}} \sum_u \sqrt{w_{vu}} |v,u\rangle$$

Each edge $\lbrace v,u \rbrace$ has one state:

$$|\beta_{vu}\rangle = \frac{1}{\sqrt{2}} \left( |v,u\rangle + |u,v\rangle \right)$$

They define two reflections. One step of the walk is their product:

$$R_\alpha = I - 2\sum_v |\alpha_v\rangle\langle\alpha_v|, \qquad R_\beta = I - 2\sum_{\lbrace v,u \rbrace} |\beta_{vu}\rangle\langle\beta_{vu}|, \qquad W = R_\beta R_\alpha$$

The parameterized walk replaces each reflection by a rotation with an angle:

$$U(\theta_1, \theta_2) = e^{-i\theta_2 R_\beta} e^{-i\theta_1 R_\alpha}, \qquad e^{-i\theta R} = \cos\theta I - i \sin\theta R$$

At $(\pi/2, \pi/2)$ this is $-W$, the standard walk up to a global sign. At $(\pi, \pi)$ it is the identity, so nothing evolves. In `sqw/optimizer.py` the two reflections are called `W_alpha` and `W_beta`.

In the circuit, each directed edge is one qubit and the walker is a one-hot state. There $R_\beta$ is a set of SWAP gates, up to a global factor $-1$ per step.

## Results

| Check | Result |
|---|---|
| Circuit against exact operator, largest amplitude error (8 qubits, 10 steps) | 3.4e-15 |
| Karate club, members in the correct group | 31 of 34 |
| Karate club, quantum walk modularity | 0.3525 |
| Karate club, best Louvain modularity over 20 seeds | 0.4198 |

- The circuit error is the largest of three graphs: unweighted, weighted, and directed with asymmetric weights. The last digit depends on the library versions.
- The karate club graph is used without weights. Nodes 2 and 8 are in the wrong group. Node 11 is left alone and counts as wrong.
- Louvain [4] gives a higher modularity than the quantum walk.
- The angle optimizer starts at the standard walk $(\pi/2, \pi/2)$ and finds no improvement on this graph.
- The steps that turn walk probabilities into groups follow Rahaman and Dutta [3].

![Karate club graph with the groups found by the quantum walk](docs/img/karate_communities.png)

To print these numbers and draw the figure again, run `python docs/make_results.py`.

## Quick start

Install first, then run this from the repository root:

```python
import networkx as nx
import numpy as np
from sqw import build_walk_operator, run_walk_numpy

G = nx.DiGraph()
G.add_weighted_edges_from([('a', 'b', 1.0), ('b', 'a', 3.0),
                           ('b', 'c', 2.0), ('c', 'b', 0.5)])
walk = build_walk_operator(G)
psi0 = np.eye(len(walk['node_list']))[0]    # start on the edge a -> b
state, _ = run_walk_numpy(walk['W'], walk['clique_map'], walk['node_index'],
                          psi0, steps=2, plot_cliques=False)
for edge, p in zip(walk['node_list'], abs(state) ** 2):
    print(edge, round(p, 3))
```

A directed graph must have both directions of every edge. The weights may differ. A missing direction raises a `ValueError`.

## Structure

```text
sqw/                               core library
  graph.py                         clique insertion
  operators.py                     R_alpha, R_beta and W as NumPy matrices
  circuit.py                       gate list and quimb circuit for one step
  walk.py                          runs the walk with NumPy or quimb
  optimizer.py                     parameterized walk and angle optimizer
  utils.py                         drawing of graphs, and of circuits with Qiskit
applications/
  community_detection.py           groups from walk probabilities
  qwalkvec.py                      node embedding, after QWalkVec [2]
notebooks/
  staggered_theory.ipynb           the exact operator on a small graph
  staggered_circuit.ipynb          the circuit, checked against the operator
  community_detection.ipynb        karate club, angle scan, Louvain
  Staggered_node_embedding.ipynb   embedding with equal and directed weights
tests/                             pytest suite
docs/make_results.py               prints the results and draws the figure
```

Qiskit is only used to draw the circuit. All circuit simulation uses quimb.

## Install

Tested with Python 3.12.

```bash
git clone https://github.com/joaomartins06/extended-staggered-quantum-walk.git
cd extended-staggered-quantum-walk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
python -m pytest
```

The tests check that $W$ is unitary, that $R_\alpha$ and $R_\beta$ are reflections, and that the circuit matches the exact operator to 1e-10. They also check the parameterized walk at its two special angles, the error for one-way edges, and the karate club result.

## Limitations

- We only test small graphs. The largest has 34 nodes and 78 edges.
- Everything is a classical simulation. Nothing was run on quantum hardware.
- The circuit needs one qubit per directed edge, so an undirected graph with $m$ edges needs $2m$ qubits.
- We claim no quantum advantage.
- Community detection is compared with known groups on one graph only.
- We do not measure the quality of the node embedding.

## References

1. R. Portugal, R. A. M. Santos, T. D. Fernandes and D. N. Gonçalves, "The Staggered Quantum Walk Model", [arXiv:1505.04761](https://arxiv.org/abs/1505.04761).
2. R. Sato, S. Haruta, K. Saito and M. Kurokawa, "QWalkVec: Node Embedding by Quantum Walk", [arXiv:2408.08534](https://arxiv.org/abs/2408.08534).
3. M. S. Rahaman and S. Dutta, "Community detection in network using Szegedy quantum walk", [arXiv:2601.21152](https://arxiv.org/abs/2601.21152).
4. V. D. Blondel, J.-L. Guillaume, R. Lambiotte and E. Lefebvre, "Fast unfolding of communities in large networks", [arXiv:0803.0476](https://arxiv.org/abs/0803.0476).

## License

MIT. See [LICENSE](LICENSE).
