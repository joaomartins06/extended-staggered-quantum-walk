"""Small test graphs: 4 nodes, 4 edges, so 8 directed edges and 8 qubits."""

import networkx as nx
import pytest

EDGES = [('v1', 'v2'), ('v2', 'v3'), ('v2', 'v4'), ('v3', 'v4')]
FORWARD = [0.5, 2.0, 1.5, 3.0]
BACKWARD = [1.0, 0.7, 4.0, 0.2]


def unweighted_graph():
    return nx.Graph(EDGES)


def weighted_graph():
    G = nx.Graph()
    for (u, v), w in zip(EDGES, FORWARD):
        G.add_edge(u, v, weight=w)
    return G


def directed_graph():
    """Both directions are present, and w_ij differs from w_ji on every edge."""
    G = nx.DiGraph()
    for (u, v), w_uv, w_vu in zip(EDGES, FORWARD, BACKWARD):
        G.add_edge(u, v, weight=w_uv)
        G.add_edge(v, u, weight=w_vu)
    return G


@pytest.fixture(params=[unweighted_graph, weighted_graph, directed_graph],
                ids=['unweighted', 'weighted', 'directed'])
def G(request):
    return request.param()


@pytest.fixture
def directed_G():
    return directed_graph()
