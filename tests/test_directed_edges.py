"""A DiGraph must have both directions of every edge."""

import networkx as nx
import pytest

from sqw import build_gate_list, build_hgraph, build_walk_operator


# Before the check, the result depended on the node names: ('a', 'b') silently
# added a hidden node (b, a), and ('b', 'a') failed with a KeyError.
@pytest.mark.parametrize('edge', [('a', 'b'), ('b', 'a')])
@pytest.mark.parametrize('build', [build_hgraph, build_walk_operator, build_gate_list])
def test_one_way_edge_is_rejected(build, edge):
    G = nx.DiGraph([edge])
    with pytest.raises(ValueError, match='both directions are required'):
        build(G)


def test_two_way_edge_is_accepted():
    G = nx.DiGraph()
    G.add_edge('a', 'b', weight=1.0)
    G.add_edge('b', 'a', weight=2.0)
    assert build_hgraph(G)['node_list'] == [('a', 'b'), ('b', 'a')]
