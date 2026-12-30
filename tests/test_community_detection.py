"""Regression test on Zachary's karate club."""

import networkx as nx
import pytest

from applications.community_detection import (detect_communities, modularity,
                                              vertices_of_max_degree)


def test_karate_club():
    karate = nx.karate_club_graph()
    G = nx.Graph(karate.edges())   # unweighted

    result = detect_communities(G, vertices_of_max_degree(G))
    assert result['converged']
    communities = result['communities']

    # Match the two large groups to the two clubs. Node 11 is left alone in its
    # own group, and we count it as wrong.
    groups = sorted((set(m) for m in communities.values()), key=len, reverse=True)
    assert [len(g) for g in groups] == [19, 14, 1]
    hi = {v for v in karate if karate.nodes[v]['club'] == 'Mr. Hi'}
    officer = set(karate) - hi
    a, b = groups[:2]
    correct = max(len(a & hi) + len(b & officer), len(a & officer) + len(b & hi))
    assert correct == 31

    Q = modularity(G, communities)
    assert Q == pytest.approx(0.3525, abs=1e-4)
    assert Q == pytest.approx(
        nx.community.modularity(G, [set(m) for m in communities.values()]))
