"""Print every number in the README results table and save its figure.

Run from anywhere: python docs/make_results.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

from applications import community_detection as cd
from sqw import build_gate_list, build_walk_operator, run_walk_numpy, run_walk_quimb

EDGES = [('v1', 'v2'), ('v2', 'v3'), ('v2', 'v4'), ('v3', 'v4')]
FORWARD, BACKWARD = [0.5, 2.0, 1.5, 3.0], [1.0, 0.7, 4.0, 0.2]


def circuit_error(G, steps=10):
    """Largest amplitude difference between the circuit and the exact walk."""
    res = build_walk_operator(G)
    nodes = res['node_list']
    k = np.arange(len(nodes))
    psi0 = (k + 1) * np.exp(1j * k)
    psi0 /= np.linalg.norm(psi0)
    exact, _ = run_walk_numpy(res['W'], res['clique_map'], res['node_index'],
                              psi0, steps, plot_cliques=False)
    layout = build_gate_list(G)
    amps, _ = run_walk_quimb(layout['gates'], layout['num_qubits'],
                             layout['index_of'], res['clique_map'],
                             dict(zip(nodes, psi0)), steps, plot_cliques=False)
    return np.abs(exact - np.array([amps[n] for n in nodes])).max()


def draw(G, clubs, groups, wrong, path):
    """Color = detected group, shape = real club, ring = wrong group."""
    ink, grey = '#191919', '#666666'
    colors = ['#257de0', '#f47230', '#b5b5b5']
    shapes = {'Officer': 'o', 'Mr. Hi': 's'}
    pos = nx.kamada_kawai_layout(G)
    fig, ax = plt.subplots(figsize=(8, 7), facecolor='white')
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#d5d5d5', width=1.0)
    for color, group in zip(colors, groups):
        for club, shape in shapes.items():
            nodes = [v for v in group if clubs[v] == club]
            if nodes:
                nx.draw_networkx_nodes(
                    G, pos, nodelist=nodes, node_color=color, node_shape=shape,
                    node_size=330, ax=ax, linewidths=2.5,
                    edgecolors=[ink if v in wrong else 'white' for v in nodes])
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight='bold',
                            font_color={v: ink if v in groups[2] else 'white' for v in G})

    def key(marker, face, edge, label):
        return Line2D([], [], ls='', marker=marker, ms=10, mfc=face, mec=edge,
                      mew=2, label=label)
    ax.legend(handles=[
        key('o', colors[0], 'white', f'detected group 1 ({len(groups[0])} members)'),
        key('o', colors[1], 'white', f'detected group 2 ({len(groups[1])} members)'),
        key('o', colors[2], 'white', 'left alone (node 11)'),
        key('o', 'white', grey, 'real club: Officer'),
        key('s', 'white', grey, 'real club: Mr. Hi'),
        key('o', 'white', ink, f'black ring: wrong group ({len(wrong)})'),
    ], loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
        fontsize=9, labelcolor=grey)
    ax.set_title('Karate club: groups found by the quantum walk', color=ink)
    ax.axis('off')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    unweighted = nx.Graph(EDGES)
    weighted = nx.Graph()
    weighted.add_weighted_edges_from((u, v, w) for (u, v), w in zip(EDGES, FORWARD))
    directed = nx.DiGraph()
    directed.add_weighted_edges_from((u, v, w) for (u, v), w in zip(EDGES, FORWARD))
    directed.add_weighted_edges_from((v, u, w) for (u, v), w in zip(EDGES, BACKWARD))
    for name, G in [('unweighted', unweighted), ('weighted', weighted),
                    ('directed', directed)]:
        print(f'circuit error, {name}, 8 qubits, 10 steps: {circuit_error(G):.1e}')

    karate = nx.karate_club_graph()
    clubs = nx.get_node_attributes(karate, 'club')
    G = nx.Graph(karate.edges())
    result = cd.detect_communities(G, cd.vertices_of_max_degree(G))
    groups = sorted(result['communities'].values(), key=len, reverse=True)

    # group 1 matches Officer, group 2 matches Mr. Hi, a lone node counts as wrong
    match = {0: 'Officer', 1: 'Mr. Hi'}
    wrong = {v for i, g in enumerate(groups) for v in g if clubs[v] != match.get(i)}
    print(f'karate club: {len(G) - len(wrong)} of {len(G)} correct, wrong: {sorted(wrong)}')
    print(f"walk modularity: {cd.modularity(G, result['communities']):.4f}")
    louvain = max(
        nx.community.modularity(G, nx.community.louvain_communities(G, seed=s))
        for s in range(20))
    print(f'best Louvain modularity, 20 seeds: {louvain:.4f}')

    path = ROOT / 'docs' / 'img' / 'karate_communities.png'
    draw(G, clubs, groups, wrong, path)
    print('saved', path.relative_to(ROOT))


if __name__ == '__main__':
    main()
