"""
Baseline Recommendation Methods for Comparison
Based on: "Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"
IEEE Access, 2023 - Section V-C.

Quatro baselines:
  1. Random         (RecByRandom)
  2. RecByInterest  (interest-based Jaccard)
  3. RecByInt&Com   (interest + neighborhood)
  4. KatzCentrality (sparse BFS-based path accumulation)
"""

import random
import numpy as np
from collections import defaultdict
from scipy.sparse import csr_matrix


# ---------------------------------------------------------------------------
# 1. Random Recommendation
# ---------------------------------------------------------------------------

def random_recommendation(hgraph, user_id, already_joined=None, top_n=10, seed=None):
    if seed is not None:
        random.seed(seed)
    already_joined = already_joined or set()
    joined_nodes   = {f"g_{gid}" for gid in already_joined}
    candidates     = [g[2:] for g in hgraph.groups if g not in joined_nodes]
    random.shuffle(candidates)
    return [(gid, 0.0) for gid in candidates[:top_n]]


# ---------------------------------------------------------------------------
# 2. Interest-Based Recommendation  (RecByInterest)
# ---------------------------------------------------------------------------

def rec_by_interest(hgraph, user_id, already_joined=None, top_n=10):
    already_joined = already_joined or set()
    joined_nodes   = {f"g_{gid}" for gid in already_joined}
    u_node         = f"u_{user_id}"
    i_user         = hgraph.N_i_of_u.get(u_node, set())
    scores = []
    for g_node in hgraph.groups:
        if g_node in joined_nodes:
            continue
        i_group = hgraph.N_i_of_g.get(g_node, set())
        union   = i_user | i_group
        sim     = len(i_user & i_group) / len(union) if union else 0.0
        scores.append((g_node[2:], sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


# ---------------------------------------------------------------------------
# 3. Interest + Neighborhood  (RecByInt&Com)
# ---------------------------------------------------------------------------

def rec_by_interest_and_community(hgraph, user_id, already_joined=None,
                                   top_n=10, w_interest=0.5, w_community=0.5):
    already_joined = already_joined or set()
    joined_nodes   = {f"g_{gid}" for gid in already_joined}
    u_node         = f"u_{user_id}"
    i_user         = hgraph.N_i_of_u.get(u_node, set())

    friends = set()
    for g_node in hgraph.N_g_of_u.get(u_node, set()):
        friends |= hgraph.N_u_of_g.get(g_node, set())
    friends.discard(u_node)

    scores = []
    for g_node in hgraph.groups:
        if g_node in joined_nodes:
            continue
        i_group  = hgraph.N_i_of_g.get(g_node, set())
        union    = i_user | i_group
        int_sim  = len(i_user & i_group) / len(union) if union else 0.0
        members  = hgraph.N_u_of_g.get(g_node, set())
        com_sim  = len(friends & members) / len(members) if members else 0.0
        scores.append((g_node[2:], w_interest * int_sim + w_community * com_sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


# ---------------------------------------------------------------------------
# 4. Katz Centrality  — SPARSE version (funciona com grafos de qualquer tamanho)
# ---------------------------------------------------------------------------

def katz_recommendation(hgraph, user_id, already_joined=None,
                         top_n=10, tau=0.5, max_path_len=4):
    """
    score(u, g) = sum_{l=1}^{max_path_len} tau^l * (caminhos de comprimento l de u a g)

    Implementacao esparsa: constroi a matriz de adjacencia como scipy.sparse.csr_matrix
    e multiplica apenas o vetor do usuario de interesse, evitando alocar a matriz densa
    completa (que seria inviavel para grafos com 200k+ nos).

    Complexidade de memoria: O(E) onde E = numero de arestas (em vez de O(N^2)).
    """
    already_joined = already_joined or set()
    joined_nodes   = {f"g_{gid}" for gid in already_joined}
    u_node         = f"u_{user_id}"
    G              = hgraph.G

    nodes    = list(G.nodes())
    node2idx = {n: i for i, n in enumerate(nodes)}
    n        = len(nodes)

    # Constroi a matriz esparsa A em formato COO -> CSR
    rows, cols, vals = [], [], []
    for src, dst, data in G.edges(data=True):
        w = data.get("weight", 0.0)
        if w > 0:
            rows.append(node2idx[src])
            cols.append(node2idx[dst])
            vals.append(w)

    A = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)

    # Vetor inicial: 1 no no do usuario, 0 no resto
    if u_node not in node2idx:
        return []

    # score = sum_l tau^l * (e_u @ A^l)
    # Multiplicamos apenas o vetor linha, nao a matriz inteira
    vec       = np.zeros(n, dtype=np.float32)
    vec[node2idx[u_node]] = 1.0

    score_vec = np.zeros(n, dtype=np.float32)
    for l in range(1, max_path_len + 1):
        vec        = vec @ A           # vetor linha * matriz esparsa: O(E)
        score_vec += (tau ** l) * vec

    # Coleta scores dos grupos nao visitados
    scores = []
    for g_node in hgraph.groups:
        if g_node in joined_nodes:
            continue
        if g_node in node2idx:
            scores.append((g_node[2:], float(score_vec[node2idx[g_node]])))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]
