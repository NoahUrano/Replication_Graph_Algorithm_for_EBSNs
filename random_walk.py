"""
Random Walk with Restart (RWR) — versao otimizada com scipy.sparse
Based on: "Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"
IEEE Access, 2023 — Section III-C e Algorithm 1.

Equacao (5) do artigo:
  r_{a+} = (1-θ) * Σ_{a'} w(a', a+) * r_{a'} + θ * r0_{a+}

Em notacao matricial (equivalente):
  r_new = (1-θ) * Aᵀ * r + θ * r0

onde A[i,j] = w(i→j). A transposta Aᵀ é usada porque queremos somar as
contribuicoes dos predecessores de cada no (arestas ENTRANDO em j).

Otimizacao: em vez de iterar nó a nó em Python puro (O(N) iteracoes de loop),
usamos uma unica multiplicacao matriz-vetor esparsa por iteracao.
O resultado matematico é identico à Equação 5 — só a implementacao muda.

Ganho tipico de velocidade: 50-200x para grafos com 100k+ nos.
"""

import numpy as np
from scipy.sparse import csr_matrix


class RandomWalkRecommender:
    """
    Implementa o Algorithm 1 do artigo usando operacoes matriciais esparsas.

    O construtor pre-computa a matriz de transicao transposta (At) uma unica
    vez. Cada chamada a recommend() reutiliza essa matriz, economizando tempo
    quando multiplos usuarios sao consultados em sequencia.

    Parametros
    ----------
    hgraph    : HeterogeneousGraph  (ja construido com .build())
    theta     : float  — probabilidade de restart θ  (padrao = 0.3)
    i_max     : int    — max iteracoes               (padrao = 100)
    threshold : float  — limiar de convergencia t    (padrao = 1e-6)
    top_n     : int    — grupos a recomendar         (padrao = 10)
    """

    def __init__(self, hgraph, theta=0.3, i_max=100, threshold=1e-6, top_n=10):
        self.hgraph    = hgraph
        self.G         = hgraph.G
        self.theta     = theta
        self.i_max     = i_max
        self.threshold = threshold
        self.top_n     = top_n

        self.nodes    = list(self.G.nodes())
        self.node2idx = {n: idx for idx, n in enumerate(self.nodes)}
        self.n_nodes  = len(self.nodes)

        # Pre-computa At (transposta da matriz de adjacencia) como CSR esparso.
        # Feito uma unica vez no construtor — reutilizado para todos os usuarios.
        self._build_sparse_matrix()

        # Pre-computa indices dos nos de grupo para coleta rapida de scores
        self.group_indices = [
            (self.node2idx[g], g[2:])          # (indice no vetor, id sem prefixo)
            for g in hgraph.groups
            if g in self.node2idx
        ]

    def _build_sparse_matrix(self):
        """
        Constroi At (transposta de A) em formato CSR.

        A[i,j] = w(i→j)  →  At[j,i] = w(i→j)
        Multiplicar At @ r equivale a:
          result[j] = Σ_i  w(i→j) * r[i]
        que é exatamente o somatório da Equação 5.
        """
        rows, cols, vals = [], [], []
        for src, dst, data in self.G.edges(data=True):
            w = data.get("weight", 0.0)
            if w > 0.0:
                i = self.node2idx[src]
                j = self.node2idx[dst]
                # Em At: linha = dst (j), coluna = src (i)
                rows.append(j)
                cols.append(i)
                vals.append(w)

        self.At = csr_matrix(
            (vals, (rows, cols)),
            shape=(self.n_nodes, self.n_nodes),
            dtype=np.float64,
        )

    def recommend(self, user_id, already_joined=None):
        """
        Calcula scores de relevancia para todos os grupos e retorna os top-n
        que o usuario ainda nao entrou.

        Parametros
        ----------
        user_id        : str ou int — ID do usuario (sem prefixo "u_")
        already_joined : set — IDs de grupos que o usuario ja participa

        Retorna
        -------
        list de (group_id, score), ordenada por score decrescente
        """
        start_node = f"u_{user_id}"
        if start_node not in self.node2idx:
            raise ValueError(f"Usuario '{user_id}' nao encontrado no grafo.")

        already_joined = already_joined or set()
        joined_idx     = {self.node2idx[f"g_{gid}"]
                          for gid in already_joined
                          if f"g_{gid}" in self.node2idx}

        # --- Inicializacao (linhas 1-5 do Algorithm 1) ---
        start_idx = self.node2idx[start_node]
        r  = np.zeros(self.n_nodes, dtype=np.float64)
        r0 = np.zeros(self.n_nodes, dtype=np.float64)
        r[start_idx]  = 1.0
        r0[start_idx] = 1.0

        one_minus_theta = 1.0 - self.theta

        # --- Iteracao (linhas 6-13 do Algorithm 1) ---
        # r_new = (1-θ) * At @ r  +  θ * r0
        # At @ r  é uma multiplicacao matriz-vetor esparsa: O(E) por iteracao
        # em vez de O(N) iteracoes de loop Python
        for _ in range(self.i_max):
            r_new = one_minus_theta * self.At.dot(r) + self.theta * r0
            diff  = np.abs(r_new - r).sum()
            r     = r_new
            if diff < self.threshold:
                break

        # --- Coleta e ordena scores dos grupos (linhas 14-15 do Algorithm 1) ---
        group_scores = [
            (raw_id, r[idx])
            for idx, raw_id in self.group_indices
            if idx not in joined_idx
        ]
        group_scores.sort(key=lambda x: x[1], reverse=True)
        return group_scores[: self.top_n]
