"""
Construção de Grafo Heterogêneo para EBSNs (Event-Based Social Networks)
Baseado em: "Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"
IEEE Access, 2023.

Grafo G(V, E) com 4 tipos de nós e 5 tipos de arestas (10 pesos direcionados):
  Tipos de nós: usuário (u), grupo (g), interesse (i), evento (e)
  Tipos de arestas: (u,g), (g,u), (u,i), (i,u), (g,i), (i,g), (g,e), (e,g), (u,e), (e,u)
"""

import numpy as np
import networkx as nx
from collections import defaultdict


class HeterogeneousGraph:
    """
    Constrói e armazena o grafo heterogêneo aumentado G(V, E, W)
    conforme descrito na Seção III-B do artigo.

    Fatores de amortecimento (padrão do artigo: Tabela 5):
      α=0.1, α'=0, α''=0.9, β=0.3, β'=0.7, γ=0.3, γ'=0.6, γ''=0.1, δ=0.3, δ'=0.7
      θ=0.3  (probabilidade de reinício do Random Walk)

    Restrições (Equações 1-4 do artigo):
      α + α' + α'' = 1   (arestas saindo de um nó de grupo)
      β + β'       = 1   (arestas saindo de um nó de evento)
      γ + γ' + γ'' = 1   (arestas saindo de um nó de usuário)
      δ + δ'       = 1   (arestas saindo de um nó de interesse)
    """

    def __init__(
        self,
        alpha=0.1,   # grupo → evento
        alpha_p=0.0, # grupo → interesse
        alpha_pp=0.9,# grupo → usuário
        beta=0.3,    # evento → grupo
        beta_p=0.7,  # evento → usuário
        gamma=0.3,   # usuário → grupo
        gamma_p=0.6, # usuário → interesse
        gamma_pp=0.1,# usuário → evento
        delta=0.3,   # interesse → grupo
        delta_p=0.7, # interesse → usuário
    ):
        # Armazena todos os fatores de amortecimento
        self.alpha    = alpha
        self.alpha_p  = alpha_p
        self.alpha_pp = alpha_pp
        self.beta     = beta
        self.beta_p   = beta_p
        self.gamma    = gamma
        self.gamma_p  = gamma_p
        self.gamma_pp = gamma_pp
        self.delta    = delta
        self.delta_p  = delta_p

        # Valida as restrições das Equações (1)-(4)
        assert abs(alpha + alpha_p + alpha_pp - 1.0) < 1e-6, "α + α' + α'' must equal 1"
        assert abs(beta + beta_p - 1.0) < 1e-6,             "β + β' must equal 1"
        assert abs(gamma + gamma_p + gamma_pp - 1.0) < 1e-6,"γ + γ' + γ'' must equal 1"
        assert abs(delta + delta_p - 1.0) < 1e-6,           "δ + δ' must equal 1"

        # O grafo direcionado ponderado (DiGraph preserva pesos assimétricos)
        self.G = nx.DiGraph()

        # Conjuntos internos de busca para cada tipo de nó
        self.users     = set()
        self.groups    = set()
        self.interests = set()
        self.events    = set()

        # Listas de adjacência por tipo (usadas para cálculo eficiente dos pesos)
        # N_g(u) = conjunto de nós de grupo conectados ao usuário u
        self.N_g_of_u  = defaultdict(set)  # grupos dos quais o usuário participa
        self.N_u_of_g  = defaultdict(set)  # usuários do grupo
        self.N_i_of_u  = defaultdict(set)  # interesses do usuário
        self.N_u_of_i  = defaultdict(set)  # usuários com este interesse
        self.N_i_of_g  = defaultdict(set)  # interesses do grupo
        self.N_g_of_i  = defaultdict(set)  # grupos com este interesse
        self.N_e_of_g  = defaultdict(set)  # eventos organizados pelo grupo
        self.N_g_of_e  = defaultdict(set)  # grupo organizador do evento
        self.N_e_of_u  = defaultdict(set)  # eventos frequentados pelo usuário
        self.N_u_of_e  = defaultdict(set)  # usuários que participaram do evento

    # ------------------------------------------------------------------
    # Funções auxiliares para ingestão de dados
    # ------------------------------------------------------------------

    def add_membership(self, user_id, group_id):
        """Um usuário entrou em um grupo → arestas (u,g) e (g,u)."""
        u, g = f"u_{user_id}", f"g_{group_id}"
        self.users.add(u)
        self.groups.add(g)
        self.N_g_of_u[u].add(g)
        self.N_u_of_g[g].add(u)

    def add_user_interest(self, user_id, interest_id):
        """Um usuário possui um interesse → arestas (u,i) e (i,u)."""
        u, i = f"u_{user_id}", f"i_{interest_id}"
        self.users.add(u)
        self.interests.add(i)
        self.N_i_of_u[u].add(i)
        self.N_u_of_i[i].add(u)

    def add_group_interest(self, group_id, interest_id):
        """Um grupo é voltado para um interesse → arestas (g,i) e (i,g)."""
        g, i = f"g_{group_id}", f"i_{interest_id}"
        self.groups.add(g)
        self.interests.add(i)
        self.N_i_of_g[g].add(i)
        self.N_g_of_i[i].add(g)

    def add_event_organizer(self, event_id, group_id):
        """Um evento pertence a (foi organizado por) um grupo → arestas (g,e) e (e,g)."""
        g, e = f"g_{group_id}", f"e_{event_id}"
        self.groups.add(g)
        self.events.add(e)
        self.N_e_of_g[g].add(e)
        self.N_g_of_e[e].add(g)

    def add_participation(self, user_id, event_id):
        """Um usuário participou de um evento → arestas (u,e) e (e,u)."""
        u, e = f"u_{user_id}", f"e_{event_id}"
        self.users.add(u)
        self.events.add(e)
        self.N_e_of_u[u].add(e)
        self.N_u_of_e[e].add(u)

    # ------------------------------------------------------------------
    # Construção do grafo: calcula pesos e popula o DiGraph
    # ------------------------------------------------------------------

    def build(self):
        """
        Calcula todos os pesos das arestas conforme a Tabela 3 e constrói o DiGraph.

        Funções de peso (da Tabela 3):
          w(u,g) = γ' / |N_g(u)|        usuário  → grupo
          w(g,u) = α''/ |N_u(g)|        grupo → usuário
          w(u,i) = γ''/ |N_i(u)|        usuário  → interesse
          w(i,u) = δ' / |N_u(i)|        interesse → usuário
          w(g,i) = α' / |N_i(g)|        grupo → interesse
          w(i,g) = δ  / |N_g(i)|        interesse → grupo
          w(g,e) = α  / |N_e(g)|        grupo → evento
          w(e,g) = β                     evento → grupo  (β fixo)
          w(u,e) = γ  / |N_e(u)|        usuário  → evento
          w(e,u) = β' / |N_u(e)|        evento → usuário
        """
        self.G.clear()

        # Adiciona todos os nós com rótulos de tipo
        for n in self.users:     self.G.add_node(n, ntype="user")
        for n in self.groups:    self.G.add_node(n, ntype="group")
        for n in self.interests: self.G.add_node(n, ntype="interest")
        for n in self.events:    self.G.add_node(n, ntype="event")

        # (u, g) e (g, u) — arestas de membership
        for u in self.users:
            for g in self.N_g_of_u[u]:
                w = self.gamma_p / len(self.N_g_of_u[u]) if self.N_g_of_u[u] else 0
                self.G.add_edge(u, g, weight=w, etype="membership")
        for g in self.groups:
            for u in self.N_u_of_g[g]:
                w = self.alpha_pp / len(self.N_u_of_g[g]) if self.N_u_of_g[g] else 0
                self.G.add_edge(g, u, weight=w, etype="membership_rev")

        # (u, i) e (i, u) — arestas usuário-interesse
        for u in self.users:
            for i in self.N_i_of_u[u]:
                w = self.gamma_pp / len(self.N_i_of_u[u]) if self.N_i_of_u[u] else 0
                self.G.add_edge(u, i, weight=w, etype="user_interest")
        for i in self.interests:
            for u in self.N_u_of_i[i]:
                w = self.delta_p / len(self.N_u_of_i[i]) if self.N_u_of_i[i] else 0
                self.G.add_edge(i, u, weight=w, etype="user_interest_rev")

        # (g, i) e (i, g) — arestas grupo-interesse
        for g in self.groups:
            for i in self.N_i_of_g[g]:
                w = self.alpha_p / len(self.N_i_of_g[g]) if self.N_i_of_g[g] else 0
                self.G.add_edge(g, i, weight=w, etype="group_interest")
        for i in self.interests:
            for g in self.N_g_of_i[i]:
                w = self.delta / len(self.N_g_of_i[i]) if self.N_g_of_i[i] else 0
                self.G.add_edge(i, g, weight=w, etype="group_interest_rev")

        # (g, e) e (e, g) — arestas evento-organizador
        for g in self.groups:
            for e in self.N_e_of_g[g]:
                w = self.alpha / len(self.N_e_of_g[g]) if self.N_e_of_g[g] else 0
                self.G.add_edge(g, e, weight=w, etype="event_organizer")
        for e in self.events:
            # w(e,g) = β  (fixo, único grupo organizador por evento)
            for g in self.N_g_of_e[e]:
                self.G.add_edge(e, g, weight=self.beta, etype="event_organizer_rev")

        # (u, e) e (e, u) — arestas de participação
        for u in self.users:
            for e in self.N_e_of_u[u]:
                w = self.gamma / len(self.N_e_of_u[u]) if self.N_e_of_u[u] else 0
                self.G.add_edge(u, e, weight=w, etype="participation")
        for e in self.events:
            for u in self.N_u_of_e[e]:
                w = self.beta_p / len(self.N_u_of_e[e]) if self.N_u_of_e[e] else 0
                self.G.add_edge(e, u, weight=w, etype="participation_rev")

        print(f"Graph built: {self.G.number_of_nodes()} nodes, "
              f"{self.G.number_of_edges()} edges")
        return self

    def summary(self):
        print(f"  Users:     {len(self.users)}")
        print(f"  Groups:    {len(self.groups)}")
        print(f"  Interests: {len(self.interests)}")
        print(f"  Events:    {len(self.events)}")
        print(f"  Edges:     {self.G.number_of_edges()}")