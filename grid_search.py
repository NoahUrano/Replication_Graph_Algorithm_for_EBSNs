"""
Grid Search — Contribuição dos Nós de Interesse
================================================
Extensão de: "Group Recommendation Based on Heterogeneous Graph Algorithm
for EBSNs" — Wu et al., IEEE Access 2023.

Investiga a questão central: os nós de interesse contribuem genuinamente
para a qualidade das recomendações, ou sua influência limitada decorre
apenas de α'=0?

Parâmetros investigados (os dois que controlam as ENTRADAS nos nós de interesse):

  α'   (alpha_p)  — grupo → interesse    (original: 0.0, desativado)
  γ''  (gamma_pp) — usuário → interesse  (original: 0.1, ativo mas baixo)

NOTA sobre nomenclatura:
  Os comentários em hetero_graph.py rotulam gamma_p como "usuário→interesse"
  e gamma_pp como "usuário→evento", mas o método build() e o README do artigo
  confirmam o contrário. A correspondência correta com a Tabela 3 do artigo é:
    γ   = gamma   = 0.3 → usuário → evento
    γ'  = gamma_p = 0.6 → usuário → grupo
    γ'' = gamma_pp= 0.1 → usuário → interesse  ← este é o parâmetro correto

Restrições satisfeitas automaticamente:
  α'' = 0.9 - α'          (α + α' + α'' = 1, com α=0.1 fixo)
  γ'  = 0.7 - γ''         (γ + γ' + γ'' = 1, com γ=0.3 fixo)

Otimização de desempenho:
  A topologia do grafo (quais nós e arestas existem) é IDÊNTICA para todas
  as 36 combinações dentro de um mesmo fold. Apenas os pesos das arestas
  mudam. Por isso:
    - Versão anterior: 36 combinações × 4 folds = 144 construções completas
    - Esta versão:     4 construções de topologia + 36×4 = 144 atualizações
                       de peso (O(E), sem overhead do NetworkX)
  Ganho típico: 5-10× em grafos grandes.

Uso:
  python grid_search.py
  python grid_search.py --data_dir ./meetup_dataset-main --max_users 1000
  python grid_search.py --data_dir ./meetup_dataset-main --output resultados.csv
"""

import argparse
import csv
import random
import time
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix

from hetero_graph     import HeterogeneousGraph
from random_walk      import RandomWalkRecommender
from metrics          import evaluate_all
from data_generator   import generate_synthetic_meetup, get_all_folds
from real_data_loader import load_meetup_dataset


# ---------------------------------------------------------------------------
# Espaço de busca
# ---------------------------------------------------------------------------

ALPHA_P_VALUES  = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # grupo → interesse
GAMMA_PP_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # usuário → interesse

# Valores originais do artigo (base para a renormalização proporcional)
ALPHA_ORIG    = 0.1   # grupo → evento   (original)
ALPHA_PP_ORIG = 0.9   # grupo → usuário  (original)
GAMMA_ORIG    = 0.3   # usuário → evento (original)
GAMMA_P_ORIG  = 0.6   # usuário → grupo  (original)

THETA = 0.3   # probabilidade de reinício (fixo)

FIXED_OTHERS = dict(
    beta    = 0.3,
    beta_p  = 0.7,
    delta   = 0.3,
    delta_p = 0.7,
)


# ---------------------------------------------------------------------------
# Renormalização proporcional
# ---------------------------------------------------------------------------

def _proportional(alpha_p, gamma_pp):
    """
    Calcula os parâmetros derivados mantendo as proporções originais
    entre os caminhos não variados.

    Quando α' aumenta, a fração restante (1−α') é distribuída entre α e α''
    na mesma proporção do original (α_orig : α''_orig = 1:9):
      α_new   = α_orig   × (1−α') / (α_orig + α''_orig)
      α''_new = α''_orig × (1−α') / (α_orig + α''_orig)

    Analogamente para γ'', distribuindo (1−γ'') entre γ e γ'
    na proporção original (γ_orig : γ'_orig = 1:2):
      γ_new   = γ_orig   × (1−γ'') / (γ_orig + γ'_orig)
      γ'_new  = γ'_orig  × (1−γ'') / (γ_orig + γ'_orig)

    Por que proporcional?
    Subtrair de um único parâmetro (ex: α'' = 0.9 − α') altera a razão
    entre grupo→evento e grupo→usuário, introduzindo uma variação adicional
    que nada tem a ver com a hipótese testada. A renormalização proporcional
    garante que α' (ou γ'') seja o único grau de liberdade efetivamente
    variado, mantendo as relações relativas entre os demais caminhos iguais
    às do modelo original.
    """
    sum_a = ALPHA_ORIG + ALPHA_PP_ORIG      # 1.0
    alpha    = round(ALPHA_ORIG    * (1.0 - alpha_p) / sum_a, 8)
    alpha_pp = round(ALPHA_PP_ORIG * (1.0 - alpha_p) / sum_a, 8)

    sum_g = GAMMA_ORIG + GAMMA_P_ORIG       # 0.9
    gamma   = round(GAMMA_ORIG   * (1.0 - gamma_pp) / sum_g, 8)
    gamma_p = round(GAMMA_P_ORIG * (1.0 - gamma_pp) / sum_g, 8)

    return alpha, alpha_pp, gamma, gamma_p


def make_params(alpha_p, gamma_pp):
    alpha, alpha_pp, gamma, gamma_p = _proportional(alpha_p, gamma_pp)
    return dict(
        alpha=alpha, alpha_p=alpha_p, alpha_pp=alpha_pp,
        gamma=gamma, gamma_p=gamma_p, gamma_pp=gamma_pp,
        **FIXED_OTHERS,
    )


# ---------------------------------------------------------------------------
# Construção e atualização do grafo
# ---------------------------------------------------------------------------

def build_graph_topology(data, alpha_p, gamma_pp):
    """
    Constrói o grafo completo (topologia + pesos) para os parâmetros dados.
    Chamado apenas uma vez por fold.
    """
    hg = HeterogeneousGraph(**make_params(alpha_p, gamma_pp))
    for u, g in data.get("memberships",      []): hg.add_membership(u, g)
    for u, i in data.get("user_interests",   []): hg.add_user_interest(u, i)
    for g, i in data.get("group_interests",  []): hg.add_group_interest(g, i)
    for e, g in data.get("event_organizers", []): hg.add_event_organizer(e, g)
    for u, e in data.get("participations",   []): hg.add_participation(u, e)
    hg.build()
    return hg


def update_weights(hg, alpha_p, gamma_pp):
    """
    Atualiza os pesos das arestas usando renormalização proporcional.
    Não reconstrói a topologia — reutiliza nós e arestas existentes.
    """
    alpha, alpha_pp, gamma, gamma_p = _proportional(alpha_p, gamma_pp)
    G = hg.G

    # (g → u): α'' / |N_u(g)|
    for g in hg.groups:
        nu = hg.N_u_of_g.get(g, set())
        if nu:
            w = alpha_pp / len(nu)
            for u in nu:
                if G.has_edge(g, u): G[g][u]['weight'] = w

    # (g → i): α' / |N_i(g)|
    for g in hg.groups:
        ni = hg.N_i_of_g.get(g, set())
        if ni:
            w = alpha_p / len(ni)
            for i in ni:
                if G.has_edge(g, i): G[g][i]['weight'] = w

    # (g → e): α / |N_e(g)|  — α agora varia proporcionalmente
    for g in hg.groups:
        ne = hg.N_e_of_g.get(g, set())
        if ne:
            w = alpha / len(ne)
            for e in ne:
                if G.has_edge(g, e): G[g][e]['weight'] = w

    # (u → g): γ' / |N_g(u)|  — γ' varia proporcionalmente com γ''
    for u in hg.users:
        ng = hg.N_g_of_u.get(u, set())
        if ng:
            w = gamma_p / len(ng)
            for g in ng:
                if G.has_edge(u, g): G[u][g]['weight'] = w

    # (u → i): γ'' / |N_i(u)|
    for u in hg.users:
        ni = hg.N_i_of_u.get(u, set())
        if ni:
            w = gamma_pp / len(ni)
            for i in ni:
                if G.has_edge(u, i): G[u][i]['weight'] = w

    # (u → e): γ / |N_e(u)|  — γ agora varia proporcionalmente
    for u in hg.users:
        ne = hg.N_e_of_u.get(u, set())
        if ne:
            w = gamma / len(ne)
            for e in ne:
                if G.has_edge(u, e): G[u][e]['weight'] = w


def build_sparse_At(G, node2idx, n):
    """
    Reconstrói apenas a matriz de transição transposta (At) a partir dos
    pesos atuais do grafo. O(E) sem overhead do NetworkX.
    Muito mais rápido que recriar o RandomWalkRecommender do zero.
    """
    rows, cols, vals = [], [], []
    for src, dst, data in G.edges(data=True):
        w = data.get('weight', 0.0)
        if w > 0.0:
            i = node2idx[src]
            j = node2idx[dst]
            rows.append(j)   # transposta: linha = destino
            cols.append(i)
            vals.append(w)
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


# ---------------------------------------------------------------------------
# Execução de um fold com pesos já configurados
# ---------------------------------------------------------------------------

def run_fold_with_rwr(hg, At, train_memberships, test_memberships,
                      top_n, seed, eval_users):
    """
    Executa o RWR usando uma matriz At já construída.
    Evita recriar o RandomWalkRecommender inteiro para cada combinação.
    """
    train_joined = defaultdict(set)
    for u, g in train_memberships:
        train_joined[str(u)].add(str(g))

    test_truth = defaultdict(set)
    for u, g in test_memberships:
        test_truth[str(u)].add(str(g))

    nodes    = list(hg.G.nodes())
    node2idx = {n: i for i, n in enumerate(nodes)}
    n_nodes  = len(nodes)

    all_test_users = [u for u in test_truth if f"u_{u}" in hg.users]
    if not all_test_users:
        return None, None

    rng = random.Random(seed)
    rng.shuffle(all_test_users)
    sampled = all_test_users[:min(eval_users, len(all_test_users))]

    group_indices = [
        (node2idx[g], g[2:])
        for g in hg.groups if g in node2idx
    ]

    one_minus_theta = 1.0 - THETA
    threshold       = 1e-6
    i_max           = 100

    recs = {}
    for uid in sampled:
        start_node = f"u_{uid}"
        if start_node not in node2idx:
            continue

        joined     = train_joined.get(uid, set())
        joined_idx = {node2idx[f"g_{gid}"]
                      for gid in joined if f"g_{gid}" in node2idx}

        start_idx = node2idx[start_node]
        r  = np.zeros(n_nodes, dtype=np.float64)
        r0 = np.zeros(n_nodes, dtype=np.float64)
        r[start_idx] = r0[start_idx] = 1.0

        for _ in range(i_max):
            r_new = one_minus_theta * At.dot(r) + THETA * r0
            if np.abs(r_new - r).sum() < threshold:
                r = r_new
                break
            r = r_new

        scores = [
            (raw_id, float(r[idx]))
            for idx, raw_id in group_indices
            if idx not in joined_idx
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        recs[uid] = [g for g, _ in scores[:top_n]]

    return recs, {u: test_truth[u] for u in sampled}


# ---------------------------------------------------------------------------
# Impressão dos resultados
# ---------------------------------------------------------------------------

def print_results_table(results, k):
    best = max(results, key=lambda r: r["mrr_m"])
    hdr  = (f"{'α':>7} {'α\'':>6} {'α\'\'':>6}  "
            f"{'γ':>7} {'γ\'\'':>6} {'γ\'':>6}  "
            f"{'MRR':>14}  {'NDCG@K':>14}  {'P@K':>14}  {'F-Measure':>14}")
    print(f"\n{hdr}")
    print("-" * len(hdr))
    def fmt(m, s): return f"{m:.4f}±{s:.4f}"
    for r in sorted(results, key=lambda x: x["mrr_m"], reverse=True):
        marker = " ◄" if r is best else ""
        print(f"{r['alpha']:>7.4f} {r['alpha_p']:>6.2f} {r['alpha_pp']:>6.4f}  "
              f"{r['gamma']:>7.4f} {r['gamma_pp']:>6.2f} {r['gamma_p']:>6.4f}  "
              f"{fmt(r['mrr_m'],  r['mrr_s']):>14}  "
              f"{fmt(r['ndcg_m'], r['ndcg_s']):>14}  "
              f"{fmt(r['p_m'],    r['p_s']):>14}  "
              f"{fmt(r['f_m'],    r['f_s']):>14}{marker}")
    print("-" * len(hdr))


def print_heatmap(results, metric="mrr_m"):
    label   = "MRR" if metric == "mrr_m" else "NDCG"
    ap_vals = sorted(set(r["alpha_p"]  for r in results))
    gpp_vals= sorted(set(r["gamma_pp"] for r in results))
    best_val= max(r[metric] for r in results)

    print(f"\nHeatmap {label} (α' nas linhas, γ'' nas colunas):")
    header = f"{'α\'\\γ\'\'':>9}" + "".join(f"  γ''={v:.1f}" for v in gpp_vals)
    print(header)
    print("-" * len(header))
    for ap in ap_vals:
        row = f"α'={ap:.1f}  "
        for gpp in gpp_vals:
            m = next((r for r in results
                      if r["alpha_p"]==ap and r["gamma_pp"]==gpp), None)
            if m:
                val    = m[metric]
                marker = "*" if abs(val - best_val) < 1e-6 else " "
                row   += f"  {val:.4f}{marker}"
            else:
                row += "      ---"
        print(row)
    print("  (* = melhor valor)")


def interpret(results):
    """
    Mostra apenas:
      1. Se alguma combinação superou a configuração original (α'=0.0, γ''=0.1)
      2. Qual combinação teve o maior ganho de MRR sobre o original
    """
    orig = next((r for r in results
                 if r["alpha_p"] == 0.0 and r["gamma_pp"] == 0.1), None)
    best = max(results, key=lambda r: r["mrr_m"])

    print("\n[Resumo]")

    if orig:
        gains = [(r, r["mrr_m"] - orig["mrr_m"]) for r in results
                 if not (r["alpha_p"] == 0.0 and r["gamma_pp"] == 0.1)]
        gains.sort(key=lambda x: x[1], reverse=True)

        improved = [(r, g) for r, g in gains if g > 0]

        print(f"  Original (α'=0.0, γ''=0.1): "
              f"MRR={orig['mrr_m']:.4f}  NDCG={orig['ndcg_m']:.4f}")
        print(f"  Combinações testadas (excluindo original): {len(gains)}")
        print(f"  Combinações com ganho sobre o original:   {len(improved)}")

        if improved:
            best_r, best_gain = improved[0]
            pct = 100 * best_gain / orig["mrr_m"] if orig["mrr_m"] else 0
            print(f"\n  Maior ganho encontrado:")
            print(f"    α={best_r['alpha']:.4f}  α'={best_r['alpha_p']:.2f}  "
                  f"α''={best_r['alpha_pp']:.4f}")
            print(f"    γ={best_r['gamma']:.4f}  γ''={best_r['gamma_pp']:.2f}  "
                  f"γ'={best_r['gamma_p']:.4f}")
            print(f"    MRR={best_r['mrr_m']:.4f}  NDCG={best_r['ndcg_m']:.4f}  "
                  f"(+{best_gain:.4f} / +{pct:.1f}% sobre o original)")
        else:
            print(f"\n  Nenhuma combinação superou o original em MRR.")
            print(f"  Melhor resultado geral: "
                  f"α'={best['alpha_p']:.2f}  γ''={best['gamma_pp']:.2f}  "
                  f"MRR={best['mrr_m']:.4f}")
    else:
        # Caso original não esteja no espaço de busca — mostra só o melhor
        print(f"  Melhor configuração encontrada:")
        print(f"    α'={best['alpha_p']:.2f}  γ''={best['gamma_pp']:.2f}  "
              f"MRR={best['mrr_m']:.4f}  NDCG={best['ndcg_m']:.4f}")


def save_csv(results, path):
    fields = ["alpha", "alpha_p", "alpha_pp",
              "gamma", "gamma_pp", "gamma_p",
              "mrr_m", "mrr_s", "ndcg_m", "ndcg_s",
              "p_m", "p_s", "r_m", "r_s", "f_m", "f_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
    print(f"\n[CSV] Resultados salvos em: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    print("=" * 70)
    print(" Grid Search — Contribuição dos Nós de Interesse")
    print(" α' (grupo→interesse) × γ'' (usuário→interesse)")
    print(f" θ={THETA} fixo | Wu et al., IEEE Access 2023")
    print("=" * 70)

    n_combos = len(ALPHA_P_VALUES) * len(GAMMA_PP_VALUES)
    print(f"\nEspaço de busca: {n_combos} combinações")
    print(f"α'   ∈ {ALPHA_P_VALUES}  (grupo→interesse, original=0.0)")
    print(f"γ''  ∈ {GAMMA_PP_VALUES}  (usuário→interesse, original=0.1)")
    print(f"Otimização: topologia construída 1× por fold, "
          f"pesos atualizados {n_combos}× por fold")

    # ---- Dados ----
    if args.data_dir:
        print(f"\n[Dados] Carregando dataset real: {args.data_dir}")
        raw_data = load_meetup_dataset(
            args.data_dir, max_users=args.max_users,
            verbose=True, seed=args.seed,
        )
    else:
        print("\n[Dados] Gerando dataset sintético ...")
        raw_data = generate_synthetic_meetup(
            n_users=args.n_users, n_groups=args.n_groups,
            n_interests=args.n_interests, n_events=args.n_events,
            seed=args.seed,
        )

    if not raw_data["memberships"]:
        print("\n[ERRO] Nenhuma membership carregada.")
        return

    # ---- Folds ----
    print(f"\n[Folds] Gerando {args.n_folds}-fold CV ...")
    folds = get_all_folds(
        raw_data["memberships"], n_folds=args.n_folds, seed=args.seed
    )

    k = args.top_n

    # ---- Pré-construir topologia uma vez por fold ----
    print(f"\n[Topologia] Construindo {args.n_folds} grafos base "
          f"(1 por fold) ...")
    fold_graphs = []
    for fold_idx, (train_m, test_m) in enumerate(folds):
        train_data = dict(raw_data)
        train_data["memberships"] = train_m
        # Usa parâmetros originais para a construção inicial
        hg = build_graph_topology(train_data, alpha_p=0.0, gamma_pp=0.1)
        nodes    = list(hg.G.nodes())
        node2idx = {n: i for i, n in enumerate(nodes)}
        fold_graphs.append((hg, node2idx, len(nodes), train_m, test_m))
        print(f"  Fold {fold_idx+1}: {hg.G.number_of_nodes():,} nós, "
              f"{hg.G.number_of_edges():,} arestas")

    # ---- Grid Search: apenas atualiza pesos ----
    print(f"\n[Grid Search] {n_combos} combinações × {args.n_folds} folds "
          f"= {n_combos * args.n_folds} atualizações de peso ...\n")

    combos   = list(product(ALPHA_P_VALUES, GAMMA_PP_VALUES))
    results  = []
    t_inicio = time.time()

    for idx, (alpha_p, gamma_pp) in enumerate(combos, start=1):
        alpha, alpha_pp, gamma, gamma_p = _proportional(alpha_p, gamma_pp)

        t0 = time.time()
        print(f"  [{idx:>2}/{n_combos}] "
              f"α={alpha:.3f} α'={alpha_p:.2f} α''={alpha_pp:.3f}  "
              f"γ={gamma:.3f} γ''={gamma_pp:.2f} γ'={gamma_p:.3f} ...",
              end=" ", flush=True)

        fold_mrr, fold_ndcg, fold_p, fold_r, fold_f = [], [], [], [], []

        for hg, node2idx, n_nodes, train_m, test_m in fold_graphs:
            # 1. Atualiza pesos (sem reconstruir topologia)
            update_weights(hg, alpha_p, gamma_pp)

            # 2. Reconstrói apenas a matriz esparsa At
            At = build_sparse_At(hg.G, node2idx, n_nodes)

            # 3. Executa o RWR
            recs, gt = run_fold_with_rwr(
                hg, At, train_m, test_m,
                top_n=k, seed=args.seed, eval_users=args.eval_users,
            )
            if gt is None:
                continue

            m = evaluate_all(recs, gt, k=k)
            fold_mrr.append(m["MRR"])
            fold_ndcg.append(m[f"NDCG@{k}"])
            fold_p.append(m[f"P@{k}"])
            fold_r.append(m[f"R@{k}"])
            fold_f.append(m["F-Measure"])

        elapsed = time.time() - t0
        eta     = (time.time() - t_inicio) / idx * (n_combos - idx)

        if fold_mrr:
            r = {
                "alpha":    alpha,
                "alpha_p":  alpha_p,
                "alpha_pp": alpha_pp,
                "gamma":    gamma,
                "gamma_pp": gamma_pp,
                "gamma_p":  gamma_p,
                "mrr_m":    round(np.mean(fold_mrr),  4),
                "mrr_s":    round(np.std(fold_mrr),   4),
                "ndcg_m":   round(np.mean(fold_ndcg), 4),
                "ndcg_s":   round(np.std(fold_ndcg),  4),
                "p_m":      round(np.mean(fold_p),    4),
                "p_s":      round(np.std(fold_p),     4),
                "r_m":      round(np.mean(fold_r),    4),
                "r_s":      round(np.std(fold_r),     4),
                "f_m":      round(np.mean(fold_f),    4),
                "f_s":      round(np.std(fold_f),     4),
            }
            results.append(r)
            print(f"MRR={r['mrr_m']:.4f}  NDCG={r['ndcg_m']:.4f}  "
                  f"({elapsed:.0f}s)  ETA: {eta/60:.1f} min")
        else:
            print("sem dados válidos")

    if not results:
        print("\nNenhum resultado válido.")
        return

    # ---- Saída ----
    print(f"\n{'='*70}")
    print(f" RESULTADO DO GRID SEARCH (θ={THETA}, K={k})")
    print(f" média ± desvio padrão sobre {args.n_folds} folds")
    print(f"{'='*70}")

    print_results_table(results, k)
    print_heatmap(results, "mrr_m")
    print_heatmap(results, "ndcg_m")
    interpret(results)

    out = args.output or "resultados_interesse.csv"
    save_csv(results, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_users",    type=int,   default=200)
    parser.add_argument("--n_groups",   type=int,   default=80)
    parser.add_argument("--n_interests",type=int,   default=30)
    parser.add_argument("--n_events",   type=int,   default=150)
    parser.add_argument("--top_n",      type=int,   default=5)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--n_folds",    type=int,   default=4)
    parser.add_argument("--data_dir",   type=str,   default=None)
    parser.add_argument("--max_users",  type=int,   default=None)
    parser.add_argument("--eval_users", type=int,   default=100)
    parser.add_argument("--output",     type=str,   default=None)
    args = parser.parse_args()
    main(args)
