"""
Main Experiment Runner
======================
Replication + Extension of: "Group Recommendation Based on Heterogeneous
Graph Algorithm for EBSNs" — Wu et al., IEEE Access 2023.

Extensões em relação ao artigo original:
  1. Métrica NDCG@K adicionada ao conjunto de avaliação
  2. Desvio padrão reportado entre folds (além da média)

Uso:
  # dados sintéticos (teste rápido)
  python main.py

  # dataset real com subconjunto de 1000 usuários
  python main.py --data_dir ./meetup_dataset-main --max_users 1000

  # dataset real maior, todos os 4 folds (mais fiel ao artigo)
  python main.py --data_dir ./meetup_dataset-main --max_users 100000 --seed 456
"""

import argparse
import random
from collections import defaultdict

import numpy as np

from hetero_graph     import HeterogeneousGraph
from random_walk      import RandomWalkRecommender
from baselines        import (
    random_recommendation,
    rec_by_interest,
    rec_by_interest_and_community,
    katz_recommendation,
)
from metrics          import evaluate_all
from data_generator   import generate_synthetic_meetup, split_memberships_train_test, get_all_folds
from real_data_loader import load_meetup_dataset


METHOD_ORDER = ["Random", "RecByInterest", "RecByInt&Com", "KatzCentrality", "HeteroRandom"]

GRAPH_PARAMS = dict(
    alpha=0.1, alpha_p=0.0, alpha_pp=0.9,
    beta=0.3,  beta_p=0.7,
    gamma=0.3, gamma_p=0.6, gamma_pp=0.1,
    delta=0.3, delta_p=0.7,
)


# ---------------------------------------------------------------------------
# Constrói o grafo a partir do dicionário de dados
# ---------------------------------------------------------------------------

def build_graph_from_data(data, params=None):
    params = params or {}
    hg = HeterogeneousGraph(**params)
    for u, g in data.get("memberships",      []): hg.add_membership(u, g)
    for u, i in data.get("user_interests",   []): hg.add_user_interest(u, i)
    for g, i in data.get("group_interests",  []): hg.add_group_interest(g, i)
    for e, g in data.get("event_organizers", []): hg.add_event_organizer(e, g)
    for u, e in data.get("participations",   []): hg.add_participation(u, e)
    hg.build()
    return hg


# ---------------------------------------------------------------------------
# Roda todos os métodos para um fold
# ---------------------------------------------------------------------------

def run_fold(hg, train_memberships, test_memberships, top_n, theta, seed, eval_users):
    """Executa todos os métodos de recomendação em um único fold."""

    train_joined = defaultdict(set)
    for u, g in train_memberships:
        train_joined[str(u)].add(str(g))

    test_truth = defaultdict(set)
    for u, g in test_memberships:
        test_truth[str(u)].add(str(g))

    all_test_users = [u for u in test_truth if f"u_{u}" in hg.users]
    if not all_test_users:
        return None, None

    rng = random.Random(seed)
    rng.shuffle(all_test_users)
    sampled = all_test_users[:min(eval_users, len(all_test_users))]

    rwr     = RandomWalkRecommender(hg, theta=theta, top_n=top_n)
    results = {m: {} for m in METHOD_ORDER}

    for uid in sampled:
        joined = train_joined.get(uid, set())
        results["Random"][uid]         = [g for g,_ in random_recommendation(
                                              hg, uid, joined, top_n=top_n, seed=seed)]
        results["RecByInterest"][uid]  = [g for g,_ in rec_by_interest(
                                              hg, uid, joined, top_n=top_n)]
        results["RecByInt&Com"][uid]   = [g for g,_ in rec_by_interest_and_community(
                                              hg, uid, joined, top_n=top_n)]
        results["KatzCentrality"][uid] = [g for g,_ in katz_recommendation(
                                              hg, uid, joined, top_n=top_n)]
        results["HeteroRandom"][uid]   = [g for g,_ in rwr.recommend(uid, joined)]

    ground_truth = {u: test_truth[u] for u in sampled}
    return results, ground_truth


# ---------------------------------------------------------------------------
# Imprime tabela de métricas com desvio padrão
# ---------------------------------------------------------------------------

def print_final_table(fold_metrics, top_n):
    """
    Imprime a tabela final com média ± desvio padrão entre folds.
    O desvio padrão mede o quanto os resultados variam entre os folds —
    quanto menor, mais estável e confiável é o método.
    """
    k = top_n
    print(f"\n{'Método':<20} {'MRR':>14} {'NDCG@K':>14} {'P@K':>14} {'R@K':>14} {'F-Measure':>14}")
    print("-" * 92)

    final = {}
    for method in METHOD_ORDER:
        fold_list = fold_metrics[method]
        if not fold_list:
            continue

        def mean_std(key):
            vals = [f[key] for f in fold_list]
            return np.mean(vals), np.std(vals)

        mrr_m,  mrr_s  = mean_std("MRR")
        ndcg_m, ndcg_s = mean_std(f"NDCG@{k}")
        p_m,    p_s    = mean_std(f"P@{k}")
        r_m,    r_s    = mean_std(f"R@{k}")
        f_m,    f_s    = mean_std("F-Measure")

        final[method] = {
            "MRR": mrr_m, f"NDCG@{k}": ndcg_m,
            f"P@{k}": p_m, f"R@{k}": r_m, "F-Measure": f_m,
        }

        def fmt(m, s): return f"{m:.4f}±{s:.4f}"
        print(f"{method:<20} {fmt(mrr_m,mrr_s):>14} {fmt(ndcg_m,ndcg_s):>14} "
              f"{fmt(p_m,p_s):>14} {fmt(r_m,r_s):>14} {fmt(f_m,f_s):>14}")

    print("-" * 92)
    return final


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    print("=" * 70)
    print(" Group Recommendation via Heterogeneous Graph (EBSNs)")
    print(" Replication + Extension of Wu et al., IEEE Access 2023")
    print("=" * 70)

    # ---- Step 1: Carregar dados ----
    if args.data_dir:
        print(f"\n[Step 1] Carregando dataset real de: {args.data_dir}")
        raw_data = load_meetup_dataset(
            args.data_dir, max_users=args.max_users, verbose=True, seed=args.seed
        )
    else:
        print("\n[Step 1] Gerando dataset sintético ...")
        raw_data = generate_synthetic_meetup(
            n_users=args.n_users, n_groups=args.n_groups,
            n_interests=args.n_interests, n_events=args.n_events,
            seed=args.seed,
        )

    if not raw_data["memberships"]:
        print("\n[ERRO] Nenhuma membership carregada. Verifique o caminho do dataset.")
        return

    # ---- Step 2: Gerar os 4 folds ----
    print(f"\n[Step 2] Gerando {args.n_folds}-fold CV ...")
    folds = get_all_folds(raw_data["memberships"], n_folds=args.n_folds, seed=args.seed)
    for i, (tr, te) in enumerate(folds):
        print(f"  Fold {i+1}: treino={len(tr):,}  teste={len(te):,}")

    # ---- Steps 3-5: Loop sobre os folds ----
    fold_metrics = {m: [] for m in METHOD_ORDER}

    for fold_idx, (train_memberships, test_memberships) in enumerate(folds):
        print(f"\n{'='*70}")
        print(f" FOLD {fold_idx+1} / {args.n_folds}")
        print(f"{'='*70}")

        train_data = dict(raw_data)
        train_data["memberships"] = train_memberships

        print(f"\n[Step 3] Construindo grafo heterogêneo (fold {fold_idx+1}) ...")
        hg = build_graph_from_data(train_data, params=GRAPH_PARAMS)
        hg.summary()

        print(f"\n[Step 4] Rodando métodos de recomendação (fold {fold_idx+1}) ...")
        results, ground_truth = run_fold(
            hg, train_memberships, test_memberships,
            top_n=args.top_n, theta=args.theta,
            seed=args.seed, eval_users=args.eval_users,
        )

        if ground_truth is None:
            print(f"  [AVISO] Fold {fold_idx+1} sem usuários de teste válidos — pulando.")
            continue

        print(f"  Avaliando sobre {len(ground_truth)} usuários ...")

        k = args.top_n
        print(f"\n[Step 5] Métricas do fold {fold_idx+1} (K={k}):")
        print("-" * 76)
        print(f"{'Método':<20} {'MRR':>8} {'NDCG@K':>8} {'P@K':>8} {'R@K':>8} {'F-Measure':>10}")
        print("-" * 76)
        for method in METHOD_ORDER:
            m = evaluate_all(results[method], ground_truth, k=k)
            fold_metrics[method].append(m)
            print(f"{method:<20}  {m['MRR']:>8.4f}  {m[f'NDCG@{k}']:>8.4f}"
                  f"  {m[f'P@{k}']:>8.4f}  {m[f'R@{k}']:>8.4f}  {m['F-Measure']:>10.4f}")
        print("-" * 76)

    # ---- Step 6: Resultado final com média ± desvio padrão ----
    completed = [m for m in METHOD_ORDER if fold_metrics[m]]
    if not completed:
        print("\nNenhum fold completado. Encerrando.")
        return

    n_completed = len(fold_metrics[completed[0]])
    print(f"\n{'='*70}")
    print(f" RESULTADO FINAL — média ± desvio padrão de {n_completed} fold(s)")
    print(f"{'='*70}")
    print(f"\n[Step 6] Resumo (K={args.top_n}):")

    final_metrics = print_final_table(fold_metrics, args.top_n)

    hetero_mrr  = final_metrics.get("HeteroRandom", {}).get("MRR", 0)
    hetero_ndcg = final_metrics.get("HeteroRandom", {}).get(f"NDCG@{args.top_n}", 0)
    print(f"\n✓ HeteroRandom MRR  (média) = {hetero_mrr:.4f}")
    print(f"✓ HeteroRandom NDCG (média) = {hetero_ndcg:.4f}")
    print(f"  (Artigo reporta MRR=0.511 no dataset Meetup completo, média de 4 folds.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_users",     type=int,   default=200)
    parser.add_argument("--n_groups",    type=int,   default=80)
    parser.add_argument("--n_interests", type=int,   default=30)
    parser.add_argument("--n_events",    type=int,   default=150)
    parser.add_argument("--top_n",       type=int,   default=5)
    parser.add_argument("--theta",       type=float, default=0.3)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--n_folds",     type=int,   default=4)
    parser.add_argument("--data_dir",    type=str,   default=None)
    parser.add_argument("--max_users",   type=int,   default=None)
    parser.add_argument("--eval_users",  type=int,   default=100)
    args = parser.parse_args()
    main(args)
