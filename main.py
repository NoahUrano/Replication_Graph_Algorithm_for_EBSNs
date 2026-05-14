"""
Main Experiment Runner
======================
Replication of: "Group Recommendation Based on Heterogeneous Graph
Algorithm for EBSNs" — Wu et al., IEEE Access 2023.

Uso:
  # dados sinteticos (teste rapido)
  python main.py

  # dataset real com subconjunto de 1000 usuarios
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
# Constroi o grafo a partir do dicionario de dados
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
# Roda todos os metodos para um fold
# ---------------------------------------------------------------------------

def run_fold(hg, train_memberships, test_memberships, top_n, theta, seed, eval_users):
    """Executa todos os metodos de recomendacao em um unico fold."""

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
# Main
# ---------------------------------------------------------------------------

def main(args):
    print("=" * 60)
    print(" Group Recommendation via Heterogeneous Graph (EBSNs)")
    print(" Replication of Wu et al., IEEE Access 2023")
    print("=" * 60)

    # ---- Step 1: Carregar dados ----
    if args.data_dir:
        print(f"\n[Step 1] Carregando dataset real de: {args.data_dir}")
        raw_data = load_meetup_dataset(
            args.data_dir, max_users=args.max_users, verbose=True, seed=args.seed
        )
    else:
        print("\n[Step 1] Gerando dataset sintetico ...")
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
    # Acumula metricas de cada fold para calcular a media no final
    fold_metrics = {m: [] for m in METHOD_ORDER}   # {metodo: [metricas_fold1, ...]}

    for fold_idx, (train_memberships, test_memberships) in enumerate(folds):
        print(f"\n{'='*60}")
        print(f" FOLD {fold_idx+1} / {args.n_folds}")
        print(f"{'='*60}")

        # Grafo construido SOMENTE com dados de treino deste fold
        train_data = dict(raw_data)
        train_data["memberships"] = train_memberships

        print(f"\n[Step 3] Construindo grafo heterogeneo (fold {fold_idx+1}) ...")
        hg = build_graph_from_data(train_data, params=GRAPH_PARAMS)
        hg.summary()

        print(f"\n[Step 4] Rodando metodos de recomendacao (fold {fold_idx+1}) ...")
        results, ground_truth = run_fold(
            hg, train_memberships, test_memberships,
            top_n=args.top_n, theta=args.theta,
            seed=args.seed, eval_users=args.eval_users,
        )

        if ground_truth is None:
            print(f"  [AVISO] Fold {fold_idx+1} sem usuarios de teste validos — pulando.")
            continue

        print(f"  Avaliando sobre {len(ground_truth)} usuarios ...")

        print(f"\n[Step 5] Metricas do fold {fold_idx+1} (K={args.top_n}):")
        print("-" * 60)
        print(f"{'Metodo':<20} {'MRR':>8} {'P@K':>8} {'R@K':>8} {'F-Measure':>10}")
        print("-" * 60)
        for method in METHOD_ORDER:
            m = evaluate_all(results[method], ground_truth, k=args.top_n)
            fold_metrics[method].append(m)
            print(f"{method:<20}  {m['MRR']:>8.4f}  {m[f'P@{args.top_n}']:>8.4f}"
                  f"  {m[f'R@{args.top_n}']:>8.4f}  {m['F-Measure']:>10.4f}")
        print("-" * 60)

    # ---- Step 6: Media dos folds (resultado final) ----
    completed = [m for m in METHOD_ORDER if fold_metrics[m]]
    if not completed:
        print("\nNenhum fold completado. Encerrando.")
        return

    n_completed = len(fold_metrics[completed[0]])
    print(f"\n{'='*60}")
    print(f" RESULTADO FINAL — media de {n_completed} fold(s)")
    print(f"{'='*60}")
    print(f"\n[Step 6] Media dos {n_completed} folds (K={args.top_n}):")
    print("-" * 60)
    print(f"{'Metodo':<20} {'MRR':>8} {'P@K':>8} {'R@K':>8} {'F-Measure':>10}")
    print("-" * 60)

    final_metrics = {}
    for method in METHOD_ORDER:
        fold_list = fold_metrics[method]
        if not fold_list:
            continue
        avg = {
            "MRR":       round(np.mean([f["MRR"]       for f in fold_list]), 4),
            f"P@{args.top_n}": round(np.mean([f[f"P@{args.top_n}"] for f in fold_list]), 4),
            f"R@{args.top_n}": round(np.mean([f[f"R@{args.top_n}"] for f in fold_list]), 4),
            "F-Measure": round(np.mean([f["F-Measure"] for f in fold_list]), 4),
        }
        final_metrics[method] = avg
        print(f"{method:<20}  {avg['MRR']:>8.4f}  {avg[f'P@{args.top_n}']:>8.4f}"
              f"  {avg[f'R@{args.top_n}']:>8.4f}  {avg['F-Measure']:>10.4f}")

    print("-" * 60)
    hetero_mrr = final_metrics.get("HeteroRandom", {}).get("MRR", 0)
    print(f"\n✓ HeteroRandom MRR (media) = {hetero_mrr:.4f}")
    print(f"  (Artigo reporta 0.511 no dataset Meetup completo, media de 4 folds.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_users",     type=int,   default=200)
    parser.add_argument("--n_groups",    type=int,   default=80)
    parser.add_argument("--n_interests", type=int,   default=30)
    parser.add_argument("--n_events",    type=int,   default=150)
    parser.add_argument("--top_n",       type=int,   default=5)
    parser.add_argument("--theta",       type=float, default=0.3)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--n_folds",     type=int,   default=4,
                        help="Numero de folds do cross-validation (padrao=4, como no artigo)")
    parser.add_argument("--data_dir",    type=str,   default=None,
                        help="Caminho para a pasta meetup_dataset-main")
    parser.add_argument("--max_users",   type=int,   default=None,
                        help="Limitar a N usuarios (ex: 1000, 5000, 10000)")
    parser.add_argument("--eval_users",  type=int,   default=100,
                        help="Usuarios avaliados por fold (padrao=100, como no artigo)")
    args = parser.parse_args()
    main(args)
