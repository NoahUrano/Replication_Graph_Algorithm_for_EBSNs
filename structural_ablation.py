"""
Structural Ablation Study — Contribuição de Tipos de Nó
========================================================
Extensão de: "Group Recommendation Based on Heterogeneous Graph Algorithm
for EBSNs" — Wu et al., IEEE Access 2023.

Motivação:
  O grafo heterogêneo tem quatro tipos de nós: usuário (u), grupo (g),
  interesse (i) e evento (e). O artigo original nunca justifica
  empiricamente se todos os tipos de nó são necessários — assume-se
  que sim, mas isso não foi testado.

  Este script testa três variantes do grafo:
    Variante A (Grafo Completo): todos os quatro tipos de nó
    Variante B (Sem Interesse):  nós de interesse removidos
    Variante C (Sem Evento):     nós de evento removidos

  Ao comparar os três, obtemos o valor empírico de cada tipo de nó
  intermediário para a qualidade das recomendações.

Renormalização dos pesos:
  Quando um tipo de nó é removido, as arestas que o usavam deixam de
  existir, e os pesos dos demais tipos de aresta são renormalizados
  para que a soma ainda seja 1.0 por nó de origem.

  Sem nós de interesse:
    γ' (user→interest) = 0  →  γ_new = 0.75, γ''_new = 0.25
    α' (group→interest) = 0  →  α_new = 0.1, α''_new = 0.9 (inalterado)

  Sem nós de evento:
    γ'' (user→event) = 0  →  γ_new = 0.333, γ'_new = 0.667
    α  (group→event) = 0  →  α'_new = 0.0, α''_new = 1.0

Uso:
  python structural_ablation.py
  python structural_ablation.py --data_dir ./meetup_dataset-main --max_users 1000
"""

import argparse
import random
from collections import defaultdict

import numpy as np

from hetero_graph    import HeterogeneousGraph
from random_walk     import RandomWalkRecommender
from metrics         import evaluate_all
from data_generator  import generate_synthetic_meetup, get_all_folds
from real_data_loader import load_meetup_dataset


# ---------------------------------------------------------------------------
# Variantes estruturais
# ---------------------------------------------------------------------------

STRUCTURAL_VARIANTS = [
    {
        "name":          "A — Full Graph",
        "desc":          "All four node types: user, group, interest, event",
        "use_interests": True,
        "use_events":    True,
        # Parâmetros originais do artigo — todos os nós presentes
        "params": dict(
            alpha=0.1, alpha_p=0.0, alpha_pp=0.9,
            beta=0.3,  beta_p=0.7,
            gamma=0.3, gamma_p=0.6, gamma_pp=0.1,
            delta=0.3, delta_p=0.7,
        ),
    },
    {
        "name":          "B — No Interest Nodes",
        "desc":          "Interest nodes removed (γ', α' zeroed and renormalized)",
        "use_interests": False,
        "use_events":    True,
        # Renormalização: γ+γ''=0.4 → γ_new=0.75, γ''_new=0.25
        # α+α''=1.0 → inalterado (α'=0 no original)
        "params": dict(
            alpha=0.1,   alpha_p=0.0, alpha_pp=0.9,
            beta=0.3,    beta_p=0.7,
            gamma=0.75,  gamma_p=0.0, gamma_pp=0.25,
            delta=0.3,   delta_p=0.7,   # delta irrelevante sem nós de interesse
        ),
    },
    {
        "name":          "C — No Event Nodes",
        "desc":          "Event nodes removed (γ'', α zeroed and renormalized)",
        "use_interests": True,
        "use_events":    False,
        # Renormalização: γ+γ'=0.9 → γ_new=0.333, γ'_new=0.667
        # α=0 → α''_new=1.0 (α'=0 no original)
        "params": dict(
            alpha=0.0,    alpha_p=0.0, alpha_pp=1.0,
            beta=0.3,     beta_p=0.7,   # beta irrelevante sem nós de evento
            gamma=0.333,  gamma_p=0.667, gamma_pp=0.0,
            delta=0.3,    delta_p=0.7,
        ),
    },
]


# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------

def build_variant(data, variant):
    """Constrói o grafo com apenas os tipos de nó da variante."""
    p  = variant["params"]
    hg = HeterogeneousGraph(**p)

    for u, g in data.get("memberships", []):
        hg.add_membership(u, g)

    if variant["use_interests"]:
        for u, i in data.get("user_interests",  []): hg.add_user_interest(u, i)
        for g, i in data.get("group_interests",  []): hg.add_group_interest(g, i)

    if variant["use_events"]:
        for e, g in data.get("event_organizers", []): hg.add_event_organizer(e, g)
        for u, e in data.get("participations",   []): hg.add_participation(u, e)

    hg.build()
    return hg


def run_fold(hg, train_memberships, test_memberships,
             top_n, theta, seed, eval_users):
    """Roda o HeteroRandom para um único fold."""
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

    rwr  = RandomWalkRecommender(hg, theta=theta, top_n=top_n)
    recs = {}
    for uid in sampled:
        joined  = train_joined.get(uid, set())
        recs[uid] = [g for g, _ in rwr.recommend(uid, joined)]

    return recs, {u: test_truth[u] for u in sampled}


def evaluate_variant(raw_data, folds, variant, args):
    """Avalia uma variante estrutural sobre todos os folds."""
    k = args.top_n
    fold_mrr, fold_ndcg, fold_p, fold_r, fold_f = [], [], [], [], []

    for fold_idx, (train_memberships, test_memberships) in enumerate(folds):
        train_data = dict(raw_data)
        train_data["memberships"] = train_memberships

        hg = build_variant(train_data, variant)

        recs, gt = run_fold(
            hg, train_memberships, test_memberships,
            top_n=k, theta=args.theta,
            seed=args.seed, eval_users=args.eval_users,
        )
        if gt is None:
            continue

        m = evaluate_all(recs, gt, k=k)
        fold_mrr.append(m["MRR"])
        fold_ndcg.append(m[f"NDCG@{k}"])
        fold_p.append(m[f"P@{k}"])
        fold_r.append(m[f"R@{k}"])
        fold_f.append(m["F-Measure"])

    if not fold_mrr:
        return None

    return {
        "name":   variant["name"],
        "desc":   variant["desc"],
        "mrr_m":  round(np.mean(fold_mrr),  4),
        "mrr_s":  round(np.std(fold_mrr),   4),
        "ndcg_m": round(np.mean(fold_ndcg), 4),
        "ndcg_s": round(np.std(fold_ndcg),  4),
        "p_m":    round(np.mean(fold_p),    4),
        "p_s":    round(np.std(fold_p),     4),
        "r_m":    round(np.mean(fold_r),    4),
        "r_s":    round(np.std(fold_r),     4),
        "f_m":    round(np.mean(fold_f),    4),
        "f_s":    round(np.std(fold_f),     4),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    print("=" * 70)
    print(" Structural Ablation Study — Node-Type Contribution")
    print(" Extension of Wu et al., IEEE Access 2023")
    print("=" * 70)

    # ---- Dados ----
    if args.data_dir:
        print(f"\n[Data] Loading real dataset: {args.data_dir}")
        raw_data = load_meetup_dataset(
            args.data_dir, max_users=args.max_users,
            verbose=True, seed=args.seed,
        )
    else:
        print("\n[Data] Generating synthetic dataset ...")
        raw_data = generate_synthetic_meetup(
            n_users=args.n_users, n_groups=args.n_groups,
            n_interests=args.n_interests, n_events=args.n_events,
            seed=args.seed,
        )

    if not raw_data["memberships"]:
        print("\n[ERROR] No memberships loaded.")
        return

    # ---- Folds ----
    print(f"\n[Folds] Generating {args.n_folds}-fold CV ...")
    folds = get_all_folds(
        raw_data["memberships"], n_folds=args.n_folds, seed=args.seed
    )

    # ---- Avaliar variantes ----
    results = []
    k = args.top_n

    for v_idx, variant in enumerate(STRUCTURAL_VARIANTS):
        print(f"\n{'='*70}")
        print(f" Variant {v_idx+1}/3: {variant['name']}")
        print(f" {variant['desc']}")
        print(f"{'='*70}")

        # Acumula métricas diretamente — grafo construído apenas uma vez por fold
        fold_mrr, fold_ndcg, fold_p, fold_r, fold_f = [], [], [], [], []

        for fold_idx, (train_m, test_m) in enumerate(folds):
            print(f"  Fold {fold_idx+1}/{args.n_folds} ...", end=" ", flush=True)
            train_data = dict(raw_data)
            train_data["memberships"] = train_m
            hg = build_variant(train_data, variant)
            recs, gt = run_fold(
                hg, train_m, test_m,
                top_n=k, theta=args.theta,
                seed=args.seed, eval_users=args.eval_users,
            )
            if gt is None:
                print("no valid users, skipping.")
                continue
            m = evaluate_all(recs, gt, k=k)
            fold_mrr.append(m["MRR"])
            fold_ndcg.append(m[f"NDCG@{k}"])
            fold_p.append(m[f"P@{k}"])
            fold_r.append(m[f"R@{k}"])
            fold_f.append(m["F-Measure"])
            print(f"MRR={m['MRR']:.4f}  NDCG={m[f'NDCG@{k}']:.4f}")

        if fold_mrr:
            results.append({
                "name":   variant["name"],
                "desc":   variant["desc"],
                "mrr_m":  round(np.mean(fold_mrr),  4),
                "mrr_s":  round(np.std(fold_mrr),   4),
                "ndcg_m": round(np.mean(fold_ndcg), 4),
                "ndcg_s": round(np.std(fold_ndcg),  4),
                "p_m":    round(np.mean(fold_p),    4),
                "p_s":    round(np.std(fold_p),     4),
                "r_m":    round(np.mean(fold_r),    4),
                "r_s":    round(np.std(fold_r),     4),
                "f_m":    round(np.mean(fold_f),    4),
                "f_s":    round(np.std(fold_f),     4),
            })

    # ---- Tabela de resultados ----
    if not results:
        print("\nNo valid results.")
        return

    print(f"\n{'='*70}")
    print(f" STRUCTURAL ABLATION RESULTS (HeteroRandom, K={k})")
    print(f" mean ± std over {args.n_folds} folds")
    print(f"{'='*70}")

    def fmt(m, s): return f"{m:.4f}±{s:.4f}"

    hdr = (f"{'Variant':<28} {'MRR':>14} {'NDCG@K':>14}"
           f" {'P@K':>14} {'F-Measure':>14}")
    print(hdr)
    print("-" * len(hdr))

    full = next((r for r in results if "Full" in r["name"]), None)

    for r in results:
        delta = ""
        if full and r["name"] != full["name"]:
            diff = r["mrr_m"] - full["mrr_m"]
            pct  = 100 * diff / full["mrr_m"] if full["mrr_m"] else 0
            delta = f"  ({diff:+.4f} / {pct:+.1f}%)"
        print(f"{r['name']:<28} {fmt(r['mrr_m'],r['mrr_s']):>14}"
              f" {fmt(r['ndcg_m'],r['ndcg_s']):>14}"
              f" {fmt(r['p_m'],r['p_s']):>14}"
              f" {fmt(r['f_m'],r['f_s']):>14}{delta}")

    print("-" * len(hdr))

    # ---- Interpretação ----
    print("\n[Interpretation]")
    if full:
        no_int = next((r for r in results if "Interest" in r["name"]), None)
        no_evt = next((r for r in results if "Event"    in r["name"]), None)

        if no_int and no_evt:
            drop_int = full["mrr_m"] - no_int["mrr_m"]
            drop_evt = full["mrr_m"] - no_evt["mrr_m"]

            more_important = "interest" if drop_int > drop_evt else "event"
            print(f"  Removing interest nodes: MRR drops by {drop_int:+.4f}")
            print(f"  Removing event nodes:    MRR drops by {drop_evt:+.4f}")
            print(f"  → {more_important.capitalize()} nodes contribute more"
                  f" to recommendation quality in this dataset.")

            if drop_int < 0:
                print(f"  → Removing interest nodes IMPROVED MRR by"
                      f" {abs(drop_int):.4f}, suggesting that in this"
                      f" sparse subset, interest edges introduce noise"
                      f" rather than useful signal.")

            if drop_evt < 0:
                print(f"  → Removing event nodes IMPROVED MRR by"
                      f" {abs(drop_evt):.4f}, suggesting that event"
                      f" participation data is too sparse to be beneficial.")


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
