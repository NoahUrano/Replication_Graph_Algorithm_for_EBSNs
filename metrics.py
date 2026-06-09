"""
Métricas de Avaliação para o Sistema de Recomendação de Grupos
Baseado em: "Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"
IEEE Access, 2023 — Seção IV-B, Equações (6)-(9).

Métricas originais do artigo:
  - MRR  (Equação 6): Mean Reciprocal Rank
  - P@K  (Equação 7): Precision at K
  - R@K  (Equação 8): Recall at K
  - F    (Equação 9): F-Measure (média harmônica entre P e R)

Métrica adicionada nesta extensão:
  - NDCG@K: Normalized Discounted Cumulative Gain
    Diferença em relação ao MRR: o MRR considera apenas a posição do
    PRIMEIRO acerto. O NDCG considera TODOS os acertos na lista, dando
    peso logaritmicamente decrescente conforme a posição. Um acerto na
    posição 1 vale mais que na posição 3, que vale mais que na posição 5.
    Isso captura melhor a qualidade global do ranking recomendado.
"""

import numpy as np
from typing import List, Dict, Set


def mean_reciprocal_rank(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]]
) -> float:
    """
    MRR = (1/|S|) * Σ_{u ∈ S} (1 / rank_u)

    onde rank_u é a posição do PRIMEIRO grupo corretamente recomendado
    para o usuário u na lista ranqueada de recomendações.
    """
    reciprocal_ranks = []
    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        rr = 0.0
        for rank, group in enumerate(rec_list, start=1):
            if group in true_groups:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def precision_at_k(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int
) -> float:
    """
    P@K = (1/|S|) * Σ_{u ∈ S} (número de grupos corretos no top-K) / K
    """
    precisions = []
    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        top_k = rec_list[:k]
        hits = sum(1 for g in top_k if g in true_groups)
        precisions.append(hits / k if k > 0 else 0.0)

    return float(np.mean(precisions)) if precisions else 0.0


def recall_at_k(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int
) -> float:
    """
    R@K = (1/|S|) * Σ_{u ∈ S} (número de grupos corretos no top-K)
                               / (número de grupos reais no ground truth)
    """
    recalls = []
    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        if not true_groups:
            continue
        top_k = rec_list[:k]
        hits = sum(1 for g in top_k if g in true_groups)
        recalls.append(hits / len(true_groups))

    return float(np.mean(recalls)) if recalls else 0.0


def f_measure(precision: float, recall: float) -> float:
    """
    F-Measure = 2 * (precision * recall) / (precision + recall)
    """
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def ndcg_at_k(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int
) -> float:
    """
    NDCG@K = (1/|S|) * Σ_{u ∈ S}  DCG_u@K / IDCG_u@K

    DCG_u@K  = Σ_{i=1}^{K}  rel_i / log2(i + 1)
    IDCG_u@K = DCG da lista ideal (todos os acertos nas primeiras posições)

    onde rel_i ∈ {0, 1}: 1 se o grupo na posição i está no ground truth.

    Intuição: um acerto na posição 1 contribui 1/log2(2) = 1.0,
    na posição 2 contribui 1/log2(3) ≈ 0.63,
    na posição 3 contribui 1/log2(4) = 0.5, e assim por diante.

    Diferença-chave em relação ao MRR:
      - MRR: só o primeiro acerto importa
      - NDCG: todos os acertos importam, ponderados pela posição
    """
    ndcg_scores = []

    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        if not true_groups:
            continue

        # DCG: percorre o top-K e acumula ganho descontado
        dcg = 0.0
        top_k = rec_list[:k]
        for i, group in enumerate(top_k, start=1):
            if group in true_groups:
                dcg += 1.0 / np.log2(i + 1)

        # IDCG: lista ideal — tantos acertos quanto possível, todos no topo
        # O número máximo de acertos possíveis dentro de K posições
        n_relevant = min(len(true_groups), k)
        idcg = sum(1.0 / np.log2(i + 1) for i in range(1, n_relevant + 1))

        if idcg > 0:
            ndcg_scores.append(dcg / idcg)

    return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0


def evaluate_all(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int = 5
) -> Dict[str, float]:
    """
    Calcula todas as métricas de avaliação de uma vez.

    Retorna dicionário com: 'MRR', 'NDCG@K', 'P@K', 'R@K', 'F-Measure'.
    """
    mrr  = mean_reciprocal_rank(recommendations, ground_truth)
    ndcg = ndcg_at_k(recommendations, ground_truth, k)
    p    = precision_at_k(recommendations, ground_truth, k)
    r    = recall_at_k(recommendations, ground_truth, k)
    f    = f_measure(p, r)

    return {
        "MRR":        round(mrr,  4),
        f"NDCG@{k}":  round(ndcg, 4),
        f"P@{k}":     round(p,    4),
        f"R@{k}":     round(r,    4),
        "F-Measure":  round(f,    4),
    }
