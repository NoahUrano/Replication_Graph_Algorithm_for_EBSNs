"""
Métricas de Avaliação para o Sistema de Recomendação de Grupos
Baseado em: "Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"
IEEE Access, 2023 — Seção IV-B, Equações (6)-(9).

Métricas utilizadas:
  - MRR  (Equação 6): Mean Reciprocal Rank
  - P@K  (Equação 7): Precision at K
  - R@K  (Equação 8): Recall at K
  - F    (Equação 9): F-Measure (média harmônica entre P e R)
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

    Parâmetros
    ----------
    recommendations : dict
        {user_id: [group_id_1, group_id_2, ...]}  (ordenado por score, melhor primeiro)
    ground_truth : dict
        {user_id: conjunto de grupos reais nos quais o usuário entrou}

    Retorno
    -------
    float : valor do MRR
    """
    reciprocal_ranks = []
    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        rr = 0.0
        for rank, group in enumerate(rec_list, start=1):
            if group in true_groups:
                rr = 1.0 / rank
                break  # apenas o primeiro acerto conta para o MRR
        reciprocal_ranks.append(rr)

    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def precision_at_k(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int
) -> float:
    """
    P@K = (1/|S|) * Σ_{u ∈ S} (número de grupos corretos no top-K) / K

    Parâmetros
    ----------
    recommendations : dict
    ground_truth : dict
    k : int  — número de recomendações consideradas

    Retorno
    -------
    float : Precision@K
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

    Parâmetros
    ----------
    recommendations : dict
    ground_truth : dict
    k : int

    Retorno
    -------
    float : Recall@K
    """
    recalls = []
    for user_id, rec_list in recommendations.items():
        true_groups = ground_truth.get(user_id, set())
        if not true_groups:
            continue  # ignora usuários sem grupos reais conhecidos
        top_k = rec_list[:k]
        hits = sum(1 for g in top_k if g in true_groups)
        recalls.append(hits / len(true_groups))

    return float(np.mean(recalls)) if recalls else 0.0


def f_measure(precision: float, recall: float) -> float:
    """
    F-Measure = 2 * (precision * recall) / (precision + recall)

    Retorna 0.0 quando precision e recall são ambos 0
    (para evitar divisão por zero).
    """
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_all(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int = 5
) -> Dict[str, float]:
    """
    Função auxiliar que calcula as quatro métricas de uma vez.

    Retorna um dicionário com as chaves: 'MRR', 'P@K', 'R@K', 'F-Measure'.
    """
    mrr = mean_reciprocal_rank(recommendations, ground_truth)
    p   = precision_at_k(recommendations, ground_truth, k)
    r   = recall_at_k(recommendations, ground_truth, k)
    f   = f_measure(p, r)

    return {
        "MRR":       round(mrr, 4),
        f"P@{k}":    round(p,   4),
        f"R@{k}":    round(r,   4),
        "F-Measure": round(f,   4),
    }
