"""
Gerador de Dataset Sintético EBSN
=================================
Gera um dataset pequeno, mas estruturalmente fiel, que imita os dados do
Meetup utilizados no artigo (Tabela 4). Como o dataset real do Meetup não
está publicamente disponível junto com este artigo, este módulo cria um
dataset sintético reproduzível para testar toda a pipeline.

Estatísticas do dataset real para referência (Tabela 4):
  Usuários: 5,153,886 | Eventos: 5,183,840 | RSVPs: 42,733,136
  Grupos: 97,587   | Membros: 10,704,068 | Interesses: 77,810
"""

import random
import numpy as np
from collections import defaultdict


def generate_synthetic_meetup(
    n_users     = 200,
    n_groups    = 80,
    n_interests = 30,
    n_events    = 150,
    avg_memberships_per_user  = 5,
    avg_interests_per_user    = 3,
    avg_interests_per_group   = 2,
    avg_events_per_group      = 3,
    avg_rsvps_per_user        = 4,
    seed = 42,
):
    """
    Retorna um dicionário com as chaves:
      memberships       : lista de (user_id, group_id)
      user_interests    : lista de (user_id, interest_id)
      group_interests   : lista de (group_id, interest_id)
      event_organizers  : lista de (event_id, group_id)
      participations    : lista de (user_id, event_id)

    Clusters de interesse são utilizados para que usuários semelhantes
    naturalmente acabem em grupos semelhantes, tornando o problema de
    recomendação não trivial.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    users     = list(range(n_users))
    groups    = list(range(n_groups))
    interests = list(range(n_interests))
    events    = list(range(n_events))

    # ---- Clusters de interesse: divide os interesses em K clusters ----
    # Usuários e grupos dentro do mesmo cluster compartilham interesses
    K = 5  # número de clusters de tópicos
    interest_clusters = defaultdict(list)
    for idx, i in enumerate(interests):
        interest_clusters[idx % K].append(i)

    user_cluster = {u: rng.randint(0, K - 1) for u in users}
    group_cluster = {g: rng.randint(0, K - 1) for g in groups}

    # ---- Associações de membros aos grupos ----
    memberships = []
    for u in users:
        uc = user_cluster[u]
        # geralmente entra em grupos do mesmo cluster, ocasionalmente em outros
        same_cluster = [g for g in groups if group_cluster[g] == uc]
        other        = [g for g in groups if group_cluster[g] != uc]
        n_join = max(1, int(np.random.poisson(avg_memberships_per_user)))
        n_same = max(0, int(n_join * 0.75))
        n_other = n_join - n_same
        chosen = set()
        chosen |= set(rng.sample(same_cluster, min(n_same, len(same_cluster))))
        chosen |= set(rng.sample(other, min(n_other, len(other))))
        for g in chosen:
            memberships.append((u, g))

    # ---- Interesses dos usuários ----
    user_interests = []
    for u in users:
        uc = user_cluster[u]
        pool = interest_clusters[uc] + rng.sample(interests, 2)
        n_int = max(1, int(np.random.poisson(avg_interests_per_user)))
        chosen = rng.sample(pool, min(n_int, len(pool)))
        for i in chosen:
            user_interests.append((u, i))

    # ---- Interesses dos grupos ----
    group_interests = []
    for g in groups:
        gc = group_cluster[g]
        pool = interest_clusters[gc]
        n_int = max(1, int(np.random.poisson(avg_interests_per_group)))
        chosen = rng.sample(pool, min(n_int, len(pool)))
        for i in chosen:
            group_interests.append((g, i))

    # ---- Organizadores de eventos (cada evento é organizado por exatamente um grupo) ----
    event_organizers = []
    for e in events:
        g = rng.choice(groups)
        event_organizers.append((e, g))

    # ---- Participações ----
    # Usuários tendem a participar de eventos organizados por grupos
    # dos quais fazem parte
    user_groups = defaultdict(set)
    for u, g in memberships:
        user_groups[u].add(g)

    group_events = defaultdict(set)
    for e, g in event_organizers:
        group_events[g].add(e)

    participations = []
    for u in users:
        # Coleta eventos dos grupos nos quais o usuário entrou
        candidate_events = set()
        for g in user_groups[u]:
            candidate_events |= group_events[g]
        candidate_events = list(candidate_events)
        if not candidate_events:
            continue
        n_attend = max(1, int(np.random.poisson(avg_rsvps_per_user)))
        chosen = rng.sample(candidate_events, min(n_attend, len(candidate_events)))
        for e in chosen:
            participations.append((u, e))

    print(f"Synthetic dataset generated:")
    print(f"  Users: {n_users}, Groups: {n_groups}, Interests: {n_interests}, Events: {n_events}")
    print(f"  Memberships: {len(memberships)}, User-Interests: {len(user_interests)}")
    print(f"  Group-Interests: {len(group_interests)}, Participations: {len(participations)}")

    return {
        "memberships":       memberships,
        "user_interests":    user_interests,
        "group_interests":   group_interests,
        "event_organizers":  event_organizers,
        "participations":    participations,
    }


def split_memberships_train_test(memberships, n_folds=4, seed=42):
    """
    Validação cruzada 4-fold conforme descrito no artigo (Seção IV-B).

    Divide a lista de memberships de forma que 3/4 dos grupos de cada
    usuário sejam usados para treino e 1/4 seja reservado para teste.

    Retorna (train_memberships, test_memberships) para um fold.
    """
    rng = random.Random(seed)

    # Agrupa memberships por usuário
    user_to_groups = defaultdict(list)
    for u, g in memberships:
        user_to_groups[u].append(g)

    train_memberships = []
    test_memberships  = []

    for u, gs in user_to_groups.items():
        shuffled = gs[:]
        rng.shuffle(shuffled)

        # Usa o último 1/n_folds como teste
        split_idx = max(1, int(len(shuffled) * (n_folds - 1) / n_folds))
        train_memberships.extend((u, g) for g in shuffled[:split_idx])
        test_memberships.extend((u, g)  for g in shuffled[split_idx:])

    return train_memberships, test_memberships


def get_all_folds(memberships, n_folds=4, seed=42):
    """
    Gera todos os n_folds splits da validação cruzada 4-fold,
    conforme descrito na Seção IV-B.

    Para cada fold k (0 até n_folds-1):
      - teste  = o k-ésimo bloco de memberships de cada usuário
      - treino = todos os outros blocos

    Retorna uma lista com n_folds tuplas:
      [(train_k, test_k), ...]
    """
    rng = random.Random(seed)

    # Agrupa memberships por usuário e embaralha uma única vez
    user_to_groups = defaultdict(list)
    for u, g in memberships:
        user_to_groups[u].append(g)

    # Para cada usuário, divide seus grupos em n_folds blocos
    user_blocks = {}
    for u, gs in user_to_groups.items():
        shuffled = gs[:]
        rng.shuffle(shuffled)
        blocks = []
        n = len(shuffled)
        for k in range(n_folds):
            start = k * n // n_folds
            end   = (k + 1) * n // n_folds
            blocks.append(shuffled[start:end])
        user_blocks[u] = blocks

    # Monta os n_folds splits:
    # fold k usa o bloco k como teste e o restante como treino
    folds = []
    for fold_k in range(n_folds):
        train_memberships = []
        test_memberships  = []
        for u, blocks in user_blocks.items():
            for k, block in enumerate(blocks):
                for g in block:
                    if k == fold_k:
                        test_memberships.append((u, g))
                    else:
                        train_memberships.append((u, g))
        folds.append((train_memberships, test_memberships))

    return folds
