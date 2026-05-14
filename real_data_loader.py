"""
Real Meetup Dataset Loader — versao eficiente em RAM
=====================================================
Estrategia de leitura em duas passagens:
  1a passagem: percorre user_group linha a linha coletando APENAS os IDs
               dos usuarios (sem guardar os pares) → pico de RAM minimo
  Sorteia N usuarios aleatorios do conjunto coletado
  2a passagem: percorre cada arquivo linha a linha e guarda SOMENTE
               as linhas cujo usuario esta no conjunto sorteado

Comparacao de RAM com a versao anterior (para --max_users 100000):
  Antes : carrega ~50M pares em RAM, depois filtra  →  ~4-6 GB de pico
  Depois: nunca acumula mais do que o resultado final →  ~0.5-1 GB de pico
"""

import os
import zipfile
import io
import random


# ---------------------------------------------------------------------------
# Interface publica
# ---------------------------------------------------------------------------

def load_meetup_dataset(data_dir, max_users=None, verbose=True, seed=42):
    network_dir = os.path.join(data_dir, "meetup_network")
    tag_dir     = os.path.join(data_dir, "meetup_tag")

    user_group_path   = _find_path(network_dir, "user_group")
    user_event0_path  = _find_path(network_dir, "user_event-0")
    user_event1_path  = _find_path(network_dir, "user_event-1")
    event_group_path  = _find_path(network_dir, "event_group")
    user_tag_path     = _find_path(tag_dir,     "user_tag")
    group_tag_path    = _find_path(tag_dir,     "group_tag")

    # ---- Passo 1: descobrir quais usuarios existem no dataset ----
    if max_users is not None:
        if verbose:
            print(f"  Coletando IDs de usuarios em user_group ...")
        all_user_ids = _collect_first_column(user_group_path)
        if verbose:
            print(f"  Total de usuarios no dataset: {len(all_user_ids):,}")

        rng = random.Random(seed)
        if max_users >= len(all_user_ids):
            allowed_users = all_user_ids
        else:
            allowed_users = set(rng.sample(sorted(all_user_ids), max_users))
        if verbose:
            print(f"  Amostrando {len(allowed_users):,} usuarios aleatorios (seed={seed}) ...")
    else:
        allowed_users = None   # None = aceitar todos

    # ---- Passo 2: ler cada arquivo filtrando durante a leitura ----
    memberships = _load_filtered(
        user_group_path, allowed_col=0, allowed_vals=allowed_users,
        verbose=verbose, label="memberships (user->group)")

    part0 = _load_filtered(
        user_event0_path, allowed_col=0, allowed_vals=allowed_users,
        verbose=verbose, label="participacoes parte 0")
    part1 = _load_filtered(
        user_event1_path, allowed_col=0, allowed_vals=allowed_users,
        verbose=verbose, label="participacoes parte 1")
    participations = part0 + part1
    if verbose:
        print(f"  Total participacoes: {len(participations):,}")

    # event_group: manter eventos que envolvem grupos dos usuarios filtrados
    # — primeiro precisamos saber quais grupos existem
    allowed_groups = {g for _, g in memberships} if memberships else None
    allowed_events = {e for _, e in participations} if participations else None

    event_organizers = _load_filtered(
        event_group_path, allowed_col=0, allowed_vals=allowed_events,
        verbose=verbose, label="event organizers (event->group)")

    user_interests = _load_filtered(
        user_tag_path, allowed_col=0, allowed_vals=allowed_users,
        verbose=verbose, label="user interests (user->tag)")

    group_interests = _load_filtered(
        group_tag_path, allowed_col=0, allowed_vals=allowed_groups,
        verbose=verbose, label="group interests (group->tag)")

    if verbose and max_users is not None:
        _print_stats(memberships, user_interests, group_interests,
                     event_organizers, participations)

    return {
        "memberships":       memberships,
        "user_interests":    user_interests,
        "group_interests":   group_interests,
        "event_organizers":  event_organizers,
        "participations":    participations,
    }


# ---------------------------------------------------------------------------
# Funcoes internas
# ---------------------------------------------------------------------------

def _find_path(folder, base_name):
    """Retorna o caminho do arquivo (csv puro, .csv.zip ou .zip)."""
    for suffix in (".csv", ".csv.zip", ".zip"):
        path = os.path.join(folder, base_name + suffix)
        if os.path.exists(path):
            return path
    return None


def _open_file(path):
    """Abre o arquivo e retorna um iterador de linhas de texto.
    Funciona para CSV puro ou ZIP (abre o primeiro CSV dentro)."""
    if path is None:
        return iter([])
    if path.endswith(".zip"):
        zf = zipfile.ZipFile(path, "r")
        csv_names = [n for n in zf.namelist()
                     if n.endswith(".csv") and not n.startswith("__MACOSX")]
        if not csv_names:
            zf.close()
            return iter([])
        f = zf.open(csv_names[0])
        return io.TextIOWrapper(f, encoding="utf-8")
    else:
        return open(path, "r", encoding="utf-8")


def _parse_line(line):
    line = line.strip()
    if not line:
        return None
    parts = line.split(",") if "," in line else line.split()
    if len(parts) >= 2:
        return (parts[0].strip(), parts[1].strip())
    return None


def _collect_first_column(path):
    """Percorre o arquivo e retorna o conjunto de valores da primeira coluna."""
    ids = set()
    for line in _open_file(path):
        result = _parse_line(line)
        if result:
            ids.add(result[0])
    return ids


def _load_filtered(path, allowed_col, allowed_vals, verbose, label):
    """
    Le o arquivo linha a linha e retorna apenas as linhas onde
    a coluna `allowed_col` esta em `allowed_vals`.
    Se allowed_vals=None, aceita todas as linhas.
    """
    if path is None:
        print(f"  [AVISO] Arquivo nao encontrado para: {label}")
        return []

    pairs = []
    for line in _open_file(path):
        result = _parse_line(line)
        if result is None:
            continue
        if allowed_vals is None or result[allowed_col] in allowed_vals:
            pairs.append(result)

    if verbose:
        fname = os.path.basename(path)
        print(f"  Carregado {len(pairs):>12,}  {label}  [{fname}]")
    return pairs


def _print_stats(memberships, user_interests, group_interests,
                 event_organizers, participations):
    users  = len({u for u, _ in memberships})
    groups = len({g for _, g in memberships})
    events = len({e for e, _ in event_organizers})
    print(f"  Apos filtro:")
    print(f"    Usuarios: {users:,}  Grupos: {groups:,}  Eventos: {events:,}")
    print(f"    Memberships: {len(memberships):,}  Participacoes: {len(participations):,}")
    print(f"    Interesses usuario: {len(user_interests):,}  Interesses grupo: {len(group_interests):,}")
