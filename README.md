# Recomendação de Grupos via Grafo Heterogêneo para EBSNs

Replicação de **"Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"**  
Wu et al., *IEEE Access*, 2023. DOI: [10.1109/ACCESS.2022.3224598](https://doi.org/10.1109/ACCESS.2022.3224598)

> **Nota acadêmica:** Este repositório foi desenvolvido como parte de um trabalho de replicação universitário. O objetivo foi reproduzir os experimentos e resultados descritos no artigo original, implementando o pipeline completo de construção do grafo heterogêneo, caminhada aleatória com reinício (RWR) e avaliação comparativa com os baselines propostos pelos autores.

---

## Visão Geral

Redes Sociais Baseadas em Eventos (EBSNs, do inglês *Event-Based Social Networks*), como o Meetup, são *heterogêneas*: combinam interações sociais online (participação em grupos, interesses) com interações offline (presença em eventos). O artigo propõe um pipeline de recomendação em duas etapas:

1. **Construção do Grafo Heterogêneo Aumentado** — Um grafo direcionado e ponderado `G(V, E, W)` com quatro tipos de nós e cinco tipos de arestas bidirecionais.
2. **Caminhada Aleatória com Reinício (RWR)** — As probabilidades estacionárias de visita a partir do nó de um usuário são usadas como pontuações de relevância para os grupos.

---

## Estrutura dos Arquivos

```
ebsn_group_recommendation/
├── hetero_graph.py     # Construção do grafo (Seção III-B do artigo)
├── random_walk.py      # Recomendador RWR — Algorithm 1
├── baselines.py        # 4 métodos baseline (Random, RecByInterest, etc.)
├── metrics.py          # MRR, P@K, R@K, F-Measure (Equações 6–9)
├── data_generator.py   # Gerador de dataset sintético estilo Meetup
├── real_data_loader.py # Carregador do dataset real do Meetup
├── visualize_graph.py  # Visualização do grafo (matplotlib + networkx)
└── main.py             # Executor do experimento completo
```

---

## Como Executar

```bash
pip install networkx numpy scikit-learn scipy

# Execução com dataset sintético padrão (200 usuários, 80 grupos)
python main.py

# Execução maior
python main.py --n_users 500 --n_groups 200 --n_interests 50 --n_events 400
```

---

## Principais Decisões de Projeto

### Estrutura do Grafo (Tabelas 1 e 2 do artigo)

| Tipo de Nó | Símbolo | Tipos de Aresta |
|------------|---------|-----------------|
| Usuário    | u       | (u,g), (u,i), (u,e) |
| Grupo      | g       | (g,u), (g,i), (g,e) |
| Interesse  | i       | (i,u), (i,g) |
| Evento     | e       | (e,g), (e,u) |

### Funções de Peso (Tabela 3)

Os pesos são assimétricos — `w(a,b) ≠ w(b,a)` em geral. Cada aresta de saída de um nó distribui o peso total uniformemente entre os vizinhos do mesmo tipo:

- `w(u→g) = γ' / |N_g(u)|`  (usuário→grupo: quantos grupos esse usuário entrou?)
- `w(g→u) = α''/ |N_u(g)|`  (grupo→usuário: quantos membros esse grupo tem?)
- etc. (ver Tabela 3 no artigo ou `hetero_graph.py`)

Os fatores de amortecimento devem satisfazer as restrições de normalização (Equações 1–4):
α + α' + α'' = 1, β + β' = 1, γ + γ' + γ'' = 1, δ + δ' = 1.

### Caminhada Aleatória com Reinício — Equação 5

```
r(a+) = (1-θ) * Σ_{a' ∈ N(a+)} w(a'→a+) * r(a') + θ * r0(a+)
```

onde `r0(u*) = 1` (o usuário de consulta) e `r0 = 0` em todos os outros nós. θ é a probabilidade de reinício (padrão 0.3, melhor valor encontrado na Tabela 5 do artigo).

### Avaliação (Equações 6–9)

Validação cruzada com 4 folds; 100 usuários amostrados aleatoriamente por fold.

| Métrica | Definição |
|---------|-----------|
| MRR     | 1/posição da primeira recomendação correta |
| P@K     | nº de acertos no top-K / K |
| R@K     | nº de acertos no top-K / nº de grupos reais |
| F       | média harmônica entre P@K e R@K |

### Resultados (artigo, dataset real Meetup — Tabela 6)

| Método         | MRR   |
|----------------|-------|
| Random         | 0,001 |
| RecByInterest  | 0,027 |
| RecByInt&Com   | 0,043 |
| KatzCentrality | 0,345 |
| HeteroRandom   | **0,511** |

---

## Usando o Dataset Real do Meetup

O dataset original está disponível em:
https://github.com/wuyuehit/meetup_dataset

Após o download, informe o caminho via `--data_dir`:

```bash
python main.py --data_dir ./meetup_dataset-main --max_users 1000
```

O carregador popula as mesmas cinco listas de relacionamentos usadas em todo o pipeline:
`memberships`, `user_interests`, `group_interests`, `event_organizers`, `participations`.

---

## Referência

Wu, Y. et al. (2023). Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs. *IEEE Access*, 11, 4798–4811.  
DOI: [10.1109/ACCESS.2022.3224598](https://doi.org/10.1109/ACCESS.2022.3224598)
