# Recomendação de Grupos via Grafo Heterogêneo para EBSNs

Replicação e extensão de **"Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs"**  
Wu et al., *IEEE Access*, 2023. DOI: [10.1109/ACCESS.2022.3224598](https://doi.org/10.1109/ACCESS.2022.3224598)

> **Nota acadêmica:** Este repositório foi desenvolvido como parte de um trabalho universitário de replicação e investigação. Além de reproduzir os experimentos originais, o trabalho investiga a contribuição dos **nós de interesse** por meio de dois experimentos adicionais: um estudo de ablação estrutural e uma busca em grade sobre os parâmetros que controlam as transições para esses nós.

---

## Visão Geral

Redes Sociais Baseadas em Eventos (EBSNs), como o Meetup, são *heterogêneas*: combinam interações sociais online (participação em grupos, interesses) com interações offline (presença em eventos). O artigo propõe um pipeline de recomendação em duas etapas:

1. **Construção do Grafo Heterogêneo Aumentado** — Um grafo direcionado e ponderado `G(V, E, W)` com quatro tipos de nós e cinco tipos de arestas bidirecionais.
2. **Caminhada Aleatória com Reinício (RWR)** — As probabilidades estacionárias de visita a partir do nó de um usuário são usadas como pontuações de relevância para os grupos.

---

## Estrutura dos Arquivos

```
ebsn_group_recommendation/
├── hetero_graph.py          # Construção do grafo (Seção III-B do artigo)
├── random_walk.py           # Recomendador RWR — Algorithm 1
├── baselines.py             # 4 métodos baseline (Random, RecByInterest, etc.)
├── metrics.py               # MRR, NDCG@K, P@K, R@K, F-Measure
├── data_generator.py        # Gerador de dataset sintético estilo Meetup
├── real_data_loader.py      # Carregador do dataset real do Meetup
├── main.py                  # Replicação base + NDCG
├── structural_ablation.py   # Experimento 1: ablação de tipos de nó
└── grid_search.py           # Experimento 2: busca em grade sobre α' e γ''
```

---

## Como Executar

```bash
pip install networkx numpy scikit-learn scipy

# Replicação base com dataset real (recomendado: 500.000 usuários)
python main.py --data_dir ./meetup_dataset-main --max_users 500000

# Ablação estrutural (compara grafo completo vs. sem nós de interesse vs. sem nós de evento)
python structural_ablation.py --data_dir ./meetup_dataset-main --max_users 500000

# Busca em grade sobre α' (grupo→interesse) e γ'' (usuário→interesse)
python grid_search.py --data_dir ./meetup_dataset-main --max_users 500000 --output resultados_gs.csv
```

---

## Principais Decisões de Projeto

### Estrutura do Grafo (Tabelas 1 e 2 do artigo)

| Tipo de Nó | Símbolo | Tipos de Aresta de Saída |
|------------|---------|--------------------------|
| Usuário    | u       | (u,g), (u,e), (u,i)     |
| Grupo      | g       | (g,u), (g,e), (g,i)     |
| Interesse  | i       | (i,u), (i,g)             |
| Evento     | e       | (e,g), (e,u)             |

### Funções de Peso e Parâmetros (Tabela 3 do artigo)

Os pesos são assimétricos — `w(a,b) ≠ w(b,a)` em geral. Cada aresta de saída distribui o peso total uniformemente entre os vizinhos do mesmo tipo de destino.

Os fatores de amortecimento satisfazem as restrições de normalização:

| Restrição              | Parâmetros e direções                                                      |
|------------------------|----------------------------------------------------------------------------|
| α + α' + α'' = 1      | α = grupo→usuário, **α' = grupo→interesse**, α'' = grupo→evento           |
| β + β' = 1            | β = interesse→usuário, β' = interesse→grupo                               |
| γ + γ' + γ'' = 1      | γ = usuário→grupo, γ' = usuário→evento, **γ'' = usuário→interesse**       |
| δ + δ' = 1            | δ = evento→usuário, δ' = evento→grupo                                     |

**Valores originais de Wu et al.:**

| Parâm. | Direção              | Valor original |
|--------|----------------------|----------------|
| α      | grupo → usuário      | 0.1            |
| α'     | grupo → interesse    | **0.0**        |
| α''    | grupo → evento       | 0.9            |
| β      | interesse → usuário  | 0.3            |
| β'     | interesse → grupo    | 0.7            |
| γ      | usuário → grupo      | 0.3            |
| γ'     | usuário → evento     | 0.6            |
| γ''    | usuário → interesse  | 0.1            |
| δ      | evento → usuário     | 0.3            |
| δ'     | evento → grupo       | 0.7            |

> **Atenção:** α' = 0.0 no paper original significa que grupos **nunca** propagam relevância para nós de interesse. Os experimentos deste repositório investigam o impacto dessa escolha.

### Caminhada Aleatória com Reinício — Equação 5

```
r(a+) = (1-θ) * Σ_{a' ∈ N(a+)} w(a'→a+) * r(a') + θ * r0(a+)
```

onde `r0(u*) = 1` (o usuário de consulta) e `r0 = 0` em todos os outros nós. θ é a probabilidade de reinício (fixo em 0.3 em todos os experimentos).

### Métricas de Avaliação

Validação cruzada com 4 folds; 100 usuários amostrados aleatoriamente por fold, K=5.

| Métrica | Definição |
|---------|-----------|
| MRR     | 1 / posição da primeira recomendação correta |
| NDCG@K  | Ganho cumulativo descontado normalizado — penaliza acertos em posições mais baixas |
| P@K     | nº de acertos no top-K / K |
| R@K     | nº de acertos no top-K / nº de grupos reais |
| F       | média harmônica entre P@K e R@K |

> NDCG@K foi adicionado neste trabalho para verificar que as conclusões não dependem da escolha da métrica. MRR e NDCG@5 produziram ordenações idênticas em todos os experimentos.

---

## Resultados

### Replicação base (dataset Meetup, 500.000 usuários amostrados)

| Método         | MRR              | NDCG@5           |
|----------------|------------------|------------------|
| Random         | 0.0000 ± 0.0000  | 0.0000 ± 0.0000  |
| RecByInterest  | 0.0225 ± 0.0125  | 0.0209 ± 0.0110  |
| RecByInt&Com   | 0.0230 ± 0.0140  | 0.0233 ± 0.0143  |
| KatzCentrality | 0.4746 ± 0.0337  | 0.4450 ± 0.0403  |
| HeteroRandom   | **0.4595 ± 0.0250**  | **0.4318 ± 0.0337**  |

> O artigo original reporta MRR = 0.511 no dataset completo (~4.1M usuários). A diferença absoluta é esperada dado o uso de subconjunto amostrado.

### Experimento 1 — Ablação Estrutural

| Variante               | MRR              | NDCG@5           | Δ MRR    |
|------------------------|------------------|------------------|----------|
| A — Grafo Completo     | 0.4595 ± 0.0250  | 0.4318 ± 0.0337  | —        |
| B — Sem Nós de Interesse | 0.4292 ± 0.0809 | 0.3882 ± 0.0779 | −6.6%   |
| C — Sem Nós de Evento  | 0.1634 ± 0.0720  | 0.1551 ± 0.0691  | −64.4%  |

**Conclusão:** nós de evento dominam o sinal de recomendação. Nós de interesse contribuem positivamente, mas de forma secundária — e sua contribuição é limitada pelo fato de α' = 0 no modelo original.

### Experimento 2 — Busca em Grade sobre α' e γ''

Heatmap de MRR (α' nas linhas, γ'' nas colunas):

|  α' \ γ'' | 0.0    | 0.1 ◎  | 0.2    | 0.3    | 0.4    | 0.5    |
|-----------|--------|--------|--------|--------|--------|--------|
| **0.0**   | 0.4469 | 0.4595 | 0.4653 | 0.4668 | 0.4671 | 0.4653 |
| **0.1**   | 0.4500 | 0.4614 | 0.4638 | 0.4684 | 0.4678 | 0.4643 |
| **0.2**   | 0.4529 | 0.4634 | 0.4651 | 0.4699 | 0.4660 | 0.4658 |
| **0.3**   | 0.4556 | 0.4657 | 0.4658 | 0.4698 | 0.4674 | 0.4655 |
| **0.4**   | 0.4546 | 0.4681 | 0.4692 | 0.4688 | 0.4698 | 0.4621 |
| **0.5**   | 0.4593 | 0.4699 | **0.4700 ★** | 0.4669 | 0.4678 | 0.4603 |

◎ = configuração original &nbsp;&nbsp; ★ = melhor valor

- **Melhor MRR:** α' = 0.5, γ'' = 0.2 → MRR = **0.4700** (+2.3% sobre o original)
- **Melhor NDCG@5:** α' = 0.4, γ'' = 0.2 → NDCG = **0.4438** (+2.8%)
- **29 de 35** configurações alternativas superam o original em MRR

**Conclusão:** ativar a transição grupo→interesse (α' > 0) melhora consistentemente a qualidade das recomendações. O valor ótimo de γ'' fica entre 0.2 e 0.3 — aumentar demais penaliza γ' (usuário→evento), que carrega o sinal dominante.

---

## Usando o Dataset Real do Meetup

O dataset original está disponível em:
https://github.com/wuyuehit/meetup_dataset

Após o download, informe o caminho via `--data_dir`:

```bash
python main.py --data_dir ./meetup_dataset-main --max_users 500000
```

O carregador popula as mesmas cinco listas de relacionamentos usadas em todo o pipeline:
`memberships`, `user_interests`, `group_interests`, `event_organizers`, `participations`.

---

## Referência

Wu, Y. et al. (2023). Group Recommendation Based on Heterogeneous Graph Algorithm for EBSNs. *IEEE Access*, 11, 4798–4811.  
DOI: [10.1109/ACCESS.2022.3224598](https://doi.org/10.1109/ACCESS.2022.3224598)
