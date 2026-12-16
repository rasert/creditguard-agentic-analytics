# 🛡️ CreditGuard — Desafio Técnico: ML/AI Engineer Sênior

> Bem-vindo ao desafio técnico do **CreditGuard**, uma fintech brasileira de análise de crédito.
> Este repositório contém o enunciado completo do desafio. Você deve implementar a solução
> a partir do zero, usando este repositório como ponto de partida.

---

## 📌 Contexto de Negócio

A **CreditGuard** é uma fintech que processa dezenas de milhares de solicitações de crédito
por dia. O time de risco enfrenta dois problemas críticos:

1. **Modelos caixa-preta:** Os modelos atuais geram um score de risco, mas os analistas de
   crédito não conseguem entender *por que* um cliente foi aprovado ou negado. Isso cria
   fricção regulatória e dificulta a auditoria de casos.

2. **Gargalo humano:** Propostas em zona de incerteza (score entre 0.35 e 0.65) exigem revisão
   manual, sobrecarregando a equipe de analistas. A empresa quer automatizar a geração de
   laudos de análise para reduzir esse gargalo em 70%.

**Seu objetivo** é construir o sistema **CreditGuard Analytics**: uma solução híbrida que une
modelagem determinística (ML clássico com explicabilidade) e inteligência agêntica (LLM +
LangGraph) para automatizar a análise de propostas de crédito de ponta a ponta.

---

## 🗃️ Dataset

O desafio usa o dataset público **[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)** do Kaggle.

### Arquivos utilizados

| Arquivo | Descrição |
|---|---|
| `application_train.csv` | Dados de treinamento com 307.511 solicitações e label `TARGET` (1 = inadimplente) |
| `application_test.csv` | Dados de teste sem label para submissão final |

> **Instruções de download:** Veja [`data/README.md`](data/README.md).

### Sobre o dataset

- **Problema:** Classificação binária — prever se um cliente irá inadimplir (`TARGET = 1`)
- **Tamanho:** ~307k linhas de treino, ~48k de teste
- **Features:** 122 colunas (demográficas, financeiras, comportamentais)
- **Desbalanceamento:** ~8% de inadimplentes — trate isso adequadamente
- **Benchmark público:** O leaderboard da competição no Kaggle permite comparar seu AUC-ROC
  com milhares de soluções da comunidade global

---

## 🏛️ Os 5 Componentes do Sistema

O sistema CreditGuard é composto por **5 componentes integrados**, cada um mapeando um pilar
de competência esperado de um ML Engineer Sênior:

```
[Solicitação de Crédito: application_train/test.csv]
         │
         ▼
[1. Pipeline de Dados (Polars)]
         │ Feature engineering, limpeza, validação de schema
         ▼
[2. Modelo de Risco (LightGBM + SHAP)]
         │ Score de probabilidade de inadimplência
         │ SHAP values: contribuição por feature
         ▼
[3. Agente de Auditoria (LangGraph)]
         ├── Tool: query_history(client_id) → DuckDB
         ├── Tool: read_shap_explanation(prediction_id)
         └── Output: laudo estruturado em linguagem natural
         ▼
[4. API de Inferência (FastAPI + Pydantic)]
         │ POST /predict → retorna score + laudo
         ▼
[5. Observabilidade (Evidently AI + Docker)]
         Monitoramento de drift, logs de predições
```

---

## 📋 Requisitos por Componente

### Componente 1 — Pipeline de Dados

**Ferramentas:** Polars, DuckDB

- Implementar ingestão dos arquivos CSV com **Polars** (não Pandas)
- Validar o schema de entrada com **Pydantic** (tipos, ranges, valores obrigatórios)
- Aplicar feature engineering:
  - Tratamento de valores ausentes com estratégia justificada
  - Encoding de variáveis categóricas
  - Criação de pelo menos **5 features derivadas** com justificativa de negócio
- Salvar o dataset processado em **DuckDB** (arquivo `.duckdb`) para uso posterior pelo agente
- O pipeline deve ser **reproduzível** (mesma seed, mesmos outputs)

**Entregável:** módulo `src/pipeline/` com testes unitários cobrindo transformações críticas

---

### Componente 2 — Modelo de Risco

**Ferramentas:** LightGBM ou XGBoost, SHAP, scikit-learn

- Treinar um classificador binário para prever `TARGET`
- Tratar o **desbalanceamento de classes** com a estratégia de sua escolha (justifique)
- Gerar **SHAP values** para todas as predições do conjunto de validação
- Serializar o modelo treinado e os SHAP values para uso pelo agente

**Métricas esperadas (valide no conjunto de validação):**

| Métrica | Referência |
|---|---|
| AUC-ROC | ≥ 0.75 (top público do Kaggle: ~0.82) |
| AUC-PR | Documente — relevante com classes desbalanceadas |
| F1-Score (threshold otimizado) | Documente e justifique o threshold escolhido |
| KS Statistic | Documente — métrica padrão em credit scoring |

> **Referência de mercado:** O leaderboard público do Kaggle tem AUC-ROC médio de 0.78.
> Atingir 0.75+ com um pipeline limpo já é considerado sólido para um portfólio.

**Entregável:** módulo `src/model/` + notebook de análise exploratória (`notebooks/01_eda.ipynb`) e
notebook de modelagem (`notebooks/02_modeling.ipynb`)

---

### Componente 3 — Agente de Auditoria

**Ferramentas:** LangGraph, LLM API (OpenAI, Anthropic ou Gemini), DuckDB

O agente é acionado para propostas em zona de incerteza (score entre 0.35 e 0.65) ou sob
demanda via API. Ele deve:

1. **Consultar o histórico** do cliente no DuckDB usando a tool `query_client_history`
2. **Ler as explicações SHAP** da predição usando a tool `read_shap_explanation`
3. **Produzir um laudo** estruturado com:
   - Score de risco e interpretação (baixo / médio / alto)
   - As 3 features mais impactantes (positivo e negativo) em linguagem natural
   - Recomendação fundamentada (Aprovado / Revisar / Negado)
   - Nível de confiança da recomendação

**Requisitos de engenharia do agente:**
- Graph de estado definido com **LangGraph** (nós, edges, estado tipado com Pydantic)
- Pelo menos **2 tools** implementadas e testadas
- O agente deve ser **avaliado** com um harness de evals: defina pelo menos 5 casos de teste
  com input/output esperado e implemente uma função de avaliação (`LLM-as-a-Judge` ou
  comparação determinística)

**Entregável:** módulo `src/agent/` + `tests/evals/` com o harness de avaliação

---

### Componente 4 — API de Inferência

**Ferramentas:** FastAPI, Pydantic, uvicorn

- Implementar endpoint `POST /predict` com:
  - Input: dados de uma solicitação de crédito (schema Pydantic)
  - Output: `{ score, risk_level, shap_summary, agent_verdict, confidence }`
- Implementar endpoint `GET /health` e `GET /metrics`
- Validação de input rigorosa com mensagens de erro claras
- Documentação automática via Swagger (`/docs`)

**Entregável:** módulo `src/api/` com testes de integração do endpoint `/predict`

---

### Componente 5 — MLOps e Observabilidade

**Ferramentas:** Docker (multi-stage build), Evidently AI, docker-compose

- **Dockerfile** multi-stage (builder + runtime) com imagem final < 500MB
- **docker-compose.yml** orquestrando: API + banco DuckDB + painel de monitoramento
- **Monitoramento de data drift** com Evidently AI:
  - Relatório de drift comparando distribuição de features em produção vs. treino
  - Pelo menos 1 métrica de drift monitorada com alerta configurado
- CI/CD com **GitHub Actions**: lint (ruff), type check (pyrefly), testes (pytest)

**Entregável:** `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` funcional

---

## 📐 Critérios de Avaliação

A entrega será avaliada nos seguintes critérios. Use esta rubrica para auto-avaliar sua solução
antes de considerar o desafio concluído:

### 🔵 Engenharia de Software (25 pontos)

| Critério | Peso |
|---|---|
| Arquitetura modular e Clean Architecture (`src/domain`, `src/pipeline`, etc.) | 8 pts |
| Type hints completos e pyrefly sem erros | 5 pts |
| Testes unitários com cobertura ≥ 70% (`pytest`, `pytest-cov`) | 7 pts |
| Formatação com `ruff` sem warnings e `pyproject.toml` configurado | 5 pts |

### 🟢 Pipeline e Dados (15 pontos)

| Critério | Peso |
|---|---|
| Pipeline Polars funcional e reproduzível | 5 pts |
| Validação de schema com Pydantic na entrada | 5 pts |
| Feature engineering justificado e documentado | 5 pts |

### 🟡 Modelagem (20 pontos)

| Critério | Peso |
|---|---|
| AUC-ROC ≥ 0.75 no conjunto de validação | 8 pts |
| SHAP values calculados e armazenados corretamente | 6 pts |
| Tratamento de desbalanceamento com justificativa | 3 pts |
| EDA e análise de negócio no notebook | 3 pts |

### 🟠 Agente LangGraph (25 pontos)

| Critério | Peso |
|---|---|
| Grafo LangGraph funcional com estado tipado | 8 pts |
| Tools implementadas e integradas ao grafo | 7 pts |
| Laudo gerado em linguagem natural coerente com o score/SHAP | 5 pts |
| Harness de evals com ≥ 5 casos de teste | 5 pts |

### 🔴 MLOps (15 pontos)

| Critério | Peso |
|---|---|
| Dockerfile multi-stage funcional (`docker build` sem erros) | 5 pts |
| `docker-compose up` sobe toda a stack | 5 pts |
| Relatório de drift com Evidently AI gerado | 5 pts |

---

## 📁 Estrutura Esperada na Entrega

```
creditguard-agentic-analytics/
├── .github/
│   └── workflows/
│       └── ci.yml                # CI: ruff + pyrefly + pytest
├── data/
│   └── README.md                 # Instruções de download do dataset
├── notebooks/
│   ├── 01_eda.ipynb              # Análise exploratória
│   └── 02_modeling.ipynb         # Experimentação e avaliação do modelo
├── src/
│   ├── domain/                   # Entidades, interfaces abstratas, contratos
│   ├── pipeline/                 # Ingestão, feature engineering (Polars)
│   ├── model/                    # Treino, avaliação, SHAP, serialização
│   ├── agent/                    # Grafo LangGraph, tools, prompts
│   ├── observability/            # Relatórios Evidently AI
│   └── api/                      # FastAPI, schemas Pydantic, routers
├── tests/
│   ├── unit/                     # Testes unitários por módulo
│   └── evals/                    # Harness de avaliação do agente
├── Dockerfile                    # Build multi-stage
├── docker-compose.yml            # Stack completa
├── pyproject.toml                # uv + ruff + pyrefly + pytest
├── Makefile                      # Targets de conveniência (lint, test, run)
└── README.md                     # Este arquivo
```

---

## 🚀 Como Começar

```bash
# 1. Clone este repositório
git clone https://github.com/rasert/creditguard-agentic-analytics.git
cd creditguard-agentic-analytics

# 2. Baixe o dataset (veja data/README.md)

# 3. Instale as dependências (uv recomendado)
uv sync

# 4. Execute o pipeline de dados
python -m src.pipeline.run

# 5. Treine o modelo
python -m src.model.train

# 6. Suba a stack completa
docker-compose up
```

---

## 🔗 Referências

- [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Evidently AI Documentation](https://docs.evidentlyai.com/)
- [LightGBM Documentation](https://lightgbm.readthedocs.io/)
- [Polars User Guide](https://docs.pola.rs/)

---

> **Nota:** Este é um desafio de portfólio pessoal, baseado nos take-home tests de empresas
> como PicPay, iFood e Hex. O objetivo é exercitar os 5 pilares de competência de um
> ML/AI Engineer Sênior. Você **não deve** implementar uma solução trivial — a qualidade
> do código e das decisões de engenharia são tão importantes quanto as métricas do modelo.
