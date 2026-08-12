# 📘 CHALLENGE.md — Guia Técnico Detalhado

> Este documento complementa o `README.md` com especificações técnicas precisas,
> exemplos de entrada/saída e decisões de design que devem ser justificadas na entrega.

---

## Parte 1 — Pipeline de Dados

### Objetivo
Transformar os arquivos CSV brutos em um dataset limpo e enriquecido, pronto para modelagem.

### Especificação Técnica

**Entrada esperada:**
```
data/raw/application_train.csv   # 307.511 linhas × 122 colunas
data/raw/application_test.csv    # 48.744 linhas × 121 colunas (sem TARGET)
```

**Saída esperada:**
```
data/processed/train_features.parquet     # Dataset de treino processado
data/processed/test_features.parquet      # Dataset de teste processado
data/processed/creditguard.duckdb         # Banco DuckDB com histórico dos clientes
```

**Schema de entrada (Pydantic) — campos obrigatórios:**

```python
class CreditApplication(BaseModel):
    SK_ID_CURR: int
    TARGET: Optional[int] = None          # Ausente no test set
    NAME_CONTRACT_TYPE: str               # "Cash loans" | "Revolving loans"
    CODE_GENDER: str                      # "M" | "F" | "XNA"
    FLAG_OWN_CAR: str                     # "Y" | "N"
    FLAG_OWN_REALTY: str                  # "Y" | "N"
    AMT_INCOME_TOTAL: float               # Renda anual declarada
    AMT_CREDIT: float                     # Valor do crédito solicitado
    AMT_ANNUITY: Optional[float]          # Parcela anual
    AMT_GOODS_PRICE: Optional[float]      # Preço do bem financiado
    DAYS_BIRTH: int                       # Negativo: dias desde nascimento
    DAYS_EMPLOYED: int                    # Negativo: dias empregado (positivo = desempregado)
    # ... demais campos como Optional
```

**Feature engineering obrigatório (mínimo 5 features derivadas):**

| Feature | Fórmula sugerida | Justificativa de negócio |
|---|---|---|
| `CREDIT_INCOME_RATIO` | `AMT_CREDIT / AMT_INCOME_TOTAL` | Comprometimento da renda |
| `ANNUITY_INCOME_RATIO` | `AMT_ANNUITY / AMT_INCOME_TOTAL` | Capacidade de pagamento mensal |
| `CREDIT_GOODS_RATIO` | `AMT_CREDIT / AMT_GOODS_PRICE` | LTV — quanto o crédito cobre o bem |
| `AGE_YEARS` | `abs(DAYS_BIRTH) / 365` | Idade legível do cliente |
| `EMPLOYED_YEARS` | `abs(DAYS_EMPLOYED) / 365` | Tempo de emprego (negativos = empregado) |

> Você deve criar suas próprias features além dessas. Documente cada uma com a justificativa
> de negócio no notebook de EDA.

**Requisitos de implementação:**
- Use **somente Polars** para manipulação de dados (não Pandas)
- O pipeline deve ser executável via `python -m src.pipeline.run`
- Salve o resultado processado em formato **Parquet** (compressão snappy)
- Salve uma tabela `applications` no DuckDB para consulta pelo agente
- Implemente `DataPipelineConfig` com Pydantic para configurações (paths, seed, etc.)

---

## Parte 2 — Modelo de Risco

### Objetivo
Treinar um classificador binário de crédito com alta performance e explicabilidade completa.

### Especificação Técnica

**Entrada:**
```
data/processed/train_features.parquet
```

**Saídas:**
```
models/lightgbm_creditguard.pkl          # Modelo serializado
models/shap_explainer.pkl                # Explainer SHAP serializado
data/processed/shap_values_val.parquet   # SHAP values do conjunto de validação
data/processed/predictions_val.parquet   # Predições + score do conjunto de validação
```

**Divisão de dados:**
```
Treino: 80% de application_train.csv
Validação: 20% de application_train.csv (estratificada por TARGET)
Teste: application_test.csv (sem label — submissão opcional ao Kaggle)
```

**Configuração mínima do LightGBM:**
```python
lgb_params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": ...,      # Justifique sua escolha
    "n_estimators": ...,       # Use early stopping
    "class_weight": ...,       # Trate o desbalanceamento aqui
    "random_state": 42,
}
```

**SHAP obrigatório:**
- Use `shap.TreeExplainer` para LightGBM
- Calcule SHAP values para **todo o conjunto de validação**
- Salve em `data/processed/shap_values_val.parquet` com colunas nomeadas por feature
- Para cada predição, armazene o **top-3 features** por magnitude de SHAP value

**Exemplo de saída de predição esperada:**
```json
{
  "SK_ID_CURR": 100001,
  "score": 0.42,
  "risk_level": "medium",
  "top_shap_features": [
    {"feature": "CREDIT_INCOME_RATIO", "shap_value": 0.18, "direction": "risk"},
    {"feature": "DAYS_EMPLOYED",       "shap_value": -0.12, "direction": "protective"},
    {"feature": "EXT_SOURCE_2",        "shap_value": -0.09, "direction": "protective"}
  ]
}
```

**Classificação de risco por score:**
| Faixa de Score | Nível | Ação Sugerida |
|---|---|---|
| 0.00 – 0.34 | `low` | Aprovação automática |
| 0.35 – 0.65 | `medium` | Acionamento do agente |
| 0.66 – 1.00 | `high` | Negação automática |

---

## Parte 3 — Agente de Auditoria

### Objetivo
Implementar um agente LangGraph que produza laudos de crédito em linguagem natural,
integrando dados de histórico (DuckDB) e explicações SHAP.

### Especificação do Grafo LangGraph

**Estado do agente:**
```python
class AuditState(TypedDict):
    client_id: int
    prediction: PredictionResult       # Score + risk_level + top SHAP features
    client_history: Optional[str]      # Resultado da query DuckDB
    shap_explanation: Optional[str]    # Explicação SHAP em linguagem natural
    verdict: Optional[AuditVerdict]    # Output final
    messages: List[BaseMessage]        # Histórico de mensagens do LLM
```

**Grafo mínimo:**
```
[START]
   │
   ▼
[fetch_client_history]   ← Tool: query_client_history(client_id)
   │
   ▼
[analyze_shap]           ← Tool: read_shap_explanation(client_id)
   │
   ▼
[generate_verdict]       ← LLM call com contexto completo
   │
   ▼
[END]
```

**Tools obrigatórias:**

```python
@tool
def query_client_history(client_id: int) -> str:
    """
    Consulta o banco DuckDB para recuperar dados históricos do cliente.
    Retorna um resumo em texto com: tipo de contrato, renda, valor solicitado,
    status de emprego e flags de documentação.
    """
    ...

@tool
def read_shap_explanation(client_id: int) -> str:
    """
    Lê os SHAP values salvos para o cliente e retorna uma explicação
    estruturada listando as features mais impactantes.
    """
    ...
```

**Schema de saída do agente (obrigatório):**
```python
class AuditVerdict(BaseModel):
    client_id: int
    score: float                           # Score do modelo (0-1)
    risk_level: Literal["low", "medium", "high"]
    recommendation: Literal["approved", "review", "denied"]
    confidence: Literal["low", "medium", "high"]
    key_factors_positive: List[str]        # Fatores que reduzem risco (linguagem natural)
    key_factors_negative: List[str]        # Fatores que aumentam risco (linguagem natural)
    summary: str                           # Laudo em 2-3 frases em português
    generated_at: datetime
```

**Exemplo de saída esperada:**
```json
{
  "client_id": 100001,
  "score": 0.42,
  "risk_level": "medium",
  "recommendation": "review",
  "confidence": "medium",
  "key_factors_positive": [
    "Cliente possui vínculo empregatício estável há 7 anos",
    "Score externo de crédito (EXT_SOURCE_2) acima da média"
  ],
  "key_factors_negative": [
    "Comprometimento de renda elevado: parcela representa 42% da renda mensal",
    "Valor do crédito supera 3x a renda anual declarada"
  ],
  "summary": "Proposta em zona de risco moderado. O histórico de emprego estável é positivo, porém o alto comprometimento de renda e a relação crédito/renda elevada indicam cautela. Recomenda-se revisão manual com solicitação de comprovação de renda adicional.",
  "generated_at": "2026-08-12T14:30:00Z"
}
```

### Harness de Avaliação (Evals)

Implemente em `tests/evals/` um harness com **mínimo de 5 casos de teste** cobrindo:

| Caso | Score | Expected Recommendation | Critério de avaliação |
|---|---|---|---|
| Cliente claramente bom | 0.05 | `approved` | Laudo deve mencionar fatores positivos |
| Cliente claramente ruim | 0.88 | `denied` | Laudo deve mencionar fatores de risco |
| Zona de incerteza — baixo risco percebido | 0.40 | `review` | Agente não deve ser assertivo demais |
| Zona de incerteza — alto risco percebido | 0.58 | `review` | Laudo deve listar riscos específicos |
| Input inválido / dados faltantes | — | erro estruturado | Agente não deve quebrar, deve retornar erro gracioso |

**Função de avaliação sugerida (LLM-as-a-Judge):**
```python
def evaluate_verdict(
    verdict: AuditVerdict,
    expected: EvalCase,
    judge_llm: BaseLLM
) -> EvalResult:
    """
    Usa um LLM como juiz para avaliar se o laudo gerado é coerente
    com o score e os dados do cliente. Retorna score 0-1 e justificativa.
    """
    ...
```

---

## Parte 4 — API de Inferência

### Endpoint `/predict`

**Request:**
```bash
POST /predict
Content-Type: application/json

{
  "SK_ID_CURR": 100001,
  "NAME_CONTRACT_TYPE": "Cash loans",
  "CODE_GENDER": "M",
  "FLAG_OWN_CAR": "N",
  "FLAG_OWN_REALTY": "Y",
  "AMT_INCOME_TOTAL": 135000.0,
  "AMT_CREDIT": 406597.5,
  "AMT_ANNUITY": 20560.5,
  "AMT_GOODS_PRICE": 351000.0,
  "DAYS_BIRTH": -9461,
  "DAYS_EMPLOYED": -637
  // ... demais features
}
```

**Response (200 OK):**
```json
{
  "client_id": 100001,
  "score": 0.42,
  "risk_level": "medium",
  "shap_summary": {
    "top_features": [
      {"feature": "CREDIT_INCOME_RATIO", "impact": "risk", "magnitude": "high"},
      {"feature": "DAYS_EMPLOYED", "impact": "protective", "magnitude": "medium"}
    ]
  },
  "agent_verdict": {
    "recommendation": "review",
    "confidence": "medium",
    "summary": "Proposta em zona de risco moderado...",
    "key_factors_positive": [...],
    "key_factors_negative": [...]
  },
  "processing_time_ms": 1240,
  "model_version": "1.0.0",
  "generated_at": "2026-08-12T14:30:00Z"
}
```

**Response (422 Unprocessable Entity):**
```json
{
  "detail": [
    {
      "loc": ["body", "AMT_INCOME_TOTAL"],
      "msg": "value must be greater than 0",
      "type": "value_error.number.not_gt"
    }
  ]
}
```

**Endpoints obrigatórios:**

| Método | Path | Descrição |
|---|---|---|
| `POST` | `/predict` | Inferência completa (modelo + agente) |
| `POST` | `/predict/score-only` | Apenas o score do modelo (sem acionar o agente) |
| `GET` | `/health` | Health check básico |
| `GET` | `/metrics` | Métricas de uso (total de requests, latência p50/p95) |
| `GET` | `/docs` | Swagger UI automático |

---

## Parte 5 — MLOps e Observabilidade

### Docker

**Requisitos do Dockerfile:**
```dockerfile
# Stage 1: Builder
FROM python:3.12-slim AS builder
# Instale dependências com uv

# Stage 2: Runtime
FROM python:3.12-slim AS runtime
# Apenas artefatos necessários, sem ferramentas de dev
# Imagem final < 500MB
```

**Requisitos do docker-compose.yml:**
```yaml
services:
  api:          # FastAPI — porta 8000
  drift-report: # Script Evidently AI que gera relatório HTML de drift
  # Opcional: adicionar Grafana + Prometheus para métricas de infra se quiser ir além do mínimo
```

### Monitoramento de Drift (Evidently AI)

Implemente um script `src/observability/generate_drift_report.py` que:

1. Carrega o dataset de referência (treino) e um dataset de produção simulado (validação)
2. Gera um **DataDriftReport** do Evidently AI comparando as distribuições
3. Salva o relatório em `reports/drift_report.html`
4. Exibe no terminal quais features apresentaram drift significativo (p-value < 0.05)

**Exemplo de output esperado:**
```
=== CreditGuard — Relatório de Data Drift ===
Dataset de referência: 246.008 amostras (treino)
Dataset de produção:   61.503 amostras (validação)

Features com drift detectado (p < 0.05):
  ⚠️  EXT_SOURCE_2          drift score: 0.23 (acima do threshold)
  ⚠️  DAYS_EMPLOYED         drift score: 0.18 (acima do threshold)
  ✅  CREDIT_INCOME_RATIO   drift score: 0.04 (estável)
  ...

Relatório completo salvo em: reports/drift_report.html
```

---

## Requisitos Não-Funcionais

### Código

- **Python 3.12+** obrigatório
- **`uv`** para gerenciamento de dependências e ambientes virtuais
- **`ruff`** para linting e formatação (linha máxima: 100 chars)
- **`mypy`** para type checking (modo strict nas configurações do `pyproject.toml`)
- Todas as funções públicas devem ter **docstrings** (formato Google ou NumPy)

### Testes

- **`pytest`** com **`pytest-cov`** para cobertura
- Cobertura mínima de **70%** nas linhas do `src/`
- Testes de integração para o endpoint `/predict`
- Testes do pipeline de dados cobrindo: schema inválido, valores ausentes, tipos incorretos

### Git

- Commits atômicos e descritivos
- Branches por feature (`feat/`, `fix/`, `chore/`)
- **Não commitar** arquivos de dados (`.csv`, `.parquet`, `.duckdb`, `.pkl`)

---

## Perguntas de Design

No seu `README.md` final (na raiz do repositório de entrega), responda:

1. **Threshold de decisão:** Como você escolheu o threshold para classificar risco low/medium/high?
   Qual é o impacto de uma taxa de falsos negativos mais alta vs. falsos positivos no contexto
   de crédito?

2. **Desbalanceamento:** Qual estratégia você usou para tratar os 8% de inadimplentes?
   Por que essa estratégia e não outra?

3. **Feature engineering:** Quais foram as 3 features mais impactantes no seu modelo?
   Isso faz sentido do ponto de vista de negócio?

4. **Agente vs. modelo:** Em quais casos o laudo do agente diverge da recomendação
   automática do modelo? Isso é um problema ou um feature?

5. **Escalabilidade:** Se o sistema precisasse processar 10.000 requests/segundo,
   o que você mudaria na arquitetura?

---

> **Dica:** As perguntas de design valem tanto quanto o código. Um candidato que entrega
> código mediano com excelente raciocínio de negócio e trade-offs bem articulados é
> preferível a um candidato que entrega código perfeito sem capacidade de explicar
> suas decisões.
