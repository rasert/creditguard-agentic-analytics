# 📂 Dados — Instruções de Download

Os arquivos de dados **não são versionados** neste repositório (são grandes demais e pertencem
ao Kaggle). Siga as instruções abaixo para baixá-los antes de iniciar o desafio.

---

## Dataset: Home Credit Default Risk

- **Fonte:** [Kaggle — Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- **Licença:** Uso restrito à competição e fins educacionais (veja os termos no Kaggle)

### Arquivos necessários para este desafio

| Arquivo | Tamanho | Descrição |
|---|---|---|
| `application_train.csv` | ~166 MB | 307.511 solicitações com label `TARGET` |
| `application_test.csv` | ~74 MB | 48.744 solicitações sem label |

> Os demais arquivos da competição (`bureau.csv`, `previous_application.csv`, etc.) são
> opcionais e estão fora do escopo deste desafio.

---

## Opção 1 — Kaggle CLI (recomendado)

```bash
# 1. Instale o cliente Kaggle
pip install kaggle

# 2. Configure sua API key
#    Acesse: https://www.kaggle.com/settings → "API" → "Create New Token"
#    Salve o arquivo kaggle.json em ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# 3. Baixe apenas os arquivos necessários
kaggle competitions download \
    -c home-credit-default-risk \
    -f application_train.csv \
    --path data/raw/

kaggle competitions download \
    -c home-credit-default-risk \
    -f application_test.csv \
    --path data/raw/

# 4. Extraia os arquivos (baixam comprimidos)
unzip data/raw/application_train.csv.zip -d data/raw/
unzip data/raw/application_test.csv.zip -d data/raw/
```

## Opção 2 — Download manual

1. Acesse: https://www.kaggle.com/competitions/home-credit-default-risk/data
2. Aceite os termos da competição
3. Baixe `application_train.csv` e `application_test.csv`
4. Mova os arquivos para `data/raw/`

---

## Estrutura esperada após o download

```
data/
├── raw/
│   ├── application_train.csv    # ← deve existir antes de rodar o pipeline
│   └── application_test.csv     # ← deve existir antes de rodar o pipeline
├── processed/                   # Criado automaticamente pelo pipeline
│   ├── train_features.parquet
│   ├── test_features.parquet
│   ├── shap_values_val.parquet
│   ├── predictions_val.parquet
│   └── creditguard.duckdb
└── README.md                    # Este arquivo
```

---

## Verificação de integridade

Após o download, você pode verificar se os arquivos estão corretos:

```bash
python -c "
import polars as pl
df = pl.read_csv('data/raw/application_train.csv')
print(f'Linhas: {df.shape[0]:,}')         # Esperado: 307.511
print(f'Colunas: {df.shape[1]}')           # Esperado: 122
print(f'Target rate: {df[\"TARGET\"].mean():.2%}')  # Esperado: ~8.07%
"
```

---

## Referências úteis para o dataset

- [Kernel de referência — EDA completa (Will Koehrsen)](https://www.kaggle.com/code/willkoehrsen/start-here-a-gentle-introduction)
- [Feature importance baseline](https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features)
- [Leaderboard público](https://www.kaggle.com/competitions/home-credit-default-risk/leaderboard) — compare seu AUC-ROC com a comunidade
