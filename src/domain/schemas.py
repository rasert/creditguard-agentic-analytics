from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CreditApplication(BaseModel):
    """Contrato de entrada de uma solicitação de crédito.

    Define os campos obrigatórios e validações de domínio compartilhados entre
    a borda da API de inferência e os testes de contrato do pipeline. Campos
    adicionais das 122 colunas originais são preservados via ``extra="allow"``.
    """

    model_config = ConfigDict(extra="allow")

    SK_ID_CURR: int = Field(..., gt=0, description="Identificador único da solicitação.")
    TARGET: Literal[0, 1] | None = Field(
        default=None,
        description="Alvo binário (1 = inadimplente); ausente no teste e na inferência.",
    )
    NAME_CONTRACT_TYPE: Literal["Cash loans", "Revolving loans"]
    CODE_GENDER: Literal["M", "F", "XNA"]
    FLAG_OWN_CAR: Literal["Y", "N"]
    FLAG_OWN_REALTY: Literal["Y", "N"]
    AMT_INCOME_TOTAL: float = Field(..., gt=0, description="Renda anual declarada.")
    AMT_CREDIT: float = Field(..., gt=0, description="Valor do crédito solicitado.")
    AMT_ANNUITY: float | None = Field(
        default=None,
        gt=0,
        description="Parcela anual do empréstimo.",
    )
    AMT_GOODS_PRICE: float | None = Field(
        default=None,
        gt=0,
        description="Preço do bem financiado.",
    )
    DAYS_BIRTH: int = Field(
        ...,
        lt=0,
        description="Dias desde o nascimento (sempre negativo).",
    )
    DAYS_EMPLOYED: int = Field(
        ...,
        description="Dias empregado (negativo) ou valor sentinela positivo 365243.",
    )


class DataPipelineConfig(BaseModel):
    """Configuração imutável do pipeline de dados e feature engineering."""

    model_config = ConfigDict(frozen=True)

    raw_train_path: Path = Field(default=Path("data/raw/application_train.csv"))
    raw_test_path: Path = Field(default=Path("data/raw/application_test.csv"))
    processed_dir: Path = Field(default=Path("data/processed"))
    duckdb_path: Path = Field(default=Path("data/processed/creditguard.duckdb"))
    random_seed: int = Field(default=42, ge=0)
    days_employed_sentinel: int = Field(
        default=365243,
        description="Valor sentinela em DAYS_EMPLOYED a substituir por nulo.",
    )
