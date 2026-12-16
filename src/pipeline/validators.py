import polars as pl

from src.domain.schemas import CreditApplication

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "SK_ID_CURR",
        "NAME_CONTRACT_TYPE",
        "CODE_GENDER",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
    }
)

ALLOWED_VALUES: dict[str, list[str]] = {
    "NAME_CONTRACT_TYPE": ["Cash loans", "Revolving loans"],
    "CODE_GENDER": ["M", "F", "XNA"],
    "FLAG_OWN_CAR": ["Y", "N"],
    "FLAG_OWN_REALTY": ["Y", "N"],
}


def validate_raw_dataframe(df: pl.DataFrame) -> None:
    """Valida em lote o schema, nulidade e domínios do DataFrame bruto.

    Args:
        df: DataFrame Polars carregado a partir dos CSVs brutos.

    Raises:
        ValueError: Se o DataFrame estiver vazio, faltar coluna obrigatória
            ou alguma linha violar as regras numéricas/categóricas de domínio.
    """
    if df.is_empty():
        raise ValueError("Dataframe is empty.")
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing}")
    numeric_rules = [
        ("SK_ID_CURR deve ser > 0", pl.col("SK_ID_CURR").is_null() | (pl.col("SK_ID_CURR") <= 0)),
        (
            "AMT_INCOME_TOTAL deve ser > 0",
            pl.col("AMT_INCOME_TOTAL").is_null() | (pl.col("AMT_INCOME_TOTAL") <= 0),
        ),
        ("AMT_CREDIT deve ser > 0", pl.col("AMT_CREDIT").is_null() | (pl.col("AMT_CREDIT") <= 0)),
        ("DAYS_BIRTH deve ser < 0", pl.col("DAYS_BIRTH").is_null() | (pl.col("DAYS_BIRTH") >= 0)),
    ]
    for message, invalid_expr in numeric_rules:
        invalid_count = df.filter(invalid_expr).height
        if invalid_count > 0:
            raise ValueError(f"Violação de schema ({invalid_count} linhas): {message}")
    for col, allowed in ALLOWED_VALUES.items():
        invalid_count = df.filter(pl.col(col).is_null() | ~pl.col(col).is_in(allowed)).height
        if invalid_count > 0:
            raise ValueError(
                f"Violação de valores permitidos ({invalid_count} linhas) para a coluna {col}"
            )


def validate_sample_records(df: pl.DataFrame, sample_size: int = 100) -> None:
    """Valida uma amostra das linhas contra o contrato Pydantic CreditApplication.

    Args:
        df: DataFrame Polars com os registros brutos.
        sample_size: Quantidade máxima de registros iniciais a validar.
    """
    for row in df.head(sample_size).to_dicts():
        CreditApplication.model_validate(row)
