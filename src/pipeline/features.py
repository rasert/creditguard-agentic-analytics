import polars as pl

from src.domain.schemas import DataPipelineConfig


def _safe_ratio(num: str, den: str) -> pl.Expr:
    return pl.col(num) / pl.when(pl.col(den) > 0).then(pl.col(den)).otherwise(None)


def build_features(df: pl.DataFrame, config: DataPipelineConfig) -> pl.DataFrame:
    """Limpa anomalias conhecidas e cria as features derivadas de negócio."""
    df = df.with_columns(
        (pl.col("DAYS_EMPLOYED") == config.days_employed_sentinel)
        .fill_null(False)
        .cast(pl.Int8)
        .alias("DAYS_EMPLOYED_ANOM"),
        pl.when(pl.col("DAYS_EMPLOYED") == config.days_employed_sentinel)
        .then(None)
        .otherwise(pl.col("DAYS_EMPLOYED"))
        .alias("DAYS_EMPLOYED"),
    )
    df = df.with_columns(pl.selectors.string().fill_null("Unknown"))
    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df.columns]
    df = df.with_columns(
        _safe_ratio("AMT_CREDIT", "AMT_INCOME_TOTAL").alias("CREDIT_INCOME_RATIO"),
        _safe_ratio("AMT_CREDIT", "AMT_GOODS_PRICE").alias("CREDIT_GOODS_RATIO"),
        _safe_ratio("AMT_CREDIT", "AMT_ANNUITY").alias("CREDIT_TERM"),
        _safe_ratio("AMT_ANNUITY", "AMT_INCOME_TOTAL").alias("ANNUITY_INCOME_RATIO"),
        (-pl.col("DAYS_BIRTH") / 365.0).alias("AGE_YEARS"),
        (-pl.col("DAYS_EMPLOYED") / 365.0).alias("EMPLOYED_YEARS"),
        (pl.mean_horizontal(ext_cols) if ext_cols else pl.lit(None, dtype=pl.Float64)).alias(
            "EXT_SOURCE_MEAN"
        ),
    )
    return df
