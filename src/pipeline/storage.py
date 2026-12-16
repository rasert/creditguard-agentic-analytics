from pathlib import Path

import duckdb
import polars as pl


def save_parquet(df: pl.DataFrame, path: Path) -> None:
    """Persiste um DataFrame Polars em formato Parquet com compressão Snappy.

    Args:
        df: DataFrame a ser gravado.
        path: Caminho do arquivo ``.parquet`` de saída.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path, compression="snappy")


def save_to_duckdb(
    train_readable: pl.DataFrame, test_readable: pl.DataFrame, duckdb_path: Path
) -> None:
    """Grava os registros limpos e legíveis na tabela ``applications`` do DuckDB.

    Une treino e teste com ``diagonal_relaxed`` (mantendo ``TARGET`` como nulo no
    teste) e substitui a tabela de forma idempotente para consulta pelo agente.

    Args:
        train_readable: DataFrame de treino após ``build_features`` (pré-encoding).
        test_readable: DataFrame de teste após ``build_features`` (pré-encoding).
        duckdb_path: Caminho do arquivo ``.duckdb`` de destino.
    """
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    combined = pl.concat([train_readable, test_readable], how="diagonal_relaxed")
    with duckdb.connect(str(duckdb_path)) as conn:
        conn.register("apps_df", combined)
        conn.execute("CREATE OR REPLACE TABLE applications AS SELECT * FROM apps_df")
