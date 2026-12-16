import polars as pl

from src.domain.schemas import DataPipelineConfig
from src.pipeline.encoder import CategoricalEncoder
from src.pipeline.features import build_features
from src.pipeline.storage import save_parquet, save_to_duckdb
from src.pipeline.validators import validate_raw_dataframe, validate_sample_records


def run_pipeline(config: DataPipelineConfig | None = None) -> None:
    """Executa o pipeline completo de ingestão, validação, features e persistência.

    Args:
        config: Configuração de caminhos e seed. Se omitida, usa os padrões de
            ``DataPipelineConfig``.
    """
    if config is None:
        config = DataPipelineConfig()

    train_raw = pl.read_csv(config.raw_train_path)
    test_raw = pl.read_csv(config.raw_test_path)

    validate_raw_dataframe(train_raw)
    validate_sample_records(train_raw)

    validate_raw_dataframe(test_raw)
    validate_sample_records(test_raw)

    train_readable = build_features(train_raw, config)
    test_readable = build_features(test_raw, config)
    save_to_duckdb(train_readable, test_readable, config.duckdb_path)

    encoder = CategoricalEncoder().fit(train_readable)
    encoder.save(config.processed_dir / "categorical_mappings.json")
    train_encoded = encoder.transform(train_readable)
    test_encoded = encoder.transform(test_readable)
    train_path = config.processed_dir / "train_features.parquet"
    test_path = config.processed_dir / "test_features.parquet"
    save_parquet(train_encoded, train_path)
    save_parquet(test_encoded, test_path)

    print(
        f"Pipeline concluído! Treino: {train_encoded.shape} -> {train_path} | "
        f"Teste: {test_encoded.shape} -> {test_path} | DuckDB: {config.duckdb_path}"
    )


if __name__ == "__main__":
    run_pipeline()
