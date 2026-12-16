from pathlib import Path

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError

from src.domain.schemas import CreditApplication, DataPipelineConfig
from src.pipeline.encoder import CategoricalEncoder
from src.pipeline.features import build_features
from src.pipeline.run import run_pipeline
from src.pipeline.storage import save_parquet, save_to_duckdb
from src.pipeline.validators import validate_raw_dataframe, validate_sample_records


def _make_valid_record(**overrides: object) -> dict[str, object]:
    """Cria um dicionário mínimo válido compatível com CreditApplication."""
    record: dict[str, object] = {
        "SK_ID_CURR": 100001,
        "TARGET": 0,
        "NAME_CONTRACT_TYPE": "Cash loans",
        "CODE_GENDER": "M",
        "FLAG_OWN_CAR": "N",
        "FLAG_OWN_REALTY": "Y",
        "AMT_INCOME_TOTAL": 120000.0,
        "AMT_CREDIT": 360000.0,
        "AMT_ANNUITY": 18000.0,
        "AMT_GOODS_PRICE": 300000.0,
        "DAYS_BIRTH": -10950,
        "DAYS_EMPLOYED": -1460,
        "OCCUPATION_TYPE": "Laborers",
        "EXT_SOURCE_1": 0.6,
        "EXT_SOURCE_2": 0.4,
        "EXT_SOURCE_3": 0.8,
    }
    record.update(overrides)
    return record


# =============================================================================
# Domínio (src/domain/schemas.py)
# =============================================================================


def test_credit_application_accepts_valid_and_sentinel() -> None:
    app = CreditApplication.model_validate(
        _make_valid_record(DAYS_EMPLOYED=365243, TARGET=None, EXTRA_COL=99)
    )
    assert app.SK_ID_CURR == 100001
    assert app.DAYS_EMPLOYED == 365243
    assert app.TARGET is None


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("SK_ID_CURR", 0),
        ("SK_ID_CURR", -1),
        ("AMT_INCOME_TOTAL", 0.0),
        ("AMT_INCOME_TOTAL", -500.0),
        ("AMT_CREDIT", 0.0),
        ("AMT_ANNUITY", 0.0),
        ("AMT_GOODS_PRICE", -10.0),
        ("DAYS_BIRTH", 0),
        ("DAYS_BIRTH", 100),
        ("TARGET", 2),
        ("NAME_CONTRACT_TYPE", "Auto loan"),
        ("CODE_GENDER", "Z"),
        ("FLAG_OWN_CAR", "YES"),
        ("FLAG_OWN_REALTY", "0"),
        ("AMT_INCOME_TOTAL", "nao_numero"),
    ],
)
def test_credit_application_rejects_invalid_values(field: str, bad_value: object) -> None:
    with pytest.raises(ValidationError):
        CreditApplication.model_validate(_make_valid_record(**{field: bad_value}))


def test_pipeline_config_is_frozen() -> None:
    cfg = DataPipelineConfig()
    assert cfg.random_seed == 42
    assert cfg.days_employed_sentinel == 365243
    with pytest.raises(ValidationError):
        cfg.random_seed = 99  # type: ignore[misc]


# =============================================================================
# Validação batch e amostra (src/pipeline/validators.py)
# =============================================================================


def test_validate_raw_dataframe_accepts_valid_df() -> None:
    df = pl.DataFrame([_make_valid_record(), _make_valid_record(SK_ID_CURR=100002, TARGET=1)])
    validate_raw_dataframe(df)
    validate_sample_records(df, sample_size=10)


def test_validate_raw_dataframe_rejects_empty() -> None:
    df = pl.DataFrame([_make_valid_record()]).clear()
    with pytest.raises(ValueError, match="empty"):
        validate_raw_dataframe(df)


def test_validate_raw_dataframe_rejects_missing_required_column() -> None:
    df = pl.DataFrame([_make_valid_record()]).drop("AMT_CREDIT")
    with pytest.raises(ValueError, match="AMT_CREDIT"):
        validate_raw_dataframe(df)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("SK_ID_CURR", 0),
        ("SK_ID_CURR", None),
        ("AMT_INCOME_TOTAL", 0.0),
        ("AMT_INCOME_TOTAL", None),
        ("AMT_CREDIT", -100.0),
        ("AMT_CREDIT", None),
        ("DAYS_BIRTH", 0),
        ("DAYS_BIRTH", 5),
        ("DAYS_BIRTH", None),
        ("NAME_CONTRACT_TYPE", "Invalid"),
        ("NAME_CONTRACT_TYPE", None),
        ("CODE_GENDER", "OTHER"),
        ("FLAG_OWN_CAR", "S"),
        ("FLAG_OWN_REALTY", "NO"),
    ],
)
def test_validate_raw_dataframe_rejects_domain_violations(field: str, bad_value: object) -> None:
    bad_row = _make_valid_record(SK_ID_CURR=2)
    bad_row[field] = bad_value
    df = pl.DataFrame([_make_valid_record(), bad_row])
    with pytest.raises(ValueError):
        validate_raw_dataframe(df)


def test_validate_sample_records_catches_optional_field_violation() -> None:
    df = pl.DataFrame([_make_valid_record(AMT_ANNUITY=-5.0)])
    with pytest.raises(ValidationError):
        validate_sample_records(df, sample_size=5)


# =============================================================================
# Feature Engineering (src/pipeline/features.py)
# =============================================================================


def test_build_features_computes_exact_values_and_cleans_sentinel() -> None:
    cfg = DataPipelineConfig()
    df = pl.DataFrame(
        [
            _make_valid_record(
                SK_ID_CURR=1,
                AMT_INCOME_TOTAL=100000.0,
                AMT_CREDIT=250000.0,
                AMT_ANNUITY=25000.0,
                AMT_GOODS_PRICE=200000.0,
                DAYS_BIRTH=-7300,
                DAYS_EMPLOYED=-1825,
                OCCUPATION_TYPE=None,
                EXT_SOURCE_1=0.3,
                EXT_SOURCE_2=None,
                EXT_SOURCE_3=0.9,
            ),
            _make_valid_record(
                SK_ID_CURR=2,
                DAYS_EMPLOYED=365243,
                AMT_GOODS_PRICE=0.0,
                AMT_ANNUITY=0.0,
                EXT_SOURCE_1=None,
                EXT_SOURCE_2=None,
                EXT_SOURCE_3=None,
            ),
        ]
    )

    out = build_features(df, cfg)
    rows = out.to_dicts()

    # Linha 1: empregado normal + nulos parciais
    assert rows[0]["DAYS_EMPLOYED_ANOM"] == 0
    assert rows[0]["DAYS_EMPLOYED"] == -1825
    assert rows[0]["OCCUPATION_TYPE"] == "Unknown"
    assert rows[0]["CREDIT_INCOME_RATIO"] == pytest.approx(2.5)
    assert rows[0]["ANNUITY_INCOME_RATIO"] == pytest.approx(0.25)
    assert rows[0]["CREDIT_GOODS_RATIO"] == pytest.approx(1.25)
    assert rows[0]["AGE_YEARS"] == pytest.approx(20.0)
    assert rows[0]["EMPLOYED_YEARS"] == pytest.approx(5.0)
    assert rows[0]["EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert rows[0]["CREDIT_TERM"] == pytest.approx(10.0)

    # Linha 2: sentinela 365243 limpo + divisões seguras por zero
    assert rows[1]["DAYS_EMPLOYED_ANOM"] == 1
    assert rows[1]["DAYS_EMPLOYED"] is None
    assert rows[1]["EMPLOYED_YEARS"] is None
    assert rows[1]["CREDIT_GOODS_RATIO"] is None
    assert rows[1]["CREDIT_TERM"] is None
    assert rows[1]["EXT_SOURCE_MEAN"] is None


def test_build_features_without_ext_source_columns() -> None:
    cfg = DataPipelineConfig()
    df = pl.DataFrame([_make_valid_record()]).drop(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"])
    out = build_features(df, cfg)
    assert out["EXT_SOURCE_MEAN"].to_list() == [None]


# =============================================================================
# CategoricalEncoder (src/pipeline/encoder.py)
# =============================================================================


def test_encoder_raises_if_transform_before_fit() -> None:
    enc = CategoricalEncoder()
    df = pl.DataFrame({"CODE_GENDER": ["M"]})
    with pytest.raises(RuntimeError):
        enc.transform(df)


def test_encoder_fit_transform_unseen_and_roundtrip(tmp_path: Path) -> None:
    train_df = pl.DataFrame(
        {
            "OCCUPATION_TYPE": ["Sales", "Unknown", "Core staff", None],
            "AMT_CREDIT": [100.0, 200.0, 300.0, 400.0],
        }
    )
    enc = CategoricalEncoder().fit(train_df)

    # Ordem determinística: Unknown=0, Core staff=1, Sales=2
    assert enc.mappings["OCCUPATION_TYPE"] == {"Unknown": 0, "Core staff": 1, "Sales": 2}

    test_df = pl.DataFrame(
        {
            "OCCUPATION_TYPE": ["Sales", "Astronaut", None, "Core staff"],
            "AMT_CREDIT": [50.0, 60.0, 70.0, 80.0],
        }
    )
    transformed = enc.transform(test_df)
    assert transformed.schema["OCCUPATION_TYPE"] == pl.Int32
    assert transformed["OCCUPATION_TYPE"].to_list() == [2, 0, 0, 1]

    # Round-trip save/load
    mapping_path = tmp_path / "nested" / "mappings.json"
    enc.save(mapping_path)
    loaded = CategoricalEncoder.load(mapping_path)
    assert loaded.mappings == enc.mappings
    assert loaded.transform(test_df)["OCCUPATION_TYPE"].to_list() == [2, 0, 0, 1]

    # Re-fit limpa colunas antigas
    enc.fit(pl.DataFrame({"OTHER_CAT": ["A"]}))
    assert "OCCUPATION_TYPE" not in enc.mappings
    assert enc.mappings == {"OTHER_CAT": {"Unknown": 0, "A": 1}}

    # Transform quando nenhuma coluna mapeada está presente
    no_cat = pl.DataFrame({"AMT_CREDIT": [10.0]})
    assert enc.transform(no_cat).equals(no_cat)


# =============================================================================
# Storage e Pipeline E2E (src/pipeline/storage.py & src/pipeline/run.py)
# =============================================================================


def test_storage_parquet_and_duckdb_idempotency(tmp_path: Path) -> None:
    train_df = pl.DataFrame([_make_valid_record(SK_ID_CURR=1, TARGET=1)])
    test_df = pl.DataFrame([_make_valid_record(SK_ID_CURR=2)]).drop("TARGET")

    parquet_path = tmp_path / "out" / "sample.parquet"
    save_parquet(train_df, parquet_path)
    assert pl.read_parquet(parquet_path).equals(train_df)

    db_path = tmp_path / "db" / "creditguard.duckdb"
    save_to_duckdb(train_df, test_df, db_path)
    # Segunda execução deve substituir (idempotência), não duplicar
    save_to_duckdb(train_df, test_df, db_path)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        rows = conn.execute(
            "SELECT SK_ID_CURR, TARGET, CODE_GENDER FROM applications ORDER BY SK_ID_CURR"
        ).fetchall()
    assert rows == [(1, 1, "M"), (2, None, "M")]


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    train_csv = raw_dir / "application_train.csv"
    test_csv = raw_dir / "application_test.csv"

    train_df = pl.DataFrame(
        [
            _make_valid_record(SK_ID_CURR=10, TARGET=0, OCCUPATION_TYPE="Accountants"),
            _make_valid_record(SK_ID_CURR=11, TARGET=1, DAYS_EMPLOYED=365243, OCCUPATION_TYPE=None),
        ]
    )
    test_df = pl.DataFrame(
        [
            _make_valid_record(
                SK_ID_CURR=20,
                DAYS_EMPLOYED=365243,
                OCCUPATION_TYPE="UnseenJobOnlyInTest",
            )
        ]
    ).drop("TARGET")

    train_df.write_csv(train_csv)
    test_df.write_csv(test_csv)

    cfg = DataPipelineConfig(
        raw_train_path=train_csv,
        raw_test_path=test_csv,
        processed_dir=processed_dir,
        duckdb_path=processed_dir / "creditguard.duckdb",
    )
    run_pipeline(cfg)

    train_out = pl.read_parquet(processed_dir / "train_features.parquet")
    test_out = pl.read_parquet(processed_dir / "test_features.parquet")
    assert (processed_dir / "categorical_mappings.json").exists()

    # Nenhuma coluna String restante após encoding
    assert all(dt != pl.String for dt in train_out.dtypes)
    assert all(dt != pl.String for dt in test_out.dtypes)
    assert train_out.height == 2
    assert test_out.height == 1

    # Categoria inédita do teste NÃO entra no fit e cai em 0 ("Unknown")
    enc = CategoricalEncoder.load(processed_dir / "categorical_mappings.json")
    assert "UnseenJobOnlyInTest" not in enc.mappings["OCCUPATION_TYPE"]
    assert test_out["OCCUPATION_TYPE"].to_list() == [0]

    # DuckDB mantém valores legíveis + 3 linhas no total
    with duckdb.connect(str(cfg.duckdb_path), read_only=True) as conn:
        db_rows = conn.execute(
            "SELECT SK_ID_CURR, OCCUPATION_TYPE, DAYS_EMPLOYED_ANOM FROM applications ORDER BY SK_ID_CURR"
        ).fetchall()
    assert db_rows == [
        (10, "Accountants", 0),
        (11, "Unknown", 1),
        (20, "UnseenJobOnlyInTest", 1),
    ]


def test_run_pipeline_rejects_invalid_test_data(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()

    train_csv = raw_dir / "application_train.csv"
    test_csv = raw_dir / "application_test.csv"

    pl.DataFrame([_make_valid_record(SK_ID_CURR=10, TARGET=0)]).write_csv(train_csv)
    pl.DataFrame([_make_valid_record(SK_ID_CURR=20, AMT_INCOME_TOTAL=-100.0)]).drop(
        "TARGET"
    ).write_csv(test_csv)

    cfg = DataPipelineConfig(
        raw_train_path=train_csv,
        raw_test_path=test_csv,
        processed_dir=processed_dir,
        duckdb_path=processed_dir / "creditguard.duckdb",
    )
    with pytest.raises(ValueError, match="AMT_INCOME_TOTAL"):
        run_pipeline(cfg)
