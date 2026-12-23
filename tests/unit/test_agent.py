import json
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from src.agent.graph import build_audit_graph
from src.agent.schemas import (
    AgentConfig,
    AuditVerdict,
    PredictionResult,
    ShapFeatureImpact,
)
from src.agent.tools import create_agent_tools


class FakeStructuredRunnable:
    """Runnable fake que simula a saída estruturada do LLM."""

    def __init__(self, verdict: AuditVerdict | None = None, exc: Exception | None = None) -> None:
        self.verdict = verdict
        self.exc = exc
        self.captured_messages: list[BaseMessage] = []

    def invoke(self, messages: list[BaseMessage]) -> AuditVerdict:
        self.captured_messages = messages
        if self.exc is not None:
            raise self.exc
        assert self.verdict is not None
        return self.verdict


class FakeChatModel:
    """Chat model fake compatível com ``with_structured_output``."""

    def __init__(self, verdict: AuditVerdict | None = None, exc: Exception | None = None) -> None:
        self.runnable = FakeStructuredRunnable(verdict=verdict, exc=exc)
        self.schema_used: Any = None
        self.calls = 0

    def with_structured_output(self, schema: Any) -> FakeStructuredRunnable:
        self.schema_used = schema
        orig_invoke = self.runnable.invoke

        def counting_invoke(messages: list[BaseMessage]) -> AuditVerdict:
            self.calls += 1
            return orig_invoke(messages)

        self.runnable.invoke = counting_invoke  # type: ignore[method-assign]
        return self.runnable


def _seed_duckdb(db_path: Path) -> None:
    df = pl.DataFrame(
        [
            {
                "SK_ID_CURR": 1001,
                "NAME_CONTRACT_TYPE": "Cash loans",
                "AMT_INCOME_TOTAL": 180000.0,
                "AMT_CREDIT": 450000.0,
                "AMT_ANNUITY": 22500.0,
                "NAME_INCOME_TYPE": "Working",
                "NAME_EDUCATION_TYPE": "Higher education",
                "OCCUPATION_TYPE": "Core staff",
                "AGE_YEARS": 35.5,
                "EMPLOYED_YEARS": 7.2,
                "DAYS_EMPLOYED_ANOM": 0,
                "FLAG_DOCUMENT_3": 1,
                "FLAG_DOCUMENT_4": 0,
                "FLAG_DOCUMENT_8": 1,
            },
            {
                "SK_ID_CURR": 1002,
                "NAME_CONTRACT_TYPE": "Revolving loans",
                "AMT_INCOME_TOTAL": 90000.0,
                "AMT_CREDIT": 200000.0,
                "AMT_ANNUITY": 10000.0,
                "NAME_INCOME_TYPE": "Pensioner",
                "NAME_EDUCATION_TYPE": "Secondary / secondary special",
                "OCCUPATION_TYPE": "Unknown",
                "AGE_YEARS": 62.0,
                "EMPLOYED_YEARS": None,
                "DAYS_EMPLOYED_ANOM": 1,
                "FLAG_DOCUMENT_3": 0,
                "FLAG_DOCUMENT_4": 0,
                "FLAG_DOCUMENT_8": 0,
            },
        ]
    )
    with duckdb.connect(str(db_path)) as conn:
        conn.register("apps", df)
        conn.execute("CREATE OR REPLACE TABLE applications AS SELECT * FROM apps")


def _seed_predictions_parquet(parquet_path: Path) -> None:
    top_feats = [
        {"feature": "EXT_SOURCE_MEAN", "shap_value": 0.42, "direction": "risk"},
        {"feature": "EMPLOYED_YEARS", "shap_value": -0.18, "direction": "protective"},
    ]
    df = pl.DataFrame(
        [
            {
                "SK_ID_CURR": 1001,
                "TARGET": 0,
                "score": 0.48,
                "risk_level": "medium",
                "top_shap_features": json.dumps(top_feats),
            }
        ]
    )
    df.write_parquet(parquet_path)


def _sample_verdict(client_id: int = 1001, score: float = 0.48) -> AuditVerdict:
    return AuditVerdict(
        client_id=client_id,
        score=score,
        risk_level="medium",
        recommendation="review",
        confidence="medium",
        key_factors_positive=["Vínculo empregatício estável de 7,2 anos."],
        key_factors_negative=["Score externo médio elevou o risco."],
        summary="Proposta em zona de risco moderado exigindo revisão manual.",
    )


# =============================================================================
# Schemas (src/agent/schemas.py)
# =============================================================================


def test_agent_schemas_validation_and_immutability() -> None:
    cfg = AgentConfig()
    assert cfg.llm_model == "gemma4:e4b"
    assert cfg.temperature == 0.0
    with pytest.raises(ValidationError):
        cfg.temperature = 1.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        AgentConfig(temperature=2.5)
    with pytest.raises(ValidationError):
        PredictionResult(
            SK_ID_CURR=1,
            score=1.2,
            risk_level="high",
            top_shap_features=[],
        )
    verdict = _sample_verdict()
    assert verdict.generated_at.tzinfo is not None


# =============================================================================
# Tools (src/agent/tools.py)
# =============================================================================


def test_query_client_history_handles_active_pensioner_and_missing(tmp_path: Path) -> None:
    missing_cfg = AgentConfig(
        duckdb_path=tmp_path / "absent.duckdb",
        predictions_val_path=tmp_path / "absent.parquet",
    )
    q_missing, _ = create_agent_tools(missing_cfg)
    assert "indisponível" in str(q_missing.invoke({"client_id": 1001}))

    db_path = tmp_path / "creditguard.duckdb"
    _seed_duckdb(db_path)
    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=tmp_path / "absent.parquet")
    q_tool, _ = create_agent_tools(cfg)

    active = str(q_tool.invoke({"client_id": 1001}))
    assert "Cliente 1001" in active
    assert "7.2 anos" in active
    assert "Documentos entregues=2" in active
    assert "Core staff" in active

    pensioner = str(q_tool.invoke({"client_id": 1002}))
    assert "Aposentado/Desempregado" in pensioner
    assert "Documentos entregues=0" in pensioner

    not_found = str(q_tool.invoke({"client_id": 9999}))
    assert "não encontrado" in not_found


def test_read_shap_explanation_handles_valid_missing_and_absent(tmp_path: Path) -> None:
    missing_cfg = AgentConfig(
        duckdb_path=tmp_path / "absent.duckdb",
        predictions_val_path=tmp_path / "absent.parquet",
    )
    _, shap_missing = create_agent_tools(missing_cfg)
    assert "indisponível" in str(shap_missing.invoke({"client_id": 1001}))

    parquet_path = tmp_path / "predictions_val.parquet"
    _seed_predictions_parquet(parquet_path)
    cfg = AgentConfig(duckdb_path=tmp_path / "absent.duckdb", predictions_val_path=parquet_path)
    _, shap_tool = create_agent_tools(cfg)

    explanation = str(shap_tool.invoke({"client_id": 1001}))
    assert "Score=0.4800" in explanation
    assert "Risco=medium" in explanation
    assert "+0.4200 (aumenta risco)" in explanation
    assert "-0.1800 (reduz risco)" in explanation

    not_found = str(shap_tool.invoke({"client_id": 9999}))
    assert "não encontrada" in not_found


# =============================================================================
# Grafo LangGraph (src/agent/graph.py)
# =============================================================================


def test_graph_offline_happy_path(tmp_path: Path) -> None:
    db_path = tmp_path / "creditguard.duckdb"
    parquet_path = tmp_path / "predictions_val.parquet"
    _seed_duckdb(db_path)
    _seed_predictions_parquet(parquet_path)

    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=parquet_path)
    fake_llm = FakeChatModel(verdict=_sample_verdict())
    graph = build_audit_graph(config=cfg, llm=fake_llm)

    result = graph.invoke({"client_id": 1001})
    assert result["error"] is None
    assert result["verdict"] == fake_llm.runnable.verdict
    assert fake_llm.schema_used is AuditVerdict
    assert fake_llm.calls == 1

    msgs = result["messages"]
    assert isinstance(msgs[0], SystemMessage)
    assert isinstance(msgs[1], HumanMessage)
    assert "Core staff" in msgs[1].content
    assert "EXT_SOURCE_MEAN: +0.4200 (aumenta risco)" in msgs[1].content


def test_graph_online_prediction_skips_parquet(tmp_path: Path) -> None:
    db_path = tmp_path / "creditguard.duckdb"
    _seed_duckdb(db_path)
    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=tmp_path / "missing.parquet")
    fake_llm = FakeChatModel(verdict=_sample_verdict(score=0.52))
    graph = build_audit_graph(config=cfg, llm=fake_llm)

    pred = PredictionResult(
        SK_ID_CURR=1001,
        score=0.52,
        risk_level="medium",
        top_shap_features=[
            ShapFeatureImpact(feature="CREDIT_TERM", shap_value=0.31, direction="risk"),
            ShapFeatureImpact(feature="AGE_YEARS", shap_value=-0.14, direction="protective"),
        ],
    )
    result = graph.invoke({"client_id": 1001, "prediction": pred})
    assert result["error"] is None
    assert result["verdict"] is not None
    assert "Score=0.5200" in result["shap_explanation"]
    assert "CREDIT_TERM: +0.3100 (aumenta risco)" in result["shap_explanation"]
    assert "AGE_YEARS: -0.1400 (reduz risco)" in result["shap_explanation"]


def test_graph_graceful_error_on_invalid_client_id(tmp_path: Path) -> None:
    cfg = AgentConfig(
        duckdb_path=tmp_path / "missing.duckdb",
        predictions_val_path=tmp_path / "missing.parquet",
    )
    fake_llm = FakeChatModel(verdict=_sample_verdict())
    graph = build_audit_graph(config=cfg, llm=fake_llm)

    result = graph.invoke({"client_id": -5})
    assert result["verdict"] is None
    assert "shap_explanation" not in result
    assert result["error"] is not None
    assert "inválido" in result["error"]
    assert fake_llm.calls == 0


def test_graph_graceful_error_when_shap_missing(tmp_path: Path) -> None:
    db_path = tmp_path / "creditguard.duckdb"
    parquet_path = tmp_path / "predictions_val.parquet"
    _seed_duckdb(db_path)
    _seed_predictions_parquet(parquet_path)

    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=parquet_path)
    fake_llm = FakeChatModel(verdict=_sample_verdict())
    graph = build_audit_graph(config=cfg, llm=fake_llm)

    result = graph.invoke({"client_id": 9999})
    assert result["verdict"] is None
    assert result["error"] is not None
    assert "não encontrada" in result["error"]
    assert fake_llm.calls == 0


def test_graph_graceful_error_when_llm_raises(tmp_path: Path) -> None:
    db_path = tmp_path / "creditguard.duckdb"
    parquet_path = tmp_path / "predictions_val.parquet"
    _seed_duckdb(db_path)
    _seed_predictions_parquet(parquet_path)

    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=parquet_path)
    fake_llm = FakeChatModel(exc=RuntimeError("Ollama timeout"))
    graph = build_audit_graph(config=cfg, llm=fake_llm)

    result = graph.invoke({"client_id": 1001})
    assert result["verdict"] is None
    assert result["error"] is not None
    assert "Ollama timeout" in result["error"]
