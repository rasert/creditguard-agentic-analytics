from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ConfigDict, Field


class ShapFeatureImpact(BaseModel):
    """Contribuição individual de uma feature calculada via SHAP."""

    feature: str
    shap_value: float
    direction: Literal["risk", "protective"]


class PredictionResult(BaseModel):
    """Resultado determinístico da predição do modelo de risco para um cliente."""

    SK_ID_CURR: int
    score: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    top_shap_features: list[ShapFeatureImpact]


class AuditVerdict(BaseModel):
    """Laudo estruturado produzido pelo agente de auditoria em português."""

    client_id: int
    score: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["low", "medium", "high"]
    recommendation: Literal["approved", "review", "denied"]
    confidence: Literal["low", "medium", "high"]
    key_factors_positive: list[str]
    key_factors_negative: list[str]
    summary: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentConfig(BaseModel):
    """Configuração imutável de fontes de dados e LLM local (Ollama) do agente."""

    model_config = ConfigDict(frozen=True)

    duckdb_path: Path = Field(default=Path("data/processed/creditguard.duckdb"))
    predictions_val_path: Path = Field(default=Path("data/processed/predictions_val.parquet"))

    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "gemma4:e4b"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class AuditState(TypedDict, total=False):
    """Estado tipado compartilhado entre os nós do grafo LangGraph."""

    client_id: int
    prediction: PredictionResult | None
    client_history: str | None
    shap_explanation: str | None
    verdict: AuditVerdict | None
    messages: list[BaseMessage]
    error: str | None
