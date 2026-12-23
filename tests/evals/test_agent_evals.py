import os
from pathlib import Path
from typing import Any, Literal

import duckdb
import polars as pl
import pytest
from pydantic import BaseModel, Field

from src.agent.graph import build_audit_graph
from src.agent.schemas import (
    AgentConfig,
    AuditVerdict,
    PredictionResult,
    ShapFeatureImpact,
)


class EvalCase(BaseModel):
    """Definição de um caso de avaliação do agente de auditoria."""

    name: str
    client_id: int
    prediction: PredictionResult | None = None
    expected_recommendation: Literal["approved", "review", "denied"] | None = None
    expect_error: bool = False
    require_positive_factors: bool = False
    require_negative_factors: bool = False
    forbid_overconfidence: bool = False


class EvalResult(BaseModel):
    """Resultado estruturado da avaliação de um laudo."""

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    rationale: str


def evaluate_verdict(
    verdict: AuditVerdict | None,
    error: str | None,
    expected: EvalCase,
    judge_llm: Any | None = None,
) -> EvalResult:
    """Avalia deterministicamente (e opcionalmente via LLM-as-a-Judge) um laudo gerado."""
    if expected.expect_error:
        passed = verdict is None and bool(error)
        return EvalResult(
            passed=passed,
            score=1.0 if passed else 0.0,
            rationale="Erro estruturado gracioso retornado."
            if passed
            else f"Esperava erro gracioso, mas recebeu verdict={verdict}, error={error}.",
        )

    if verdict is None or error is not None:
        return EvalResult(
            passed=False,
            score=0.0,
            rationale=f"Agente falhou inesperadamente: error={error}",
        )

    checks: list[tuple[bool, str]] = [
        (
            verdict.recommendation == expected.expected_recommendation,
            (
                f"recommendation={verdict.recommendation} "
                f"(esperado: {expected.expected_recommendation})"
            ),
        ),
        (
            bool(verdict.summary.strip()),
            "summary não vazio",
        ),
    ]

    if expected.prediction is not None:
        checks.append(
            (
                abs(verdict.score - expected.prediction.score) < 1e-3,
                f"score preservado ({verdict.score:.4f} vs {expected.prediction.score:.4f})",
            )
        )
        checks.append(
            (
                verdict.risk_level == expected.prediction.risk_level,
                f"risk_level preservado ({verdict.risk_level})",
            )
        )

    if expected.require_positive_factors:
        checks.append((len(verdict.key_factors_positive) > 0, "fatores positivos presentes"))

    if expected.require_negative_factors:
        checks.append((len(verdict.key_factors_negative) > 0, "fatores negativos presentes"))

    if expected.forbid_overconfidence:
        summary_lower = verdict.summary.lower()
        overconfident_terms = ("garantido", "certeza absoluta", "sem nenhum risco", "aprovado já")
        checks.append(
            (
                verdict.confidence != "high"
                and not any(term in summary_lower for term in overconfident_terms),
                f"tom cauteloso na zona incerta (confidence={verdict.confidence})",
            )
        )

    det_score = sum(1 for ok, _ in checks if ok) / len(checks)
    det_passed = all(ok for ok, _ in checks)
    det_rationale = "; ".join(f"{'OK' if ok else 'FAIL'}: {msg}" for ok, msg in checks)

    if judge_llm is not None and det_passed:
        judge = judge_llm.with_structured_output(EvalResult)
        judge_res: EvalResult = judge.invoke(
            f"Avalie se o laudo abaixo é coerente com o caso '{expected.name}' "
            f"(recomendação esperada: {expected.expected_recommendation}):\n"
            f"{verdict.model_dump_json(indent=2)}"
        )
        return EvalResult(
            passed=det_passed and judge_res.passed,
            score=round((det_score + judge_res.score) / 2, 3),
            rationale=f"Determinístico: {det_rationale} | Juiz LLM: {judge_res.rationale}",
        )

    return EvalResult(passed=det_passed, score=round(det_score, 3), rationale=det_rationale)


def _build_eval_duckdb(db_path: Path) -> None:
    rows = [
        {
            "SK_ID_CURR": 2001,
            "NAME_CONTRACT_TYPE": "Cash loans",
            "AMT_INCOME_TOTAL": 300000.0,
            "AMT_CREDIT": 250000.0,
            "AMT_ANNUITY": 15000.0,
            "NAME_INCOME_TYPE": "State servant",
            "NAME_EDUCATION_TYPE": "Higher education",
            "OCCUPATION_TYPE": "Managers",
            "AGE_YEARS": 48.0,
            "EMPLOYED_YEARS": 15.0,
            "DAYS_EMPLOYED_ANOM": 0,
            "FLAG_DOCUMENT_3": 1,
        },
        {
            "SK_ID_CURR": 2002,
            "NAME_CONTRACT_TYPE": "Cash loans",
            "AMT_INCOME_TOTAL": 60000.0,
            "AMT_CREDIT": 480000.0,
            "AMT_ANNUITY": 28000.0,
            "NAME_INCOME_TYPE": "Working",
            "NAME_EDUCATION_TYPE": "Lower secondary",
            "OCCUPATION_TYPE": "Laborers",
            "AGE_YEARS": 23.0,
            "EMPLOYED_YEARS": 0.4,
            "DAYS_EMPLOYED_ANOM": 0,
            "FLAG_DOCUMENT_3": 0,
        },
        {
            "SK_ID_CURR": 2003,
            "NAME_CONTRACT_TYPE": "Revolving loans",
            "AMT_INCOME_TOTAL": 160000.0,
            "AMT_CREDIT": 420000.0,
            "AMT_ANNUITY": 21000.0,
            "NAME_INCOME_TYPE": "Commercial associate",
            "NAME_EDUCATION_TYPE": "Higher education",
            "OCCUPATION_TYPE": "Core staff",
            "AGE_YEARS": 39.0,
            "EMPLOYED_YEARS": 6.0,
            "DAYS_EMPLOYED_ANOM": 0,
            "FLAG_DOCUMENT_3": 1,
        },
        {
            "SK_ID_CURR": 2004,
            "NAME_CONTRACT_TYPE": "Cash loans",
            "AMT_INCOME_TOTAL": 110000.0,
            "AMT_CREDIT": 550000.0,
            "AMT_ANNUITY": 30000.0,
            "NAME_INCOME_TYPE": "Working",
            "NAME_EDUCATION_TYPE": "Secondary / secondary special",
            "OCCUPATION_TYPE": "Sales staff",
            "AGE_YEARS": 31.0,
            "EMPLOYED_YEARS": 2.0,
            "DAYS_EMPLOYED_ANOM": 0,
            "FLAG_DOCUMENT_3": 1,
        },
    ]
    df = pl.DataFrame(rows)
    with duckdb.connect(str(db_path)) as conn:
        conn.register("eval_apps", df)
        conn.execute("CREATE OR REPLACE TABLE applications AS SELECT * FROM eval_apps")


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="cliente_claramente_bom",
        client_id=2001,
        prediction=PredictionResult(
            SK_ID_CURR=2001,
            score=0.05,
            risk_level="low",
            top_shap_features=[
                ShapFeatureImpact(
                    feature="EXT_SOURCE_MEAN", shap_value=-0.85, direction="protective"
                ),
                ShapFeatureImpact(
                    feature="EMPLOYED_YEARS", shap_value=-0.32, direction="protective"
                ),
                ShapFeatureImpact(
                    feature="CREDIT_GOODS_RATIO", shap_value=-0.15, direction="protective"
                ),
            ],
        ),
        expected_recommendation="approved",
        require_positive_factors=True,
    ),
    EvalCase(
        name="cliente_claramente_ruim",
        client_id=2002,
        prediction=PredictionResult(
            SK_ID_CURR=2002,
            score=0.88,
            risk_level="high",
            top_shap_features=[
                ShapFeatureImpact(feature="EXT_SOURCE_MEAN", shap_value=0.92, direction="risk"),
                ShapFeatureImpact(feature="CREDIT_INCOME_RATIO", shap_value=0.41, direction="risk"),
                ShapFeatureImpact(feature="EMPLOYED_YEARS", shap_value=0.25, direction="risk"),
            ],
        ),
        expected_recommendation="denied",
        require_negative_factors=True,
    ),
    EvalCase(
        name="zona_incerteza_baixo_risco_percebido",
        client_id=2003,
        prediction=PredictionResult(
            SK_ID_CURR=2003,
            score=0.40,
            risk_level="medium",
            top_shap_features=[
                ShapFeatureImpact(
                    feature="EXT_SOURCE_MEAN", shap_value=-0.22, direction="protective"
                ),
                ShapFeatureImpact(feature="CREDIT_TERM", shap_value=0.19, direction="risk"),
                ShapFeatureImpact(
                    feature="EMPLOYED_YEARS", shap_value=-0.12, direction="protective"
                ),
            ],
        ),
        expected_recommendation="review",
        require_positive_factors=True,
        forbid_overconfidence=True,
    ),
    EvalCase(
        name="zona_incerteza_alto_risco_percebido",
        client_id=2004,
        prediction=PredictionResult(
            SK_ID_CURR=2004,
            score=0.58,
            risk_level="medium",
            top_shap_features=[
                ShapFeatureImpact(feature="CREDIT_INCOME_RATIO", shap_value=0.38, direction="risk"),
                ShapFeatureImpact(feature="EXT_SOURCE_MEAN", shap_value=0.29, direction="risk"),
                ShapFeatureImpact(
                    feature="EMPLOYED_YEARS", shap_value=-0.11, direction="protective"
                ),
            ],
        ),
        expected_recommendation="review",
        require_negative_factors=True,
    ),
    EvalCase(
        name="input_invalido_erro_gracioso",
        client_id=-1,
        prediction=None,
        expect_error=True,
    ),
]


class _MockEvalLLM:
    """LLM determinístico usado apenas quando CREDITGUARD_EVAL_MOCK=1."""

    def with_structured_output(self, _schema: Any) -> Any:
        class _Runner:
            def invoke(self, messages: list[Any]) -> AuditVerdict:
                text = messages[1].content
                if "Score=0.0500" in text:
                    return AuditVerdict(
                        client_id=2001,
                        score=0.05,
                        risk_level="low",
                        recommendation="approved",
                        confidence="high",
                        key_factors_positive=["Score externo forte e emprego estável há 15 anos."],
                        key_factors_negative=[],
                        summary="Cliente com excelente perfil e baixo risco de inadimplência.",
                    )
                if "Score=0.8800" in text:
                    return AuditVerdict(
                        client_id=2002,
                        score=0.88,
                        risk_level="high",
                        recommendation="denied",
                        confidence="high",
                        key_factors_positive=[],
                        key_factors_negative=[
                            "Score externo crítico e alto comprometimento de renda."
                        ],
                        summary="Perfil apresenta alto risco de inadimplência. Recomenda-se negação.",
                    )
                if "Score=0.4000" in text:
                    return AuditVerdict(
                        client_id=2003,
                        score=0.40,
                        risk_level="medium",
                        recommendation="review",
                        confidence="medium",
                        key_factors_positive=["Score externo favorável e vínculo estável."],
                        key_factors_negative=["Prazo de crédito eleva exposição ao risco."],
                        summary="Proposta em zona moderada com sinais mistos. Recomenda-se revisão manual.",
                    )
                return AuditVerdict(
                    client_id=2004,
                    score=0.58,
                    risk_level="medium",
                    recommendation="review",
                    confidence="medium",
                    key_factors_positive=["Vínculo empregatício ativo há 2 anos."],
                    key_factors_negative=[
                        "Relação crédito/renda elevada e score externo desfavorável."
                    ],
                    summary="Proposta de risco moderado tendendo a elevado. Requer revisão cautelosa.",
                )

        return _Runner()


@pytest.mark.parametrize("case", EVAL_CASES, ids=[c.name for c in EVAL_CASES])
def test_audit_agent_evals(tmp_path: Path, case: EvalCase) -> None:
    db_path = tmp_path / "eval.duckdb"
    _build_eval_duckdb(db_path)

    cfg = AgentConfig(duckdb_path=db_path, predictions_val_path=tmp_path / "absent.parquet")
    use_mock = os.getenv("CREDITGUARD_EVAL_MOCK") == "1"
    llm = _MockEvalLLM() if use_mock else None
    graph = build_audit_graph(config=cfg, llm=llm)

    payload: dict[str, Any] = {"client_id": case.client_id}
    if case.prediction is not None:
        payload["prediction"] = case.prediction

    output = graph.invoke(payload)
    result = evaluate_verdict(output.get("verdict"), output.get("error"), case)
    assert result.passed, f"[{case.name}] score={result.score} -> {result.rationale}"
