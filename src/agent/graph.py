from typing import Any, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

from src.agent.schemas import AgentConfig, AuditState, AuditVerdict, PredictionResult
from src.agent.tools import create_agent_tools

SYSTEM_PROMPT = """Você é um analista sênior de risco de crédito do CreditGuard.
Sua tarefa é redigir um laudo estruturado e auditável seguindo rigorosamente estas regras:

1. Fidelidade factual: baseie-se EXCLUSIVAMENTE nos dados do histórico do cliente e nos
   fatores SHAP fornecidos. Nunca invente números, valores monetários ou atributos ausentes.
2. Identificação exata: preserve literalmente `client_id`, `score` e `risk_level` recebidos.
3. Política de recomendação por faixa de risco:
   - `low` (score < 0.35): `recommendation = "approved"`. Destaque fatores positivos.
   - `medium` (0.35 <= score <= 0.65): `recommendation = "review"`. Adote tom cauteloso,
     sem assertividade excessiva, listando tanto fatores positivos quanto riscos específicos.
   - `high` (score > 0.65): `recommendation = "denied"`. Destaque os fatores de risco.
4. Idioma e concisão: escreva `key_factors_positive`, `key_factors_negative` e `summary`
   (2 a 3 frases objetivas) em português do Brasil, traduzindo os termos técnicos para
   linguagem clara de negócio.
"""


def _format_prediction_shap(prediction: PredictionResult) -> str:
    """Formata um ``PredictionResult`` online no mesmo padrão textual da tool SHAP.

    Args:
        prediction: Resultado estruturado da predição do modelo de risco.

    Returns:
        Resumo textual com identificador, score, faixa de risco e impactos SHAP.
    """
    lines = [
        (
            f"Cliente {prediction.SK_ID_CURR} | Score={prediction.score:.4f} | "
            f"Risco={prediction.risk_level}."
        ),
        "Principais fatores SHAP:",
    ]
    for item in prediction.top_shap_features:
        impact = "aumenta risco" if item.direction == "risk" else "reduz risco"
        lines.append(f"- {item.feature}: {item.shap_value:+.4f} ({impact})")
    return "\n".join(lines)


def build_audit_graph(config: AgentConfig | None = None, llm: Any | None = None) -> Any:
    """Constrói e compila o grafo LangGraph de auditoria de crédito.

    Executa o fluxo linear ``START -> fetch_client_history -> analyze_shap ->
    generate_verdict -> END``, utilizando o modelo local via Ollama por padrão
    (com ``reasoning=False`` para baixa latência) ou um LLM injetado para testes.

    Args:
        config: Configuração de fontes de dados e LLM. Se omitida, usa os padrões
            de ``AgentConfig``.
        llm: Instância opcional de chat model compatível com
            ``with_structured_output(AuditVerdict)``.

    Returns:
        Grafo LangGraph compilado pronto para ``invoke``.
    """
    cfg = config or AgentConfig()
    query_client_history, read_shap_explanation = create_agent_tools(cfg)
    active_llm = llm or ChatOllama(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        temperature=cfg.temperature,
        reasoning=False,
    )
    structured_llm = active_llm.with_structured_output(AuditVerdict)

    def fetch_client_history(state: AuditState) -> dict[str, Any]:
        if state.get("client_id", 0) <= 0:
            return {"client_history": None, "error": "client_id inválido."}

        history = str(query_client_history.invoke({"client_id": state["client_id"]}))
        return {"client_history": history}

    def analyze_shap(state: AuditState) -> dict[str, Any]:
        if state.get("error"):
            return {}

        if prediction := state.get("prediction"):
            return {"shap_explanation": _format_prediction_shap(prediction)}

        explanation = str(read_shap_explanation.invoke({"client_id": state["client_id"]}))
        return {"shap_explanation": explanation}

    def generate_verdict(state: AuditState) -> dict[str, Any]:
        if state.get("error"):
            return {"verdict": None}

        shap_text = state.get("shap_explanation") or ""
        if not shap_text or "não encontrada" in shap_text or "indisponível" in shap_text:
            return {"verdict": None, "error": shap_text or "Explicação SHAP ausente."}

        messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Histórico do cliente:\n{state.get('client_history')}\n\n"
                    f"Explicação SHAP:\n{shap_text}"
                )
            ),
        ]
        try:
            verdict = structured_llm.invoke(messages)
            return {"verdict": verdict, "messages": messages, "error": None}
        except Exception as exc:
            return {
                "verdict": None,
                "messages": messages,
                "error": f"Falha ao gerar laudo: {exc}",
            }

    workflow = StateGraph(cast(Any, AuditState))
    workflow.add_node("fetch_client_history", fetch_client_history)
    workflow.add_node("analyze_shap", analyze_shap)
    workflow.add_node("generate_verdict", generate_verdict)

    workflow.add_edge(START, "fetch_client_history")
    workflow.add_edge("fetch_client_history", "analyze_shap")
    workflow.add_edge("analyze_shap", "generate_verdict")
    workflow.add_edge("generate_verdict", END)

    return workflow.compile()
