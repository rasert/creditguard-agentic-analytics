import json

import duckdb
import polars as pl
from langchain_core.tools import BaseTool, tool

from src.agent.schemas import AgentConfig


def create_agent_tools(config: AgentConfig) -> tuple[BaseTool, BaseTool]:
    """Cria as ferramentas de histórico DuckDB e explicação SHAP injetando configuração.

    Args:
        config: Configuração imutável com os caminhos do DuckDB e do Parquet de predições.

    Returns:
        Tupla contendo ``(query_client_history, read_shap_explanation)``.
    """

    @tool
    def query_client_history(client_id: int) -> str:
        """Consulta o DuckDB para recuperar o perfil legível do cliente."""
        if not config.duckdb_path.exists():
            return f"Base de histórico indisponível para o cliente {client_id}."
        with duckdb.connect(str(config.duckdb_path), read_only=True) as conn:
            cursor = conn.execute(
                "SELECT * FROM applications WHERE SK_ID_CURR = ? LIMIT 1",
                [client_id],
            )
            raw_row = cursor.fetchone()
            if raw_row is None or cursor.description is None:
                return f"Histórico não encontrado para o cliente {client_id}."
            row = {desc[0]: val for desc, val in zip(cursor.description, raw_row, strict=True)}

        docs_count = sum(
            1 for key, val in row.items() if key.startswith("FLAG_DOCUMENT_") and val == 1
        )
        employed_str = (
            "Aposentado/Desempregado (sem vínculo ativo)"
            if row.get("DAYS_EMPLOYED_ANOM") == 1 or row.get("EMPLOYED_YEARS") is None
            else f"{row['EMPLOYED_YEARS']:.1f} anos"
        )

        return (
            f"Cliente {client_id}: "
            f"Contrato={row.get('NAME_CONTRACT_TYPE', 'N/A')}, "
            f"Renda anual={row.get('AMT_INCOME_TOTAL', 0):,.2f}, "
            f"Crédito solicitado={row.get('AMT_CREDIT', 0):,.2f}, "
            f"Parcela anual={row.get('AMT_ANNUITY') or 0:,.2f}, "
            f"Tipo de renda={row.get('NAME_INCOME_TYPE', 'N/A')}, "
            f"Escolaridade={row.get('NAME_EDUCATION_TYPE', 'N/A')}, "
            f"Ocupação={row.get('OCCUPATION_TYPE', 'Unknown')}, "
            f"Idade={row.get('AGE_YEARS') or 0:.1f} anos, "
            f"Tempo de emprego={employed_str}, "
            f"Documentos entregues={docs_count}."
        )

    @tool
    def read_shap_explanation(client_id: int) -> str:
        """Lê os SHAP values salvos para o cliente e resume os fatores."""
        if not config.predictions_val_path.exists():
            return f"Explicação SHAP indisponível para o cliente {client_id}."

        result: pl.DataFrame = (
            pl.scan_parquet(config.predictions_val_path)
            .filter(pl.col("SK_ID_CURR") == client_id)
            .collect()
        )
        if result.is_empty():
            return f"Explicação SHAP não encontrada para o cliente {client_id}."

        row = result.to_dicts()[0]
        factors = json.loads(row["top_shap_features"])

        lines = [
            f"Cliente {client_id} | Score={row['score']:.4f} | Risco={row['risk_level']}.",
            "Principais fatores SHAP:",
        ]
        for item in factors:
            impact = "aumenta risco" if item["direction"] == "risk" else "reduz risco"
            lines.append(f"- {item['feature']}: {float(item['shap_value']):+.4f} ({impact})")
        return "\n".join(lines)

    return query_client_history, read_shap_explanation
