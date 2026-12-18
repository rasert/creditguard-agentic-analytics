from typing import Any

import numpy as np
import shap


def compute_shap_values(model: Any, x: np.ndarray) -> tuple[shap.TreeExplainer, np.ndarray]:
    """Cria o TreeExplainer SHAP e calcula os valores para a classe positiva.

    Args:
        model: Modelo baseado em árvores já treinado (ex.: ``LGBMClassifier``).
        x: Matriz de features numéricas com shape ``(n_amostras, n_features)``.

    Returns:
        Tupla contendo o ``TreeExplainer`` ajustado e o array 2D de SHAP values
        referentes à classe positiva (``TARGET = 1``).
    """
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = values[1]
    return explainer, np.asarray(values, dtype=np.float64)


def extract_top_shap_features(
    shap_row: np.ndarray, feature_names: list[str], top_k: int = 3
) -> list[dict[str, Any]]:
    """Extrai as ``top_k`` features mais impactantes por magnitude de SHAP value.

    Args:
        shap_row: Vetor 1D com os SHAP values de uma única solicitação.
        feature_names: Lista ordenada com os nomes das features correspondentes.
        top_k: Quantidade máxima de features a retornar.

    Returns:
        Lista ordenada por impacto absoluto com ``feature``, ``shap_value`` e
        ``direction`` (``"risk"`` ou ``"protective"``).

    Raises:
        ValueError: Se o tamanho de ``shap_row`` diferir de ``feature_names``.
    """
    if len(shap_row) != len(feature_names):
        raise ValueError(
            f"Tamanho de shap_row ({len(shap_row)}) difere de feature_names ({len(feature_names)})."
        )

    top_indices = np.argsort(np.abs(shap_row))[::-1][:top_k]
    results: list[dict[str, Any]] = []
    for idx in top_indices:
        i = int(idx)
        val = float(shap_row[i])
        results.append(
            {
                "feature": feature_names[i],
                "shap_value": round(val, 4),
                "direction": "risk" if val > 0 else "protective",
            }
        )
    return results
