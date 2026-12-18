import json
from pathlib import Path

import joblib
import lightgbm as lgbm
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import train_test_split

from src.model.explain import compute_shap_values, extract_top_shap_features
from src.model.metrics import classify_risk_level, evaluate_predictions
from src.pipeline.storage import save_parquet


class ModelConfig(BaseModel):
    """Configuração imutável de caminhos e hiperparâmetros de treinamento."""

    model_config = ConfigDict(frozen=True)

    train_parquet_path: Path = Field(default=Path("data/processed/train_features.parquet"))
    model_path: Path = Field(default=Path("models/lightgbm_creditguard.pkl"))
    explainer_path: Path = Field(default=Path("models/shap_explainer.pkl"))
    shap_val_path: Path = Field(default=Path("data/processed/shap_values_val.parquet"))
    predictions_val_path: Path = Field(default=Path("data/processed/predictions_val.parquet"))
    val_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_seed: int = Field(default=42, ge=0)
    learning_rate: float = Field(default=0.03, gt=0.0, le=1.0)
    n_estimators: int = Field(default=2000, gt=0)
    early_stopping_rounds: int = Field(default=50, gt=0)


def train_model(config: ModelConfig | None = None) -> dict[str, float]:
    """Treina o LightGBM com validação estratificada, calcula SHAP e persiste artefatos.

    Args:
        config: Configuração de caminhos e hiperparâmetros. Se omitida, usa os padrões
            de ``ModelConfig``.

    Returns:
        Dicionário com métricas calculadas no conjunto de validação (``auc_roc``,
        ``auc_pr``, ``ks_statistic``, ``best_threshold`` e ``best_f1``).
    """
    if config is None:
        config = ModelConfig()

    df = pl.read_parquet(config.train_parquet_path)

    feature_cols = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET")]
    x = df.select(feature_cols).to_numpy()
    y = df["TARGET"].to_numpy()
    client_ids = df["SK_ID_CURR"].to_numpy()

    x_train, x_val, y_train, y_val, _ids_train, ids_val = train_test_split(
        x, y, client_ids, test_size=config.val_size, random_state=config.random_seed, stratify=y
    )

    model = lgbm.LGBMClassifier(
        objective="binary",
        metric="auc",
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        random_state=config.random_seed,
        n_jobs=-1,
        class_weight="balanced",
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1,
    )
    model.fit(
        x_train,
        y_train,
        feature_name=feature_cols,
        eval_set=[(x_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgbm.early_stopping(stopping_rounds=config.early_stopping_rounds, verbose=False)
        ],
    )
    y_proba = np.asarray(model.predict_proba(x_val), dtype=np.float64)[:, 1]
    metrics = evaluate_predictions(y_val, y_proba)
    explainer, shap_values = compute_shap_values(model, x_val)

    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    config.explainer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_path)
    joblib.dump(explainer, config.explainer_path)

    shap_df = pl.DataFrame(shap_values, schema=feature_cols).with_columns(
        pl.Series("SK_ID_CURR", ids_val)
    )
    save_parquet(shap_df, config.shap_val_path)

    top_features_json = [
        json.dumps(extract_top_shap_features(shap_values[i], feature_cols, top_k=3))
        for i in range(len(ids_val))
    ]
    preds_df = pl.DataFrame(
        {
            "SK_ID_CURR": ids_val,
            "TARGET": y_val,
            "score": y_proba,
            "risk_level": [classify_risk_level(float(s)) for s in y_proba],
            "top_shap_features": top_features_json,
        }
    )
    save_parquet(preds_df, config.predictions_val_path)

    print(
        f"Treino concluído (best_iteration={model.best_iteration_}) | "
        f"AUC-ROC={metrics['auc_roc']:.4f} | AUC-PR={metrics['auc_pr']:.4f} | "
        f"KS={metrics['ks_statistic']:.4f} | F1={metrics['best_f1']:.4f} "
        f"(th={metrics['best_threshold']:.4f})"
    )
    return metrics


if __name__ == "__main__":
    train_model()
