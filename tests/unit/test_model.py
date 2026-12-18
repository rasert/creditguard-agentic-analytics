import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from scipy.stats import ks_2samp

from src.model.explain import compute_shap_values, extract_top_shap_features
from src.model.metrics import (
    classify_risk_level,
    compute_ks_statistic,
    evaluate_predictions,
    find_best_f1_threshold,
)
from src.model.train import ModelConfig, train_model

# =============================================================================
# Métricas e classificação de risco (src/model/metrics.py)
# =============================================================================


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "low"),
        (0.3499, "low"),
        (0.35, "medium"),
        (0.5, "medium"),
        (0.65, "medium"),
        (0.6501, "high"),
        (1.0, "high"),
    ],
)
def test_classify_risk_level_boundaries(score: float, expected: str) -> None:
    assert classify_risk_level(score) == expected


@pytest.mark.parametrize("bad_score", [-0.01, 1.01, float("nan")])
def test_classify_risk_level_rejects_out_of_range(bad_score: float) -> None:
    with pytest.raises(ValueError):
        classify_risk_level(bad_score)


def test_compute_ks_statistic_matches_scipy() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_perfect = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    assert compute_ks_statistic(y_true, y_perfect) == pytest.approx(1.0)

    y_overlap = np.array([0.1, 0.45, 0.6, 0.4, 0.7, 0.9])
    expected_ks = float(ks_2samp(y_overlap[y_true == 1], y_overlap[y_true == 0]).statistic)
    assert compute_ks_statistic(y_true, y_overlap) == pytest.approx(expected_ks)


def test_find_best_f1_threshold_and_evaluate_predictions() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.6, 0.9])

    # No threshold=0.6: positivos preditos = [0.7(0), 0.6(1), 0.9(1)] -> TP=2, FP=1, FN=0
    # precision = 2/3, recall = 1.0 -> F1 = 2*(2/3)*1 / (5/3) = 0.8
    best_th, best_f1 = find_best_f1_threshold(y_true, y_proba)
    assert best_th == pytest.approx(0.6)
    assert best_f1 == pytest.approx(0.8)

    metrics = evaluate_predictions(y_true, y_proba)
    assert set(metrics.keys()) == {
        "auc_roc",
        "auc_pr",
        "ks_statistic",
        "best_threshold",
        "best_f1",
    }
    assert metrics["best_threshold"] == pytest.approx(0.6)
    assert metrics["best_f1"] == pytest.approx(0.8)
    assert metrics["auc_roc"] == pytest.approx(0.875)
    assert metrics["ks_statistic"] == pytest.approx(0.75)
    assert metrics["auc_pr"] == pytest.approx((1.0 + 2 / 3) / 2)


# =============================================================================
# Explicabilidade SHAP (src/model/explain.py)
# =============================================================================


def test_extract_top_shap_features_ranks_by_abs_magnitude() -> None:
    shap_row = np.array([0.02, -0.35124, 0.18444, -0.05, 0.41236])
    names = ["F1", "F2", "F3", "F4", "F5"]

    top3 = extract_top_shap_features(shap_row, names, top_k=3)
    assert top3 == [
        {"feature": "F5", "shap_value": 0.4124, "direction": "risk"},
        {"feature": "F2", "shap_value": -0.3512, "direction": "protective"},
        {"feature": "F3", "shap_value": 0.1844, "direction": "risk"},
    ]


def test_extract_top_shap_features_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="shap_row"):
        extract_top_shap_features(np.array([0.1, 0.2]), ["ONLY_ONE"])


def test_compute_shap_values_with_real_lgbm() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    model = lgb.LGBMClassifier(n_estimators=5, random_state=42, verbose=-1)
    model.fit(x, y)

    explainer, values = compute_shap_values(model, x[:10])
    assert explainer is not None
    assert values.shape == (10, 4)
    assert values.dtype == np.float64


def test_compute_shap_values_handles_list_output(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTreeExplainer:
        def __init__(self, _model: object) -> None:
            pass

        def shap_values(self, _x: np.ndarray) -> list[np.ndarray]:
            c0 = np.array([[0.1, -0.2], [0.3, -0.4]])
            c1 = np.array([[-0.1, 0.2], [-0.3, 0.4]])
            return [c0, c1]

    monkeypatch.setattr("src.model.explain.shap.TreeExplainer", FakeTreeExplainer)
    _, values = compute_shap_values(object(), np.zeros((2, 2)))
    assert np.allclose(values, np.array([[-0.1, 0.2], [-0.3, 0.4]]))


# =============================================================================
# Treinamento ponta a ponta (src/model/train.py)
# =============================================================================


def test_model_config_is_frozen_and_validated() -> None:
    cfg = ModelConfig()
    assert cfg.random_seed == 42
    assert cfg.val_size == 0.2
    with pytest.raises(ValidationError):
        cfg.random_seed = 7  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ModelConfig(val_size=1.0)
    with pytest.raises(ValidationError):
        ModelConfig(learning_rate=0.0)


def test_train_model_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_rows = 120
    # 25% inadimplentes (30 de 120) com sinal forte em EXT_SOURCE_MEAN e CREDIT_INCOME_RATIO
    y = np.array([1] * 30 + [0] * 90)
    ext_mean = np.where(y == 1, rng.uniform(0.1, 0.4, n_rows), rng.uniform(0.6, 0.9, n_rows))
    credit_ratio = np.where(y == 1, rng.uniform(4.0, 7.0, n_rows), rng.uniform(1.0, 3.0, n_rows))
    age_years = np.where(y == 1, rng.uniform(21.0, 35.0, n_rows), rng.uniform(40.0, 65.0, n_rows))
    income = rng.uniform(50_000.0, 200_000.0, n_rows)

    df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(1000, 1000 + n_rows),
            "TARGET": y,
            "EXT_SOURCE_MEAN": ext_mean,
            "CREDIT_INCOME_RATIO": credit_ratio,
            "AGE_YEARS": age_years,
            "AMT_INCOME_TOTAL": income,
        }
    )
    train_parquet = tmp_path / "train_features.parquet"
    df.write_parquet(train_parquet)

    cfg = ModelConfig(
        train_parquet_path=train_parquet,
        model_path=tmp_path / "models" / "lgbm.pkl",
        explainer_path=tmp_path / "models" / "explainer.pkl",
        shap_val_path=tmp_path / "processed" / "shap_val.parquet",
        predictions_val_path=tmp_path / "processed" / "preds_val.parquet",
        val_size=0.2,
        random_seed=1,
        learning_rate=0.05,
        n_estimators=30,
        early_stopping_rounds=10,
    )

    metrics = train_model(cfg)
    assert metrics["auc_roc"] > 0.85
    assert cfg.model_path.exists()
    assert cfg.explainer_path.exists()
    assert cfg.shap_val_path.exists()
    assert cfg.predictions_val_path.exists()

    model = joblib.load(cfg.model_path)
    assert model.class_weight == "balanced"
    assert "SK_ID_CURR" not in model.feature_name_
    assert "TARGET" not in model.feature_name_
    assert model.feature_name_ == [
        "EXT_SOURCE_MEAN",
        "CREDIT_INCOME_RATIO",
        "AGE_YEARS",
        "AMT_INCOME_TOTAL",
    ]

    preds_df = pl.read_parquet(cfg.predictions_val_path)
    shap_df = pl.read_parquet(cfg.shap_val_path)

    # 20% de 120 = 24 linhas, estratificadas (25% de 24 = 6 positivos)
    assert preds_df.height == 24
    assert shap_df.height == 24
    assert preds_df.filter(pl.col("TARGET") == 1).height == 6
    assert preds_df["SK_ID_CURR"].to_list() == shap_df["SK_ID_CURR"].to_list()

    for row in preds_df.to_dicts():
        assert row["risk_level"] == classify_risk_level(row["score"])
        top_feats = json.loads(row["top_shap_features"])
        assert len(top_feats) == 3
        assert all({"feature", "shap_value", "direction"} <= set(item) for item in top_feats)
