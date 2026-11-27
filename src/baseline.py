import numpy as np
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE


def predict_zero(n):
    return np.zeros(n, dtype=float)


def predict_median(y_train, n):
    return np.full(n, np.median(y_train), dtype=float)


def predict_ratio(clicks_24h_train, clicks_30m_train, clicks_30m_eval):
    """Прогноз по общему отношению 24h/30m, рассчитанному только на train."""
    total_30m = np.sum(clicks_30m_train)

    if total_30m <= 0:
        raise ValueError("Сумма кликов за 30 минут на train должна быть больше нуля.")

    growth_ratio = np.sum(clicks_24h_train) / total_30m
    predictions = np.asarray(clicks_30m_eval, dtype=float) * (growth_ratio - 1)

    return np.maximum(predictions, 0)


def build_lgbm_pipeline(preprocessing):
    """LightGBM baseline. preprocessing передаётся отдельно после согласования."""
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "model",
                LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=-1,
                ),
            ),
        ]
    )
