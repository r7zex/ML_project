import argparse
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from src.anomalies import baseline_sample_weights
from src.config import DATA_PATH, RANDOM_STATE, TARGET_COL
from src.data import load_baseline_data
from src.features import build_baseline_features
from src.metrics import evaluate_metrics
from src.split import chronological_split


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


def _build_lgbm_model():
    return LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def build_lgbm_pipeline(preprocessing):
    """Build a LightGBM pipeline with the caller's feature transformer."""
    return Pipeline([("preprocessing", preprocessing), ("model", _build_lgbm_model())])


def run_baseline(data_path=DATA_PATH):
    """Train the selected stage 2 configuration and evaluate it on validation."""
    train, valid, test = chronological_split(load_baseline_data(data_path))
    weights = baseline_sample_weights(train)
    model = _build_lgbm_model().set_params(objective="regression")
    model.fit(
        build_baseline_features(train),
        np.log1p(train[TARGET_COL].to_numpy()),
        sample_weight=weights.to_numpy(),
    )
    prediction = np.maximum(np.expm1(model.predict(build_baseline_features(valid))), 0)
    return {
        "Train rows": len(train),
        "Validation rows": len(valid),
        "Test rows": len(test),
        "Downweighted train rows": int(weights.lt(1).sum()),
        **evaluate_metrics(valid[TARGET_COL].to_numpy(), prediction),
    }


def main():
    parser = argparse.ArgumentParser(description="Run the selected SendGuard900K baseline.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help="Path to the raw CSV.")
    args = parser.parse_args()

    for name, value in run_baseline(args.data_path).items():
        formatted = str(value) if isinstance(value, int) else f"{value:.3f}"
        print(f"{name}: {formatted}")


if __name__ == "__main__":
    main()
