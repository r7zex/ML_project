import numpy as np


def _arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred должны иметь одинаковую длину.")

    return y_true, y_pred


def wape(y_true, y_pred):
    """WAPE в процентах. Возвращает NaN, если сумма таргета равна нулю."""
    y_true, y_pred = _arrays(y_true, y_pred)
    denominator = np.sum(y_true)

    if denominator == 0:
        return np.nan

    return np.sum(np.abs(y_true - y_pred)) / denominator * 100


def mdape(y_true, y_pred):
    """MdAPE в процентах только по наблюдениям с положительным таргетом."""
    y_true, y_pred = _arrays(y_true, y_pred)
    mask = y_true > 0

    if not np.any(mask):
        return np.nan

    errors = np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]
    return np.median(errors) * 100


def sla_hit_rate(y_true, y_pred):
    """Доля прогнозов в коридоре max(25% таргета, 5 кликов), в процентах."""
    y_true, y_pred = _arrays(y_true, y_pred)
    tolerance = np.maximum(0.25 * y_true, 5)
    return np.mean(np.abs(y_true - y_pred) <= tolerance) * 100


def mae(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return np.mean(np.abs(y_true - y_pred))


def evaluate_metrics(y_true, y_pred):
    return {
        "WAPE": wape(y_true, y_pred),
        "MdAPE": mdape(y_true, y_pred),
        "SLA Hit Rate": sla_hit_rate(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
    }
