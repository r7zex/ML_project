import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.covariance import LedoitWolf

from src.config import TARGET_30M_COL
from src.features import AUDIENCE_COLUMN, EARLY_OPENS_COLUMN

AUDIENCE_BINS = (1, 100, 1_000, 5_000, 15_000, 50_000, np.inf)
Z_SCORE_CUTOFF = 8
ANOMALY_WEIGHT = 0.25


def _group_anomalies(values):
    eligible = values.dropna()
    if eligible.empty:
        return eligible.index

    mean = values.mean()
    std = values.std(ddof=0).where(lambda value: value.gt(0))
    # Match the notebook's scaling reconstructed from the three-sigma bounds.
    lower = mean - 3 * std
    upper = mean + 3 * std
    z_score = eligible.sub((lower + upper) / 2).div((upper - lower) / 6).abs()
    quota = int(z_score.max(axis=1).gt(Z_SCORE_CUTOFF).sum())
    if quota == 0:
        return eligible.index[:0]

    lower_tail = eligible.rank(method="max", pct=True)
    upper_tail = eligible.rank(method="max", pct=True, ascending=False)
    ecdf_score = -np.log(np.minimum(lower_tail, upper_tail)).sum(axis=1).to_numpy()

    percentile = (eligible.rank(method="average") - 0.5) / len(eligible)
    normal_ranks = ndtri(percentile.to_numpy())
    distance = LedoitWolf().fit(normal_ranks).mahalanobis(normal_ranks)

    ecdf_top = np.argsort(-ecdf_score, kind="stable")[:quota]
    distance_top = np.argsort(-distance, kind="stable")[:quota]
    return eligible.index.take(np.union1d(ecdf_top, distance_top))


def baseline_sample_weights(train):
    """Downweight the union of the ECDF and Mahalanobis selections on train."""
    audience = train[AUDIENCE_COLUMN]
    positive_audience = audience.where(audience.gt(0))
    groups = pd.cut(audience, bins=AUDIENCE_BINS, right=False)
    values = pd.DataFrame({
        "ctr_30_pct": 100 * (train[TARGET_30M_COL] / positive_audience),
        "open_rate_30_pct": 100 * (train[EARLY_OPENS_COLUMN] / positive_audience),
        "message_content_size": train["message_content_size"],
        "message_images_count": train["message_images_count"],
        "message_links_count": train["message_links_count"],
    }).replace([np.inf, -np.inf], np.nan)

    weights = pd.Series(1.0, index=train.index, name="sample_weight")
    for _, group in values.groupby(groups, observed=True):
        weights.loc[_group_anomalies(group)] = ANOMALY_WEIGHT
    return weights
