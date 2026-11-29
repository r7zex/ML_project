import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from src.config import TARGET_24H_COL, TARGET_30M_COL, TIME_COL
from src.features import AUDIENCE_COLUMN, build_baseline_features

ID_COLUMNS = {"row_id", "client_id", "campaign_id", "campaign_test_id"}
TEXT_MISSING = ["None", "none", "null", "NULL", "nan", "NaN", ""]
MISSING_SENTINELS = [-1, "-1", "-1.0", -999, "-999", -9999, "-9999", *TEXT_MISSING]
DOMAIN_DATE_COLUMNS = (
    "domain_in_links_min_creation_time",
    "domain_in_links_max_creation_time",
    "domain_in_links_avg_creation_time",
    "domain_in_links_most_used_creation_time",
)
CUMULATIVE_METRICS = (
    "opens",
    "unique_opens",
    "clicks",
    "unique_clicks",
    "soft_bounced",
    "hard_bounced",
    "resigned",
    "complaint",
)
COUNTER_LIMITS = (
    ("campaign_unique_opens_count", "campaign_opens_count"),
    ("campaign_unique_clicks_count", "campaign_clicks_count"),
    ("registrar_domain_number", "domain_number"),
    ("message_links_blocked_count", "message_links_count"),
)


def _valid_click_counts(data):
    clicks_30 = pd.to_numeric(data[TARGET_30M_COL], errors="coerce")
    clicks_24 = pd.to_numeric(data[TARGET_24H_COL], errors="coerce")
    audience = pd.to_numeric(data[AUDIENCE_COLUMN], errors="coerce")
    return (
        np.isfinite(clicks_30)
        & np.isfinite(clicks_24)
        & np.isfinite(audience)
        & clicks_30.ge(0)
        & clicks_24.ge(clicks_30)
        & audience.ge(0)
        & clicks_24.le(audience)
    )


def _counter_violations(data):
    pairs = list(COUNTER_LIMITS)
    for metric in CUMULATIVE_METRICS:
        columns = [f"campaign_{metric}_count_{window}" for window in (30, 60, 180, 1440)]
        columns.append(f"campaign_{metric}_count")
        available = [column for column in columns if column in data]
        pairs.extend(zip(available, available[1:]))

    invalid = pd.Series(False, index=data.index)
    for lower, upper in pairs:
        if lower in data and upper in data:
            invalid |= data[lower].gt(data[upper]).fillna(False)
    return invalid


def clean_historical_data(raw_data):
    """Apply the data cleaning used for the SendGuard900K baseline."""
    data = raw_data.loc[:, ~raw_data.columns.duplicated()]
    duplicate_columns = [column for column in data if column != "row_id"]
    data = data.drop_duplicates(subset=duplicate_columns)
    data = data.loc[_valid_click_counts(data)].copy()

    for column in data:
        if column in ID_COLUMNS:
            continue
        sentinels = TEXT_MISSING if "_diff" in column else MISSING_SENTINELS
        data[column] = data[column].replace(sentinels, np.nan)
        if any(marker in column for marker in ("_count", "_size", "_diff", "_number")):
            data[column] = pd.to_numeric(data[column], errors="coerce")
            if "_diff" not in column:
                data[column] = data[column].mask(data[column].lt(0))

    for column in (TIME_COL, *DOMAIN_DATE_COLUMNS):
        if column in data:
            dates = pd.to_datetime(data[column], format="mixed", utc=True, errors="coerce")
            lower = "2020-01-01" if column == TIME_COL else "1985-01-01"
            data[column] = dates.mask(dates.lt(lower) | dates.gt("2025-01-01"))

    return data.loc[~_counter_violations(data)].reset_index(drop=True)


preprocessing = FunctionTransformer(build_baseline_features, validate=False)
