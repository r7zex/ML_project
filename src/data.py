import numpy as np
import pandas as pd

from src.config import DATA_PATH, TARGET_24H_COL, TARGET_30M_COL, TARGET_COL, TIME_COL
from src.features import BASELINE_INPUT_COLUMNS
from src.preprocessing import clean_historical_data


def load_raw_data(path=DATA_PATH):
    """Read the CSV and keep stable row identifiers."""
    data = pd.read_csv(path)
    if "row_id" not in data.columns:
        data.insert(0, "row_id", np.arange(len(data), dtype=np.int64))

    required = (TIME_COL, TARGET_24H_COL, TARGET_30M_COL)
    missing = [column for column in required if column not in data]
    if missing:
        raise KeyError(f"Missing dataset columns: {missing}")
    return data


def _add_target(data):
    for column in (TARGET_30M_COL, TARGET_24H_COL):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data[TARGET_COL] = data[TARGET_24H_COL] - data[TARGET_30M_COL]
    return data


def load_data(path=DATA_PATH):
    """Read campaign data with UTC dates and calculate the click increment."""
    data = load_raw_data(path)
    data[TIME_COL] = pd.to_datetime(data[TIME_COL], format="mixed", errors="coerce", utc=True)
    return _add_target(data)


def load_baseline_data(path=DATA_PATH):
    """Build the cleaned historical inputs and target for the baseline."""
    data = _add_target(clean_historical_data(load_raw_data(path)))
    return data.loc[:, ["row_id", TIME_COL, TARGET_COL, *BASELINE_INPUT_COLUMNS]]
