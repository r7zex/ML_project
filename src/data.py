import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    TIME_COL,
    TARGET_24H_COL,
    TARGET_30M_COL,
    TARGET_COL,
)


def load_data(path=DATA_PATH):
    """Загружает исходный CSV, добавляет row_id и рассчитывает таргет."""
    df = pd.read_csv(path)

    if "row_id" not in df.columns:
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))

    required = [TIME_COL, TARGET_24H_COL, TARGET_30M_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(f"В датасете отсутствуют столбцы: {missing}")

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce", utc=True)
    df[TARGET_24H_COL] = pd.to_numeric(df[TARGET_24H_COL], errors="coerce")
    df[TARGET_30M_COL] = pd.to_numeric(df[TARGET_30M_COL], errors="coerce")
    df[TARGET_COL] = df[TARGET_24H_COL] - df[TARGET_30M_COL]

    return df
