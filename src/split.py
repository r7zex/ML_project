import pandas as pd

from src.config import TIME_COL


def chronological_split(
    data,
    time_col=TIME_COL,
    train_size=0.70,
    valid_size=0.15,
    embargo="24h",
):
    """Хронологический split с 24-часовым зазором между периодами."""
    if train_size <= 0 or valid_size <= 0 or train_size + valid_size >= 1:
        raise ValueError("Некорректные размеры train/validation/test.")

    if time_col not in data.columns:
        raise KeyError(f"Нет столбца времени: {time_col}")

    df = data.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)

    if df[time_col].isna().any():
        raise ValueError(
            f"В {time_col} есть некорректные даты. Сначала разберите их."
        )

    df = df.sort_values(time_col, kind="stable").reset_index(drop=True)

    train_end = int(len(df) * train_size)
    valid_end = int(len(df) * (train_size + valid_size))

    train = df.iloc[:train_end].copy()
    valid = df.iloc[train_end:valid_end].copy()
    test = df.iloc[valid_end:].copy()

    if train.empty or valid.empty or test.empty:
        raise ValueError("После разбиения одна из выборок оказалась пустой.")

    gap = pd.Timedelta(embargo)
    train_cutoff = valid[time_col].min() - gap
    valid_cutoff = test[time_col].min() - gap

    train = train.loc[train[time_col] <= train_cutoff].copy()
    valid = valid.loc[valid[time_col] <= valid_cutoff].copy()

    if train.empty or valid.empty:
        raise ValueError("24-часовой зазор сделал train или validation пустой.")

    return train, valid, test
