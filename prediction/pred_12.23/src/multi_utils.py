"""多目标实验共用的小工具：掩码、窗口长度、滞后矩阵、历史均值。"""
from __future__ import annotations

import numpy as np
import polars as pl

from src import config


def masks(df):
    d = df["date"].to_numpy()
    return {
        "train": np.isin(d, config.SLIDING_TRAIN_DATES),
        "val": np.isin(d, config.SLIDING_VAL_DATES),
        "test": np.isin(d, config.SLIDING_TEST_DATES),
    }


def l_for_B(B: int, H: int | None = None) -> int:
    return max(1, int(round((H or config.MULTI_HIST_SEC) / B)))


def lags_matrix(df: pl.DataFrame, l: int, arr: np.ndarray) -> np.ndarray:
    pos = df.select(
        pl.int_range(pl.len()).over("seg_id").alias("_p"))["_p"].to_numpy()
    n = df.height
    idx = np.arange(n)
    out = np.full((n, l), np.nan, dtype=np.float32)
    a = arr.astype(np.float32)
    for j in range(l):
        m = pos >= j
        out[m, j] = a[(idx - j)[m]]
    return out


def hist_mean(df: pl.DataFrame, l: int, now_col: str) -> np.ndarray:
    return df.with_columns(
        pl.col(now_col).rolling_mean(window_size=l, min_samples=l)
        .over("seg_id").alias("_hm"))["_hm"].to_numpy().astype(np.float64)
