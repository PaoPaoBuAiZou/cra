"""bin 缓存 → 样本索引与特征矩阵。"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config
from .bins import load


def prepare(dates: list[str] | None = None) -> pl.DataFrame:
    df = load(dates).sort(["seg_id", "bin"])
    df = df.with_columns(
        pl.col("y_now").rolling_mean(
            window_size=config.HIST_BINS, min_periods=config.HIST_BINS)
        .over("seg_id").alias("hist_mean"))
    return df


def split_masks(df: pl.DataFrame) -> dict[str, np.ndarray]:
    d = df["date"].to_numpy()
    return {
        "core_train": np.isin(d, config.CORE_TRAIN_DATES),
        "inner_val": np.isin(d, config.INNER_VAL_DATES),
        "outer_val": np.isin(d, config.OUTER_VAL_DATES),
        "test": np.isin(d, config.TEST_DATES),
        "train_all": np.isin(d, config.TRAIN_DATES),
    }


def feature_matrix(df: pl.DataFrame, features: list[str]) -> np.ndarray:
    return df.select([pl.col(c).cast(pl.Float64) for c in features]).to_numpy(
        ).astype(np.float32)


def valid_ends(df: pl.DataFrame, seq_len: int, stride: int = 1) -> np.ndarray:
    """同段内有完整 seq_len 个历史 bin、且目标可用的行索引。"""
    pos = df.select(
        pl.int_range(pl.len()).over("seg_id").alias("_pos"))["_pos"].to_numpy()
    y = df["y_target"].to_numpy()
    y_now = df["y_now"].to_numpy()
    ok = (pos >= seq_len - 1) & np.isfinite(y) & np.isfinite(y_now)
    idx = np.where(ok)[0]
    if len(idx):
        key = df["seg_id"].to_numpy()
        assert np.all(key[idx - seq_len + 1] == key[idx]), "sequence crosses segment"
    return idx[::stride]


def standardize(Xtr: np.ndarray, *others: np.ndarray):
    mu = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    mu[~np.isfinite(mu)] = 0.0
    sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0

    def trans(X):
        return np.where(np.isfinite(X), (X - mu) / sd, 0.0).astype(np.float32)

    return trans(Xtr), [trans(X) for X in others], mu, sd


def winsorize(Xtr: np.ndarray, *others: np.ndarray):
    lo = np.nanquantile(Xtr, config.WINSOR_Q[0], axis=0)
    hi = np.nanquantile(Xtr, config.WINSOR_Q[1], axis=0)
    lo = np.where(np.isfinite(lo), lo, -np.inf)
    hi = np.where(np.isfinite(hi), hi, np.inf)

    def clip(X):
        return np.clip(X, lo, hi)

    return clip(Xtr), [clip(X) for X in others]
