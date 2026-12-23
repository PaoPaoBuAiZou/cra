"""120s bin 的 10s 滑窗精确聚合。

对偏移 r ∈ {0,10,...,110} 秒，构造 120s bin 网格 [r+120k, r+120(k+1))；
每个偏移网格的每个窗口都从原始烟支行重新计算统计量（分位数用最近值法，
与 v1.1 一致；std 为样本标准差 ddof=1），不做近似。
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from . import config
from .bins import _mask_invalid, _read_one, chunk_paths


def assign_bin_start(ts_ms: pl.Series, offset_sec: int) -> pl.Series:
    off = int(offset_sec) * 1000
    return (off + ((ts_ms - off) // config.BIN_MS) * config.BIN_MS).alias(
        "bin_start_ms")


def _feature_aggs_sliding() -> list[pl.Expr]:
    aggs: list[pl.Expr] = [
        pl.len().alias("n_stable"),
        pl.col("f4").mean().alias("f4_mean"),
    ]
    for c in config.CONT_FIELDS:
        aggs += [
            pl.col(c).mean().alias(f"{c}__mean"),
            pl.col(c).std(ddof=1).alias(f"{c}__std"),
            pl.col(c).min().alias(f"{c}__min"),
            pl.col(c).max().alias(f"{c}__max"),
            pl.col(c).quantile(0.10, interpolation="nearest").alias(f"{c}__p10"),
            pl.col(c).quantile(0.90, interpolation="nearest").alias(f"{c}__p90"),
        ]
    f180 = pl.col("f180").cast(pl.Int64, strict=False).fill_null(0)
    aggs += [
        pl.col("f173").is_not_null().mean().alias("valid173_ratio"),
        (f180 != 0).mean().alias("reject_rate"),
        ((f180 // 1) % 2).mean().alias("f180_bit0"),
        ((f180 // 2) % 2).mean().alias("f180_bit1"),
        ((f180 // 32768) % 2).mean().alias("f180_bit15"),
        ((f180 // 65536) % 2).mean().alias("f180_bit16"),
        ((pl.col("f205").max() - pl.col("f205").min())
         .clip(lower_bound=0.0) / pl.len()).alias("f205_inc_rate"),
    ]
    return aggs


def build_day(date: str, force: bool = False, verbose: bool = True,
              offsets: list[int] | None = None) -> dict:
    out = config.SLIDING_CACHE_DIR / f"{date}.parquet"
    offsets = offsets if offsets is not None else config.SLIDE_OFFSETS
    if out.exists() and not force:
        df = pl.read_parquet(out)
        return {"date": date, "rows": df.height,
                "offsets": df["offset"].n_unique(), "cached": True}

    t0 = time.time()
    parts_raw = [_read_one(p) for p in chunk_paths(date)]
    df = pl.concat(parts_raw, how="vertical")
    df = df.unique(subset=["f3", "f6"], keep="first", maintain_order=True)
    df = df.with_columns(
        pl.col("f3").str.strptime(
            pl.Datetime, format="%Y-%m-%d %H:%M:%S%.f", strict=False).alias("ts")
    ).drop_nulls("ts")
    df = df.filter(pl.col("f6").is_in([1.0, 2.0, 3.0, 4.0]))
    df = df.with_columns([
        pl.col("f1").cast(pl.Int8),
        pl.col("f6").cast(pl.Int8),
        pl.col("ts").dt.epoch("ms").alias("ts_ms"),
    ])
    df = _mask_invalid(df)
    stable = df.with_columns(
        ((pl.col("f5") == 1) & (pl.col("f13") == 1) & (pl.col("f83") == 0)
         & (pl.col("f108") != 0) & (pl.col("f4") > 0)).alias("_ok")
    ).filter(pl.col("_ok")).drop("_ok")
    del df

    parts = []
    for off in offsets:
        d = stable.with_columns(assign_bin_start(pl.col("ts_ms"), off))
        agg = d.group_by(["f1", "f6", "bin_start_ms"]).agg(_feature_aggs_sliding())
        agg = agg.filter(
            pl.col("n_stable") >=
            config.BIN_COVERAGE * pl.col("f4_mean") * config.BIN_SEC / 240.0)
        agg = agg.with_columns(pl.lit(int(off)).cast(pl.Int16).alias("offset"))
        parts.append(agg)
    del stable
    feat = pl.concat(parts, how="vertical")
    feat = feat.with_columns(
        (pl.col("bin_start_ms") // 1000).cast(pl.Int64).alias("bin_start")
    ).drop("bin_start_ms")

    # 目标 bin：起点 = 特征 bin 起点 + B + d，落在偏移 (r+d) mod B 网格
    feat = feat.with_columns([
        ((pl.col("offset") + config.DELAY_SEC) % config.BIN_SEC)
        .cast(pl.Int16).alias("t_off"),
        (pl.col("bin_start") + config.BIN_SEC + config.DELAY_SEC)
        .alias("t_start"),
    ])
    tgt = feat.select([
        pl.col("f1"), pl.col("f6"),
        pl.col("offset").alias("t_off"),
        pl.col("bin_start").alias("t_start"),
        pl.col("f173__mean").alias("y_target"),
        pl.col("valid173_ratio").alias("target_valid_ratio"),
        pl.col("n_stable").alias("target_n"),
    ]).with_columns(
        ((pl.col("target_valid_ratio") >= config.MIN_TARGET_VALID_RATIO)
         & (pl.col("y_target") >= config.TARGET_MIN)
         & (pl.col("y_target") <= config.TARGET_MAX)).alias("_tv")
    ).filter(pl.col("_tv")).drop("_tv")

    feat = feat.join(tgt, on=["f1", "f6", "t_off", "t_start"], how="inner")
    feat = feat.with_columns([
        pl.col("t_start").alias("target_bin_start"),
        pl.col("t_off").alias("target_offset"),
    ]).drop(["t_off", "t_start"])

    feat = feat.sort(["offset", "f1", "f6", "bin_start"])
    new_seg = (
        (pl.col("offset").diff() != 0)
        | (pl.col("f1").diff() != 0)
        | (pl.col("f6").diff() != 0)
        | (pl.col("bin_start").diff() != config.BIN_SEC)
    ).fill_null(True)
    feat = feat.with_columns(new_seg.cast(pl.Int32).cum_sum().alias("seg"))
    feat = feat.with_columns([
        pl.lit(date).alias("date"),
        pl.concat_str([
            pl.lit(date), pl.col("offset").cast(pl.String),
            pl.col("f1").cast(pl.String), pl.col("f6").cast(pl.String),
            pl.col("seg").cast(pl.String),
        ], separator="_").alias("seg_id"),
        pl.col("f173__mean").alias("y_now"),
    ])

    config.SLIDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat.write_parquet(out, compression="zstd")
    info = {"date": date, "rows": feat.height,
            "offsets": int(feat["offset"].n_unique()), "cached": False,
            "seconds": round(time.time() - t0, 1)}
    if verbose:
        print(f"[bins_sliding] {info}", flush=True)
    return info


def build_all(dates: list[str] | None = None, force: bool = False) -> list[dict]:
    dates = dates or config.ALL_DATES
    return [build_day(d, force=force) for d in dates]


def load(dates: list[str] | None = None) -> pl.DataFrame:
    dates = dates or config.ALL_DATES
    files = [config.SLIDING_CACHE_DIR / f"{d}.parquet" for d in dates]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing sliding cache: {missing[:3]} ...")
    return pl.concat([pl.read_parquet(p) for p in files], how="vertical")
