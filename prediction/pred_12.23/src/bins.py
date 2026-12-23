"""原始单支烟 CSV → 120s bin 缓存。

特征 bin 与目标 bin 使用两套网格：
- 特征 bin k: [120k, 120k+120)
- 目标 bin j: [120j+30, 120j+150)
预测时刻 t 为特征 bin k 结束，目标为 j=k+1。
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from . import config


def chunk_paths(date: str) -> list[Path]:
    ps = sorted(config.RAW_DIR.glob(f"{date}单支烟_*.csv"),
                key=lambda p: int(p.stem.split("_")[-1]))
    if not ps:
        raise FileNotFoundError(f"no CSV for {date} in {config.RAW_DIR}")
    return ps


def _read_one(path: Path) -> pl.DataFrame:
    schema = {c: pl.Float64 for c in config.LOAD_COLS if c != "f3"}
    schema["f3"] = pl.String
    return pl.read_csv(
        path,
        columns=config.LOAD_COLS,
        schema_overrides=schema,
        null_values=["", "NA", "null", "NaN"],
    )


def _mask_invalid(df: pl.DataFrame) -> pl.DataFrame:
    # 0 = 未测量/被剔除
    for c in config.ZERO_AS_MISSING:
        df = df.with_columns(
            pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None).alias(c))
    # 旧管线哨兵值
    for c, v in config.SENTINEL.items():
        df = df.with_columns(
            pl.when(pl.col(c) != v).then(pl.col(c)).otherwise(None).alias(c))
    lo, hi = config.F105_RANGE
    df = df.with_columns(
        pl.when((pl.col("f105") >= lo) & (pl.col("f105") <= hi))
        .then(pl.col("f105")).otherwise(None).alias("f105"))
    return df


def _feature_aggs() -> list[pl.Expr]:
    aggs: list[pl.Expr] = [
        pl.len().alias("n_stable"),
        pl.col("f4").mean().alias("f4_mean"),
    ]
    for c in config.CONT_FIELDS:
        aggs += [
            pl.col(c).mean().alias(f"{c}__mean"),
            pl.col(c).std().alias(f"{c}__std"),
            pl.col(c).min().alias(f"{c}__min"),
            pl.col(c).max().alias(f"{c}__max"),
            pl.col(c).quantile(0.10).alias(f"{c}__p10"),
            pl.col(c).quantile(0.90).alias(f"{c}__p90"),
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


def _target_aggs() -> list[pl.Expr]:
    return [
        pl.len().alias("target_n"),
        pl.col("f4").mean().alias("tf4_mean"),
        pl.col("f173").is_not_null().sum().cast(pl.Float64).alias("target_valid"),
        pl.col("f173").mean().alias("target_y"),
    ]


def build_day(date: str, force: bool = False, verbose: bool = True) -> dict:
    out = config.CACHE_DIR / f"{date}.parquet"
    if out.exists() and not force:
        df = pl.read_parquet(out)
        return {"date": date, "bins": df.height, "samples": _n_samples(df),
                "cached": True}

    t0 = time.time()
    parts = [_read_one(p) for p in chunk_paths(date)]
    df = pl.concat(parts, how="vertical")

    # (f3, f6) 全局唯一；这里只是保险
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
    df = df.with_columns([
        (pl.col("ts_ms") // config.BIN_MS).alias("bin"),
        ((pl.col("ts_ms") - config.DELAY_MS) // config.BIN_MS).alias("tbin"),
        ((pl.col("f5") == 1) & (pl.col("f13") == 1) & (pl.col("f83") == 0)
         & (pl.col("f108") != 0) & (pl.col("f4") > 0)).alias("ok"),
    ])

    stable = df.filter(pl.col("ok"))

    feat = stable.group_by(["f1", "f6", "bin"]).agg(_feature_aggs())
    feat = feat.filter(
        pl.col("n_stable") >=
        config.BIN_COVERAGE * pl.col("f4_mean") * config.BIN_SEC / 240.0)

    tgt = stable.group_by(["f1", "f6", "tbin"]).agg(_target_aggs())
    tgt = tgt.with_columns(
        (pl.col("target_valid") / pl.col("target_n")).alias("target_valid_ratio"))
    tgt = tgt.filter(
        (pl.col("target_n") >=
         config.BIN_COVERAGE * pl.col("tf4_mean") * config.BIN_SEC / 240.0)
        & (pl.col("target_valid_ratio") >= config.MIN_TARGET_VALID_RATIO)
        & (pl.col("target_y") >= config.TARGET_MIN)
        & (pl.col("target_y") <= config.TARGET_MAX)
    )

    feat = feat.with_columns((pl.col("bin") + 1).alias("tbin"))
    feat = feat.join(
        tgt.select(["f1", "f6", "tbin", "target_y", "target_valid_ratio", "target_n"]),
        on=["f1", "f6", "tbin"], how="inner")

    feat = feat.sort(["f1", "f6", "bin"])
    feat = feat.with_columns(
        ((pl.col("bin").diff() != 1) | (pl.col("f1").diff() != 0)
         | (pl.col("f6").diff() != 0)).fill_null(True)
        .cast(pl.Int32).cum_sum().alias("seg"))
    feat = feat.with_columns([
        pl.lit(date).alias("date"),
        pl.concat_str([
            pl.lit(date), pl.col("f1").cast(pl.String),
            pl.col("f6").cast(pl.String), pl.col("seg").cast(pl.String),
        ], separator="_").alias("seg_id"),
        pl.col("f173__mean").alias("y_now"),
        pl.col("tbin").alias("target_bin"),
        pl.col("target_y").alias("y_target"),
    ])
    feat = feat.drop(["tbin", "target_y"])

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    feat.write_parquet(out, compression="zstd")
    info = {"date": date, "bins": feat.height, "samples": _n_samples(feat),
            "cached": False, "seconds": round(time.time() - t0, 1)}
    if verbose:
        print(f"[bins] {info}", flush=True)
    return info


def _n_samples(df: pl.DataFrame) -> int:
    """粗略样本数：同段内连续 10 个 bin 可用的位置数。"""
    if df.height == 0:
        return 0
    d = df.sort(["seg_id", "bin"])
    pos = pl.int_range(pl.len()).over("seg_id")
    return int(d.filter(pos >= config.HIST_BINS - 1).height)


def build_all(dates: list[str] | None = None, force: bool = False) -> list[dict]:
    dates = dates or config.ALL_DATES
    return [build_day(d, force=force) for d in dates]


def load(dates: list[str] | None = None) -> pl.DataFrame:
    dates = dates or config.ALL_DATES
    files = [config.CACHE_DIR / f"{d}.parquet" for d in dates]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing bin cache: {missing[:3]} ...")
    return pl.concat([pl.read_parquet(p) for p in files], how="vertical")
