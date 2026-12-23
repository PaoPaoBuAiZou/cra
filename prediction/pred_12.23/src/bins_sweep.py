"""bin 宽度 B 扫描：每个 B 使用不重叠网格 s=B，执行延迟 d=30s。

逐日读取原始 CSV 一次，对每个 B：
- 特征网格 offset=0，宽度 B，完整统计量；
- 目标网格 offset = d % B（为 0 时共用特征网格），最小统计量；
- 目标 bin 起点 = 特征 bin 起点 + B + d，精确 join；
- 按 B 连续分段。
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from . import config
from .bins import _mask_invalid, _read_one, chunk_paths
from .bins_sliding import _feature_aggs_sliding


def assign_bin_start(ts_ms: pl.Expr | pl.Series, offset_sec: int,
                     bin_sec: int):
    off = int(offset_sec) * 1000
    bin_ms = int(bin_sec) * 1000
    return off + ((ts_ms - off) // bin_ms) * bin_ms


def _target_mini_aggs() -> list[pl.Expr]:
    return [
        pl.len().alias("target_n"),
        pl.col("f4").mean().alias("tf4_mean"),
        pl.col("f173").is_not_null().sum().cast(pl.Float64).alias("target_valid"),
        pl.col("f173").mean().alias("y_target"),
    ]


def _load_day(date: str) -> pl.DataFrame:
    parts = [_read_one(p) for p in chunk_paths(date)]
    df = pl.concat(parts, how="vertical")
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
    ]).drop(["f3", "ts"])
    df = _mask_invalid(df)
    df = df.with_columns(
        ((pl.col("f5") == 1) & (pl.col("f13") == 1) & (pl.col("f83") == 0)
         & (pl.col("f108") != 0) & (pl.col("f4") > 0)).alias("_ok")
    ).filter(pl.col("_ok")).drop("_ok")
    return df


def _build_one(stable: pl.DataFrame, date: str, B: int) -> pl.DataFrame:
    bin_ms = B * 1000
    exp_k = B / 240.0  # expected = f4_mean * B / 240

    feat = stable.with_columns(
        assign_bin_start(pl.col("ts_ms"), 0, B).alias("bin_start_ms"))
    feat = feat.group_by(["f1", "f6", "bin_start_ms"]).agg(_feature_aggs_sliding())
    feat = feat.filter(
        pl.col("n_stable") >= config.BIN_COVERAGE * pl.col("f4_mean") * exp_k)
    feat = feat.with_columns(
        (pl.col("bin_start_ms") // 1000).cast(pl.Int64).alias("bin_start")
    ).drop("bin_start_ms")

    r_t = config.SWEEP_DELAY_SEC % B
    if r_t == 0:
        tgt = feat.select([
            pl.col("f1"), pl.col("f6"),
            pl.col("bin_start").alias("t_start"),
            pl.col("f173__mean").alias("y_target"),
            pl.col("valid173_ratio").alias("target_valid_ratio"),
            pl.col("n_stable").alias("target_n"),
        ])
    else:
        td = stable.with_columns(
            assign_bin_start(pl.col("ts_ms"), r_t, B).alias("bin_start_ms"))
        tgt = td.group_by(["f1", "f6", "bin_start_ms"]).agg(_target_mini_aggs())
        tgt = tgt.filter(
            pl.col("target_n") >=
            config.BIN_COVERAGE * pl.col("tf4_mean") * exp_k)
        tgt = tgt.with_columns(
            (pl.col("target_valid") / pl.col("target_n")).alias("target_valid_ratio"),
            (pl.col("bin_start_ms") // 1000).cast(pl.Int64).alias("t_start"),
        )
    tgt = tgt.filter(
        (pl.col("target_valid_ratio") >= config.MIN_TARGET_VALID_RATIO)
        & pl.col("y_target").is_not_null()
        & (pl.col("y_target") >= config.TARGET_MIN)
        & (pl.col("y_target") <= config.TARGET_MAX)
    ).select([
        "f1", "f6", "t_start", "y_target",
        "target_valid_ratio", "target_n",
    ])

    feat = feat.with_columns(
        (pl.col("bin_start") + B + config.SWEEP_DELAY_SEC).alias("t_start"))
    feat = feat.join(tgt, on=["f1", "f6", "t_start"], how="inner")
    feat = feat.with_columns(
        pl.col("t_start").alias("target_bin_start")
    ).drop("t_start")

    feat = feat.sort(["f1", "f6", "bin_start"])
    new_seg = (
        (pl.col("f1").diff() != 0)
        | (pl.col("f6").diff() != 0)
        | (pl.col("bin_start").diff() != B)
    ).fill_null(True)
    feat = feat.with_columns(new_seg.cast(pl.Int32).cum_sum().alias("seg"))
    feat = feat.with_columns([
        pl.lit(date).alias("date"),
        pl.lit(B).cast(pl.Int16).alias("B"),
        pl.lit(r_t).cast(pl.Int16).alias("target_offset"),
        pl.concat_str([
            pl.lit(date), pl.lit(str(B)),
            pl.col("f1").cast(pl.String), pl.col("f6").cast(pl.String),
            pl.col("seg").cast(pl.String),
        ], separator="_").alias("seg_id"),
        pl.col("f173__mean").alias("y_now"),
    ])
    return feat


def build_day(date: str, bs: list[int] | None = None, force: bool = False,
              verbose: bool = True) -> list[dict]:
    bs = bs or config.BIN_SWEEP_B
    todo = []
    for B in bs:
        out = config.SWEEP_CACHE_DIR / f"B{B}" / f"{date}.parquet"
        if force or not out.exists():
            todo.append(B)
    if not todo:
        return [{"date": date, "B": B, "cached": True} for B in bs]

    t0 = time.time()
    stable = _load_day(date)
    t_load = time.time() - t0
    infos = []
    for B in bs:
        out = config.SWEEP_CACHE_DIR / f"B{B}" / f"{date}.parquet"
        if B not in todo:
            infos.append({"date": date, "B": B, "cached": True})
            continue
        t1 = time.time()
        feat = _build_one(stable, date, B)
        out.parent.mkdir(parents=True, exist_ok=True)
        feat.write_parquet(out, compression="zstd")
        info = {"date": date, "B": B, "rows": feat.height,
                "segments": int(feat["seg_id"].n_unique()),
                "seconds": round(time.time() - t1, 1), "cached": False}
        infos.append(info)
        if verbose:
            print(f"[bins_sweep] {info}", flush=True)
    if verbose:
        print(f"[bins_sweep] {date} load={round(t_load,1)}s total={round(time.time()-t0,1)}s", flush=True)
    return infos


def build_all(dates: list[str] | None = None, bs: list[int] | None = None,
              force: bool = False) -> list[dict]:
    dates = dates or config.ALL_DATES
    out = []
    for d in dates:
        out += build_day(d, bs=bs, force=force)
    return out


def load(B: int, dates: list[str] | None = None) -> pl.DataFrame:
    dates = dates or config.ALL_DATES
    files = [config.SWEEP_CACHE_DIR / f"B{B}" / f"{d}.parquet" for d in dates]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing sweep cache: {missing[:3]} ...")
    return pl.concat([pl.read_parquet(p) for p in files], how="vertical")
