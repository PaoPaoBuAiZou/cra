"""多目标 bin 缓存：6 个目标 + pass_rate 特征。

与旧 bins_sweep 的区别：
- feature bin 表保留所有 feature-valid bin（不因 target 无效删除）；
- target 网格上计算 6 个目标值及各自 valid 标志，左连接回 feature bin；
- 特征增加 pass_rate。
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from . import config
from .bins_sliding import _feature_aggs_sliding
from .bins_sweep import _load_day, assign_bin_start


def _pass_rate_expr() -> pl.Expr:
    p = pl.col("f173").fill_null(-1e9)
    lo = pl.col("f59").fill_null(-1e9) + pl.col("f32").fill_null(0.0)
    hi = pl.col("f59").fill_null(-1e9) + pl.col("f55").fill_null(0.0)
    cond = (p >= lo) & (p <= hi)
    return (pl.when(cond).then(1).otherwise(0).sum().cast(pl.Float64)
            / pl.len())


def _feature_aggs_multi() -> list[pl.Expr]:
    return _feature_aggs_sliding() + [_pass_rate_expr().alias("pass_rate")]


def _target_aggs_multi() -> list[pl.Expr]:
    return [
        pl.len().alias("target_n"),
        pl.col("f4").mean().alias("tf4_mean"),
        pl.col("f173").is_not_null().sum().cast(pl.Float64).alias("valid173_n"),
        (pl.col("f173").is_not_null().mean()).alias("valid173_ratio"),
        pl.col("f173").mean().alias("y_f173_mean"),
        pl.col("f173").std(ddof=1).alias("y_f173_std"),
        _pass_rate_expr().alias("y_pass_rate"),
        pl.col("f175").is_not_null().mean().alias("valid175_ratio"),
        pl.col("f175").mean().alias("y_f175_mean"),
        pl.col("f174").is_not_null().mean().alias("valid174_ratio"),
        pl.col("f174").mean().alias("y_f174_mean"),
        pl.col("f95").is_not_null().mean().alias("valid95_ratio"),
        pl.col("f95").mean().alias("y_f95_mean"),
    ]


def _build_one(stable: pl.DataFrame, date: str, B: int) -> pl.DataFrame:
    bin_ms = B * 1000
    exp_k = B / 240.0

    # ── feature bins (offset 0) ─────────────────────────────
    feat = stable.with_columns(
        assign_bin_start(pl.col("ts_ms"), 0, B).alias("bin_start_ms"))
    feat = feat.group_by(["f1", "f6", "bin_start_ms"]).agg(_feature_aggs_multi())
    feat = feat.filter(
        pl.col("n_stable") >= config.BIN_COVERAGE * pl.col("f4_mean") * exp_k)
    feat = feat.with_columns(
        (pl.col("bin_start_ms") // 1000).cast(pl.Int64).alias("bin_start")
    ).drop("bin_start_ms")

    # ── target bins (offset d % B) ──────────────────────────
    r_t = config.SWEEP_DELAY_SEC % B
    td = stable.with_columns(
        assign_bin_start(pl.col("ts_ms"), r_t, B).alias("bin_start_ms"))
    tgt = td.group_by(["f1", "f6", "bin_start_ms"]).agg(_target_aggs_multi())
    cnt_ok = (pl.col("target_n") >=
              config.BIN_COVERAGE * pl.col("tf4_mean") * exp_k)
    r173 = config.MULTI_TARGET_RANGES
    tgt = tgt.with_columns([
        (pl.col("bin_start_ms") // 1000).cast(pl.Int64).alias("bin_start"),
        cnt_ok.alias("_cnt_ok"),
    ]).with_columns([
        (pl.col("_cnt_ok") & (pl.col("valid173_ratio") >= 0.9)
         & (pl.col("y_f173_mean") >= r173["f173_mean"][0])
         & (pl.col("y_f173_mean") <= r173["f173_mean"][1])
         ).fill_null(False).alias("valid_draw_resistance"),
        (pl.col("_cnt_ok") & (pl.col("valid173_ratio") >= 0.9)
         & (pl.col("valid173_n") >= 2)
         & (pl.col("y_f173_std") >= r173["f173_std"][0])
         & (pl.col("y_f173_std") <= r173["f173_std"][1])
         ).fill_null(False).alias("valid_draw_resistance_std"),
        (pl.col("_cnt_ok") & (pl.col("y_pass_rate") >= 0.0)
         & (pl.col("y_pass_rate") <= 1.0)
         ).fill_null(False).alias("valid_pass_rate"),
        (pl.col("_cnt_ok") & (pl.col("valid175_ratio") >= 0.9)
         & (pl.col("y_f175_mean") >= r173["f175_mean"][0])
         & (pl.col("y_f175_mean") <= r173["f175_mean"][1])
         ).fill_null(False).alias("valid_seal_leak"),
        (pl.col("_cnt_ok") & (pl.col("valid174_ratio") >= 0.9)
         & (pl.col("y_f174_mean") >= r173["f174_mean"][0])
         & (pl.col("y_f174_mean") <= r173["f174_mean"][1])
         ).fill_null(False).alias("valid_ventilation"),
        (pl.col("_cnt_ok") & (pl.col("valid95_ratio") >= 0.9)
         & (pl.col("y_f95_mean") >= r173["f95_mean"][0])
         & (pl.col("y_f95_mean") <= r173["f95_mean"][1])
         ).fill_null(False).alias("valid_weight"),
    ])
    tgt = tgt.select([
        "f1", "f6", "bin_start",
        "y_f173_mean", "y_f173_std", "y_pass_rate",
        "y_f175_mean", "y_f174_mean", "y_f95_mean",
        "valid_draw_resistance", "valid_draw_resistance_std",
        "valid_pass_rate", "valid_seal_leak", "valid_ventilation",
        "valid_weight", "target_n",
    ]).rename({"bin_start": "t_start"})

    # ── left join target to feature bins ────────────────────
    feat = feat.with_columns(
        (pl.col("bin_start") + B + config.SWEEP_DELAY_SEC).alias("t_start"))
    feat = feat.join(tgt, on=["f1", "f6", "t_start"], how="left")
    for v in ("valid_draw_resistance", "valid_draw_resistance_std",
              "valid_pass_rate", "valid_seal_leak", "valid_ventilation",
              "valid_weight"):
        feat = feat.with_columns(pl.col(v).fill_null(False))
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
    ])
    return feat


def build_day(date: str, bs: list[int] | None = None, force: bool = False,
              verbose: bool = True) -> list[dict]:
    bs = bs or config.MULTI_B
    todo = []
    for B in bs:
        out = config.MULTI_CACHE_DIR / f"B{B}" / f"{date}.parquet"
        if force or not out.exists():
            todo.append(B)
    if not todo:
        return [{"date": date, "B": B, "cached": True} for B in bs]
    t0 = time.time()
    stable = _load_day(date)
    t_load = time.time() - t0
    infos = []
    for B in bs:
        out = config.MULTI_CACHE_DIR / f"B{B}" / f"{date}.parquet"
        if B not in todo:
            infos.append({"date": date, "B": B, "cached": True})
            continue
        t1 = time.time()
        feat = _build_one(stable, date, B)
        out.parent.mkdir(parents=True, exist_ok=True)
        feat.write_parquet(out, compression="zstd")
        info = {"date": date, "B": B, "rows": feat.height,
                "segments": int(feat["seg_id"].n_unique()),
                "target_valid": {
                    k: int(feat[k].sum()) for k in (
                        "valid_draw_resistance", "valid_draw_resistance_std",
                        "valid_pass_rate", "valid_seal_leak",
                        "valid_ventilation", "valid_weight")},
                "seconds": round(time.time() - t1, 1), "cached": False}
        infos.append(info)
        if verbose:
            print(f"[bins_multi] {info}", flush=True)
    if verbose:
        print(f"[bins_multi] {date} load={round(t_load,1)}s "
              f"total={round(time.time()-t0,1)}s", flush=True)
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
    files = [config.MULTI_CACHE_DIR / f"B{B}" / f"{d}.parquet" for d in dates]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing multi cache: {missing[:3]} ...")
    return pl.concat([pl.read_parquet(p) for p in files], how="vertical")
