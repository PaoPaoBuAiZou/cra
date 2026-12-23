"""特征工程与扩展窗口：在不改动现有 cache/FineWindow 的前提下增加派生/原始特征列。"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config, dataset, multi_utils as mu
from .fine_search import TEST_DAYS, TUNE_DAYS, FOLDS, FineWindow

# 通过字段审计筛选的非恒定原始字段（后续可扩展）
EXTRA_RAW_FIELDS = [
    "f96",   # 压实端位置
    "f85",   # SE 布带张紧压力
    "f86",   # SE 总气源压力
    "f94",   # SE 蜘蛛手负压
    "f88",   # 封口器温度
    "f149",  # 水松纸加热温度
    "f150",  # 搓板加热温度
    "f111",  # SRM 计算速度
    "f188",  # 可配置 MLP 参数1（5段平均相关）
]
STAT_SUFFIXES = ["mean", "std", "min", "max", "p10", "p90"]

GROUPS = {
    "A1_weight": [
        "d_f95_f63_mean", "d_f95_f64_mean", "d_f95_f63_rel",
        "d_f95_f63_std_ratio",
    ],
    "A2_segment": [
        "d_seg_front_back", "d_seg_end_center", "d_seg_slope",
        "d_seg_curvature", "d_seg_mean_minus_weight", "d_seg_range",
        "d_seg_cv",
    ],
    "A3_pressure": [
        "d_f34_f35", "d_f36_f35", "d_f105_dev17", "d_f4_norm",
    ],
    "A4_change": [
        "d_f63_range", "d_f64_range", "d_f63_mean_minus_p10",
        "d_f64_mean_minus_p10",
        "d_f95_mean_diff1", "d_f95_mean_diff3", "d_f95_mean_diff5",
        "d_f63_mean_diff1", "d_f64_mean_diff1",
        "d_f97_mean_diff1", "d_f101_mean_diff1",
        "d_f34_mean_diff1", "d_f35_mean_diff1",
    ],
    "B1_f96": [f"x_f96__{s}" for s in STAT_SUFFIXES],
    "B2_se_belts": [f"x_{c}__{s}" for c in ("f85", "f86", "f94")
                    for s in STAT_SUFFIXES],
    "B3_temps": [f"x_{c}__{s}" for c in ("f88", "f149", "f150")
                 for s in STAT_SUFFIXES],
    "B4_speed": [f"x_f111__{s}" for s in STAT_SUFFIXES],
    "B5_f188": [f"x_f188__{s}" for s in STAT_SUFFIXES],
}


def add_derived_features(df: pl.DataFrame,
                         groups: list[str]) -> tuple[pl.DataFrame, list[str]]:
    """按组在已有 cache 表上构造派生特征；只使用同 bin 统计或历史 shift。"""
    df = df.sort(["seg_id", "bin_start"])
    added: list[str] = []
    exprs: list[pl.Expr] = []

    def add_expr(name: str, expr: pl.Expr, group: str):
        if group in groups:
            exprs.append(expr.alias(name))
            added.append(name)

    # A1 重量/设定偏差
    add_expr("d_f95_f63_mean",
             pl.col("f95__mean") - pl.col("f63__mean"), "A1_weight")
    add_expr("d_f95_f64_mean",
             pl.col("f95__mean") - pl.col("f64__mean"), "A1_weight")
    add_expr("d_f95_f63_rel",
             (pl.col("f95__mean") - pl.col("f63__mean"))
             / pl.when(pl.col("f63__mean") != 0)
             .then(pl.col("f63__mean")).otherwise(None),
             "A1_weight")
    add_expr("d_f95_f63_std_ratio",
             pl.col("f95__std")
             / pl.when(pl.col("f63__mean") != 0)
             .then(pl.col("f63__mean")).otherwise(None),
             "A1_weight")

    # A2 五段段值形态
    s97, s98, s99, s100, s101 = [pl.col(f"f{i}__mean") for i in (97, 98, 99, 100, 101)]
    add_expr("d_seg_front_back", s101 - s97, "A2_segment")
    add_expr("d_seg_end_center", (s97 + s101) / 2.0 - s99, "A2_segment")
    add_expr("d_seg_slope",
             (-2.0 * s97 - s98 + s100 + 2.0 * s101) / 10.0, "A2_segment")
    add_expr("d_seg_curvature", s97 - 2.0 * s99 + s101, "A2_segment")
    seg_mean = (s97 + s98 + s99 + s100 + s101) / 5.0
    add_expr("d_seg_mean_minus_weight",
             seg_mean - pl.col("f95__mean"), "A2_segment")
    seg_max = pl.max_horizontal([s97, s98, s99, s100, s101])
    seg_min = pl.min_horizontal([s97, s98, s99, s100, s101])
    add_expr("d_seg_range", seg_max - seg_min, "A2_segment")
    add_expr("d_seg_cv",
             pl.max_horizontal([pl.col(f"f{i}__std") for i in (97, 98, 99, 100, 101)])
             / pl.when(seg_mean != 0).then(seg_mean).otherwise(None),
             "A2_segment")

    # A3 设备压力/状态组合
    add_expr("d_f34_f35", pl.col("f34__mean") - pl.col("f35__mean"), "A3_pressure")
    add_expr("d_f36_f35", pl.col("f36__mean") - pl.col("f35__mean"), "A3_pressure")
    add_expr("d_f105_dev17", pl.col("f105__mean") - 17.0, "A3_pressure")
    add_expr("d_f4_norm", pl.col("f4__mean") / 10000.0, "A3_pressure")

    # A4 设定变化/历史滚动差分（仅历史，不跨段）
    add_expr("d_f63_range", pl.col("f63__max") - pl.col("f63__min"), "A4_change")
    add_expr("d_f64_range", pl.col("f64__max") - pl.col("f64__min"), "A4_change")
    add_expr("d_f63_mean_minus_p10", pl.col("f63__mean") - pl.col("f63__p10"), "A4_change")
    add_expr("d_f64_mean_minus_p10", pl.col("f64__mean") - pl.col("f64__p10"), "A4_change")
    for k in (1, 3, 5):
        add_expr(f"d_f95_mean_diff{k}",
                 pl.col("f95__mean") - pl.col("f95__mean").shift(k).over("seg_id"),
                 "A4_change")
    for col in ("f63", "f64", "f97", "f101", "f34", "f35"):
        add_expr(f"d_{col}_mean_diff1",
                 pl.col(f"{col}__mean") - pl.col(f"{col}__mean").shift(1).over("seg_id"),
                 "A4_change")

    if exprs:
        df = df.with_columns(exprs)
    return df, added


class FeatureWindow(FineWindow):
    """支持额外特征列的 FineWindow 副本（不修改原类）。"""

    def __init__(self, df: pl.DataFrame, target: str, B: int, l: int,
                 H: int | None = None, extra_cols: list[str] | None = None,
                 feature_cols: list[str] | None = None):
        self.target = target
        self.B = int(B)
        self.l = int(l)
        self.H = int(H if H is not None else l * B)
        tinfo = config.MULTI_TARGETS[target]
        work = df.with_columns([
            pl.when(pl.col(tinfo["valid"])).then(pl.col(tinfo["y"]))
            .otherwise(None).alias("y_target"),
            pl.col(tinfo["now"]).alias("y_now"),
        ]).sort(["seg_id", "bin_start"])
        self.work = work
        self.y = work["y_target"].to_numpy().astype(np.float64)
        self.y_now = work["y_now"].to_numpy().astype(np.float64)
        self.seg = work["seg_id"].to_numpy()
        self.dates = work["date"].to_numpy()
        self.feats = (list(feature_cols) if feature_cols is not None
                      else config.multi_feature_columns() + list(extra_cols or []))
        self.feat_mat = work.select(
            [pl.col(c).cast(pl.Float64) for c in self.feats]
        ).to_numpy().astype(np.float32)
        self.lags = mu.lags_matrix(work, self.l, self.y_now)
        self.Xraw = np.column_stack([self.feat_mat, self.lags]).astype(np.float32)
        ends_all = dataset.valid_ends(work, self.l)
        self.ends = {}
        for fi, (tr_days, va_days) in enumerate(FOLDS):
            mtr = np.isin(self.dates, tr_days)
            mva = np.isin(self.dates, va_days)
            etr = ends_all[mtr[ends_all]]
            eva = ends_all[mva[ends_all]]
            etr = etr[np.isfinite(self.y[etr]) & np.isfinite(self.y_now[etr])]
            eva = eva[np.isfinite(self.y[eva]) & np.isfinite(self.y_now[eva])]
            self.ends[f"f{fi}_train"] = etr
            self.ends[f"f{fi}_val"] = eva
        mt = np.isin(self.dates, TUNE_DAYS)
        et = ends_all[mt[ends_all]]
        et = et[np.isfinite(self.y[et]) & np.isfinite(self.y_now[et])]
        self.ends["tune_all"] = et
        if np.isin(self.dates, TEST_DAYS).any():
            mte = np.isin(self.dates, TEST_DAYS)
            ete = ends_all[mte[ends_all]]
            ete = ete[np.isfinite(self.y[ete]) & np.isfinite(self.y_now[ete])]
            self.ends["test"] = ete
        self._xstd = {}
        self._ar_cache = {}


def extra_raw_columns(fields: list[str] | None = None) -> list[str]:
    fields = fields or EXTRA_RAW_FIELDS
    return [f"x_{c}__{s}" for c in fields for s in STAT_SUFFIXES]


def group_columns(groups: list[str]) -> list[str]:
    out: list[str] = []
    for g in groups:
        out.extend(GROUPS.get(g, [g]))
    return out


def load_extra_cache(B: int, dates: list[str]) -> pl.DataFrame:
    """读取额外原始字段缓存；只允许 TUNE_DAYS 等明确传入日期。"""
    extra_dir = config.ROOT / "cache" / "bins_multi_extra" / f"B{B}"
    frames = []
    for d in dates:
        if d in TEST_DAYS:
            raise ValueError("refuse to load TEST_DAYS in feature abbreviation")
        p = extra_dir / f"{d}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"missing extra cache: {p}")
        frames.append(pl.read_parquet(p))
    return pl.concat(frames, how="vertical")


def build_window(target: str, B: int, l: int, H: int | None,
                 groups: list[str], df: pl.DataFrame | None = None,
                 use_extra_cache: bool = False) -> FeatureWindow:
    """加载 TUNE_DAYS cache，附加派生/额外原始特征，返回 FeatureWindow。"""
    dates = TUNE_DAYS
    if df is None:
        from . import bins_multi
        df = bins_multi.load(B, dates)
    if "date" in df.columns:
        assert not np.isin(df["date"].to_numpy(), TEST_DAYS).any(), \
            "TEST_DAYS must not enter feature selection"
    df, derived = add_derived_features(df, groups)
    extra_cols = list(derived)
    raw_groups = [g for g in groups if g.startswith("B")]
    if raw_groups and use_extra_cache:
        needed = [c for c in group_columns(groups) if c.startswith("x_")]
        if not needed:
            raise ValueError(f"no extra raw columns resolved for groups={groups}")
        extra = load_extra_cache(B, dates)
        missing_cols = [c for c in needed if c not in extra.columns]
        if missing_cols:
            raise KeyError(f"extra cache lacks columns: {missing_cols}")
        extra = extra.select(["date", "f1", "f6", "B", "bin_start"] + needed)
        extra_cols += needed
        df = df.join(extra, on=["date", "f1", "f6", "B", "bin_start"],
                     how="left", coalesce=False)
        missing = df[needed].null_count().to_dicts()[0]
        bad = {k: v for k, v in missing.items() if v > 0}
        if bad:
            raise RuntimeError(f"extra feature join missing values: {bad}")
    elif raw_groups:
        # 没有额外缓存时 B 组列不存在，直接报错避免静默使用空特征
        raise FileNotFoundError(
            "extra raw feature groups require cache/bins_multi_extra; "
            "run scripts/active/build_extra_feature_cache.py first")
    return FeatureWindow(df, target, B, l, H=H, extra_cols=extra_cols)
