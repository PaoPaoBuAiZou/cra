"""细粒度窗口 + 模型超参数搜索的共享定义与工具。

搜索只使用 TUNE_DAYS = train 13 天 + outer val 3 天（共 16 天）；
test 不进入本模块的折划分，最终只在 run_fine_final.py 中评估一次。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import config, dataset, metrics, multi_utils as mu

TARGETS = [
    "draw_resistance", "draw_resistance_std", "pass_rate",
    "seal_leak", "ventilation", "weight",
]
TUNE_DAYS = config.TRAIN_DATES + config.OUTER_VAL_DATES
TEST_DAYS = config.TEST_DATES
FOLDS = [
    (TUNE_DAYS[:7], TUNE_DAYS[7:10]),    # fold 0
    (TUNE_DAYS[:10], TUNE_DAYS[10:13]),  # fold 1 (0415-0417)
    (TUNE_DAYS[:13], TUNE_DAYS[13:16]),  # fold 2 (outer val 0418/0420/0421)
]

# 之前高指标区域附近的细网格
FINE_GRIDS = {
    "draw_resistance": {
        "B": list(range(25, 46, 1)),
        "H": [300, 360, 420, 480, 540, 600, 660, 720],
    },
    "draw_resistance_std": {
        "B": list(range(20, 56, 1)),
        "H": [300, 360, 420, 480, 600, 720],
    },
    "pass_rate": {
        "B": list(range(44, 91, 2)),
        "H": [120, 180, 240, 300, 360],
    },
    "seal_leak": {
        "B": list(range(30, 56, 1)),
        "H": [300, 360, 420, 480, 540, 600, 660, 720],
    },
    "ventilation": {
        "B": list(range(25, 51, 1)),
        "H": [300, 360, 420, 480, 540, 600, 660, 720],
    },
    "weight": {
        "B": list(range(20, 36, 1)),
        "H": [120, 180, 240, 300, 360],
    },
}
RIDGE_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
AR_MAX_P = 30
AR_SCREEN_P = [1, 2, 3, 5, 8, 10, 15, 20]  # window screen 的快速 p 网格（HPO 用全 p）


def all_fine_B() -> list[int]:
    vals = set()
    for g in FINE_GRIDS.values():
        vals.update(g["B"])
    return sorted(vals)


def window_specs(target: str) -> list[dict]:
    """返回该目标的所有 (B,l) 窗口，按 (B,l) 去重。"""
    g = FINE_GRIDS[target]
    out, seen = [], set()
    for B in g["B"]:
        for H_nom in g["H"]:
            l = max(1, int(round(H_nom / B)))
            if (B, l) in seen:
                continue
            seen.add((B, l))
            out.append({"target": target, "B": B, "H": l * B,
                        "H_nom": H_nom, "l": l})
    return out


class FastSegEval:
    """快速段内 micro R²/MSE/MAE，用于窗口筛查和 HPO objective。"""

    def __init__(self, y: np.ndarray, seg: np.ndarray):
        y = np.asarray(y, dtype=np.float64)
        seg = np.asarray(seg)
        self.n_input = len(y)
        base = np.isfinite(y)
        yv = y[base]
        sv = seg[base]
        if len(yv) == 0:
            self.empty = True
            self.keep_mask = base
            return
        self.empty = False
        uniq, inv = np.unique(sv, return_inverse=True)
        cnt = np.bincount(inv)
        sy = np.bincount(inv, weights=yv)
        sy2 = np.bincount(inv, weights=yv * yv)
        ss = sy2 - sy * sy / np.maximum(cnt, 1)
        keep = (cnt >= 2) & (ss > 0)
        keep_row = keep[inv] if len(inv) else np.zeros(0, dtype=bool)
        self.keep_mask = np.zeros(self.n_input, dtype=bool)
        self.keep_mask[np.where(base)[0][keep_row]] = True
        self.y_all = y
        self.y_all_finite = np.isfinite(y)
        self.y = y[self.keep_mask]
        self.seg = seg[self.keep_mask]
        # re-code kept segments compactly
        if len(self.seg):
            _, self.codes = np.unique(self.seg, return_inverse=True)
        else:
            self.codes = np.zeros(0, dtype=np.int64)
        self.sst = float(((self.y - self._seg_mean()) ** 2).sum()) if len(self.y) else 0.0

    def _seg_mean(self):
        k = int(self.codes.max()) + 1 if len(self.codes) else 0
        cnt = np.bincount(self.codes, minlength=k)
        sy = np.bincount(self.codes, weights=self.y, minlength=k)
        return (sy / np.maximum(cnt, 1))[self.codes]

    def score(self, pred: np.ndarray, row_mask: np.ndarray | None = None) -> dict:
        if self.empty:
            return {"r2": float("nan"), "mse": float("nan"), "mae": float("nan")}
        p_in = np.asarray(pred, dtype=np.float64)
        if row_mask is not None:
            p_in = p_in[row_mask]
        if len(p_in) == self.n_input:
            p_full = p_in
            p = p_in[self.keep_mask]
        elif len(p_in) == len(self.y):
            p_full = None
            p = p_in
        else:
            raise ValueError(f"pred len {len(p_in)} != eval {len(self.y)} (input {self.n_input})")
        # MSE/MAE over all finite y rows (与 metrics.mse/mae 一致)
        if p_full is not None:
            ok = self.y_all_finite & np.isfinite(p_full)
            if ok.any():
                e_all = self.y_all[ok] - p_full[ok]
                mse = float((e_all * e_all).mean())
                mae = float(np.abs(e_all).mean())
            else:
                mse = mae = float("nan")
        else:
            mse = mae = float("nan")
        m = np.isfinite(p)
        if not m.all():
            yy = self.y[m]
            cc = self.codes[m]
            if len(yy) == 0:
                return {"r2": float("nan"), "mse": mse, "mae": mae}
            cnt = np.bincount(cc)
            sy = np.bincount(cc, weights=yy)
            sst = float(((yy - (sy / np.maximum(cnt, 1))[cc]) ** 2).sum())
            err = yy - p[m]
            r2 = 1 - float((err * err).sum()) / sst if sst > 0 else float("nan")
            if not np.isfinite(mse):
                mse, mae = float((err * err).mean()), float(np.abs(err).mean())
            return {"r2": float(r2), "mse": mse, "mae": mae}
        err = self.y - p
        r2 = 1 - float((err * err).sum()) / self.sst if self.sst > 0 else float("nan")
        if not np.isfinite(mse):
            mse, mae = float((err * err).mean()), float(np.abs(err).mean())
        return {"r2": float(r2), "mse": mse, "mae": mae}


class FineWindow:
    """一个 (target, B, l) 窗口的数据与折划分。调用方负责只传入 TUNE_DAYS 或全量。"""

    def __init__(self, df: pl.DataFrame, target: str, B: int, l: int,
                 H: int | None = None):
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
        self.feats = config.multi_feature_columns()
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

    def standardized(self, fold_key: str) -> np.ndarray:
        if fold_key in self._xstd:
            return self._xstd[fold_key]
        tr = self.ends[f"{fold_key}_train"]
        Xtr = self.Xraw[tr]
        mu = np.nanmean(Xtr, axis=0)
        sd = np.nanstd(Xtr, axis=0)
        mu[~np.isfinite(mu)] = 0.0
        sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
        X = np.where(np.isfinite(self.Xraw), (self.Xraw - mu) / sd, 0.0).astype(np.float32)
        self._xstd[fold_key] = X
        return X

    def ar_base(self, p: int, fold_key: str) -> np.ndarray:
        key = (p, fold_key)
        if key in self._ar_cache:
            return self._ar_cache[key]
        lags = self.lags
        X = np.column_stack([lags[:, :p], np.ones(len(lags))])
        tr = self.ends[f"{fold_key}_train"]
        Xtr = X[tr]
        ok = np.isfinite(Xtr).all(axis=1)
        coef, *_ = np.linalg.lstsq(Xtr[ok], self.y[tr][ok], rcond=None)
        base = X @ coef
        self._ar_cache[key] = base
        return base

    def ar_base_all(self, p: int) -> np.ndarray:
        key = (p, "tune_all")
        if key in self._ar_cache:
            return self._ar_cache[key]
        lags = self.lags
        X = np.column_stack([lags[:, :p], np.ones(len(lags))])
        tr = self.ends["tune_all"]
        Xtr = X[tr]
        ok = np.isfinite(Xtr).all(axis=1)
        coef, *_ = np.linalg.lstsq(Xtr[ok], self.y[tr][ok], rcond=None)
        base = X @ coef
        self._ar_cache[key] = base
        return base

    # ── deterministic model fold evaluation ─────────────────────────
    def eval_ar_fold(self, p: int, fi: int) -> dict:
        tr = self.ends[f"f{fi}_train"]
        va = self.ends[f"f{fi}_val"]
        lags = self.lags
        X = np.column_stack([lags[:, :p], np.ones(len(lags))])
        Xtr = X[tr]
        ok = np.isfinite(Xtr).all(axis=1)
        coef, *_ = np.linalg.lstsq(Xtr[ok], self.y[tr][ok], rcond=None)
        pred = X @ coef
        ev = FastSegEval(self.y[va], self.seg[va])
        return ev.score(pred[va])

    def eval_ridge_fold(self, fi: int, alphas: list[float] | None = None) -> dict:
        alphas = alphas or RIDGE_ALPHAS
        tr = self.ends[f"f{fi}_train"]
        va = self.ends[f"f{fi}_val"]
        # 只标准化折 train / val，避免为每个折复制整表
        Xtr_raw = self.Xraw[tr].astype(np.float64)
        Xva_raw = self.Xraw[va].astype(np.float64)
        mu = np.nanmean(Xtr_raw, axis=0)
        sd = np.nanstd(Xtr_raw, axis=0)
        mu[~np.isfinite(mu)] = 0.0
        sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
        Xtr = np.where(np.isfinite(Xtr_raw), (Xtr_raw - mu) / sd, 0.0)
        Xva = np.where(np.isfinite(Xva_raw), (Xva_raw - mu) / sd, 0.0)
        Ztr1 = np.column_stack([Xtr, np.ones(len(tr))])
        Xva1 = np.column_stack([Xva, np.ones(len(va))])
        delta = self.y[tr] - self.y_now[tr]
        XtX = Ztr1.T @ Ztr1
        Xty = Ztr1.T @ delta
        ev = FastSegEval(self.y[va], self.seg[va])
        out = {}
        for a in alphas:
            reg = np.eye(XtX.shape[0]) * a
            reg[-1, -1] = 0.0
            coef = np.linalg.solve(XtX + reg, Xty)
            pred = self.y_now[va] + Xva1 @ coef
            m = ev.score(pred)
            out[str(a)] = m
        return out
