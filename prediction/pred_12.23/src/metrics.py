"""评估指标：段内 R²、MSE/RMSE/MAE、逐日、按段 bootstrap。"""
from __future__ import annotations

import numpy as np

# 120s bin 下段普遍较短；只用 1 个样本的段无法贡献 R²，至少保留 2 个
MIN_SEG_SAMPLES = 2
# macro 是各段 R² 等权平均，短段方差小、R² 极不稳定，至少 10 个样本才纳入
MIN_SEG_MACRO = 10


def _mask(y, p):
    return np.isfinite(y) & np.isfinite(p)


def r2(y, p) -> float:
    m = _mask(y, p)
    if m.sum() < 2:
        return float("nan")
    y, p = y[m], p[m]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(1 - ((y - p) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")


def mse(y, p) -> float:
    m = _mask(y, p)
    return float(np.mean((y[m] - p[m]) ** 2)) if m.sum() else float("nan")


def rmse(y, p) -> float:
    v = mse(y, p)
    return float(np.sqrt(v)) if np.isfinite(v) else float("nan")


def mae(y, p) -> float:
    m = _mask(y, p)
    return float(np.mean(np.abs(y[m] - p[m]))) if m.sum() else float("nan")


def _segment_sums(y, p, seg, min_n: int = MIN_SEG_SAMPLES):
    """返回每个段的 (sse, sst)，用于 micro R² 与 bootstrap。"""
    ids, sse, sst = [], [], []
    for s in np.unique(seg):
        m = (seg == s) & _mask(y, p)
        if m.sum() < min_n:
            continue
        yy, pp = y[m], p[m]
        ss = float(((yy - yy.mean()) ** 2).sum())
        if ss <= 0:
            continue
        ids.append(s)
        sse.append(float(((yy - pp) ** 2).sum()))
        sst.append(ss)
    return np.asarray(ids), np.asarray(sse), np.asarray(sst)


def within_segment(y, p, seg) -> tuple[float, float]:
    ids, sse, sst = _segment_sums(y, p, seg, MIN_SEG_SAMPLES)
    if len(ids) == 0:
        return float("nan"), float("nan")
    micro = 1 - sse.sum() / sst.sum()
    _, sse_m, sst_m = _segment_sums(y, p, seg, MIN_SEG_MACRO)
    macro = float((1 - sse_m / sst_m).mean()) if len(sse_m) else float("nan")
    return float(micro), macro


def per_day_seg(y, p, seg, dates) -> dict[str, float]:
    out = {}
    for d in np.unique(dates):
        m = dates == d
        micro, _ = within_segment(y[m], p[m], seg[m])
        out[str(d)] = micro
    return out


def summarize(y, p, seg, dates) -> dict:
    micro, macro = within_segment(y, p, seg)
    return {
        "seg_micro_r2": micro,
        "seg_macro_r2": macro,
        "mse": mse(y, p),
        "rmse": rmse(y, p),
        "mae": mae(y, p),
        "per_day_seg": per_day_seg(y, p, seg, dates),
    }


def bootstrap_delta(y, p_a, p_b, seg, n_boot: int = 1000,
                    seed: int = 42) -> tuple[float, float, float]:
    """段内 ΔR² = R²(b) - R²(a) 的按段 bootstrap 95% CI。"""
    ids_a, sse_a, sst_a = _segment_sums(y, p_a, seg)
    ids_b, sse_b, sst_b = _segment_sums(y, p_b, seg)
    common = np.intersect1d(ids_a, ids_b)
    if len(common) < 2:
        return float("nan"), float("nan"), float("nan")
    ia = {s: i for i, s in enumerate(ids_a)}
    ib = {s: i for i, s in enumerate(ids_b)}
    sse_a = np.array([sse_a[ia[s]] for s in common])
    sst_a = np.array([sst_a[ia[s]] for s in common])
    sse_b = np.array([sse_b[ib[s]] for s in common])
    sst_b = np.array([sst_b[ib[s]] for s in common])

    base = float((1 - sse_b.sum() / sst_b.sum()) - (1 - sse_a.sum() / sst_a.sum()))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    n = len(common)
    for i in range(n_boot):
        pick = rng.integers(0, n, size=n)
        vals[i] = ((1 - sse_b[pick].sum() / sst_b[pick].sum())
                   - (1 - sse_a[pick].sum() / sst_a[pick].sum()))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi)
