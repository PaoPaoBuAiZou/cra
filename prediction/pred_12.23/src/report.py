"""实验图与 report.md 生成。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .metrics import within_segment


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_loss(hist_by_seed: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for seed, hist in hist_by_seed.items():
        ep = [r["epoch"] for r in hist]
        axes[0].plot(ep, [r["train_loss"] for r in hist], label=f"train s{seed}")
        axes[0].plot(ep, [r["val_loss"] for r in hist], "--", label=f"val s{seed}")
        axes[1].plot(ep, [r["val_seg_r2"] for r in hist], label=f"seed {seed}")
    axes[0].set(xlabel="epoch", ylabel="loss", title="train / val loss")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="epoch", ylabel="segment R²", title="inner-val segment R²")
    axes[1].legend(fontsize=7)
    _save(fig, path)


def plot_ar_orders(rows: list[dict], path: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    orders = [r["order"] for r in rows]
    ax.plot(orders, [r["outer_val_seg_micro_r2"] for r in rows], "o-", label="outer val")
    ax.plot(orders, [r["test_seg_micro_r2"] for r in rows], "s--", label="test")
    ax.set(xlabel="AR order", ylabel="segment R²", title="AR order sweep")
    ax.legend()
    _save(fig, path)


def plot_pred_vs_true(y, p, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(y, p, s=5, alpha=0.25, edgecolors="none")
    lo = float(np.nanpercentile(np.concatenate([y, p]), 0.5))
    hi = float(np.nanpercentile(np.concatenate([y, p]), 99.5))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(xlabel="true f173 mean", ylabel="predicted", title=title,
           xlim=(lo, hi), ylim=(lo, hi))
    _save(fig, path)


def plot_timeseries(df: pl.DataFrame, path: Path, title: str = "test"):
    """真实值与预测值随时间变化的曲线；按天分面板，段与段之间留空隙。"""
    dates = sorted(df["date"].unique().to_list())
    n = len(dates)
    fig, axes = plt.subplots(n, 1, figsize=(12, max(2.6, 2.8 * n)),
                             squeeze=False)
    first = {"true": True, "lstm": True, "ar": True}
    for ax, d in zip(axes[:, 0], dates):
        sub = df.filter(pl.col("date") == d)
        x = 0
        for seg in sub["seg_id"].unique(maintain_order=True):
            s = sub.filter(pl.col("seg_id") == seg)
            xpos = np.arange(x, x + s.height)
            ax.plot(xpos, s["y_true"].to_numpy(), color="black", lw=1.0,
                    label="true" if first["true"] else None)
            first["true"] = False
            ax.plot(xpos, s["pred_lstm"].to_numpy(), color="tab:blue", lw=1.0,
                    label="AR+LSTM" if first["lstm"] else None)
            first["lstm"] = False
            if "pred_ar" in s.columns:
                ax.plot(xpos, s["pred_ar"].to_numpy(), color="tab:orange",
                        lw=0.8, ls="--", label="AR" if first["ar"] else None)
                first["ar"] = False
            x += s.height + 8
        micro, _ = within_segment(
            sub["y_true"].to_numpy(), sub["pred_lstm"].to_numpy(),
            sub["seg_id"].to_numpy())
        ax.set_title(f"{d}  segment R²={micro:.3f}", loc="left")
        ax.set_ylabel("f173")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0, 0].legend(ncol=3, fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("sample index (gaps between segments)")
    fig.suptitle(f"{title}: true vs predicted", y=0.995)
    _save(fig, path)


def plot_residual(y, p, path: Path, title: str):
    r = p - y
    r = r[np.isfinite(r)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(r, bins=80, color="#4c72b0", alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    ax.set(xlabel="pred − true", ylabel="count",
           title=f"{title}  mean={r.mean():.2f} sd={r.std():.2f}")
    _save(fig, path)


def plot_r2_by_day(per_day: dict, path: Path, title: str):
    days = sorted(per_day)
    vals = [per_day[d] for d in days]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(days, vals, color="#55a868")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="date", ylabel="segment R²", title=title)
    ax.tick_params(axis="x", rotation=45)
    _save(fig, path)


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_report(run_dir: Path, hyper: dict, metrics: dict):
    fig = run_dir / "figure"
    m = metrics

    lines = [
        "# 吸阻 120s bin 预测实验报告",
        "",
        f"- run：`{run_dir.name}`",
        f"- run_type：`{hyper.get('run_type', 'normal')}`",
        "",
        "## 1. 超参数",
        "",
        "| 参数 | 值 |",
        "|---|---|",
    ]
    for k, v in hyper.items():
        if k in ("features", "environment", "data_fingerprint", "data_summary"):
            continue
        lines.append(f"| {k} | `{v}` |")
    lines += [
        "",
        f"- 特征数：{hyper.get('n_features')}；完整特征列表见 "
        f"`{run_dir / 'hyperparams.json'}`。",
        f"- 运行环境：{hyper.get('environment')}",
        f"- 完整超参数与数据指纹见 `{run_dir / 'hyperparams.json'}`。",
        "",
        "## 2. 数据与切分",
        "",
        f"- 有效 bin 数：{m['data']['bins']:,}",
        f"- 可用样本数（10 个历史 bin）：{m['data']['samples']:,}",
        "",
        "| 集合 | 日期 | 样本数 |",
        "|---|---|---|",
    ]
    for k, v in m["data"]["split_counts"].items():
        days = ", ".join(m["data"]["split_dates"][k])
        lines.append(f"| {k} | {days} | {v:,} |")

    lines += [
        "",
        "## 3. 训练过程",
        "",
        f"![loss]({fig.relative_to(run_dir) / 'loss_curve.png'})",
        "",
        "## 4. 主结果",
        "",
        "指标口径：段内 R²（主），按 `(date, f1, f6, seg)` 分组，micro 每段至少 2 个样本；"
        "macro 仅统计至少 10 个样本的段。MSE 为 f173²，RMSE/MAE 为 f173 单位。"
        "120s bin 下段普遍较短，未沿用旧口径的 30 样本门槛。",
        "",
        "### 4.1 基线",
        "",
        "| split | 模型 | 段内 R² | 段内 macro R² | MSE | RMSE | MAE |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in ("outer_val", "test"):
        for name, d in m["baselines"][split].items():
            lines.append(
                f"| {split} | {name} | {_fmt(d.get('seg_micro_r2'))} | "
                f"{_fmt(d.get('seg_macro_r2'))} | {_fmt(d.get('mse'), 3)} | "
                f"{_fmt(d.get('rmse'), 3)} | {_fmt(d.get('mae'), 3)} |")

    lines += [
        "",
        "所有基线都在与 LSTM 相同的样本行上评估，保证可比。",
        "",
        "### 4.2 AR 阶数",
        "",
        "| AR 阶数 | outer val 段内 R² (n) | test 段内 R² (n) |",
        "|---|---|---|",
    ]
    for r in m["ar_orders"]:
        lines.append(
            f"| {r['order']} | {_fmt(r['outer_val_seg_micro_r2'])} "
            f"({r.get('n_outer_val', '—')}) | {_fmt(r['test_seg_micro_r2'])} "
            f"({r.get('n_test', '—')}) |")
    lines += [
        "",
        f"![ar order]({fig.relative_to(run_dir) / 'ar_order_curve.png'})",
        "",
        "### 4.3 AR + LSTM 残差（逐 seed）",
        "",
        "| seed | best epoch | inner-val R² | outer val R² | test R² | test MSE | test RMSE | test MAE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for seed, r in m["lstm_seeds"].items():
        iv, ov, te = r["inner_val"], r["outer_val"], r["test"]
        lines.append(
            f"| {seed} | {r['best_epoch']} | {_fmt(iv['seg_micro_r2'])} | "
            f"{_fmt(ov['seg_micro_r2'])} | {_fmt(te['seg_micro_r2'])} | "
            f"{_fmt(te['mse'], 3)} | {_fmt(te['rmse'], 3)} | {_fmt(te['mae'], 3)} |")
    ens = m["lstm_ensemble"]
    lines += [
        "",
        f"3 seed 平均：outer val 段内 R² = **{_fmt(ens['outer_val']['seg_micro_r2'])}**，"
        f"test 段内 R² = **{_fmt(ens['test']['seg_micro_r2'])}**。",
        "",
        f"相对 AR({hyper['ar_order']}) 的 test ΔR² = **{_fmt(ens['delta_vs_ar_test'][0])}**，"
        f"95% CI [{_fmt(ens['delta_vs_ar_test'][1])}, {_fmt(ens['delta_vs_ar_test'][2])}]。",
        "",
        "## 5. 分日/分段结果",
        "",
        f"![r2 by day]({fig.relative_to(run_dir) / 'r2_by_day.png'})",
        "",
        "| 日期 | test 段内 R² |",
        "|---|---|",
    ]
    for d, v in sorted(ens["test"]["per_day_seg"].items()):
        lines.append(f"| {d} | {_fmt(v)} |")

    lines += [
        "",
        "## 6. 预测与残差",
        "",
        f"![pred curve]({fig.relative_to(run_dir) / 'pred_curve.png'})",
        "",
        f"![pred vs true]({fig.relative_to(run_dir) / 'pred_vs_true.png'})",
        "",
        f"![residual]({fig.relative_to(run_dir) / 'residual_hist.png'})",
        "",
        "## 7. 结论",
        "",
    ]
    lines += [f"- {c}" for c in m.get("conclusions", [])]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
