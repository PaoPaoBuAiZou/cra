"""多目标实验的图与报告生成。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from . import metrics
from .report import plot_pred_vs_true, plot_residual, plot_r2_by_day, _save


def plot_pred_curve_generic(df: pl.DataFrame, path: Path,
                            pred_col: str = "pred_selected",
                            base_col: str | None = "pred_baseline",
                            title: str = "test"):
    dates = sorted(df["date"].unique().to_list())
    n = max(1, len(dates))
    fig, axes = plt.subplots(n, 1, figsize=(12, max(2.6, 2.8 * n)),
                             squeeze=False)
    first = {"true": True, "pred": True, "base": True}
    for ax, d in zip(axes[:, 0], dates):
        sub = df.filter(pl.col("date") == d)
        x = 0
        for seg in sub["seg_id"].unique(maintain_order=True):
            s = sub.filter(pl.col("seg_id") == seg)
            xpos = np.arange(x, x + s.height)
            ax.plot(xpos, s["y_true"].to_numpy(), color="black", lw=1.0,
                    label="true" if first["true"] else None)
            first["true"] = False
            ax.plot(xpos, s[pred_col].to_numpy(), color="tab:blue", lw=1.0,
                    label="selected" if first["pred"] else None)
            first["pred"] = False
            if base_col and base_col in s.columns:
                ax.plot(xpos, s[base_col].to_numpy(), color="tab:orange",
                        lw=0.8, ls="--", label="baseline" if first["base"] else None)
                first["base"] = False
            x += s.height + 8
        micro, _ = metrics.within_segment(
            sub["y_true"].to_numpy(), sub[pred_col].to_numpy(),
            sub["seg_id"].to_numpy())
        ax.set_title(f"{d}  segment R²={micro:.3f}", loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0, 0].legend(ncol=3, fontsize=8, loc="upper right")
    axes[-1, 0].set_xlabel("sample index (gaps between segments)")
    fig.suptitle(f"{title}: true vs predicted", y=0.995)
    _save(fig, path)


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def write_screen_report(run_dir: Path, hyper: dict, m: dict):
    fig = run_dir / "figure"
    target = hyper["target"]
    kind = hyper["kind"]
    sel = m["selected"]
    lines = [
        f"# {target} — B={hyper['B']}s 预测实验报告（screen）",
        "",
        "## 一分钟结论",
        "",
        f"- 目标：`{hyper['target_definition']}`",
        f"- B={hyper['B']}s，l={hyper['l']}（H={hyper['actual_history_sec']}s），"
        f"d={hyper['delay_sec']}s，s={hyper['stride_sec']}s",
        f"- 选中模型：`{m['selected_model']}`；test 段内 R² = "
        f"**{_fmt(sel['test']['seg_micro_r2'])}**，"
        f"MSE = {_fmt(sel['test']['mse'])}，RMSE = {_fmt(sel['test']['rmse'])}，"
        f"MAE = {_fmt(sel['test']['mae'])}",
    ]
    if kind == "rate":
        lines.append(f"- 合格率 MAE = {_fmt(sel['test']['mae']*100, 2)} 个百分点")
    lines += [
        f"- test 段内 R² 95% bootstrap CI："
        f"[{_fmt(m['selected']['r2_ci_test'][0])}, {_fmt(m['selected']['r2_ci_test'][1])}]",
        "",
        "## 1. 超参数与数据",
        "",
        "| 参数 | 值 |",
        "|---|---|",
        f"| target | `{target}` |",
        f"| B (bin 宽度) | `{hyper['B']}` s |",
        f"| l (历史 bin 数) | `{hyper['l']}` |",
        f"| 实际历史时长 | `{hyper['actual_history_sec']}` s |",
        f"| d (执行延迟) | `{hyper['delay_sec']}` s |",
        f"| 滑窗步长 | `{hyper['stride_sec']}` s |",
        f"| 特征数 | `{hyper['n_features']}` |",
        f"| 选中模型 | `{m['selected_model']}` |",
    ]
    if m.get("lgb_params"):
        lines.append(f"| LightGBM 参数 | `{m['lgb_params']}` |")
    if m.get("ar_order"):
        lines.append(f"| AR 阶数 | `{m['ar_order']}` |")
    lines += [
        "",
        "| 集合 | 日期 | 样本数 |",
        "|---|---|---|",
        f"| train | 13 天（0401–0417） | {m['n_train']} |",
        f"| val | 0418,0420,0421 | {m['n_val']} |",
        f"| test | 0422,0423,0424 | {m['n_test']} |",
        "",
        f"- test 目标值统计：mean={_fmt(m['target_stats']['mean'], 3)}, "
        f"std={_fmt(m['target_stats']['std'], 3)}, "
        f"min={_fmt(m['target_stats']['min'], 3)}, max={_fmt(m['target_stats']['max'], 3)}",
        "",
        f"完整 JSON 见 `{run_dir/'hyperparams.json'}`、`{run_dir/'metrics.json'}`。",
        "",
        "## 2. 指标口径",
        "",
        "- 主指标：段内 R²（按 `(date, f1, f6, seg)` 分组，micro 每段至少 2 个样本；macro 仅统计至少 10 个样本的段）。",
        "- 误差：MSE、RMSE、MAE，单位为目标物理单位；pass_rate 另报百分点 MAE。",
        "- test 不参与模型选择；模型选择只用 val。",
        "",
        "## 3. 模型对比",
        "",
        "| split | 模型 | 段内 R² | 段内 macro R² | MSE | RMSE | MAE |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in ("val", "test"):
        for name, d in m["baselines"][split].items():
            lines.append(
                f"| {split} | {name} | {_fmt(d.get('seg_micro_r2'))} | "
                f"{_fmt(d.get('seg_macro_r2'))} | {_fmt(d.get('mse'), 4)} | "
                f"{_fmt(d.get('rmse'), 4)} | {_fmt(d.get('mae'), 4)} |")
    lines += [
        "",
        "## 4. 分日结果（test，选中模型）",
        "",
        "| 日期 | 段内 R² |",
        "|---|---|",
    ]
    for d, v in sorted(sel["test"]["per_day_seg"].items()):
        lines.append(f"| {d} | {_fmt(v)} |")
    lines += [
        "",
        f"![r2 by day]({fig.relative_to(run_dir)/'r2_by_day.png'})",
        "",
        "## 5. 预测与残差",
        "",
        f"![pred curve]({fig.relative_to(run_dir)/'pred_curve.png'})",
        "",
        f"![pred vs true]({fig.relative_to(run_dir)/'pred_vs_true.png'})",
        "",
        f"![residual]({fig.relative_to(run_dir)/'residual_hist.png'})",
        "",
        "## 6. 结论",
        "",
    ]
    lines += [f"- {c}" for c in m.get("conclusions", [])]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
