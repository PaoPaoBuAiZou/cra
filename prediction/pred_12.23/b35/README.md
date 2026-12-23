# B=35 版本（v6.0）

- 日期：2026-12-23
- 口径：统一 `B=35s`、`d=30s`、4 轨合池、严格 13+3+3；16 天 `TUNE_DAYS` 3 折时间 CV 选参，test 0422–0424 仅评估一次。
- 模型：`AR(p)+LSTM 残差`，3 seeds（42/202/2026）平均。
- 特征：沿用 v6.0 各目标 `feature_cols`（5 目标默认 129 维，`seal_leak` K=40；详见 [../docs/FEATURES.md](../docs/FEATURES.md)）。
- 汇总报告：[docs/b35_unified_v6_report.md](docs/b35_unified_v6_report.md)

## 结果

| 目标 | 特征数 | H / l | ar_p | fixed_epochs | 3折 CV R² | test 段内 R² | test R² 95% CI | test MSE | test MAE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| draw_resistance | 129 | 490 / 14 | 10 | 4 | 0.5727 | 0.6130 | [0.5395, 0.6688] | 0.8481 | 0.7074 |
| draw_resistance_std | 129 | 595 / 17 | 11 | 4 | 0.1136 | 0.0895 | [-0.0074, 0.1798] | 0.0764 | 0.1753 |
| pass_rate | 129 | 70 / 2 | 1 | 6 | 0.4564 | -0.0786 | [-0.7573, 0.3289] | 0.000104 | 0.0049 |
| seal_leak | 40 | 490 / 14 | 1 | 4 | 0.5863 | 0.5698 | [0.5075, 0.6158] | 0.5539 | 0.5766 |
| ventilation | 129 | 350 / 10 | 7 | 4 | 0.5770 | 0.4805 | [0.3856, 0.5597] | 0.1391 | 0.2697 |
| weight | 129 | 315 / 9 | 7 | 9 | 0.0457 | 0.1518 | [0.0548, 0.2413] | 0.3307 | 0.4364 |

各目标完整超参数、params 与可复现元数据见 `targets/<target>/bundle.json` / `hyperparams.json` / `metrics.json`。

## 复现

```bash
python scripts/retrain.py --version b35 --cache-dir /path/to/cache --output-dir outputs/b35_repro
```

权重 `.pt` 不随包提交，由上述命令重训生成。
