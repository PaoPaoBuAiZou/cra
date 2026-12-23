# B=120 版本（v7.0）

- 日期：2026-12-23
- 口径：统一 `B=120s`、`d=30s`、4 轨合池、严格 13+3+3；16 天 `TUNE_DAYS` 3 折时间 CV 选参，test 0422–0424 仅评估一次。
- 模型：`AR(p)+LSTM 残差`，3 seeds（42/202/2026）平均。
- 特征：与 B=35 版本相同的逐目标 `feature_cols`（5 目标默认 129 维，`seal_leak` K=40；详见 [../docs/FEATURES.md](../docs/FEATURES.md)）。
- 搜索：`l=1..10` 窗口粗筛 top-2 l + LSTM Optuna（标准预算，最多 40 trials）；详见 [docs/b120_hpo_report.md](docs/b120_hpo_report.md)。

## 结果

| 目标 | 特征数 | H / l | ar_p | fixed_epochs | 3折 CV R² | test 段内 R² | test R² 95% CI | test MSE | test MAE |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| draw_resistance | 129 | 600 / 5 | 3 | 3 | 0.4711 | 0.6128 | [0.5476, 0.6622] | 0.7596 | 0.6585 |
| draw_resistance_std | 129 | 840 / 7 | 5 | 7 | 0.0322 | 0.0440 | [-0.1033, 0.1747] | 0.0498 | 0.1430 |
| pass_rate | 129 | 360 / 3 | 1 | 7 | 0.3543 | 0.5164 | [0.3227, 0.6467] | 0.0000412 | 0.0033 |
| seal_leak | 40 | 720 / 6 | 5 | 6 | 0.4972 | 0.5317 | [0.4632, 0.5854] | 0.5085 | 0.5418 |
| ventilation | 129 | 960 / 8 | 8 | 3 | 0.4764 | 0.4900 | [0.3848, 0.5734] | 0.1115 | 0.2387 |
| weight | 129 | 240 / 2 | 2 | 14 | -0.1132 | 0.2451 | [0.0564, 0.3987] | 0.1177 | 0.2385 |

注意：`pass_rate`、`weight` 的 test R² 较高但 3 折 CV 更低甚至为负，属于不稳定结果；`draw_resistance_std` 为弱目标。详见 [docs/b120_hpo_report.md](docs/b120_hpo_report.md)。

各目标完整超参数、params 与可复现元数据见 `targets/<target>/bundle.json` / `hyperparams.json` / `metrics.json`。

## 复现

```bash
python scripts/retrain.py --version b120 --cache-dir /path/to/cache --output-dir outputs/b120_repro
```

权重 `.pt` 不随包提交，由上述命令重训生成。
