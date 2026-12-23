# 统一 B=35 六目标重训报告（v6.0）

- **超参数（首条）**：六目标统一固定 `B=35s`、`d=30s`、4 轨合池、严格 13+3+3 时间顺序划分；模型均为 `AR(p)+LSTM 残差`，3 seeds（42/202/2026）平均；调参只用 16 天 `TUNE_DAYS` 的 3 折时间 CV，test（0422–0424）只在最终配置上评估一次。各目标 l/H/ar_p/params 见下表及各自 `hyperparams.json`。
- 日期：2026-12-23
- 目的：按统一 `B=35` 口径重训六个目标（v6.0），产出可复现元数据（feature_cols、标准化参数、AR 系数、超参数）；`pass_rate` 因原细网格 B 从 44 起，先在 B=35 补做窗口粗筛与 LSTM 3 折 CV 搜索。
- 说明：`seal_leak` 复用 v5.0 已通过确认的 K=40 特征子集；`weight` 只重训 LSTM（不复做 B=24 上的 Ridge 融合）。旧 v4/v5 记录未改动。

## 1. 搜索与配置来源

- `pass_rate` B=35：TUNE_DAYS 上对 l=1..10 做 linear + fixed LightGBM 窗口粗筛（3 折 CV），取 top-2 l（l=1、l=2）做 LSTM Optuna 搜索；预算 initial=10、batch=5、extend=10、patience=2、max_cap=40；实际 15 trials 后无提升早停，最佳 CV R²=0.4564（l=2，H=70，ar_p=1）。
- 其余目标直接使用既有 B=35 搜索结果：`draw_resistance`（trials CSV B=35 最优）、`draw_resistance_std` / `weight`（`best_lstm_b_*_B35.json`）、`seal_leak`（v5.0 K40）、`ventilation`（v4.0 final）。
- 最终重训：全部 16 天 `TUNE_DAYS`；fixed epochs 沿用前序协议 `round(mean(best_epoch))+1`（或原 v4/v5 保存值）。

## 2. 六目标结果（B=35，v6.0）

| 目标 | H / l | ar_p | CV 3折 R² | CV MSE | test 段内 R² | test R² 95% CI | test MSE | test RMSE | test MAE | n_test |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| draw_resistance | 490 / 14 | 10 | 0.5727 | 0.7268 | **0.6130** | [0.5395, 0.6688] | 0.8481 | 0.9209 | 0.7074 | 12972 |
| draw_resistance_std | 595 / 17 | 11 | 0.1136 | 0.1275 | **0.0895** | [-0.0074, 0.1798] | 0.0764 | 0.2765 | 0.1753 | 12416 |
| pass_rate | 70 / 2 | 1 | 0.4564 | 0.000043 | **-0.0786** | [-0.7573, 0.3289] | 0.000104 | 0.0102 | 0.0049 | 15868 |
| seal_leak | 490 / 14 | 1 | 0.5863 | 0.5344 | **0.5698** | [0.5075, 0.6158] | 0.5539 | 0.7443 | 0.5766 | 12972 |
| ventilation | 350 / 10 | 7 | 0.5770 | 0.1369 | **0.4805** | [0.3856, 0.5597] | 0.1391 | 0.3730 | 0.2697 | 13808 |
| weight | 315 / 9 | 7 | 0.0457 | 0.3008 | **0.1518** | [0.0548, 0.2413] | 0.3307 | 0.5751 | 0.4364 | 14052 |

## 3. 与各目标前序最终配置对比（仅作记录，不用于反选）

| 目标 | 前序最终记录 | 前序 B / test R² | v6.0 B=35 test R² | 说明 |
|---|---|---:|---:|---|
| draw_resistance | v4.0 B39/H468/l12 | 39 / 0.6306 | 0.6130 | 略低，B=35 协议统一口径 |
| draw_resistance_std | v4.0 B37/H481/l13 | 37 / 0.0402 | 0.0895 | 弱目标，CI 跨 0 |
| pass_rate | v4.0 B56/H112/l2 | 56 / -0.1373 | -0.0786 | 仍为负，CV 0.4564；CI 跨 0 |
| seal_leak | v5.0 K40 B35 | 35 / 0.5698 | 0.5698 | 同 B=35 同配置重训，结果一致 |
| ventilation | v4.0 B35/H350/l10 | 35 / 0.4805 | 0.4805 | 同 B=35 同配置重训，结果一致 |
| weight | v5.0 ensemble B24 | 24 / 0.0190 | 0.1518 | 本版只重训 LSTM；弱目标需谨慎解读 |

## 4. 结论与局限

- 统一 B=35 后，主目标 `draw_resistance` test 段内 R²=0.6130（CV 0.5727），与 v4.0（0.6306）接近；`seal_leak`、`ventilation` 与各自 B=35 原结果一致。
- `pass_rate` 在 B=35 下 15 个 LSTM trial 的最佳 CV R²=0.4564，test 段内 R²=-0.0786，仍表现弱于可接受水平，且 CI 跨 0；按协议如实报告，不用 test 反选。
- `draw_resistance_std`（test 0.0895，CI 跨 0）与 `weight`（CV 0.0457、test 0.1518，波动较大）属于弱可预测目标，不能表述为强预测能力。
- 未做新特征筛选/融合搜索（除沿用 seal_leak K40）；所有配置在 test 评估前固定。

## 5. 实验记录与可复现元数据

每个目标记录目录 `pred_target/<target>/experience/<target>_v6.0_B35_*_unified_<时间>/` 包含：
`report.md`、`hyperparams.json`、`metrics.json`、`bundle.json`、`ar_coef.npz`、`scaler.npz`、`model_seed{42,202,2026}.pt`、`predictions_test.parquet`、`train.log`、`figure/`。

| 目标 | 记录目录 |
|---|---|
| draw_resistance | `pred_target/draw_resistance/experience/draw_resistance_v6.0_B35_H490_l14_unified_20261223_102710` |
| draw_resistance_std | `pred_target/draw_resistance_std/experience/draw_resistance_std_v6.0_B35_H595_l17_unified_20261223_102834` |
| pass_rate | `pred_target/pass_rate/experience/pass_rate_v6.0_B35_H70_l2_unified_20261223_110449` |
| seal_leak | `pred_target/seal_leak/experience/seal_leak_v6.0_B35_H490_l14_unified_20261223_102912` |
| ventilation | `pred_target/ventilation/experience/ventilation_v6.0_B35_H350_l10_unified_20261223_103002` |
| weight | `pred_target/weight/experience/weight_v6.0_B35_H315_l9_unified_20261223_103110` |

- 搜索产物：`doc/results/b35_unified/`（pass_rate 窗口粗筛、trials CSV、Optuna DB、best JSON、汇总 JSON）。
- 元数据口径：`bundle.json` 记录 feature_cols、窗口、超参数、训练日期、缓存指纹与环境；`ar_coef.npz` 为最终 16 天拟合的 AR(p) 系数（末位为截距）；`scaler.npz` 为 feature+lags 的标准化 mu/sd。
