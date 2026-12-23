# B=120 六目标超参数寻优报告（v7.0）

- **超参数（首条）**：六目标统一 `B=120s`、`d=30s`、4 轨合池、严格 13+3+3 时间顺序划分；模型为 `AR(p)+LSTM 残差`，3 seeds（42/202/2026）平均；特征沿用 v6.0 各目标 `feature_cols`（5 个目标默认 129 维，`seal_leak` 为 K=40 子集）；选参只用 16 天 `TUNE_DAYS` 的 3 折时间 CV，test（0422–0424）只在最终配置上评估一次。各目标 H/l/ar_p/params 见下表及 `hyperparams.json`。
- 日期：2026-12-23
- 目的：固定 v6.0 特征，对六个目标在 `B=120` 下做超参数寻优，观察精度可达多少；不改旧 v4/v5/v6 记录。
- 搜索预算：`TUNE_DAYS` 上对 `l=1..10`（H=120..1200s）做 linear + fixed LightGBM 3 折窗口粗筛，取 top-2 l；LSTM Optuna 搜索采用 `initial_cap=10, batch=5, extend=10, patience=2, min_delta=0.002, max_cap=40`，并在首 trial 以对应 v6.0 配置作为参考起点（仅落在搜索空间内）。

## 1. 搜索概况

| 目标 | 特征数 | l 候选（粗筛 top-2） | Optuna trials | 停止原因 | 最佳 l / H | ar_p | fixed_epochs |
|---|---:|---|---:|---|---|---:|---:|
| draw_resistance | 129 | l=5, 7 | 15 | no_improve | 5 / 600 | 3 | 3 |
| draw_resistance_std | 129 | l=7, 8 | 20 | no_improve | 7 / 840 | 5 | 7 |
| pass_rate | 129 | l=4, 3 | 15 | no_improve | 3 / 360 | 1 | 7 |
| seal_leak | 40 | l=6, 7 | 25 | no_improve | 6 / 720 | 5 | 6 |
| ventilation | 129 | l=8, 7 | 25 | no_improve | 8 / 960 | 8 | 3 |
| weight | 129 | l=2, 6 | 35 | no_improve | 2 / 240 | 2 | 14 |

各目标最佳配置参数（完整见各记录 `hyperparams.json` / `bundle.json`）：

| 目标 | hidden | layers | dropout | lr | weight_decay | batch_size | loss | residual_clip_sigma | lr_gamma |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| draw_resistance | 256 | 2 | 0.3928 | 2.23e-4 | 4.87e-4 | 128 | mse | 2.0 | 0.85 |
| draw_resistance_std | 512 | 1 | 0.1297 | 3.71e-4 | 8.76e-3 | 512 | huber | 5.0 | 0.90 |
| pass_rate | 512 | 3 | 0.1510 | 1.46e-4 | 6.39e-6 | 128 | huber | 5.0 | 0.95 |
| seal_leak | 512 | 1 | 0.2258 | 1.52e-3 | 6.89e-4 | 512 | huber | 2.0 | 0.90 |
| ventilation | 512 | 2 | 0.0607 | 1.09e-3 | 7.18e-4 | 256 | huber | 5.0 | 0.90 |
| weight | 512 | 2 | 0.0571 | 2.57e-4 | 1.95e-3 | 256 | huber | 3.0 | 0.85 |

## 2. 主结果（B=120，v7.0）

| 目标 | 3折 CV R² | CV MSE | CV MAE | test 段内 R² | test R² 95% CI | test MSE | test RMSE | test MAE | n_test |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| draw_resistance | 0.4711 | 0.7370 | 0.6489 | **0.6128** | [0.5476, 0.6622] | 0.7596 | 0.8716 | 0.6585 | 3515 |
| draw_resistance_std | 0.0322 | 0.0843 | 0.1508 | **0.0440** | [-0.1033, 0.1747] | 0.0498 | 0.2232 | 0.1430 | 3227 |
| pass_rate | 0.3543 | 0.0000229 | 0.0030 | **0.5164** | [0.3227, 0.6467] | 0.0000412 | 0.0064 | 0.0033 | 3900 |
| seal_leak | 0.4972 | 0.5328 | 0.5458 | **0.5317** | [0.4632, 0.5854] | 0.5085 | 0.7131 | 0.5418 | 3363 |
| ventilation | 0.4764 | 0.1354 | 0.2581 | **0.4900** | [0.3848, 0.5734] | 0.1115 | 0.3340 | 0.2387 | 3107 |
| weight | -0.1132 | 0.0750 | 0.2115 | **0.2451** | [0.0564, 0.3987] | 0.1177 | 0.3431 | 0.2385 | 4116 |

逐日 test 段内 R²：

| 目标 | 0422 | 0423 | 0424 |
|---|---:|---:|---:|
| draw_resistance | 0.7001 | 0.5200 | 0.5874 |
| draw_resistance_std | -0.1420 | -0.0224 | 0.2681 |
| pass_rate | 0.2728 | 0.4210 | 0.6455 |
| seal_leak | 0.5605 | 0.5462 | 0.4660 |
| ventilation | 0.5812 | 0.4900 | 0.2833 |
| weight | -0.0939 | 0.0189 | 0.4086 |

## 3. 与 v6.0（B=35）及旧 B=120 线性基线对比

| 目标 | v6.0 B=35 test R² | v7.0 B=120 CV R² | v7.0 B=120 test R² | 旧 B=120 线性 rolling-CV R²（参考） |
|---|---:|---:|---:|---:|
| draw_resistance | 0.6130 | 0.4711 | 0.6128 | 0.4246 |
| draw_resistance_std | 0.0895 | 0.0322 | 0.0440 | -0.0119 |
| pass_rate | -0.0786 | 0.3543 | 0.5164 | 0.1564 |
| seal_leak | 0.5698 | 0.4972 | 0.5317 | 0.4149 |
| ventilation | 0.4805 | 0.4764 | 0.4900 | 0.3972 |
| weight | 0.1518 | -0.1132 | 0.2451 | -0.1267 |

> 旧 B=120 线性参考来自 `doc/reports/b_sensitivity_report.md` 的修正 rolling CV（线性/AR/Ridge），不用于本轮选参。

## 4. 结论与局限

- `draw_resistance`：B=120 test 段内 R²=0.6128，与 v6.0 B=35（0.6130）基本持平，但 3 折 CV 仅 0.4711（B=35 为 0.5727），test 与 CV 差异明显，不能据此认为 B=120 更稳。
- `pass_rate`：B=120 CV=0.3543、test=0.5164，test 相对 v6.0 B=35（-0.0786）明显更高，但 CV 仍低于 v6.0 的 0.4564，且 test CI=[0.3227, 0.6467] 与逐日差异大，属于不稳定结果；不能仅凭 test 判定 B=120 更好。
- `weight`：B=120 CV=-0.1132（3 折 CV 为负，说明按 CV 未学到稳定信号），但 test=0.2451（CI=[0.0564, 0.3987]，逐日 0422=-0.0939、0424=0.4086）；CV/test 明显不一致，仍属弱目标，需谨慎解读。
- `seal_leak`（test 0.5317，低于 v6.0 的 0.5698）、`ventilation`（test 0.4900，略高于 v6.0 的 0.4805）均处于同一量级。
- `draw_resistance_std` test=0.0440、CI=[-0.1033, 0.1747]，仍为弱目标。
- 所有目标均未按 test 反选配置；B=120 与 B=35 的差异主要来自 bin 平滑度/样本数和搜索空间，本报告只陈述观察结果。

## 5. 实验记录与产物

每个 v7.0 记录目录包含：`report.md`、`hyperparams.json`、`metrics.json`、`bundle.json`、`ar_coef.npz`、`scaler.npz`、`model_seed{42,202,2026}.pt`、`predictions_test.parquet`、`train.log`、`figure/`。

| 目标 | 记录目录 |
|---|---|
| draw_resistance | `pred_target/draw_resistance/experience/draw_resistance_v7.0_B120_H600_l5_hpo_20261223_145136` |
| draw_resistance_std | `pred_target/draw_resistance_std/experience/draw_resistance_std_v7.0_B120_H840_l7_hpo_20261223_145159` |
| pass_rate | `pred_target/pass_rate/experience/pass_rate_v7.0_B120_H360_l3_hpo_20261223_145214` |
| seal_leak | `pred_target/seal_leak/experience/seal_leak_v7.0_B120_H720_l6_hpo_20261223_145319` |
| ventilation | `pred_target/ventilation/experience/ventilation_v7.0_B120_H960_l8_hpo_20261223_145333` |
| weight | `pred_target/weight/experience/weight_v7.0_B120_H240_l2_hpo_20261223_145345` |

- 搜索中间产物：`doc/results/b120_hpo/`（窗口粗筛 jsonl、Optuna DB、trials CSV、best JSON、汇总 JSON 与运行日志）。
- 特征来源：`prediction/pred_12.23/targets/<target>/bundle.json` 的 v6.0 `feature_cols`。
- 本次未更新 `prediction/pred_12.23` 模型包，未修改 CRA 原始代码。
