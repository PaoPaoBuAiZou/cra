# draw_resistance — B=120 超参数寻优最终实验报告（draw_resistance_v7.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=120s，H=600s，l=5，ar_p=3；特征数=129（沿用 v6.0 feature_cols）；params=`{"hidden": 256, "layers": 2, "dropout": 0.39280280347206076, "lr": 0.00022303063754006575, "weight_decay": 0.0004867229926229248, "batch_size": 128, "loss": "mse", "lr_gamma": 0.85}`；fixed_epochs=3；seeds=[42, 202, 2026]。
- 口径：4 月单支烟 4 轨合池；B=120s，d=30s；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；l/ar_p/超参数只用 16 天内 3 折 CV 选择，test 不参与任何选择
- 搜索来源：`doc/results/b120_hpo/best_draw_resistance_B120.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=3515，test 目标 std=2.6636

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.4011，MSE=0.7775，MAE=0.6778
- fold1：R²=0.4190，MSE=0.5429，MAE=0.5647
- fold2：R²=0.5931，MSE=0.8906，MAE=0.7043
- 3 折 mean R²=0.4711，MSE=0.7370，MAE=0.6489

## 2. test 结果（只评估一次）

- **段内 R² = 0.6128**，MSE = 0.7596，RMSE = 0.8716，MAE = 0.6585
- test R² 95% bootstrap CI = [0.5476, 0.6622]
- 逐 seed test R²：42: 0.6142，202: 0.6006，2026: 0.6163

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.7001 | 0.7307 | 0.6513 |
| 0423 | 0.5200 | 0.8103 | 0.6704 |
| 0424 | 0.5874 | 0.7294 | 0.6519 |

## 4. 可复现元数据

- `bundle.json`：窗口、目标定义、超参数、feature_cols、训练日期、数据指纹、环境
- `ar_coef.npz`：最终 16 天拟合的 AR(p) 系数（末位为截距）
- `scaler.npz`：标准化 mu/sd（feature+lags）
- `model_seed*.pt`：3 seeds 模型权重（本地保存）

## 5. 图

![pred curve](figure/pred_curve.png)

![pred vs true](figure/pred_vs_true.png)

![residual](figure/residual_hist.png)

![r2 by day](figure/r2_by_day.png)
