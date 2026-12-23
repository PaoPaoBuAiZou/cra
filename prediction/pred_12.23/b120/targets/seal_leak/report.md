# seal_leak — B=120 超参数寻优最终实验报告（seal_leak_v7.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=120s，H=720s，l=6，ar_p=5；特征数=40（沿用 v6.0 feature_cols）；params=`{"hidden": 512, "layers": 1, "dropout": 0.22578739664258493, "lr": 0.001524939640456874, "weight_decay": 0.0006892042563901579, "batch_size": 512, "loss": "huber", "lr_gamma": 0.9}`；fixed_epochs=6；seeds=[42, 202, 2026]。
- 口径：4 月单支烟 4 轨合池；B=120s，d=30s；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；l/ar_p/超参数只用 16 天内 3 折 CV 选择，test 不参与任何选择
- 搜索来源：`doc/results/b120_hpo/best_seal_leak_B120.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=3363，test 目标 std=2.5832

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.4543，MSE=0.5246，MAE=0.5518
- fold1：R²=0.4650，MSE=0.4366，MAE=0.5055
- fold2：R²=0.5722，MSE=0.6372，MAE=0.5802
- 3 折 mean R²=0.4972，MSE=0.5328，MAE=0.5458

## 2. test 结果（只评估一次）

- **段内 R² = 0.5317**，MSE = 0.5085，RMSE = 0.7131，MAE = 0.5418
- test R² 95% bootstrap CI = [0.4632, 0.5854]
- 逐 seed test R²：42: 0.5236，202: 0.5350，2026: 0.5250

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.5605 | 0.5679 | 0.5728 |
| 0423 | 0.5463 | 0.4627 | 0.5136 |
| 0424 | 0.4660 | 0.4980 | 0.5416 |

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
