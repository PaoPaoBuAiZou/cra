# draw_resistance_std — B=120 超参数寻优最终实验报告（draw_resistance_std_v7.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=120s，H=840s，l=7，ar_p=5；特征数=129（沿用 v6.0 feature_cols）；params=`{"hidden": 512, "layers": 1, "dropout": 0.1296921796501727, "lr": 0.00037092921636491057, "weight_decay": 0.008761971101023697, "batch_size": 512, "loss": "huber", "lr_gamma": 0.9}`；fixed_epochs=7；seeds=[42, 202, 2026]。
- 口径：4 月单支烟 4 轨合池；B=120s，d=30s；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；l/ar_p/超参数只用 16 天内 3 折 CV 选择，test 不参与任何选择
- 搜索来源：`doc/results/b120_hpo/best_draw_resistance_std_B120.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=3227，test 目标 std=0.3290

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.2579，MSE=0.0404，MAE=0.1359
- fold1：R²=0.0051，MSE=0.0433，MAE=0.1302
- fold2：R²=-0.1662，MSE=0.1692，MAE=0.1863
- 3 折 mean R²=0.0322，MSE=0.0843，MAE=0.1508

## 2. test 结果（只评估一次）

- **段内 R² = 0.0440**，MSE = 0.0498，RMSE = 0.2232，MAE = 0.1430
- test R² 95% bootstrap CI = [-0.1033, 0.1747]
- 逐 seed test R²：42: 0.0126，202: 0.0582，2026: 0.0130

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | -0.1420 | 0.0694 | 0.1479 |
| 0423 | -0.0224 | 0.0306 | 0.1338 |
| 0424 | 0.2681 | 0.0512 | 0.1488 |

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
