# draw_resistance_std — 统一 B=35 最终实验报告（draw_resistance_std_v6.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=35s，H=595s，l=17，ar_p=11；特征数=129（默认全特征）；params=`{"hidden": 512, "layers": 1, "dropout": 0.1296921796501727, "lr": 0.00037092921636491057, "weight_decay": 0.008761971101023697, "batch_size": 512, "loss": "huber", "lr_gamma": 0.9}`；fixed_epochs=4；seeds=[42, 202, 2026]。
- 统一口径：六目标固定 B=35s、d=30s；4 月单支烟 4 轨合池；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；调参只用 3 折 CV，test 不参与任何选择
- 配置来源：`doc/results/fine_search/best_lstm_b_draw_resistance_std_B35.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=12416，test 目标 std=0.3753

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.2941，MSE=0.0598，MAE=0.1704
- fold1：R²=0.0398，MSE=0.0966，MAE=0.1700
- fold2：R²=0.0070，MSE=0.2260，MAE=0.1880
- 3 折 mean R²=0.1136，MSE=0.1275，MAE=0.1761

## 2. test 结果（只评估一次）

- **段内 R² = 0.0895**，MSE = 0.0764，RMSE = 0.2765，MAE = 0.1753
- test R² 95% bootstrap CI = [-0.0074, 0.1798]
- 逐 seed test R²：42: 0.0891，202: 0.0756，2026: 0.0874

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | -0.0926 | 0.1173 | 0.1888 |
| 0423 | 0.1370 | 0.0489 | 0.1643 |
| 0424 | 0.2943 | 0.0642 | 0.1737 |

## 4. 可复现元数据

- `bundle.json`：窗口、目标定义、超参数、feature_cols、训练日期、数据指纹、环境
- `ar_coef.npz`：最终 16 天拟合的 AR(p) 系数（末位为截距）
- `scaler.npz`：标准化 mu/sd（feature+lags）
- `model_seed*.pt`：3 seeds 模型权重（本地保存；本轮不计划上传）

## 5. 图

![pred curve](figure/pred_curve.png)

![pred vs true](figure/pred_vs_true.png)

![residual](figure/residual_hist.png)

![r2 by day](figure/r2_by_day.png)
