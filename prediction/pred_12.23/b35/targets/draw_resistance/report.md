# draw_resistance — 统一 B=35 最终实验报告（draw_resistance_v6.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=35s，H=490s，l=14，ar_p=10；特征数=129（默认全特征）；params=`{"hidden": 512, "layers": 1, "dropout": 0.4813492837118047, "lr": 0.0005570356684653055, "weight_decay": 0.005900948706560606, "batch_size": 128, "loss": "mse", "lr_gamma": 0.95}`；fixed_epochs=4；seeds=[42, 202, 2026]。
- 统一口径：六目标固定 B=35s、d=30s；4 月单支烟 4 轨合池；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；调参只用 3 折 CV，test 不参与任何选择
- 配置来源：`doc/results/fine_search/trials_lstm_draw_resistance.csv#B35`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=12972，test 目标 std=2.7180

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.5366，MSE=0.7500，MAE=0.6715
- fold1：R²=0.4994，MSE=0.6081，MAE=0.6083
- fold2：R²=0.6821，MSE=0.8223，MAE=0.6852
- 3 折 mean R²=0.5727，MSE=0.7268，MAE=0.6550

## 2. test 结果（只评估一次）

- **段内 R² = 0.6130**，MSE = 0.8481，RMSE = 0.9209，MAE = 0.7074
- test R² 95% bootstrap CI = [0.5395, 0.6688]
- 逐 seed test R²：42: 0.6339，202: 0.6179，2026: 0.5512

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.5966 | 1.0678 | 0.8091 |
| 0423 | 0.6184 | 0.7465 | 0.6559 |
| 0424 | 0.6310 | 0.7261 | 0.6562 |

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
