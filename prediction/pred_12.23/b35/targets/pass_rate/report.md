# pass_rate — 统一 B=35 最终实验报告（pass_rate_v6.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=35s，H=70s，l=2，ar_p=1；特征数=129（默认全特征）；params=`{"hidden": 512, "layers": 3, "dropout": 0.15100726010177334, "lr": 0.00014632879286192863, "weight_decay": 6.392716819743242e-06, "batch_size": 128, "loss": "huber", "lr_gamma": 0.95}`；fixed_epochs=6；seeds=[42, 202, 2026]。
- 统一口径：六目标固定 B=35s、d=30s；4 月单支烟 4 轨合池；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；调参只用 3 折 CV，test 不参与任何选择
- 配置来源：`doc/results/b35_unified/best_lstm_b_pass_rate_B35.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=15868，test 目标 std=0.0240

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.4847，MSE=0.0000，MAE=0.0036
- fold1：R²=0.2420，MSE=0.0000，MAE=0.0037
- fold2：R²=0.6424，MSE=0.0001，MAE=0.0043
- 3 折 mean R²=0.4564，MSE=0.0000，MAE=0.0039

## 2. test 结果（只评估一次）

- **段内 R² = -0.0786**，MSE = 0.0001，RMSE = 0.0102，MAE = 0.0049
- test R² 95% bootstrap CI = [-0.7573, 0.3289]
- 逐 seed test R²：42: -0.0993，202: -0.0623，2026: -0.0978

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | -0.0538 | 0.0000 | 0.0050 |
| 0423 | 0.3045 | 0.0001 | 0.0042 |
| 0424 | -0.2642 | 0.0002 | 0.0057 |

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
