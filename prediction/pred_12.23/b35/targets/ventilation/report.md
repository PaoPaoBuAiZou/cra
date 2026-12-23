# ventilation — 统一 B=35 最终实验报告（ventilation_v6.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=35s，H=350s，l=10，ar_p=7；特征数=129（默认全特征）；params=`{"hidden": 512, "layers": 2, "dropout": 0.10177693116595664, "lr": 0.0005856263672677397, "weight_decay": 0.00012480055279715408, "batch_size": 256, "loss": "huber", "lr_gamma": 0.9}`；fixed_epochs=4；seeds=[42, 202, 2026]。
- 统一口径：六目标固定 B=35s、d=30s；4 月单支烟 4 轨合池；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；调参只用 3 折 CV，test 不参与任何选择
- 配置来源：`doc/results/fine_search/final_ventilation.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=13808，test 目标 std=1.1095

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.5432，MSE=0.1373，MAE=0.2644
- fold1：R²=0.5424，MSE=0.1232，MAE=0.2532
- fold2：R²=0.6455，MSE=0.1501，MAE=0.2736
- 3 折 mean R²=0.5770，MSE=0.1369，MAE=0.2637

## 2. test 结果（只评估一次）

- **段内 R² = 0.4805**，MSE = 0.1391，RMSE = 0.3730，MAE = 0.2697
- test R² 95% bootstrap CI = [0.3856, 0.5597]
- 逐 seed test R²：42: 0.4798，202: 0.4721，2026: 0.4722

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.4862 | 0.1720 | 0.3047 |
| 0423 | 0.5112 | 0.1199 | 0.2485 |
| 0424 | 0.4310 | 0.1260 | 0.2566 |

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
