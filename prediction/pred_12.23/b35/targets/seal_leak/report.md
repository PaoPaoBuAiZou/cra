# seal_leak — 统一 B=35 最终实验报告（seal_leak_v6.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=35s，H=490s，l=14，ar_p=1；特征数=40（K=40 特征减法子集）；params=`{"hidden": 512, "layers": 3, "dropout": 0.22397858048978792, "lr": 0.00038902716407194387, "weight_decay": 0.003982614029682935, "batch_size": 512, "loss": "mse", "lr_gamma": 0.9}`；fixed_epochs=4；seeds=[42, 202, 2026]。
- 统一口径：六目标固定 B=35s、d=30s；4 月单支烟 4 轨合池；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；调参只用 3 折 CV，test 不参与任何选择
- 配置来源：`pred_target/seal_leak/experience/seal_leak_v5.0_featureprune_K40_20261222_021418`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=12972，test 目标 std=2.6469

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.5589，MSE=0.5287，MAE=0.5639
- fold1：R²=0.5259，MSE=0.4959，MAE=0.5462
- fold2：R²=0.6742，MSE=0.5785，MAE=0.5753
- 3 折 mean R²=0.5863，MSE=0.5344，MAE=0.5618

## 2. test 结果（只评估一次）

- **段内 R² = 0.5698**，MSE = 0.5539，RMSE = 0.7443，MAE = 0.5766
- test R² 95% bootstrap CI = [0.5075, 0.6158]
- 逐 seed test R²：42: 0.5665，202: 0.5666，2026: 0.5692

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.5707 | 0.6378 | 0.6163 |
| 0423 | 0.5940 | 0.5016 | 0.5512 |
| 0424 | 0.5365 | 0.5237 | 0.5631 |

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
