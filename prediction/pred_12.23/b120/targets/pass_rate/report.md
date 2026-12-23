# pass_rate — B=120 超参数寻优最终实验报告（pass_rate_v7.0）

- **超参数（首条）**：模型 `AR+LSTM`；B=120s，H=360s，l=3，ar_p=1；特征数=129（沿用 v6.0 feature_cols）；params=`{"hidden": 512, "layers": 3, "dropout": 0.15100726010177334, "lr": 0.00014632879286192863, "weight_decay": 6.392716819743242e-06, "batch_size": 128, "loss": "huber", "lr_gamma": 0.95}`；fixed_epochs=7；seeds=[42, 202, 2026]。
- 口径：4 月单支烟 4 轨合池；B=120s，d=30s；严格 13+3+3 时间顺序划分
- 调优数据：train 13 天 + outer val 3 天 = 16 天（`0401,0402,0403,0407,0408,0409,0410,0411,0413,0414,0415,0416,0417,0418,0420,0421`）；l/ar_p/超参数只用 16 天内 3 折 CV 选择，test 不参与任何选择
- 搜索来源：`doc/results/b120_hpo/best_pass_rate_B120.json`
- 最终训练：全部 16 天重训 3 seeds 平均；test（0422–0424）仅评估一次
- 样本：test n=3900，test 目标 std=0.0114

## 1. 3 折 CV（TUNE_DAYS 16 天内）

- fold0：R²=0.3596，MSE=0.0000，MAE=0.0030
- fold1：R²=0.3682，MSE=0.0000，MAE=0.0026
- fold2：R²=0.3351，MSE=0.0000，MAE=0.0033
- 3 折 mean R²=0.3543，MSE=0.0000，MAE=0.0030

## 2. test 结果（只评估一次）

- **段内 R² = 0.5164**，MSE = 0.0000，RMSE = 0.0064，MAE = 0.0033
- test R² 95% bootstrap CI = [0.3227, 0.6467]
- 逐 seed test R²：42: 0.5235，202: 0.5302，2026: 0.4778

## 3. 逐日 test

| 日期 | 段内 R² | MSE | MAE |
|---|---:|---:|---:|
| 0422 | 0.2728 | 0.0000 | 0.0030 |
| 0423 | 0.4210 | 0.0000 | 0.0031 |
| 0424 | 0.6455 | 0.0001 | 0.0040 |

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
