# pred_12.23 吸阻/多目标预测模型包（B=35 v6.0 / B=120 v7.0）

本目录是独立的小模型预测包，包含 `pred_12.23` 两套统一 bin 宽度口径：
- `b35/`：B=35s，v6.0（2026-12-23）
- `b120/`：B=120s，v7.0（2026-12-23）

两套版本均独立保存完整元数据、配置、报告和图，便于按需选择使用。
本包**不修改 CRA 原有代码**（不改 `src/resistance_control/`、`configs/predictor.yaml` 和原有 `mean_pred/std_pred` 模型路径）。

> 按约定，本包**不包含模型权重 `.pt`、原始数据与 bin 缓存**；权重可用 `scripts/retrain.py` 复现生成。
> 每目标保留了超参数、特征列、AR 系数、标准化参数、指标与报告。

## 目录结构

```text
prediction/pred_12.23/
├── README.md                         # 本文件（两个版本总览）
├── requirements.txt                  # 复现环境版本记录
├── .gitignore                        # 忽略 *.pt、outputs/、cache/、__pycache__/
├── MANIFEST.sha256                   # 全部文件校验和
├── docs/
│   └── FEATURES.md                   # 两版本通用特征说明（129 维构成、seal_leak K40、lag）
├── src/                              # 共享代码（bin/特征/AR+LSTM/评估）
├── scripts/
│   ├── build_cache.py                # 从原始 4 月单支烟 CSV 构建 B=35 或 B=120 缓存
│   └── retrain.py                    # 按版本 bundle.json 复现重训与 test 一次评估
├── b35/
│   ├── README.md                     # B=35 v6.0 版本说明与结果
│   ├── docs/b35_unified_v6_report.md # 汇总报告
│   └── targets/<target>/             # bundle/metadata/AR/scaler/report/figure
└── b120/
    ├── README.md                     # B=120 v7.0 版本说明与结果
    ├── docs/b120_hpo_report.md       # 汇总报告
    └── targets/<target>/             # bundle/metadata/AR/scaler/report/figure
```

六个目标：`draw_resistance`、`draw_resistance_std`、`pass_rate`、`seal_leak`、`ventilation`、`weight`。

## 两版本结果总览（test 0422–0424 段内 micro R²）

| 目标 | B=35 (v6.0) CV R² | B=35 test R² [95% CI] | B=120 (v7.0) CV R² | B=120 test R² [95% CI] |
|---|---:|---|---:|---|
| draw_resistance | 0.5727 | 0.6130 [0.5395, 0.6688] | 0.4711 | 0.6128 [0.5476, 0.6622] |
| draw_resistance_std | 0.1136 | 0.0895 [-0.0074, 0.1798] | 0.0322 | 0.0440 [-0.1033, 0.1747] |
| pass_rate | 0.4564 | -0.0786 [-0.7573, 0.3289] | 0.3543 | 0.5164 [0.3227, 0.6467] |
| seal_leak | 0.5863 | 0.5698 [0.5075, 0.6158] | 0.4972 | 0.5317 [0.4632, 0.5854] |
| ventilation | 0.5770 | 0.4805 [0.3856, 0.5597] | 0.4764 | 0.4900 [0.3848, 0.5734] |
| weight | 0.0457 | 0.1518 [0.0548, 0.2413] | -0.1132 | 0.2451 [0.0564, 0.3987] |

选择时请注意：
- 两版本使用相同数据划分、同一套逐目标特征（5 个目标默认 129 维，`seal_leak` K=40），只是 bin 宽度/窗口/超参不同；选择口径见各版本 `README.md` 与 `docs/` 报告。
- 不能只按 test R² 选择：如 `pass_rate`、`weight` 在 B=120 下 test 较高但 3 折 CV 更低甚至为负，属于不稳定结果；`draw_resistance_std` 两版本均为弱目标。

## 口径

- 数据：4 月单支烟，4 轨合池；不使用 10 月数据、不使用微波数据。
- 划分：严格时间顺序 13+3+3；train 13 天 + outer val 3 天 = 16 天 `TUNE_DAYS`（0401–0421 有数据的 16 天）；test 0422–0424 只在最终配置评估一次。
- 模型：每目标独立 `AR(p) + LSTM 残差`，3 seeds（42 / 202 / 2026）平均；执行延迟 `d=30s`；`H = l × B`。
- 特征：详见 [docs/FEATURES.md](docs/FEATURES.md)。
- 指标：主指标段内 micro R²（按 `(date, f1, f6, seg)` 分组）；不报 pooled R²。

## 复现步骤

环境版本记录（2026-12-23）：`numpy 2.4.6`、`polars 1.42.1`、`torch 2.12.1`（CUDA 13.0）、`matplotlib 3.11.0`；见 `requirements.txt`。

### 1. 准备数据与 bin 缓存

原始数据目录需包含 `0401单支烟_*.csv` 等文件（列名口径见 `src/config.py` 的 `LOAD_COLS`，字段含义见原 CRA 仓库 `字段说明.xlsx`）。

```bash
# B=35
python scripts/build_cache.py --B 35 \
  --raw-dir /path/to/4月D10单支微波数据/单支烟 \
  --cache-dir /path/to/cache --workers 4
# B=120
python scripts/build_cache.py --B 120 \
  --raw-dir /path/to/4月D10单支微波数据/单支烟 \
  --cache-dir /path/to/cache --workers 4
```

生成 `<cache-dir>/bins_multi/B{B}/MMDD.parquet`。

### 2. 重训并验证

```bash
python scripts/retrain.py --version b35 \
  --cache-dir /path/to/cache --output-dir outputs/b35_repro

python scripts/retrain.py --version b120 \
  --cache-dir /path/to/cache --output-dir outputs/b120_repro
```

- 可用 `--targets` 指定单目标；可用环境变量 `PRED_12_23_RAW_DIR` / `PRED_12_23_MULTI_CACHE_DIR` 覆盖路径。
- 快速 smoke（只加载 TUNE_DAYS、1 seed、1 epoch，不触碰 test）：加 `--smoke`。
- 输出目录包含 `model_seed{42,202,2026}.pt`、`repro_metrics.json` 与 `repro_summary.json`。
- 验证口径：`scaler.npz` 的 `mu/sd` 与 `ar_coef.npz` 系数可精确复现；LSTM test 指标应接近对应版本 `targets/<target>/metrics.json`。由于 CUDA/cuDNN 版本与 GPU 非确定性，重新训练的权重和 test R² 可能有小幅数值差异。

## 目标目录文件说明

`b35/targets/<target>/` 与 `b120/targets/<target>/` 均包含：

- `bundle.json`：唯一完整配置（窗口、超参数、feature_cols、训练日期、缓存指纹、环境）
- `hyperparams.json`：实验记录超参数（含 CV 折与搜索协议）
- `metrics.json`：3 折 CV + test 指标 + CI + 逐日指标
- `ar_coef.npz`：AR(p) 系数（末位为截距）
- `scaler.npz`：`feature_cols + lag_cols` 的标准化 `mu/sd`
- `report.md` 与 `figure/`：该目标实验报告和图

AR 基线计算：`lags[:, :ar_p] @ coef[:ar_p] + coef[-1]`。

## 备注

- 两版本均使用相同特征集来源：`b35/targets/<target>/bundle.json` 的 `feature_cols`（B=120 沿用同一组特征）。
- `seal_leak` 使用 v5.0 确认的 K=40 特征子集（TUNE_DAYS 内排序、test 未参与）；`weight` 两版本均只训练 LSTM，未包含 Ridge 融合。
- 旧 v4/v5 实验记录保持在 `pred_12.23` 原仓库中；本包发布 v6.0（B=35）与 v7.0（B=120）。
- 原 CRA `lightgbm_post_decision` 接口的 363/678 维 LightGBM 契约与本包不兼容；本包是独立模型包，不会自动替换原有预测器。
