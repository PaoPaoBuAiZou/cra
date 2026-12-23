# 各目标特征说明（B=35 v6.0 与 B=120 v7.0 通用）

本文件说明六个模型使用的特征。**两个版本使用相同的逐目标特征集**；
**机器可读的唯一事实来源**是 `b35/targets/<target>/bundle.json` 和
`b120/targets/<target>/bundle.json` 的 `feature_cols`（顺序即模型输入顺序）、
`hyperparams.json` 的 `feature_cols` 与 `scaler.npz` 的 `feature_cols` / `lag_cols`。

## 1. 六目标特征使用总览

| 目标 | 特征集合 | 特征数 | lag 来源（y_now 列） | B=35：l / 单步输入维数 | B=120：l / 单步输入维数 |
|---|---|---:|---|---:|---:|
| draw_resistance | 默认全特征 | 129 | `f173__mean` | 14 / 143 | 5 / 134 |
| draw_resistance_std | 默认全特征 | 129 | `f173__std` | 17 / 146 | 7 / 136 |
| pass_rate | 默认全特征 | 129 | `pass_rate` | 2 / 131 | 3 / 132 |
| seal_leak | K=40 子集 | 40 | `f175__mean` | 14 / 54 | 6 / 46 |
| ventilation | 默认全特征 | 129 | `f174__mean` | 10 / 139 | 8 / 137 |
| weight | 默认全特征 | 129 | `f95__mean` | 9 / 138 | 2 / 131 |

说明：

- 单步输入维数 = 特征数 + lag 列数（`bundle.json` 的 `input_dim`）。
- 序列长度 `l` 同时等于历史 bin 数；LSTM 输入张量形状为 `(l, input_dim)`，
  对最后 `l` 个连续 bin，每个 bin 一行 `[feature_cols, lag_cols]`，按时间顺序送入 LSTM。
- `lag_j` 是目标 `y_now` 统计量在历史 bin 上的滞后值：`lag_0` 为当前特征 bin，
  `lag_1` 为前一个 bin，…，共 `l` 个。
- 所有 `input_dim` 列在 16 天 TUNE_DAYS 上做标准化：`mu/sd` 见 `scaler.npz`；缺失值标准化后置 0。
- B=120 沿用 B=35/v6.0 的逐目标特征集（`seal_leak` 同样为 K=40 子集），只是窗口 `H=l×B` 与 l/ar_p/超参数不同。

## 2. 默认 129 维特征的构成

### 2.1 连续字段 × 6 个统计量（20 × 6 = 120 维）

每个连续字段在每个 bin 内按稳定生产烟支（`f5==1, f13==1, f83==0, f108!=0, f4>0`）计算：
`mean`、`std`（样本标准差 ddof=1）、`min`、`max`、`p10`、`p90`。
特征名格式 `{字段}__{统计量}`，例如 `f173__mean`。

| 字段 | 中文含义（字段说明.xlsx） | 单位 | 6 个统计量 |
|---|---|---|---|
| f173 | 吸阻值 | 毫米水柱 | mean/std/min/max/p10/p90 |
| f174 | 通风度值 | — | 同上 |
| f175 | 漏气值 | — | 同上 |
| f95 | 烟条实际重量 | mg | 同上 |
| f97 | 烟支段值1 | mg | 同上 |
| f98 | 烟支段值2 | mg | 同上 |
| f99 | 烟支段值3 | mg | 同上 |
| f100 | 烟支段值4 | mg | 同上 |
| f101 | 烟支段值5 | mg | 同上 |
| f105 | 圆周值 | mm | 同上 |
| f106 | 烟丝水分 | % | 同上 |
| f4 | 机器生产速度 | 支/分 | 同上 |
| f34 | VE风室负压 | mbar | 同上 |
| f35 | VE空气分配箱压力 | mbar | 同上 |
| f36 | VE一次风选压力 | mbar | 同上 |
| f63 | 烟条额定重量（设定） | mg | 同上 |
| f64 | 烟条内部额定重量（设定） | — | 同上 |
| f194 | 压实比率 | — | 同上 |
| f198 | 重量长期标准偏差（MLP） | — | 同上 |
| f199 | 重量短期标准偏差（MLP） | — | 同上 |

预处理：`f173/f174/f175/f63/f64` 的 0 值作为未测量/剔除置为空；`f95/f97–f101` 的哨兵值 `-77` 置为空；
`f105` 只保留 `[10, 25]` 范围。

### 2.2 质量/状态特征（9 维）

| 特征 | 定义 |
|---|---|
| n_stable | bin 内稳定生产烟支数 |
| valid173_ratio | bin 内 `f173` 有效（非空/非 0）比例 |
| reject_rate | bin 内 `f180 != 0` 比例（整机废品字非零率） |
| f180_bit0 | `f180` 第 0 位为 1 的比例 |
| f180_bit1 | `f180` 第 1 位为 1 的比例 |
| f180_bit15 | `f180` 第 15 位为 1 的比例 |
| f180_bit16 | `f180` 第 16 位为 1 的比例 |
| f205_inc_rate | `(max(f205) - min(f205)) / n_stable`，`f205` 为吸阻烟支数计数 |
| pass_rate | bin 内 `f173 ∈ [f59+f32, f59+f55]` 的比例（分母含被剔除支） |

合计：120 + 9 = **129 维**，按上表字段顺序 + 质量特征顺序排列；完整有序列表见
`b35/targets/draw_resistance/bundle.json` 的 `feature_cols`（其余四个使用默认特征的目标完全相同）。

## 3. seal_leak 的 K=40 特征子集

`seal_leak` 在 B=35 与 B=120 两个版本中均使用从 129 维中筛选出的 40 维（按选定顺序）：

```text
f175__mean, f173__mean, f95__mean, f174__mean, f175__p90, f175__p10,
f105__mean, valid173_ratio, f173__p90, f97__p90, f105__min, f199__mean,
f205_inc_rate, f106__mean, f174__std, f34__std, f99__mean, f97__mean,
f101__mean, f101__p90, f175__std, f173__std, f105__p90, f199__p10,
f98__mean, f34__mean, f173__p10, f95__p10, f101__std, f175__min,
f98__p10, f194__mean, f98__min, f174__p10, f97__std, f36__std,
f199__p90, pass_rate, f64__mean, f99__p10
```

筛选口径：在 TUNE_DAYS 内按折做 LightGBM gain + permutation 重要性排序，K=40 通过 3 折 CV 和 3 seeds 确认，test 未参与筛选。详见 `b35/targets/seal_leak/hyperparams.json` / `bundle.json`。

## 4. 如何核对模型实际输入

```python
import json, numpy as np
for version in ('b35', 'b120'):
    b = json.load(open(f'{version}/targets/seal_leak/bundle.json'))
    print(version, b['n_features'], b['l'], b['input_dim'], b['feature_cols'])
    s = np.load(f'{version}/targets/seal_leak/scaler.npz')
    print(s['feature_cols'], s['lag_cols'], s['mu'].shape, s['sd'].shape)
```
