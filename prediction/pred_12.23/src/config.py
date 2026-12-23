"""pred_12.23 共享配置：120s bin、10 个历史 bin、30s 执行延迟。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("PRED_12_23_RAW_DIR", "/root/autodl-tmp/4月D10单支微波数据/单支烟"))
CACHE_DIR = Path(os.environ.get("PRED_12_23_CACHE_DIR", str(ROOT / "cache" / "bins")))

# 所有预测目标统一放在 pred_target/<target>/，实验记录统一放 <target>/experience/
TARGET_ROOT = ROOT / "pred_target"
TARGETS = ["draw_resistance", "draw_resistance_std", "pass_rate",
           "weight", "ventilation", "seal_leak"]
DRAW_DIR = TARGET_ROOT / "draw_resistance"
EXPERIENCE_DIR = DRAW_DIR / "experience"


def target_dir(name: str) -> Path:
    return TARGET_ROOT / name


def experience_dir(name: str) -> Path:
    return target_dir(name) / "experience"

# ── bin 口径 ────────────────────────────────────────────────
BIN_SEC = 120
BIN_MS = BIN_SEC * 1000
HIST_BINS = 10
DELAY_SEC = 30
DELAY_MS = DELAY_SEC * 1000
PRED_STRIDE = 1  # 以 bin 为单位，1 = 不重叠，步长 120s

# ── 数据划分 ────────────────────────────────────────────────
ALL_DATES = [
    "0401", "0402", "0403", "0407", "0408", "0409", "0410", "0411",
    "0413", "0414", "0415", "0416", "0417", "0418", "0420", "0421",
    "0422", "0423", "0424",
]
TRAIN_DATES = ["0401", "0402", "0403", "0407", "0408", "0409", "0410",
               "0411", "0413", "0414", "0415", "0416", "0417"]
INNER_VAL_DATES = ["0415", "0416", "0417"]
CORE_TRAIN_DATES = [d for d in TRAIN_DATES if d not in INNER_VAL_DATES]
OUTER_VAL_DATES = ["0418", "0420", "0421"]
TEST_DATES = ["0422", "0423", "0424"]

# ── 滑窗配置（10s 步长，12 个偏移网格）────────────────────
SLIDE_STRIDE_SEC = 10
SLIDE_OFFSETS = list(range(0, BIN_SEC, SLIDE_STRIDE_SEC))
SLIDING_CACHE_DIR = ROOT / "cache" / "bins_s10"
SLIDING_TRAIN_DATES = TRAIN_DATES          # 13 天
SLIDING_VAL_DATES = OUTER_VAL_DATES        # 3 天
SLIDING_TEST_DATES = TEST_DATES            # 3 天
SLIDING_STRIDES = {"train": 10, "val": 30,
                   "test": 120, "test_aux": 30, "test_fine": 10}

# ── bin 宽度 B 扫描（s=B 不重叠，d=30 固定）────────────────
BIN_SWEEP_B = list(range(10, 121, 5))
SWEEP_DELAY_SEC = 30
SWEEP_CACHE_DIR = ROOT / "cache" / "bins_sweep"
SWEEP_L_GRID = [1, 2, 3, 5, 8, 10, 15, 20, 30]
SWEEP_P_GRID = [1, 2, 3, 5, 8, 10, 15, 20, 30]
SWEEP_MIN_TRAIN = 1000
SWEEP_MIN_VAL = 200
SWEEP_LSTM_CONFIGS = [
    {"hidden": 64, "layers": 1, "dropout": 0.2, "lr": 1e-3},
    {"hidden": 128, "layers": 2, "dropout": 0.3, "lr": 1e-3},
    {"hidden": 64, "layers": 1, "dropout": 0.2, "lr": 3e-4},
    {"hidden": 128, "layers": 2, "dropout": 0.4, "lr": 3e-4},
]
SWEEP_LSTM_SCREEN_EPOCHS = 15
SWEEP_LSTM_SCREEN_PATIENCE = 3
SWEEP_SCREEN_MAX_TRAIN = 30000
SWEEP_LSTM_FINAL_EPOCHS = 60
SWEEP_LSTM_FINAL_PATIENCE = 10

# ── 多目标预测（本周任务）─────────────────────────────────
MULTI_CACHE_DIR = Path(os.environ.get("PRED_12_23_MULTI_CACHE_DIR", str(ROOT / "cache" / "bins_multi")))
MULTI_B = BIN_SWEEP_B
MULTI_HIST_SEC = 360          # 统一协议：固定历史物理时长
MULTI_H_SENSITIVITY = [180, 360, 720]
MULTI_TARGETS = {
    "draw_resistance": {
        "y": "y_f173_mean", "valid": "valid_draw_resistance",
        "now": "f173__mean", "kind": "mean", "unit": "f173"},
    "draw_resistance_std": {
        "y": "y_f173_std", "valid": "valid_draw_resistance_std",
        "now": "f173__std", "kind": "std", "unit": "f173"},
    "pass_rate": {
        "y": "y_pass_rate", "valid": "valid_pass_rate",
        "now": "pass_rate", "kind": "rate", "unit": "rate"},
    "seal_leak": {
        "y": "y_f175_mean", "valid": "valid_seal_leak",
        "now": "f175__mean", "kind": "mean", "unit": "f175"},
    "ventilation": {
        "y": "y_f174_mean", "valid": "valid_ventilation",
        "now": "f174__mean", "kind": "mean", "unit": "f174"},
    "weight": {
        "y": "y_f95_mean", "valid": "valid_weight",
        "now": "f95__mean", "kind": "mean", "unit": "f95"},
}
MULTI_EXTRA_FEATURE = "pass_rate"
MULTI_TARGET_RANGES = {
    "f173_mean": (100.0, 200.0),
    "f173_std": (0.0, 100.0),
    "f174_mean": (0.0, 100.0),
    "f175_mean": (0.0, 110.0),
    "f95_mean": (200.0, 400.0),
}
MULTI_L_P = [1, 2, 3, 5, 8, 10, 15, 20]
LGBM_PARAMS = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
    reg_alpha=0.5, reg_lambda=0.5, random_state=42, n_jobs=8,
    verbosity=-1,
)

# ── 字段 ────────────────────────────────────────────────────
LOAD_COLS = [
    "f1", "f3", "f4", "f5", "f6", "f13", "f83", "f108",
    "f173", "f174", "f175", "f95", "f97", "f98", "f99", "f100", "f101",
    "f105", "f106", "f34", "f35", "f36", "f63", "f64", "f194", "f198",
    "f199", "f180", "f205", "f59", "f32", "f55",
]

CONT_FIELDS = [
    "f173", "f174", "f175", "f95", "f97", "f98", "f99", "f100", "f101",
    "f105", "f106", "f4", "f34", "f35", "f36", "f63", "f64", "f194",
    "f198", "f199",
]
STATS = ["mean", "std", "min", "max", "p10", "p90"]

# 0 = 未测量/被剔除，不作为物理读数
ZERO_AS_MISSING = {
    "f173", "f174", "f175", "f63", "f64",
}
# 旧管线里的哨兵值
SENTINEL = {c: -77.0 for c in ["f95", "f97", "f98", "f99", "f100", "f101"]}
F105_RANGE = (10.0, 25.0)

QUALITY_FEATURES = [
    "n_stable", "valid173_ratio", "reject_rate",
    "f180_bit0", "f180_bit1", "f180_bit15", "f180_bit16",
    "f205_inc_rate",
]

TARGET_COL = "f173"
TARGET_MIN = 100.0
TARGET_MAX = 200.0
MIN_TARGET_VALID_RATIO = 0.90
BIN_COVERAGE = 0.90

# ── 模型 ────────────────────────────────────────────────────
AR_ORDER = 10
AR_ORDERS = [5, 10, 20, 30]
SEQ_LEN = HIST_BINS
RESID_CLIP_SIGMA = 5.0
SEEDS = [42, 202, 2026]
LR_GAMMA = 0.95
GRAD_CLIP = 1.0

LSTM_PARAMS = dict(
    hidden=128,
    layers=2,
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=256,
    loss="huber",
    epochs=60,
    patience=10,
)

WINSOR_Q = (0.001, 0.999)


def feature_columns() -> list[str]:
    cols = [f"{c}__{s}" for c in CONT_FIELDS for s in STATS]
    cols += QUALITY_FEATURES
    return cols


def multi_feature_columns() -> list[str]:
    return feature_columns() + [MULTI_EXTRA_FEATURE]
