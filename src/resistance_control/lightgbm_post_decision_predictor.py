"""新LightGBM吸阻均值/标准差模型的决策后窗口反事实适配器。

外部预测项目训练的是两个独立残差模型：均值模型读取15个10秒滚动窗口，标准差
模型读取30个滚动窗口，窗口步长均为2秒。为了让两者在同一个决策后32秒终点对齐，
本适配器以决策时刻T为锚点读取[T-36s, T+32s)，构造30个窗口：

    [T-36,T-26), [T-34,T-24), ..., [T+22,T+32)

标准差模型使用全部30窗；均值模型使用最后15窗，即[T-6,T+32)覆盖范围内的窗口。
模型输出是相对最新目标历史值的残差，最终预测值等于“最新滚动指标+预测残差”。

模型训练输入是已经按烟支索引和道次拼接好的单支烟/微波CSV。本模块不在每次奖励
计算时读取并拼接大型XLSX；正式运行前应离线生成按日期、分片保存的前轨合并CSV。
"""

from __future__ import annotations

import math
import pickle
import re
import hashlib
import json
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd

from .predictor import CandidateAction, CounterfactualPredictor, PredictionResult


@dataclass(frozen=True)
class _ModelBundle:
    """一个已校验模型及其训练时固化的输入元数据。"""

    name: str
    model: Any
    selected: tuple[str, ...]
    horizon: int
    sequence_length: int
    target_statistic: str


@dataclass(frozen=True)
class _PreparedModelInputs:
    """一次候选动作对应的两个模型输入及残差还原基准。

    这里缓存的是已经完成滚动窗口统计、序列展平、差分和趋势拼接后的最终数值向量，
    而不是大型原始CSV切片。因此命中缓存后只需调用两个LightGBM模型，不再读取CSV，
    也不再重复计算30个滚动窗口的统计特征。
    """

    mean_input: np.ndarray
    current_mean: float
    std_input: np.ndarray
    current_std: float


class LightGbmPostDecisionPredictor(CounterfactualPredictor):
    """从预拼接CSV复现外部LightGBM特征工程并执行反事实预测。"""

    def __init__(self, config: dict[str, Any]) -> None:
        predictor = config["predictor"]
        model_config = predictor["models"]
        self.mean_bundle = self._load_bundle(
            "mean", Path(model_config["mean_model_path"]), "mean"
        )
        self.std_bundle = self._load_bundle(
            "std", Path(model_config["std_model_path"]), "std"
        )
        self._validate_model_contract()

        data = predictor["merged_data"]
        self.merged_root = Path(data["root"])
        self.raw_source_regex = re.compile(str(data["raw_source_filename_regex"]))
        self.merged_regex = re.compile(str(data["merged_filename_regex"]))
        self.timestamp_field = str(data.get("timestamp_field", "f3"))
        self.track_field = str(data.get("track_field", "f6"))
        self.model_tracks = tuple(int(item) for item in data.get("model_tracks", [1, 2]))
        self.supported_decision_rods = {
            int(item) for item in data.get("supported_decision_rods", [1, 2])
        }
        # 放开决策窗口道次不改变外部模型的前轨输入：仍使用同一时刻前轨合并数据。
        # 该开关只取消适用性门禁，不把3/4道静默重标为1/2道。
        self.ignore_decision_rod = bool(data.get("ignore_decision_rod", False))
        if self.model_tracks != (1, 2):
            raise ValueError("当前外部模型只在前轨1/2道数据上训练，model_tracks必须为[1,2]")
        if not self.supported_decision_rods or not self.supported_decision_rods <= {1, 2}:
            raise ValueError("supported_decision_rods只能是前轨1/2道的非空子集")

        window = predictor["window"]
        self.history_before_seconds = float(window.get("history_before_seconds", 36))
        self.post_decision_seconds = float(window.get("post_decision_seconds", 32))
        self.window_seconds = float(window.get("base_window_seconds", 10))
        self.stride_seconds = float(window.get("stride_seconds", 2))
        self.minimum_rows = int(window.get("minimum_rows_per_window", 400))
        self.gap_threshold_seconds = float(window.get("gap_threshold_seconds", 60))
        self.action_delay_seconds = float(window.get("action_delay_seconds", 0))
        if (
            self.history_before_seconds != 36
            or self.post_decision_seconds != 32
            or self.window_seconds != 10
            or self.stride_seconds != 2
        ):
            raise ValueError("当前权重接口要求决策前36秒、决策后32秒、10秒窗和2秒步长")
        self.total_windows = int(
            round(
                (self.history_before_seconds + self.post_decision_seconds - self.window_seconds)
                / self.stride_seconds
            )
        ) + 1
        if self.total_windows != 30:
            raise ValueError("当前时间范围必须恰好构造30个滚动窗口")

        self.interventions = dict(predictor["interventions"])
        self.weight_response = dict(predictor["weight_response"])
        self._validate_action_contract()

        runtime = predictor.get("runtime", {})
        self.csv_chunksize = int(runtime.get("csv_chunksize", 100_000))
        self.cache_entries = int(runtime.get("raw_cache_entries", 16))
        # 临时实验开关：只反转“动作相对不调控基线”造成的均值变化，不改变基线
        # 均值、标准差预测或动作后的模型输入。关闭后完全恢复模型原始输出方向。
        self.invert_action_mean_change = bool(
            runtime.get("invert_action_mean_change", False)
        )
        if self.csv_chunksize < 1 or self.cache_entries < 1:
            raise ValueError("csv_chunksize和raw_cache_entries必须为正整数")
        self._file_index: dict[tuple[str, int], Path] | None = None
        self._raw_cache: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()
        self._cache_lock = Lock()
        self._model_lock = Lock()

        # SQLite单文件缓存便于训练、验证和测试复用，也能保存多套数据集的结果。
        # 缓存键同时包含模型/特征配置指纹、样本身份、合并文件版本和动作内容；修改
        # 模型、响应系数或合并CSV后会自然形成新键，不会误用旧特征。
        feature_cache = runtime.get("feature_cache", {})
        self.feature_cache_enabled = bool(feature_cache.get("enabled", False))
        self.feature_cache_path = Path(
            feature_cache.get(
                "path", "data/cache/prediction/lightgbm_inputs.sqlite3"
            )
        )
        self.feature_cache_mode = str(feature_cache.get("mode", "read_write"))
        if self.feature_cache_mode not in {"read_only", "read_write"}:
            raise ValueError("runtime.feature_cache.mode只能是read_only或read_write")
        self._feature_cache_connection: sqlite3.Connection | None = None
        self._feature_cache_lock = Lock()
        self._feature_config_fingerprint = self._build_feature_config_fingerprint(
            model_config=model_config,
            window=window,
        )
        if self.feature_cache_enabled:
            self._open_feature_cache()

        # 两个模型可能选择不同统计量。这里生成原始字段最小并集，避免读取合并CSV中
        # 与推理无关的上百列。
        self.required_model_fields = self._required_raw_fields(
            self.mean_bundle.selected + self.std_bundle.selected
        )

    def predict(
        self, state: dict[str, Any], actions: list[CandidateAction]
    ) -> PredictionResult:
        """在同一真实时间片副本上应用动作并预测均值与标准差。"""

        self._validate_state(state)
        decision_time = pd.to_datetime(state["metadata"]["end_time"], errors="raise")
        prepared = self._read_prepared_inputs(state, actions)
        if prepared is None:
            if self.feature_cache_enabled and self.feature_cache_mode == "read_only":
                raise ValueError(
                    "预测特征缓存未命中且当前为read_only；请先运行"
                    "将feature_cache.mode设为read_write后重新运行以构建缓存"
                )
            prepared = self._prepare_inputs(state, actions, decision_time)
            self._write_prepared_inputs(state, actions, prepared)
        # LightGBM通常可并发predict，但第三方pickle的线程构建方式未知。小模型推理
        # 耗时远小于CSV准备，使用锁换取确定性和跨版本安全性。
        with self._model_lock:
            mean_delta = self._predict_scalar(self.mean_bundle, prepared.mean_input)
            std_delta = self._predict_scalar(self.std_bundle, prepared.std_input)
        mean = prepared.current_mean + mean_delta
        std = prepared.current_std + std_delta
        if actions and self.invert_action_mean_change:
            # 方向反转必须以同一真实窗口的不调控预测为轴：
            # adjusted = baseline - (raw_candidate - baseline)。
            # 不能简单给绝对均值乘-1，否则会把约150Pa的业务量纲破坏掉。
            baseline_prepared = self._read_prepared_inputs(state, [])
            if baseline_prepared is None:
                if self.feature_cache_enabled and self.feature_cache_mode == "read_only":
                    raise ValueError(
                        "均值方向反转需要不调控基线缓存，但当前read_only未命中；"
                        "请补齐原始预测数据和模型，并将feature_cache.mode设为read_write后重新运行"
                    )
                baseline_prepared = self._prepare_inputs(state, [], decision_time)
                self._write_prepared_inputs(state, [], baseline_prepared)
            with self._model_lock:
                baseline_delta = self._predict_scalar(
                    self.mean_bundle, baseline_prepared.mean_input
                )
            baseline_mean = baseline_prepared.current_mean + baseline_delta
            mean = baseline_mean - (mean - baseline_mean)
        if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
            raise ValueError("LightGBM预测必须返回有限均值和非负有限标准差")
        return PredictionResult(resistance_mean=float(mean), resistance_std=float(std))

    def cache_inputs(
        self,
        state: dict[str, Any],
        action_sets: list[list[CandidateAction]],
    ) -> dict[str, int]:
        """预计算或只读核验一个样本的多个动作输入，返回命中/新增计数。

        ``read_write``模式下，缺失动作会从原始时间片构造并写入；一个样本的所有动作
        连续处理时会复用内存LRU，所以大型CSV只扫描一次。``read_only``模式下只允许
        检查既有条目，任一缺失都立即报错，便于冻结后证明全量缓存仍完整且没有写入。
        """

        if not self.feature_cache_enabled:
            raise ValueError("预测配置尚未启用runtime.feature_cache.enabled")
        self._validate_state(state)
        decision = pd.to_datetime(state["metadata"]["end_time"], errors="raise")
        hit = written = 0
        for actions in action_sets:
            if self._read_prepared_inputs(state, actions) is not None:
                hit += 1
                continue
            if self.feature_cache_mode == "read_only":
                action_text = ", ".join(
                    f"{item.parameter}:{item.delta:+g}" for item in actions
                ) or "no_adjustment"
                raise ValueError(
                    "冻结缓存缺少预测特征，read_only模式禁止现场补算："
                    f"{action_text}"
                )
            prepared = self._prepare_inputs(state, actions, decision)
            self._write_prepared_inputs(state, actions, prepared)
            written += 1
        return {"cache_hits": hit, "cache_writes": written}

    def cache_summary(self) -> dict[str, Any]:
        """返回当前模型/配置版本的缓存条目数，供脚本和运行报告审计。"""

        connection = self._feature_cache_connection
        if not self.feature_cache_enabled or connection is None:
            return {"enabled": False}
        with self._feature_cache_lock:
            count = int(connection.execute(
                "SELECT COUNT(*) FROM prediction_inputs WHERE config_fingerprint=?",
                (self._feature_config_fingerprint,),
            ).fetchone()[0])
        return {
            "enabled": True,
            "path": str(self.feature_cache_path.resolve()),
            "mode": self.feature_cache_mode,
            "config_fingerprint": self._feature_config_fingerprint,
            "current_version_entries": count,
            "file_size_bytes": (
                self.feature_cache_path.stat().st_size
                if self.feature_cache_path.is_file() else 0
            ),
        }

    def _prepare_inputs(
        self,
        state: dict[str, Any],
        actions: list[CandidateAction],
        decision_time: pd.Timestamp,
    ) -> _PreparedModelInputs:
        """从一个真实时间片构造动作后的两个最终模型输入。"""

        frame = self._load_aligned_rows(state).copy(deep=True)
        self._apply_actions(frame, actions, decision_time)
        mean_input, current_mean = self._model_input(
            frame, decision_time, self.mean_bundle
        )
        std_input, current_std = self._model_input(
            frame, decision_time, self.std_bundle
        )
        return _PreparedModelInputs(mean_input, current_mean, std_input, current_std)

    def _build_feature_config_fingerprint(
        self,
        *,
        model_config: dict[str, Any],
        window: dict[str, Any],
    ) -> str:
        """计算会影响最终模型输入含义的配置指纹。

        模型文件使用路径、字节数和纳秒修改时间标识。这里不在每次启动时读取整个
        pickle计算SHA256，避免给数百MB模型增加不必要的启动开销；如果模型被替换，
        正常文件系统写入会改变大小或修改时间。
        """

        model_revisions = {}
        for name, value in sorted(model_config.items()):
            path = Path(value).resolve()
            stat = path.stat()
            model_revisions[name] = {
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        payload = {
            "schema": "lightgbm_final_inputs_v1",
            "models": model_revisions,
            "mean_selected": self.mean_bundle.selected,
            "std_selected": self.std_bundle.selected,
            "window": window,
            "interventions": self.interventions,
            # 只纳入实际重量计算使用的字段，不包含标定报告等溯源元数据。
            "weight_response": {
                key: self.weight_response[key]
                for key in (
                    "actual_weight_field",
                    "actual_weight_response_coefficient",
                    "segment_response_coefficients",
                )
            },
            "timestamp_field": self.timestamp_field,
            "track_field": self.track_field,
            "model_tracks": self.model_tracks,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def close(self) -> None:
        """运行结束或异常退出时释放缓存连接；可重复调用。"""
        with self._feature_cache_lock:
            if self._feature_cache_connection is not None:
                self._feature_cache_connection.close()
                self._feature_cache_connection = None
        self._raw_cache.clear()


    def _open_feature_cache(self) -> None:
        """打开并校验SQLite特征缓存。"""

        if self.feature_cache_mode == "read_only":
            if not self.feature_cache_path.is_file():
                raise FileNotFoundError(f"预测特征缓存不存在: {self.feature_cache_path}")
            uri = f"file:{self.feature_cache_path.resolve()}?mode=ro"
            connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.feature_cache_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.feature_cache_path, check_same_thread=False)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_inputs (
                    cache_key TEXT PRIMARY KEY,
                    config_fingerprint TEXT NOT NULL,
                    state_identity TEXT NOT NULL,
                    action_identity TEXT NOT NULL,
                    mean_features BLOB NOT NULL,
                    mean_feature_count INTEGER NOT NULL,
                    current_mean REAL NOT NULL,
                    std_features BLOB NOT NULL,
                    std_feature_count INTEGER NOT NULL,
                    current_std REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_prediction_inputs_config "
                "ON prediction_inputs(config_fingerprint)"
            )
            connection.commit()
        self._feature_cache_connection = connection

    def _cache_identity(
        self, state: dict[str, Any], actions: list[CandidateAction]
    ) -> tuple[str, str, str]:
        """生成包含数据版本的稳定缓存键及可审计身份文本。"""

        metadata = state["metadata"]
        source = Path(str(metadata["source_file"])).resolve()
        merged_revisions = []
        for path in self._resolve_merged_files(source):
            resolved = path.resolve()
            stat = resolved.stat()
            merged_revisions.append({
                "path": str(resolved),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        state_payload = {
            "source_file": str(source),
            "end_time": pd.to_datetime(metadata["end_time"], errors="raise").isoformat(),
            "rod": int(float(metadata["rod"])),
            "merged_files": merged_revisions,
        }
        action_payload = [
            {"parameter": action.parameter, "delta": float(action.delta)}
            for action in actions
        ]
        state_text = json.dumps(
            state_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        action_text = json.dumps(
            action_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(
            f"{self._feature_config_fingerprint}\n{state_text}\n{action_text}".encode(
                "utf-8"
            )
        ).hexdigest()
        return digest, state_text, action_text

    def _read_prepared_inputs(
        self, state: dict[str, Any], actions: list[CandidateAction]
    ) -> _PreparedModelInputs | None:
        """读取最终输入向量；未启用或未命中时返回None。"""

        connection = self._feature_cache_connection
        if not self.feature_cache_enabled or connection is None:
            return None
        cache_key, _, _ = self._cache_identity(state, actions)
        with self._feature_cache_lock:
            row = connection.execute(
                "SELECT mean_features, mean_feature_count, current_mean, "
                "std_features, std_feature_count, current_std "
                "FROM prediction_inputs WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        mean = np.frombuffer(row[0], dtype=np.float32).copy().reshape(1, int(row[1]))
        std = np.frombuffer(row[3], dtype=np.float32).copy().reshape(1, int(row[4]))
        expected_mean = int(getattr(self.mean_bundle.model, "n_features_in_", mean.shape[1]))
        expected_std = int(getattr(self.std_bundle.model, "n_features_in_", std.shape[1]))
        if mean.shape[1] != expected_mean or std.shape[1] != expected_std:
            raise ValueError("缓存特征维数与当前LightGBM模型不一致，请重新预计算")
        return _PreparedModelInputs(mean, float(row[2]), std, float(row[5]))

    def _write_prepared_inputs(
        self,
        state: dict[str, Any],
        actions: list[CandidateAction],
        prepared: _PreparedModelInputs,
    ) -> None:
        """以幂等方式写入一个动作的最终输入向量。"""

        connection = self._feature_cache_connection
        if (
            not self.feature_cache_enabled
            or self.feature_cache_mode != "read_write"
            or connection is None
        ):
            return
        cache_key, state_text, action_text = self._cache_identity(state, actions)
        mean = np.ascontiguousarray(prepared.mean_input, dtype=np.float32).reshape(-1)
        std = np.ascontiguousarray(prepared.std_input, dtype=np.float32).reshape(-1)
        with self._feature_cache_lock:
            connection.execute(
                """
                INSERT OR REPLACE INTO prediction_inputs (
                    cache_key, config_fingerprint, state_identity, action_identity,
                    mean_features, mean_feature_count, current_mean,
                    std_features, std_feature_count, current_std
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    self._feature_config_fingerprint,
                    state_text,
                    action_text,
                    mean.tobytes(),
                    mean.size,
                    prepared.current_mean,
                    std.tobytes(),
                    std.size,
                    prepared.current_std,
                ),
            )
            connection.commit()

    def supports(self, state: dict[str, Any]) -> tuple[bool, str]:
        """返回窗口能否由当前前轨模型评价，供数据验收工具提前筛选。"""

        try:
            self._validate_state(state)
            self._resolve_merged_files(Path(str(state["metadata"]["source_file"])))
        except Exception as error:
            return False, str(error)
        return True, "supported"

    def describe(self) -> dict[str, Any]:
        """返回不含模型对象的可审计接口摘要。"""

        return {
            "backend": "lightgbm_post_decision",
            "merged_data_root": str(self.merged_root),
            "model_tracks": list(self.model_tracks),
            "supported_decision_rods": sorted(self.supported_decision_rods),
            "ignore_decision_rod": self.ignore_decision_rod,
            "time_range": {
                "history_before_seconds": self.history_before_seconds,
                "post_decision_seconds": self.post_decision_seconds,
                "base_window_seconds": self.window_seconds,
                "stride_seconds": self.stride_seconds,
                "total_windows": self.total_windows,
            },
            "mean_model": self._bundle_description(self.mean_bundle),
            "std_model": self._bundle_description(self.std_bundle),
            "action_semantics": {
                "weight_nominal_target": "修改f63，并让f95同幅、f97～f101按系数响应；不隐含修改f64",
                "weight_internal_target": "仅按自身delta修改f64，不传播到重量响应字段",
            },
            "temporary_adjustments": {
                "invert_action_mean_change": self.invert_action_mean_change,
                "scope": "仅反转动作相对不调控基线的吸阻均值变化；不反转标准差",
            },
        }

    @staticmethod
    def _load_bundle(
        name: str, path: Path, target_statistic: str
    ) -> _ModelBundle:
        """加载可信本地pickle，并校验训练元数据没有缺失。

        pickle可执行任意Python代码，只能加载项目成员提供且来源可信的模型文件。
        """

        if not path.is_file():
            raise FileNotFoundError(f"{name}模型文件不存在: {path}")
        with path.open("rb") as handle:
            saved = pickle.load(handle)  # noqa: S301 - 本项目显式加载可信本地模型制品
        required = {"model", "selected", "horizon", "seq_len"}
        if not isinstance(saved, dict) or not required <= set(saved):
            raise ValueError(f"{name}模型pickle缺少字段: {sorted(required - set(saved or {}))}")
        selected = tuple(str(item) for item in saved["selected"])
        if not selected or len(set(selected)) != len(selected):
            raise ValueError(f"{name}模型selected为空或包含重复特征")
        model = saved["model"]
        if not callable(getattr(model, "predict", None)):
            raise ValueError(f"{name}模型对象没有predict接口")
        return _ModelBundle(
            name=name,
            model=model,
            selected=selected,
            horizon=int(saved["horizon"]),
            sequence_length=int(saved["seq_len"]),
            target_statistic=target_statistic,
        )

    def _validate_model_contract(self) -> None:
        expected = {
            "mean": {"horizon": 4, "sequence_length": 15, "features": 363},
            "std": {"horizon": 2, "sequence_length": 30, "features": 678},
        }
        for bundle in (self.mean_bundle, self.std_bundle):
            contract = expected[bundle.name]
            if bundle.horizon != contract["horizon"]:
                raise ValueError(f"{bundle.name}模型horizon应为{contract['horizon']}")
            if bundle.sequence_length != contract["sequence_length"]:
                raise ValueError(
                    f"{bundle.name}模型seq_len应为{contract['sequence_length']}"
                )
            calculated = (
                bundle.sequence_length * (len(bundle.selected) + 1)
                + 8
                + 2 * len(bundle.selected)
            )
            model_features = int(getattr(bundle.model, "n_features_in_", calculated))
            if calculated != contract["features"] or model_features != calculated:
                raise ValueError(
                    f"{bundle.name}模型输入维数不一致：元数据计算{calculated}，"
                    f"模型声明{model_features}，预期{contract['features']}"
                )

    def _validate_action_contract(self) -> None:
        if set(self.interventions) != {
            "weight_nominal_target", "weight_internal_target"
        }:
            raise ValueError("interventions必须且只能包含f63重量响应动作与f64设定动作")
        if self.interventions["weight_nominal_target"].get("device_field") != "f63":
            raise ValueError("weight_nominal_target必须映射f63")
        if self.interventions["weight_internal_target"].get("device_field") != "f64":
            raise ValueError("weight_internal_target必须映射f64")
        required = {
            "action_parameter", "linked_setpoint_fields",
            "linked_setpoint_response_coefficient", "actual_weight_field",
            "actual_weight_response_coefficient", "segment_response_coefficients",
        }
        missing = required - set(self.weight_response)
        if missing:
            raise ValueError(f"weight_response缺少字段: {sorted(missing)}")
        if self.weight_response["action_parameter"] != "weight_nominal_target":
            raise ValueError("只有f63动作允许触发重量响应链")
        if list(self.weight_response["linked_setpoint_fields"]):
            raise ValueError("当前动作语义下f63不再隐含联动f64，linked_setpoint_fields必须为空")
        if not math.isclose(
            float(self.weight_response["linked_setpoint_response_coefficient"]), 1.0
        ):
            raise ValueError("f64联动系数必须为1.0")
        if str(self.weight_response["actual_weight_field"]) != "f95":
            raise ValueError("实际重量响应字段必须为f95")
        if not math.isclose(
            float(self.weight_response["actual_weight_response_coefficient"]), 1.0
        ):
            raise ValueError("当前工艺约束要求f95响应系数为1.0")
        segment = self.weight_response["segment_response_coefficients"]
        # 响应系数按字段名应用，YAML键的排列不改变动作含义。
        if set(segment) != {"f97", "f98", "f99", "f100", "f101"}:
            raise ValueError("分段重量响应系数必须且只能包含f97～f101")
        if any(not math.isfinite(float(value)) or float(value) <= 0 for value in segment.values()):
            raise ValueError("分段重量响应系数必须都是正有限数")

    def _validate_state(self, state: dict[str, Any]) -> None:
        metadata = state.get("metadata", {})
        source = Path(str(metadata.get("source_file", "")))
        # 原始路径仅作来源标识；实际特征从预拼接CSV读取，不依赖旧机器目录。
        match = self.raw_source_regex.search(source.name)
        if not match or not {"date", "part"} <= set(match.groupdict()):
            raise ValueError("窗口metadata.source_file缺失或无法解析日期和分片号")
        if not str(metadata.get("end_time", "")).strip():
            raise ValueError("窗口缺少metadata.end_time")
        try:
            rod = int(float(metadata.get("rod")))
        except (TypeError, ValueError) as error:
            raise ValueError("窗口metadata.rod不是有效道次") from error
        if not self.ignore_decision_rod and rod not in self.supported_decision_rods:
            raise ValueError(
                f"模型只通过前轨道次{sorted(self.supported_decision_rods)}验收，当前rod={rod}"
            )

    def _load_aligned_rows(self, state: dict[str, Any]) -> pd.DataFrame:
        metadata = state["metadata"]
        source = Path(str(metadata["source_file"]))
        decision = pd.to_datetime(metadata["end_time"], errors="raise")
        key = (str(source.resolve()), decision.isoformat())
        with self._cache_lock:
            cached = self._raw_cache.get(key)
            if cached is not None:
                self._raw_cache.move_to_end(key)
                return cached.copy(deep=True)

        start = decision - timedelta(seconds=self.history_before_seconds)
        stop = decision + timedelta(seconds=self.post_decision_seconds)
        required = {
            self.timestamp_field, self.track_field, "f173", "f63", "f64", "f95",
            "f97", "f98", "f99", "f100", "f101",
        } | self.required_model_fields
        pieces: list[pd.DataFrame] = []
        for path in self._resolve_merged_files(source):
            header = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
            missing = sorted(required - set(header))
            if missing:
                raise ValueError(f"预拼接文件{path.name}缺少模型字段: {missing}")
            for chunk in pd.read_csv(
                path,
                usecols=sorted(required),
                chunksize=self.csv_chunksize,
                encoding="utf-8-sig",
                low_memory=False,
            ):
                timestamps = pd.to_datetime(chunk[self.timestamp_field], errors="coerce")
                tracks = pd.to_numeric(chunk[self.track_field], errors="coerce")
                mask = (
                    (timestamps >= start) & (timestamps < stop) & tracks.isin(self.model_tracks)
                )
                selected = chunk.loc[mask].copy()
                if not selected.empty:
                    selected["__timestamp"] = timestamps.loc[selected.index]
                    pieces.append(selected)
        frame = self._finalize_aligned_rows(pieces, decision)
        with self._cache_lock:
            self._raw_cache[key] = frame.copy(deep=True)
            self._raw_cache.move_to_end(key)
            while len(self._raw_cache) > self.cache_entries:
                self._raw_cache.popitem(last=False)
        return frame

    def preload_raw_windows(self, states: list[dict[str, Any]]) -> list[str | None]:
        """批量预热时间片，每个相关CSV只扫描一次；返回各窗口的缺失原因。

        只优化IO，不改变对齐、完整性检查或动作特征。调用方需限制批大小，
        确保整批可留在原始片段LRU中；预测输入SQLite仍由cache_inputs/predict写入。
        """
        if len(states) > self.cache_entries:
            raise ValueError('批量窗口数不能超过raw_cache_entries')
        errors: list[str | None] = [None] * len(states)
        pieces: list[list[tuple[int, pd.DataFrame]]] = [[] for _ in states]
        requests: dict[Path, list[tuple[int, int, pd.Timestamp, pd.Timestamp]]] = {}
        identities = {}
        for i, state in enumerate(states):
            try:
                self._validate_state(state)
                source = Path(str(state['metadata']['source_file']))
                decision = pd.to_datetime(state['metadata']['end_time'], errors='raise')
                key = (str(source.resolve()), decision.isoformat())
                paths = self._resolve_merged_files(source)
                identities[i] = (key, decision)
                for order, path in enumerate(paths):
                    requests.setdefault(path, []).append((
                        i, order, decision - timedelta(seconds=self.history_before_seconds),
                        decision + timedelta(seconds=self.post_decision_seconds)))
            except (ValueError, FileNotFoundError) as error:
                errors[i] = str(error)
        required = {
            self.timestamp_field, self.track_field, 'f173', 'f63', 'f64', 'f95',
            'f97', 'f98', 'f99', 'f100', 'f101',
        } | self.required_model_fields
        # 每个窗口独立保留分片顺序，时间戳相同的合法烟支记录不会被重排或去重。
        for path, windows in requests.items():
            header = set(pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns)
            missing = sorted(required - header)
            if missing:
                for i, _, _, _ in windows:
                    errors[i] = f'预拼接文件{path.name}缺少模型字段: {missing}'
                continue
            for chunk in pd.read_csv(path, usecols=sorted(required), chunksize=self.csv_chunksize,
                                     encoding='utf-8-sig', low_memory=False):
                timestamps = pd.to_datetime(chunk[self.timestamp_field], errors='coerce')
                tracks = pd.to_numeric(chunk[self.track_field], errors='coerce').isin(self.model_tracks)
                for i, order, start, stop in windows:
                    if errors[i] is not None:
                        continue
                    mask = (timestamps >= start) & (timestamps < stop) & tracks
                    selected = chunk.loc[mask].copy()
                    if not selected.empty:
                        selected['__timestamp'] = timestamps.loc[selected.index]
                        pieces[i].append((order, selected))
        for i, (key, decision) in identities.items():
            if errors[i] is not None:
                continue
            try:
                ordered = [frame for _, frame in sorted(pieces[i], key=lambda item: item[0])]
                frame = self._finalize_aligned_rows(ordered, decision)
                with self._cache_lock:
                    self._raw_cache[key] = frame
                    self._raw_cache.move_to_end(key)
                    while len(self._raw_cache) > self.cache_entries:
                        self._raw_cache.popitem(last=False)
            except ValueError as error:
                errors[i] = str(error)
        return errors

    def _finalize_aligned_rows(self, pieces: list[pd.DataFrame], decision: pd.Timestamp) -> pd.DataFrame:
        start = decision - timedelta(seconds=self.history_before_seconds)
        stop = decision + timedelta(seconds=self.post_decision_seconds)
        if not pieces:
            raise ValueError("预拼接数据中没有覆盖决策前36秒至决策后32秒的前轨记录")
        # 高速生产数据可能合法地具有相同毫秒、相同道次的多条烟支记录；按时间
        # 去重会悄悄改变滚动均值和标准差。正常分片不重叠，因此仅稳定排序。
        frame = pd.concat(pieces, ignore_index=True).sort_values(
            "__timestamp", kind="stable"
        ).reset_index(drop=True)
        earliest, latest = frame["__timestamp"].min(), frame["__timestamp"].max()
        tolerance = timedelta(seconds=self.stride_seconds)
        if earliest > start + tolerance or latest < stop - tolerance:
            raise ValueError(
                f"预拼接数据时间覆盖不足：需要[{start},{stop})，实际[{earliest},{latest}]"
            )
        gaps = frame["__timestamp"].diff().dt.total_seconds().dropna()
        if len(gaps) and float(gaps.max()) > self.gap_threshold_seconds:
            raise ValueError("模型输入时间范围跨越生产间断，不能构造连续序列")
        frame.attrs["range_start"] = start
        frame.attrs["decision_time"] = decision
        return frame

    def _resolve_merged_files(self, raw_source: Path) -> list[Path]:
        match = self.raw_source_regex.search(raw_source.name)
        if not match or not {"date", "part"} <= set(match.groupdict()):
            raise ValueError(f"无法从原始文件名解析日期和分片号: {raw_source.name}")
        date, part = match.group("date"), int(match.group("part"))
        index = self._merged_file_index()
        exact = index.get((date, part))
        if exact is None:
            raise FileNotFoundError(
                f"找不到{date}第{part}分片的预拼接前轨CSV；请检查merged_data.root和文件名"
            )
        # 同时查看相邻分片，允许决策时刻靠近CSV边界时取得前36秒或后32秒数据。
        candidates = [index[key] for key in ((date, part - 1), (date, part), (date, part + 1))
                      if key in index]
        return candidates

    def _merged_file_index(self) -> dict[tuple[str, int], Path]:
        with self._cache_lock:
            if self._file_index is not None:
                return self._file_index
        if not self.merged_root.is_dir():
            raise FileNotFoundError(f"预拼接数据目录不存在: {self.merged_root}")
        index: dict[tuple[str, int], Path] = {}
        for path in sorted(self.merged_root.rglob("*.csv")):
            match = self.merged_regex.search(path.name)
            if not match or not {"date", "part"} <= set(match.groupdict()):
                continue
            key = (match.group("date"), int(match.group("part")))
            if key in index:
                raise ValueError(f"预拼接数据存在重复日期/分片{key}: {index[key]}和{path}")
            index[key] = path
        if not index:
            raise FileNotFoundError("merged_data.root下没有符合merged_filename_regex的CSV")
        with self._cache_lock:
            self._file_index = index
        return index

    def _apply_actions(
        self, frame: pd.DataFrame, actions: list[CandidateAction], decision: pd.Timestamp
    ) -> None:
        if len(actions) > 2:
            raise ValueError("预测器一次最多接受一个f63动作和一个f64动作")
        if not actions:
            return
        by_parameter = {action.parameter: action for action in actions}
        if len(by_parameter) != len(actions):
            raise ValueError("预测动作中同一参数不能重复出现")
        if set(by_parameter) - set(self.interventions):
            raise ValueError(f"预测器不支持动作参数: {sorted(set(by_parameter) - set(self.interventions))}")
        effective = decision + timedelta(seconds=self.action_delay_seconds)
        mask = frame["__timestamp"] >= effective
        for parameter, action in by_parameter.items():
            delta = float(action.delta)
            if not math.isfinite(delta) or abs(delta) < 1e-12:
                raise ValueError("动作delta必须是非零有限数")
            field = str(self.interventions[parameter]["device_field"])
            frame.loc[mask, field] = self._numeric(frame.loc[mask, field], field) + delta

        # f64只修改自身；f95及五段重量只响应f63。组合动作中二者的方向和幅度
        # 完全独立；上层动作目录可以进一步屏蔽缺少人工证据的组合，但不会改变
        # 预测器对任意合法f63/f64组合的反事实计算方式。
        f63_action = by_parameter.get("weight_nominal_target")
        if f63_action is None:
            return
        delta = float(f63_action.delta)
        actual = str(self.weight_response["actual_weight_field"])
        actual_coefficient = float(self.weight_response["actual_weight_response_coefficient"])
        frame.loc[mask, actual] = (
            self._numeric(frame.loc[mask, actual], actual) + delta * actual_coefficient
        )
        for segment, coefficient in self.weight_response["segment_response_coefficients"].items():
            frame.loc[mask, segment] = (
                self._numeric(frame.loc[mask, segment], segment) + delta * float(coefficient)
            )

    def _model_input(
        self, frame: pd.DataFrame, decision: pd.Timestamp, bundle: _ModelBundle
    ) -> tuple[np.ndarray, float]:
        rows: list[list[float]] = []
        targets: list[float] = []
        first = decision - timedelta(seconds=self.history_before_seconds)
        for index in range(self.total_windows):
            left = first + timedelta(seconds=index * self.stride_seconds)
            right = left + timedelta(seconds=self.window_seconds)
            window = frame.loc[
                (frame["__timestamp"] >= left) & (frame["__timestamp"] < right)
            ]
            if len(window) < self.minimum_rows:
                raise ValueError(
                    f"第{index + 1}个模型窗口只有{len(window)}行，小于{self.minimum_rows}"
                )
            rows.append([self._feature(window, name) for name in bundle.selected])
            resistance = self._numeric(window["f173"], "f173").to_numpy(dtype=float)
            resistance = resistance[resistance > 0]
            if not len(resistance):
                raise ValueError(f"第{index + 1}个模型窗口没有有效正吸阻值")
            targets.append(
                float(np.mean(resistance))
                if bundle.target_statistic == "mean"
                else float(np.std(resistance, ddof=0))
            )

        length = bundle.sequence_length
        sensor = np.asarray(rows[-length:], dtype=np.float32)
        target = np.asarray(targets[-length:], dtype=np.float32)
        sequence = np.column_stack([sensor, target])[None, :, :]
        features = self._sequence_features(sequence, len(bundle.selected))
        expected = int(getattr(bundle.model, "n_features_in_", features.shape[1]))
        if features.shape != (1, expected):
            raise ValueError(
                f"{bundle.name}模型输入形状错误：得到{features.shape}，预期(1,{expected})"
            )
        if not np.isfinite(features).all():
            raise ValueError(f"{bundle.name}模型输入包含NaN或Inf")
        return features, float(target[-1])

    def _feature(self, window: pd.DataFrame, name: str) -> float:
        if name.startswith("dens_prof_"):
            return self._profile_feature(window, "Density", name.removeprefix("dens_prof_"))
        if name.startswith("moist_prof_"):
            return self._profile_feature(window, "Moisture", name.removeprefix("moist_prof_"))
        if name.endswith("_mean"):
            field = name[:-5]
            return float(np.mean(self._numeric(window[field], field)))
        if name.endswith("_std"):
            field = name[:-4]
            return float(np.std(self._numeric(window[field], field), ddof=0))
        raise ValueError(f"不支持的外部模型基础特征: {name}")

    def _profile_feature(self, window: pd.DataFrame, prefix: str, statistic: str) -> float:
        fields = [f"{prefix}_{index}" for index in range(1, 33)]
        profile = np.asarray(
            [float(np.mean(self._numeric(window[field], field))) for field in fields],
            dtype=float,
        )
        functions = {
            "mean": lambda: float(np.mean(profile)),
            "std": lambda: float(np.std(profile, ddof=0)),
            "slope": lambda: float(np.polyfit(np.arange(32), profile, 1)[0]),
            "asym": lambda: float(np.mean(profile[:16]) - np.mean(profile[16:])),
        }
        if statistic not in functions:
            raise ValueError(f"不支持的剖面统计量: {prefix}.{statistic}")
        return functions[statistic]()

    @staticmethod
    def _sequence_features(sequence: np.ndarray, sensor_count: int) -> np.ndarray:
        """逐项复现外部项目src/sequences.py的展平、差分和趋势顺序。"""

        sample_count, _, _ = sequence.shape
        target = sequence[:, :, -1]
        sensors = sequence[:, :, :sensor_count]
        flat = sequence.reshape(sample_count, -1)
        slopes = np.column_stack([
            target[:, -1] - target[:, -(lag + 1)]
            for lag in [1, 2, 3, 4, 5, 8, 10]
        ])
        acceleration = (target[:, -1] - 2 * target[:, -2] + target[:, -3])[:, None]
        trend_long = sensors[:, -1, :] - sensors[:, 0, :]
        trend_short = sensors[:, -1, :] - sensors[:, -5, :]
        return np.hstack([flat, slopes, acceleration, trend_long, trend_short])

    @staticmethod
    def _predict_scalar(bundle: _ModelBundle, features: np.ndarray) -> float:
        raw = np.asarray(bundle.model.predict(features)).reshape(-1)
        if raw.size != 1 or not math.isfinite(float(raw[0])):
            raise ValueError(f"{bundle.name}模型predict必须返回一个有限标量")
        return float(raw[0])

    @staticmethod
    def _numeric(series: pd.Series, field: str) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"模型字段{field}包含缺失或非有限数值")
        return values

    @staticmethod
    def _required_raw_fields(selected: tuple[str, ...]) -> set[str]:
        fields: set[str] = set()
        for name in selected:
            if name.startswith("dens_prof_"):
                fields.update(f"Density_{index}" for index in range(1, 33))
            elif name.startswith("moist_prof_"):
                fields.update(f"Moisture_{index}" for index in range(1, 33))
            elif name.endswith("_mean"):
                fields.add(name[:-5])
            elif name.endswith("_std"):
                fields.add(name[:-4])
            else:
                raise ValueError(f"无法从模型特征名解析原始字段: {name}")
        return fields

    @staticmethod
    def _bundle_description(bundle: _ModelBundle) -> dict[str, Any]:
        return {
            "horizon": bundle.horizon,
            "sequence_length": bundle.sequence_length,
            "selected_feature_count": len(bundle.selected),
            "selected_features": list(bundle.selected),
            "expanded_feature_count": int(
                getattr(bundle.model, "n_features_in_", 0)
            ),
        }
