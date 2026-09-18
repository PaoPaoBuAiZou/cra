"""Training-Free共用的真实窗口任务、数据读取和预测奖励。

混合训练与公共闭环复用这些能力；候选反思和经验准入由训练模块实现。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from .predictor import CandidateAction, CounterfactualPredictor, PredictionResult


@dataclass(frozen=True)
class WindowControlTask:
    """一个真实窗口任务；混合路线额外携带样本类型与本地参考标签。"""

    task_id: str
    window_context: dict[str, Any]
    # 旧版纯预测路线没有数据集标注时，按“低合格率无人工答案”处理，保持接口兼容。
    sample_kind: str = "unadjusted_low_pass"
    reference: dict[str, Any] | None = None


@dataclass(frozen=True)
class PredictiveRewardResult:
    """预测奖励、分项得分和候选/基线预测结果。"""

    total: float
    deviation_improvement: float
    std_improvement: float
    action_cost: float
    baseline_prediction: dict[str, Any]
    candidate_prediction: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "deviation_improvement": self.deviation_improvement,
            "std_improvement": self.std_improvement,
            "action_cost": self.action_cost,
            "baseline_prediction": self.baseline_prediction,
            "candidate_prediction": self.candidate_prediction,
        }


class PredictionRewardEvaluator:
    """比较“不调整”和候选动作的预测结果，计算多目标奖励。"""

    def __init__(
        self,
        training_config: dict[str, Any],
        rag_config: dict[str, Any],
        predictor: CounterfactualPredictor,
    ) -> None:
        self.config = training_config["reward"]
        self.action_constraints = rag_config["strategy"]["allowed_actions"]
        self.predictor = predictor
        self._baseline_cache: dict[str, PredictionResult] = {}
        self._cache_lock = Lock()

    def evaluate(self, strategy: dict[str, Any], task: WindowControlTask) -> PredictiveRewardResult:
        actions = [
            CandidateAction(parameter=item["parameter"], delta=float(item["delta"]))
            for item in strategy.get("actions", [])
        ] if strategy.get("decision") == "adjust" else []
        baseline = self._baseline(task)
        candidate = self.predictor.predict(task.window_context, actions)
        target = _target(task.window_context)

        raw_deviation = abs(baseline.resistance_mean - target) - abs(candidate.resistance_mean - target)
        deviation = math.tanh(raw_deviation / float(self.config["deviation_scale"]))
        if baseline.resistance_std is None or candidate.resistance_std is None:
            raise ValueError("预测模型必须同时输出吸阻标准差resistance_std")
        std = math.tanh(
            (baseline.resistance_std - candidate.resistance_std) / float(self.config["std_scale"])
        )
        action_cost = self._action_cost(actions)
        total = (
            float(self.config["deviation_improvement_weight"]) * deviation
            + float(self.config["std_improvement_weight"]) * std
            - float(self.config["action_cost_weight"]) * action_cost
        )
        return PredictiveRewardResult(
            total=round(total, 6),
            deviation_improvement=round(deviation, 6),
            std_improvement=round(std, 6),
            action_cost=round(action_cost, 6),
            baseline_prediction=_prediction_dict(baseline),
            candidate_prediction=_prediction_dict(candidate),
        )

    def _baseline(self, task: WindowControlTask) -> PredictionResult:
        with self._cache_lock:
            cached = self._baseline_cache.get(task.task_id)
        if cached is not None:
            return cached
        prediction = self.predictor.predict(task.window_context, [])
        with self._cache_lock:
            self._baseline_cache[task.task_id] = prediction
        return prediction

    def _action_cost(self, actions: list[CandidateAction]) -> float:
        if not actions:
            return 0.0
        costs = []
        for action in actions:
            constraint = self.action_constraints[action.parameter]
            maximum = max(abs(float(constraint["min_delta"])), abs(float(constraint["max_delta"])), 1e-12)
            costs.append(min(abs(action.delta) / maximum, 1.0))
        # 多动作策略应付出累加代价。旧版取平均会出现“额外增加一个小动作反而降低
        # 总动作成本”的漏洞，使奖励模型偏爱没有必要的组合调控。累加后截断到1，
        # 既惩罚复杂动作，又保持action_cost_weight的固定量纲。
        return min(sum(costs), 1.0)


def load_window_tasks(
    path: str | Path,
    selection_mode: str,
    validation_fraction: float,
    purge_gap_windows: int,
    max_train_samples: int | None,
    max_validation_samples: int | None,
) -> tuple[list[WindowControlTask], list[WindowControlTask]]:
    """按指定策略选择真实窗口，按时间切分并在边界执行purge。

    ``selection_mode``与RAG输入模式使用相同名称，保证Training-Free和微调路线
    看到的窗口范围与实际推理一致；``adjust_required``仅作为显式兼容选择保留。
    """

    contexts = [
        context for context in _read_contexts(Path(path))
        if _window_selected(context, selection_mode)
    ]
    contexts.sort(key=lambda item: str(item.get("metadata", {}).get("end_time", "")))
    if len(contexts) < 2 + purge_gap_windows:
        raise ValueError("满足状态要求的实际时序窗口不足，无法拆分训练集和验证集")
    validation_size = max(1, round(len(contexts) * validation_fraction))
    split = len(contexts) - validation_size
    train_contexts = contexts[: max(0, split - purge_gap_windows)]
    validation_contexts = contexts[split:]
    if max_train_samples is not None:
        train_contexts = train_contexts[-int(max_train_samples):]
    if max_validation_samples is not None:
        validation_contexts = validation_contexts[: int(max_validation_samples)]
    if not train_contexts or not validation_contexts:
        raise ValueError("purge和样本上限处理后训练集或验证集为空")
    return _tasks(train_contexts), _tasks(validation_contexts)


def _window_selected(context: dict[str, Any], selection_mode: str) -> bool:
    """实现训练数据选择门控，并与RAG两种输入模式保持相同语义。"""

    decision = context.get("decision", {})
    quality = context.get("quality_assessment", {})
    data_valid = decision.get("status") != "data_invalid" and quality.get("data_valid") is not False
    if selection_mode == "llm_full_judgement":
        return data_valid
    if selection_mode == "rule_pass_rate":
        if not data_valid:
            return False
        try:
            pass_rate = float(decision["pass_rate"])
            minimum = float(decision["min_pass_rate"])
        except (KeyError, TypeError, ValueError):
            return False
        return math.isfinite(pass_rate) and math.isfinite(minimum) and pass_rate < minimum
    if selection_mode == "adjust_required":
        return decision.get("status") == "adjust_required"
    raise ValueError(f"不支持的窗口选择模式: {selection_mode}")


def _tasks(contexts: list[dict[str, Any]]) -> list[WindowControlTask]:
    result = []
    for index, context in enumerate(contexts):
        metadata = context.get("metadata", {})
        task_id = f"{metadata.get('group_id','unknown')}|{metadata.get('session_id','')}|{metadata.get('window_index',index)}"
        result.append(WindowControlTask(task_id=task_id, window_context=context))
    return result


def _read_contexts(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        return payload
    raise ValueError("窗口文件必须是JSON对象、对象数组或JSONL")


def _target(context: dict[str, Any]) -> float:
    value = context.get("decision", {}).get("resistance_target")
    return float(value) if value is not None else _feature_mean(context, "resistance_target")


def _feature_mean(context: dict[str, Any], name: str) -> float:
    return float(context["case_compatible"]["before_features"][name]["mean"])


def _prediction_dict(prediction: PredictionResult) -> dict[str, Any]:
    return {
        "resistance_mean": prediction.resistance_mean,
        "resistance_std": prediction.resistance_std,
    }
