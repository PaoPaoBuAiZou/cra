"""训练共用标签、参考评分和案例隔离；不包含旧训练流程。"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .case_action_projection import project_case_actions
from .knowledge_base import KnowledgeBase
from .retrieval import RagRetriever


@dataclass(frozen=True)
class ReferenceFeedbackTask:
    """一个完整窗口及其仅供本地评分使用的参考标签。"""

    task_id: str
    sample_kind: str
    window_context: dict[str, Any]
    reference: dict[str, Any]


class ReferenceRewardEvaluator:
    """计算策略与参考决策/人工有效动作的一致性奖励。"""

    def __init__(self, config: dict[str, Any], rag_config: dict[str, Any]) -> None:
        self.config = config["reward"]
        self.allowed = rag_config["strategy"]["allowed_actions"]

    def invalid(self, error: str) -> dict[str, Any]:
        """无效JSON、API异常或越界动作统一得到可审计的低奖励。"""

        return {
            "total": float(self.config.get("invalid_strategy_reward", 0.0)),
            "valid": False,
            "decision_correct": False,
            "parameter_f1": 0.0,
            "direction_accuracy": 0.0,
            "magnitude_score": 0.0,
            "error": error,
        }

    def evaluate(self, strategy: dict[str, Any], task: ReferenceFeedbackTask) -> dict[str, Any]:
        """高合格率评价不调节；人工案例评价决策、参数、方向和幅度。"""

        expected_decision = str(task.reference["decision"])
        decision_correct = strategy.get("decision") == expected_decision
        if task.sample_kind == "unadjusted_high_pass":
            # no_adjustment是该类样本唯一参考；合法但主动调控的策略不应通过参数
            # 层面的部分得分掩盖错误决策。
            total = 1.0 if decision_correct and strategy.get("actions") == [] else 0.0
            return {
                "total": total,
                "valid": True,
                "decision_correct": bool(total == 1.0),
                "parameter_f1": None,
                "direction_accuracy": None,
                "magnitude_score": None,
                "error": None,
            }

        expected = {
            str(action["parameter"]): action for action in task.reference.get("actions", [])
        }
        predicted = {
            str(action["parameter"]): action for action in strategy.get("actions", [])
        }
        common = set(expected) & set(predicted)
        precision = len(common) / len(predicted) if predicted else 0.0
        recall = len(common) / len(expected) if expected else 0.0
        parameter_f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        direction_scores = [
            float(math.copysign(1, float(predicted[name]["delta"])) ==
                  math.copysign(1, float(expected[name]["delta"])))
            for name in common
        ]
        direction_accuracy = (
            sum(direction_scores) / len(direction_scores) if direction_scores else 0.0
        )
        tolerance_steps = float(self.config.get("magnitude_tolerance_steps", 2.0))
        magnitude_scores: list[float] = []
        for name in common:
            step = float(self.allowed[name]["step"])
            tolerance = max(step * tolerance_steps, step)
            error = abs(float(predicted[name]["delta"]) - float(expected[name]["delta"]))
            magnitude_scores.append(max(0.0, 1.0 - error / tolerance))
        magnitude_score = (
            sum(magnitude_scores) / len(magnitude_scores) if magnitude_scores else 0.0
        )
        weights = self.config
        weight_sum = sum(float(weights[name]) for name in (
            "decision_weight", "parameter_weight", "direction_weight", "magnitude_weight"
        ))
        total = (
            float(weights["decision_weight"]) * float(decision_correct)
            + float(weights["parameter_weight"]) * parameter_f1
            + float(weights["direction_weight"]) * direction_accuracy
            + float(weights["magnitude_weight"]) * magnitude_score
        ) / weight_sum
        return {
            "total": total,
            "valid": True,
            "decision_correct": decision_correct,
            "parameter_f1": parameter_f1,
            "direction_accuracy": direction_accuracy,
            "magnitude_score": magnitude_score,
            "error": None,
        }


class _TrainingCaseScopedRetriever:
    """只允许检索训练集人工案例，并排除当前样本自身。"""

    def __init__(
        self,
        kb: KnowledgeBase,
        rag_config: dict[str, Any],
        version_id: int,
        allowed_external_ids: set[str],
        excluded_external_id: str | None,
    ) -> None:
        config = deepcopy(rag_config)
        formal_top_k = int(config["retrieval"]["positive_case_top_k"])
        config["retrieval"]["positive_case_top_k"] = max(
            formal_top_k, len(allowed_external_ids) + 1
        )
        # 全库派生经验由42条案例生成，其中包含验证案例；参考反馈路线必须排除它，
        # 只保留外部通用原则和本路线经离线准入形成的经验。
        config["retrieval"]["excluded_experience_sources"] = ["derived_from_cases"]
        # 在排序截断之前限制训练案例范围；否则测试案例占据前K名时会漏掉可用训练案例。
        config["retrieval"]["allowed_case_external_ids"] = sorted(allowed_external_ids)
        config["retrieval"]["excluded_case_external_ids"] = [excluded_external_id] if excluded_external_id else []
        self.inner = RagRetriever(kb, config, experience_version_id=version_id)
        self.allowed = allowed_external_ids
        self.excluded = excluded_external_id
        self.formal_top_k = formal_top_k

    def retrieve(self, window_context: dict[str, Any]) -> dict[str, Any]:
        result = self.inner.retrieve(window_context)
        result["positive_cases"] = [
            item for item in result["positive_cases"]
            if str(item.get("external_id", "")) in self.allowed
            and str(item.get("external_id", "")) != self.excluded
        ][: self.formal_top_k]
        summary = result["case_retrieval_summary"]
        summary["case_scope"] = "training_manual_cases_only"
        summary["returned_cases"] = len(result["positive_cases"])
        return result


def project_manual_reference_to_current_action(record: dict[str, Any]) -> dict[str, Any] | None:
    """把历史重量动作规范化到当前f63/f64二维动作空间。

    当前二维动作空间可直接表达f63和f64各自的方向与幅度，因此同步、不同幅、反方向
    和纯f64案例都保留原始动作。只有包含白名单外动作或动作结构非法时才返回None。
    原始案例文件始终不修改。
    """

    annotation = record.get("dataset_annotation", {})
    if annotation.get("sample_kind") != "manual_adjustment":
        return record
    reference = annotation.get("reference", {})
    actions = reference.get("actions", [])
    if not isinstance(actions, list):
        return None
    supported_actions = [
        action for action in actions
        if action.get("parameter") in {
            "weight_nominal_target", "weight_internal_target"
        }
        or action.get("device_field") in {"f63", "f64"}
    ]
    if not supported_actions or len(supported_actions) != len(actions):
        return None
    # 二维动作空间可直接表达原始f63/f64组合，不再要求同幅，也不再删除f64。
    decision_actions, projection = project_case_actions(
        supported_actions, {"enabled": False}
    )
    if decision_actions is None:
        return None
    result = deepcopy(record)
    projected = result["dataset_annotation"]["reference"]
    projected["historical_actions"] = deepcopy(actions)
    projected["actions"] = deepcopy(decision_actions)
    projected["action_projection"] = projection
    return result
