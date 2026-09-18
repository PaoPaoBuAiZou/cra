"""基于当前窗口的结构化案例相似检索与经验条件检索。"""

from __future__ import annotations

import json
import math
from typing import Any

from .case_action_projection import project_case_actions
from .knowledge_base import KnowledgeBase, POSITIVE_LABELS


class RagRetriever:
    """从SQLite检索成功案例和适用经验。"""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        config: dict[str, Any],
        experience_version_id: int | None = None,
    ) -> None:
        self.knowledge_base = knowledge_base
        self.config = config["retrieval"]
        self.allowed_actions = set(config["strategy"]["allowed_actions"])
        # None表示读取当前活动experiences表；指定版本用于离线评估候选快照，
        # 不会提前污染运行时经验库。
        self.experience_version_id = experience_version_id

    def retrieve(self, window_context: dict[str, Any]) -> dict[str, Any]:
        """为一个第一阶段窗口构造完整RAG召回结果。"""

        query_features = _before_features(window_context)
        with self.knowledge_base.connect() as connection:
            case_rows = connection.execute("SELECT * FROM cases").fetchall()
            if self.experience_version_id is None:
                experience_rows = connection.execute(
                    "SELECT * FROM experiences WHERE status='published'"
                ).fetchall()
            else:
                snapshots = connection.execute(
                    "SELECT payload_json FROM experience_version_items WHERE version_id=?",
                    (self.experience_version_id,),
                ).fetchall()
                experience_rows = [json.loads(item["payload_json"]) for item in snapshots]

        scored_cases: list[dict[str, Any]] = []
        incompatible_reasons: dict[str, int] = {}
        scope_excluded = 0
        for row in case_rows:
            allowed_ids = self.config.get("allowed_case_external_ids")
            if allowed_ids is not None and str(row["external_id"]) not in allowed_ids:
                scope_excluded += 1
                continue
            if str(row["external_id"]) in self.config.get("excluded_case_external_ids", []):
                scope_excluded += 1
                continue
            scored = self._score_case(row, query_features)
            projected, projection = project_case_actions(
                scored["action"], self.config.get("case_action_policy")
            )
            if projected is None:
                reason = str(projection["reason"])
                incompatible_reasons[reason] = incompatible_reasons.get(reason, 0) + 1
                continue
            # ``action``是允许大模型类比的当前决策动作；完整历史动作仍保留在
            # ``historical_actions``，只用于审计，不应被模型误当成可直接输出动作。
            scored["historical_actions"] = scored["action"]
            scored["action"] = projected
            scored["action_projection"] = projection
            scored_cases.append(scored)
        minimum_score = float(self.config["minimum_similarity_score"])
        minimum_matches = int(self.config.get("minimum_matched_statistics", 1))
        eligible_positive = [
            case
            for case in scored_cases
            if case["effect_label"] in POSITIVE_LABELS
            and case["similarity_score"] >= minimum_score
            and case["matched_statistic_count"] >= minimum_matches
        ]
        positive = sorted(
            eligible_positive,
            key=lambda item: item["similarity_score"],
            reverse=True,
        )[: int(self.config["positive_case_top_k"])]
        experiences, excluded_experiences, excluded_principles = self._retrieve_experiences(
            experience_rows, query_features, window_context
        )
        # 诊断信息不会发送给大模型，但retrieve命令会打印它，便于区分“知识库为空”
        # 与“存在案例但全部低于相似度/覆盖度门槛”。
        return {
            "case_retrieval_summary": {
                "stored_cases": len(case_rows),
                "evaluated_cases": len(scored_cases),
                "action_compatible_cases": len(scored_cases),
                "excluded_action_incompatible_cases": len(case_rows) - scope_excluded - len(scored_cases),
                "excluded_outside_case_scope": scope_excluded,
                "action_incompatibility_reasons": incompatible_reasons,
                "minimum_similarity_score": minimum_score,
                "minimum_matched_statistics": minimum_matches,
                "qualified_cases": len(eligible_positive),
                "returned_cases": len(positive),
                "machine_and_rod_ignored": True,
            },
            "positive_cases": positive,
            "experiences": experiences,
            "experience_retrieval_summary": {
                "stored_experiences": len(experience_rows),
                "excluded_action_incompatible_experiences": excluded_experiences,
                # 无动作的通用原则已作为机理知识固定注入Prompt，不在经验字段重复。
                "excluded_non_actionable_principles": excluded_principles,
                "returned_experiences": len(experiences),
            },
        }

    def _score_case(
        self,
        row: Any,
        query_features: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """计算均值、标准差和趋势的加权距离，不使用机台或道次信息。"""

        case_features = json.loads(row["before_json"])
        weighted_distance = 0.0
        total_weight = 0.0
        matched_feature_names: set[str] = set()
        matched_statistics = 0
        contributions: list[dict[str, Any]] = []
        for feature, statistic_definitions in self.config["numeric_features"].items():
            for statistic, definition in statistic_definitions.items():
                query_value = _statistic(query_features, feature, statistic)
                case_value = _statistic(case_features, feature, statistic)
                if query_value is None or case_value is None:
                    continue
                weight = float(definition["weight"])
                scale = float(definition["scale"])
                normalized = min(abs(query_value - case_value) / scale, 3.0)
                weighted_distance += weight * normalized
                total_weight += weight
                matched_feature_names.add(feature)
                matched_statistics += 1
                contributions.append(
                    {
                        "feature": feature,
                        "statistic": statistic,
                        "query": query_value,
                        "case": case_value,
                        "absolute_difference": abs(query_value - case_value),
                        "scale": scale,
                        "weight": weight,
                        "normalized_difference": normalized,
                        "weighted_difference": weight * normalized,
                    }
                )

        mean_distance = weighted_distance / total_weight if total_weight else 3.0
        score = math.exp(-mean_distance)
        closest = sorted(contributions, key=lambda item: item["normalized_difference"])[:6]
        largest = sorted(
            contributions, key=lambda item: item["weighted_difference"], reverse=True
        )[:6]

        return {
            "case_id": int(row["id"]),
            "external_id": row["external_id"],
            "similarity_score": round(score, 6),
            "mean_weighted_distance": round(mean_distance, 6),
            "matched_feature_count": len(matched_feature_names),
            "matched_statistic_count": matched_statistics,
            "effect_label": row["effect_label"],
            "context": json.loads(row["context_json"]),
            "before_features": _compact_features(case_features),
            "action": json.loads(row["action_json"]),
            "effect": json.loads(row["effect_json"]),
            "description": row["description"],
            "closest_statistic_differences": closest,
            "largest_statistic_differences": largest,
        }

    def _retrieve_experiences(
        self,
        rows: list[Any],
        query_features: dict[str, dict[str, Any]],
        window_context: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], int, int]:
        """按结构化适用条件过滤，再按类型、置信度和支持度排序。

        旧经验通常只有resistance_direction，仍保持兼容；二次凝练经验还可包含吸阻
        绝对偏差、合格率和其他变量统计边界。只要所需统计量缺失或超出边界，就不把
        该经验发送给决策大模型，避免自然语言中的适用条件形同虚设。
        """

        direction = _resistance_direction(query_features)
        accepted_types = set(self.config.get("accepted_experience_types", ["recommended", "principle"]))
        # 某些离线实验必须排除由完整案例库归纳的经验。例如验证案例已经留出时，
        # 若仍使用全库派生经验，验证动作可能间接泄漏进提示词。默认空集合保持原有
        # 在线RAG行为；实验路线可在配置副本中按source精确排除。
        excluded_sources = set(self.config.get("excluded_experience_sources", []))
        results: list[dict[str, Any]] = []
        excluded_action_incompatible = 0
        excluded_non_actionable_principles = 0
        for row in rows:
            if row["experience_type"] not in accepted_types:
                continue
            if str(row["source"]) in excluded_sources:
                continue
            action_guidance = json.loads(row["action_guidance_json"])
            if (
                bool(self.config.get("exclude_non_actionable_principles", False))
                and row["experience_type"] == "principle"
                and not action_guidance
            ):
                # 这类条目只解释一般原理，没有可执行动作边界。新版将其转写为
                # mechanism.knowledge；继续作为经验发送会重复占用上下文并混淆语义。
                excluded_non_actionable_principles += 1
                continue
            # 通用原则允许没有动作指导；只要经验明确推荐了动作，其所有参数就
            # 必须仍在当前白名单中。这样旧版本快照中的f64经验也不会重新泄漏。
            if action_guidance and any(
                str(item.get("parameter", "")) not in self.allowed_actions
                for item in action_guidance if isinstance(item, dict)
            ):
                excluded_action_incompatible += 1
                continue
            conditions = json.loads(row["conditions_json"])
            required_direction = conditions.get("resistance_direction")
            if required_direction not in {None, "any", direction}:
                continue
            if not _experience_conditions_match(
                conditions, query_features, window_context
            ):
                continue
            # 方向完全匹配或具有已命中的结构化数值边界时优先。过去只有
            # resistance_direction会提高排序分，导致“高合格率且均值接近目标”这类
            # 更精确的保护经验反而排在无条件通用原则之后，可能无法进入top-k。
            # 未知自然语言条件仍不会加分，避免未执行的条件制造虚假精确性。
            condition_score = (
                1.0
                if required_direction == direction
                or _has_active_structured_conditions(conditions)
                else 0.35
            )
            support_score = min(math.log1p(int(row["support_count"])) / math.log(31), 1.0)
            score = condition_score + 0.5 * float(row["confidence"]) + 0.25 * support_score
            results.append(
                {
                    "experience_id": int(row["id"]),
                    "score": round(score, 6),
                    "type": row["experience_type"],
                    "rule": row["rule"],
                    "conditions": conditions,
                    "action_guidance": action_guidance,
                    "evidence": json.loads(row["evidence_json"]),
                    "support_count": int(row["support_count"]),
                    "success_count": int(row["success_count"]),
                    "confidence": float(row["confidence"]),
                    "version": int(row["version"]),
                    "source": str(row["source"]),
                }
            )
        selected = sorted(results, key=lambda item: item["score"], reverse=True)[
            : int(self.config["experience_top_k"])
        ]
        return (
            selected,
            excluded_action_incompatible,
            excluded_non_actionable_principles,
        )


def validate_experience_conditions(conditions: dict[str, Any]) -> None:
    """阻止可入库但永远无法命中的畸形数值条件。"""
    if not isinstance(conditions, dict):
        raise ValueError("经验conditions必须为对象")
    def check(bounds):
        if not isinstance(bounds, dict) or set(bounds) - {"min", "max"}:
            raise ValueError("经验数值边界必须为min/max对象")
        values = [value for value in bounds.values() if value is not None]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("经验数值边界必须为有限数")
        if bounds.get("min") is not None and bounds.get("max") is not None and bounds["min"] > bounds["max"]:
            raise ValueError("经验边界min不能大于max")
    for key in ("absolute_mean_deviation", "pass_rate"):
        if key in conditions:
            check(conditions[key])
    features = conditions.get("feature_bounds", {})
    if not isinstance(features, dict):
        raise ValueError("feature_bounds必须为变量→统计量→min/max对象")
    for statistics in features.values():
        if not isinstance(statistics, dict):
            raise ValueError("feature_bounds必须为变量→统计量→min/max对象，不能使用扁平键值")
        for bounds in statistics.values():
            check(bounds)


def _experience_conditions_match(
    conditions: dict[str, Any],
    query_features: dict[str, dict[str, Any]],
    window_context: dict[str, Any],
) -> bool:
    """判断窗口是否满足凝练经验的结构化数值边界。

    支持的固定决策边界是吸阻绝对偏差和逐支合格率；``feature_bounds``为以后把水分、
    风压、重量稳定性等统计条件正式标定后预留的通用接口。未知字段不会被当作硬条件，
    它们仍作为自然语言证据交给大模型，避免未经标定就错误过滤经验。
    """

    resistance = _mean(query_features, "resistance")
    target = _mean(query_features, "resistance_target")
    deviation = (
        abs(resistance - target)
        if resistance is not None and target is not None else None
    )
    if not _matches_bounds(deviation, conditions.get("absolute_mean_deviation")):
        return False

    decision = window_context.get("decision", {})
    pass_rate: float | None
    try:
        pass_rate = float(decision.get("pass_rate"))
        if not math.isfinite(pass_rate):
            pass_rate = None
    except (TypeError, ValueError):
        pass_rate = None
    if not _matches_bounds(pass_rate, conditions.get("pass_rate")):
        return False

    feature_bounds = conditions.get("feature_bounds", {})
    if not isinstance(feature_bounds, dict):
        return False
    for feature, statistics in feature_bounds.items():
        if not isinstance(statistics, dict):
            return False
        for statistic, bounds in statistics.items():
            if not _matches_bounds(
                _statistic(query_features, str(feature), str(statistic)), bounds
            ):
                return False
    return True


def _has_active_structured_conditions(conditions: dict[str, Any]) -> bool:
    """判断经验是否包含检索器真正执行的数值边界。

    只有吸阻绝对偏差、合格率和变量统计边界会在匹配函数中实际校验，因此排序加分
    也只认可这些字段。空字典或只有自然语言扩展字段的经验仍按通用原则处理。
    """

    for name in ("absolute_mean_deviation", "pass_rate"):
        bounds = conditions.get(name)
        if isinstance(bounds, dict) and any(
            bounds.get(key) is not None for key in ("min", "max")
        ):
            return True
    feature_bounds = conditions.get("feature_bounds")
    return isinstance(feature_bounds, dict) and bool(feature_bounds)


def _matches_bounds(value: float | None, bounds: Any) -> bool:
    """空边界表示不限制；存在边界但窗口值缺失时采用保守的不匹配策略。"""

    if bounds is None:
        return True
    if not isinstance(bounds, dict):
        return False
    active = {key: bounds.get(key) for key in ("min", "max") if bounds.get(key) is not None}
    if not active:
        return True
    if value is None or not math.isfinite(value):
        return False
    try:
        if "min" in active and value < float(active["min"]):
            return False
        if "max" in active and value > float(active["max"]):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _before_features(context: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """兼容读取完整窗口对象或单独case_compatible对象。"""

    if "case_compatible" in context:
        return context["case_compatible"]["before_features"]
    if "before_features" in context:
        return context["before_features"]
    raise ValueError("输入缺少case_compatible.before_features，无法进行案例相似检索")


def _statistic(features: dict[str, Any], name: str, statistic: str) -> float | None:
    """读取某变量的指定统计量，并把缺失、非法或无穷值统一视为不可比较。"""

    try:
        value = features[name][statistic]
        result = float(value)
        return result if math.isfinite(result) else None
    except (KeyError, TypeError, ValueError):
        return None


def _mean(features: dict[str, Any], name: str) -> float | None:
    """经验方向判断仍使用吸阻与目标的均值。"""

    return _statistic(features, name, "mean")


def _resistance_direction(features: dict[str, Any]) -> str:
    resistance = _mean(features, "resistance")
    target = _mean(features, "resistance_target")
    if resistance is None or target is None:
        return "unknown"
    return "high" if resistance > target else "low"


def _compact_features(features: dict[str, Any]) -> dict[str, Any]:
    """案例送入提示词时保留检索核心统计量和样本数，控制上下文长度。"""

    return {
        name: {
            key: stats.get(key)
            for key in ("mean", "std", "normalized_slope", "count")
            if key in stats
        }
        for name, stats in features.items()
    }
