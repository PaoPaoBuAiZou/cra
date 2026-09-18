"""按监督来源路由的动作奖励、预测奖励及完整动作匹配评测。

本模块不改变LLM权重。Training-Free最大化reward，同时记录loss=1-reward。
人工有效窗口直接以工程师真实动作计分，预测只作诊断；无人工需要调控窗口使用
检索案例与预测质量加权；不需要调控窗口严格以空动作标签计分。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .hybrid_training_free import HybridRewardEvaluator, HybridRewardResult
from .sample_labels import SOURCE_TO_CLASS, CLASS_NAMES, sample_source


def validate_weighted_reward(config: dict[str, Any]) -> None:
    """调用API前检查评分量纲和权重；不允许NaN悄悄通过比较。"""

    r = config["reward"]
    for keys in (("case_weight", "prediction_weight"), ("prediction_mean_weight", "prediction_std_weight")):
        values = [float(r[k]) for k in keys]
        if any(not math.isfinite(v) or v < 0 for v in values) or not math.isclose(sum(values), 1):
            raise ValueError(f"{keys}必须非负有限且合计为1")
    if float(r["prediction_weight"]) <= 0:
        raise ValueError("prediction_weight必须大于0，以支持没有相似案例的窗口")
    for k in ("case_delta_scale", "prediction_mean_scale", "prediction_std_scale"):
        if not math.isfinite(float(r[k])) or float(r[k]) <= 0:
            raise ValueError(f"{k}必须为正有限数")


def action_deltas(actions: list[dict[str, Any]]) -> dict[str, float]:
    """把顺序无关的动作数组变为参数→有符号幅度；重复参数和零幅度视为非法。"""

    values: dict[str, float] = {}
    for action in actions:
        key = str(action["parameter"])
        delta = float(action["delta"])
        if not key or key in values or not math.isfinite(delta) or delta == 0:
            raise ValueError("动作包含空参数、重复参数或非法幅度")
        values[key] = delta
    return values


def exact_strategy_match(strategy: dict[str, Any], reference: dict[str, Any]) -> bool:
    """比较是否调控、参数集合和有符号幅度；1e-9仅处理浮点表示误差。"""

    try:
        decision = strategy["decision"]
        if decision != reference["decision"] or decision not in {"adjust", "no_adjustment"}:
            return False
        actual = action_deltas(strategy["actions"])
        expected = action_deltas(reference["actions"])
        if decision == "no_adjustment":
            return not actual and not expected
        return bool(actual) and actual.keys() == expected.keys() and all(
            math.isclose(actual[k], expected[k], rel_tol=0, abs_tol=1e-9) for k in actual
        )
    except (KeyError, TypeError, ValueError):
        return False


class CasePredictiveRewardEvaluator(HybridRewardEvaluator):
    """需要调控样本使用两项评分，不需要调控样本使用确定的空动作标签。

    预测器只负责评价，不替LLM选择输出动作。对于``no_adjustment``类别仍计算预测
    结果作为诊断信息，但它的数值不进入总奖励，避免模型为了很小的预测改善而误调。
    """

    def __init__(self, training_config, rag_config, predictor):
        super().__init__(training_config, rag_config, predictor)
        validate_weighted_reward(training_config)
        self.predictor = predictor
        self.weights = training_config["reward"]

    def _score_plan(self, plan, task):
        prediction = self.predictor.predict(task.window_context, list(plan.actions))
        target = float(task.window_context["case_compatible"]["before_features"]["resistance_target"]["mean"])
        mean = float(prediction.resistance_mean)
        std = float(prediction.resistance_std)
        if not all(math.isfinite(v) for v in (mean, std, target)) or std < 0:
            raise ValueError("预测结果必须为有限均值和非负标准差")
        # 用绝对质量衡量，而非把不调控固定为0：偏差越小、标准差越小，得分越高。
        mean_score = math.exp(-abs(mean - target) / float(self.weights["prediction_mean_scale"]))
        std_score = math.exp(-std / float(self.weights["prediction_std_scale"]))
        score = (float(self.weights["prediction_mean_weight"]) * mean_score
                 + float(self.weights["prediction_std_weight"]) * std_score)
        return {
            "action_id": plan.action_id, "description": plan.description,
            "predictive_reward": score,
            "mean_score": mean_score, "std_score": std_score,
            "candidate_prediction": {"resistance_mean": mean, "resistance_std": std},
            "reference": {"decision": plan.decision, "actions": [
                {"parameter": a.parameter, "delta": a.delta} for a in plan.actions
            ]},
            "action_magnitude": sum(abs(a.delta) for a in plan.actions),
        }

    def _rank_actions(self, task):
        # 同一窗口重复采样只预测一次。沿用锁，确保线程不会重复构造昂贵特征。
        with self._cache_lock:
            if task.task_id not in self._rank_cache:
                rows = [self._score_plan(p, task) for p in self.catalog.plans]
                # 完全同分时选择总幅度较小者，再按ID稳定排序；不随LLM输出改变答案。
                rows.sort(key=lambda r: (-r["predictive_reward"], r["action_magnitude"], r["action_id"]))
                for rank, row in enumerate(rows, 1):
                    row["rank"] = rank
                self._rank_cache[task.task_id] = rows
            return self._rank_cache[task.task_id]

    def reference_for(self, task):
        """人工保留真值；无人工需要调控窗口在非空动作中选预测最优；正常为空动作。"""

        source = sample_source(task.window_context)
        if source == "manual_adjustment":
            if not task.reference or not task.reference.get("actions"):
                raise ValueError("人工样本缺少真实参考动作")
            return task.reference, "human_observed"
        if source == "unadjusted_high_pass":
            return {"decision": "no_adjustment", "actions": []}, "no_adjustment_label"
        best = next(r for r in self._rank_actions(task) if r["reference"]["decision"] == "adjust")
        return best["reference"], "predictor_optimal_adjustment"

    def _case_score(self, strategy, task, retrieval):
        source = sample_source(task.window_context)
        if source == "unadjusted_high_pass":
            # 成功调控案例库不含“不调控”动作，正常窗口的参考项使用已知空动作标签。
            # 否则所有正常窗口会被案例项鼓励调控，违反“不需要调控”的任务定义。
            return float(strategy["decision"] == "no_adjustment"), [], "no_adjustment_label"
        predicted = action_deltas(strategy["actions"])
        if source == "manual_adjustment":
            # 人工有效窗口具有当前样本自身的强监督动作。它比相似案例和预测器更直接，
            # 因此总奖励只比较当前候选与工程师真实动作；检索案例仍会进入Prompt，
            # 但不能覆盖人工标签。幅度相差一个步长时保留渐进分，而非直接从1降到0。
            expected = action_deltas(task.reference["actions"])
            score = self._action_similarity(predicted, expected)
            return score, [{
                "reference_source": "human_observed",
                "action_similarity": score,
            }], "human_observed_action"
        evidence = []
        for case in retrieval.get("positive_cases", []):
            expected = action_deltas(case["action"])
            action_similarity = self._action_similarity(predicted, expected)
            weight = float(case["similarity_score"])
            if not math.isfinite(weight) or weight <= 0:
                continue
            evidence.append({"case_id": case["case_id"], "similarity": weight,
                             "action_similarity": action_similarity})
        total_weight = sum(e["similarity"] for e in evidence)
        score = sum(e["similarity"]*e["action_similarity"] for e in evidence)/total_weight if total_weight else None
        return score, evidence, "retrieved_training_cases"

    def _action_similarity(self, predicted, expected):
        """计算两个动作的参数、方向和幅度相似度，结果范围为0～1。"""

        parameters = predicted.keys() | expected.keys()
        if not parameters:
            return 1.0
        scores = []
        for key in parameters:
            p, e = predicted.get(key, 0), expected.get(key, 0)
            # 参数遗漏/多调、方向相反都得0；同参数同方向再按幅度差指数衰减。
            scores.append(
                math.exp(
                    -abs(p - e) / float(self.weights["case_delta_scale"])
                )
                if p * e > 0
                else 0.0
            )
        return sum(scores) / len(scores)

    def evaluate(self, strategy, task, retrieval=None):
        # 必须由调用方传入同次RAG证据，禁止偷偷检索全库或使用当前人工标签替代。
        if retrieval is None:
            raise ValueError("两项奖励需要传入本次LLM调用的retrieval证据")
        try:
            selected = self.catalog.match_strategy(strategy)
        except ValueError as error:
            return HybridRewardResult(0, {"valid": False, "loss": 1.0, "error": str(error)})
        rankings = self._rank_actions(task)
        row = next(r for r in rankings if r["action_id"] == selected.action_id)
        case_score, evidence, case_source = self._case_score(strategy, task, retrieval)
        reference, reference_source = self.reference_for(task)
        source = sample_source(task.window_context)

        if source == "unadjusted_high_pass":
            # 这是确定监督标签而非反事实优化任务：任何非空动作都视为误调。
            # 预测质量继续写入明细供排查，但其有效权重严格为0。
            total = float(exact_strategy_match(strategy, reference))
            wc, wp = 1.0, 0.0
            scoring_policy = "strict_no_adjustment_label"
        elif source == "manual_adjustment":
            # 工程师真实动作是该窗口最强监督。预测器可能存在方向或幅度误差，不能
            # 稀释人工标签；prediction_reward仍保留在明细中，便于独立评估预测器。
            wc, wp = 1.0, 0.0
            total = float(case_score)
            scoring_policy = "human_observed_action_only"
        else:
            # 没有相似案例是正常情况；仅使用预测项并归一化权重，同时显式标记缺失。
            wc = float(self.weights["case_weight"]) if case_score is not None else 0.0
            wp = float(self.weights["prediction_weight"])
            wc, wp = wc/(wc+wp), wp/(wc+wp)
            total = wc*(case_score or 0) + wp*row["predictive_reward"]
            scoring_policy = "retrieved_case_and_prediction"
        return HybridRewardResult(total, {
            "valid": True, "loss": 1.0-total, "reward_source": "case_predictive_weighted_v1",
            "scoring_policy": scoring_policy,
            "sample_kind": SOURCE_TO_CLASS[source], "sample_source": source,
            "case_reward": case_score, "case_reward_source": case_source,
            "case_evidence": evidence, "case_evidence_missing": case_score is None,
            "prediction_reward": row["predictive_reward"],
            "effective_weights": {"case": wc, "prediction": wp},
            "selected_action_id": selected.action_id,
            "selected_prediction": row["candidate_prediction"],
            "baseline_prediction": next(r["candidate_prediction"] for r in rankings if r["action_id"] == "no_adjustment"),
            "prediction_best_action_id": rankings[0]["action_id"],
            "reference": reference, "reference_source": reference_source,
            "exact_match": exact_strategy_match(strategy, reference),
            "action_rankings": rankings,
        })


def exact_evaluation_metrics(rows, tasks, evaluator, attempts_per_task):
    """按两类及三个来源分别汇总；API缺失仍进入分母，不能只算成功返回的调用。"""

    by_id = {r["task_id"]: r for r in rows}
    classes, sources, reference_sources = (
        defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    )
    for task in tasks:
        source = sample_source(task.window_context)
        reference, reference_source = evaluator.reference_for(task)
        row = by_id[task.task_id]
        row.update(sample_kind=SOURCE_TO_CLASS[source], sample_source=source,
                   evaluation_reference=reference, reference_source=reference_source)
        trajectories = row.get("trajectories", [])
        correct = 0
        for t in trajectories:
            matched = exact_strategy_match(t.get("strategy", {}), reference)
            t["exact_match"] = matched
            correct += int(matched)
        for group in (
            classes[SOURCE_TO_CLASS[source]], sources[source],
            reference_sources[reference_source],
        ):
            group["task_count"] += 1
            group["attempts"] += attempts_per_task
            group["correct_count"] += correct
            group["valid_count"] += len(trajectories)
            group["reward_sum"] += sum(t["reward"]["total"] for t in trajectories)
    def summary(group):
        return {k: {**dict(v), "accuracy": v["correct_count"]/v["attempts"],
                    "mean_reward": v["reward_sum"]/v["attempts"]} for k,v in group.items()}
    count = sum(v["correct_count"] for v in classes.values())
    attempts = sum(v["attempts"] for v in classes.values())
    return {"definition": "是否调控、参数集合、方向与幅度全部一致；逐次调用计分",
            "class_names": CLASS_NAMES,
            "reference_policy": "人工采用真实动作，无人工需要调控采用预测最优非空动作",
            "correct_count": count, "attempts": attempts, "accuracy": count/attempts if attempts else 0,
            "by_sample_kind": summary(classes), "by_sample_source": summary(sources),
            # 该字段直接回答“人工参考”和“预测参考”各自表现；不调控标签单列，
            # 不会混入上述两种需要调控样本的准确率。
            "by_reference_source": summary(reference_sources)}
