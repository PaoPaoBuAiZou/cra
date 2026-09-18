"""混合预测Training-Free编排：两类任务、案例/预测加权奖励、完整动作匹配。

当前入口使用案例与预测加权奖励。旧无预测参考训练流程已移除，
共用标签与案例隔离组件位于training_support.py。事实来源与业务标签分别保存。
"""

from __future__ import annotations

import json
import math
import sys
import hashlib
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import yaml

from .action_space import PresetActionCatalog, PresetActionPlan, expand_action_grid
from .knowledge_base import KnowledgeBase
from .llm_api import LlmClient
from .predictor import CounterfactualPredictor
from .training_support import (
    ReferenceFeedbackTask,
    ReferenceRewardEvaluator,
    _TrainingCaseScopedRetriever,
)
from .training_support import project_manual_reference_to_current_action
from .rl_common import PredictionRewardEvaluator, WindowControlTask
from .training_free import TrainingFreeLoop
from .sample_labels import sample_source, normalize_sample


SUPPORTED_SAMPLE_KINDS = {
    "manual_adjustment",
    "unadjusted_high_pass",
    "unadjusted_low_pass",
}


def load_hybrid_training_free_config(path: str | Path, *, action_grid: dict[str, Any]) -> dict[str, Any]:
    """读取混合路线配置，并在调用API/预测模型前完成静态校验。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for section in (
        "training", "dataset", "reward_routing", "sampling", "reward",
        "reflection", "admission",
    ):
        if section not in config:
            raise ValueError(f"混合Training-Free配置缺少必需段: {section}")
    if config["training"].get("mode") != "hybrid_predictive":
        raise ValueError("training.mode必须为hybrid_predictive")
    if config["training"].get("input_mode", "llm_full_judgement") != "llm_full_judgement":
        raise ValueError(
            "混合训练同时包含高合格率不调控样本，training.input_mode必须为"
            "llm_full_judgement，否则这些样本会被pass_rate规则在模型调用前跳过"
        )
    config["action_space"] = expand_action_grid(action_grid)
    config["output"] = {}
    dataset = config["dataset"]
    fixed_paths = ("train_path", "validation_path", "test_path", "manifest_path")
    if any(dataset.get(key) for key in fixed_paths):
        if not all(dataset.get(key) for key in fixed_paths):
            raise ValueError(f"固定混合数据集必须同时配置{list(fixed_paths)}")
    else:
        if not dataset.get("source"):
            raise ValueError("dataset必须配置固定数据集路径或旧版source")
        if not 0 < float(dataset["validation_fraction"]) < 1:
            raise ValueError("dataset.validation_fraction必须在0和1之间")
    if int(config["sampling"]["candidates_per_task"]) < 2:
        raise ValueError("sampling.candidates_per_task至少为2")
    for key in ("evaluation_candidates_per_task", "test_candidates_per_task"):
        if int(config["sampling"].get(key, 1)) < 1:
            raise ValueError(f"sampling.{key}至少为1")
    for key in ("task_max_workers", "candidate_max_workers"):
        if int(config["sampling"].get(key, 1)) <= 0:
            raise ValueError(f"sampling.{key}必须大于0")
    if int(config["sampling"].get("evaluation_task_retries", 2)) < 0:
        raise ValueError("sampling.evaluation_task_retries不能小于0")
    if int(config["sampling"].get("evaluation_recovery_rounds", 0)) < 0:
        raise ValueError("sampling.evaluation_recovery_rounds不能小于0")
    delay = float(config["sampling"].get("evaluation_recovery_delay_seconds", 1.0))
    if not math.isfinite(delay) or not 0 <= delay <= 30:
        raise ValueError("sampling.evaluation_recovery_delay_seconds必须在[0,30]内")
    if int(config["sampling"].get("diversity_retries_per_task", 0)) < 0:
        raise ValueError("sampling.diversity_retries_per_task不能小于0")
    scheme = config["reward"].get("scheme", "legacy_routed")
    if scheme == "case_predictive_weighted_v1":
        from .case_predictive_reward import validate_weighted_reward
        validate_weighted_reward(config)
    elif scheme == "legacy_routed":
        gap_scale = float(config["reward"].get("ranking_gap_scale", 0))
        if not math.isfinite(gap_scale) or gap_scale <= 0:
            raise ValueError("reward.ranking_gap_scale必须为正有限数")
        reward_weights = [
            float(config["reward"].get(name, -1))
            for name in (
                "deviation_improvement_weight",
                "std_improvement_weight",
                "action_cost_weight",
            )
        ]
        if any(not math.isfinite(value) or value < 0 for value in reward_weights):
            raise ValueError("预测奖励的均值、标准差和动作成本权重必须为非负有限数")
        if not math.isclose(sum(reward_weights), 1.0, abs_tol=1e-9):
            raise ValueError("预测奖励的三项权重之和必须为1")
    else:
        raise ValueError("未知reward.scheme")
    reflection = config["reflection"]
    if reflection.get("evidence_mode", "absolute") not in {"absolute", "source_aware"}:
        raise ValueError("reflection.evidence_mode必须为absolute或source_aware")
    gap = float(reflection.get("minimum_reward_gap", 0.05))
    if not math.isfinite(gap) or not 0 < gap <= 1:
        raise ValueError("reflection.minimum_reward_gap必须在(0,1]内")
    if int(reflection.get("validation_retries", 1)) < 0:
        raise ValueError("reflection.validation_retries不能小于0")
    if not 0 <= float(reflection.get("high_reward_tolerance", 0.05)) <= 1:
        raise ValueError("reflection.high_reward_tolerance必须在0和1之间")
    if not 0 <= float(reflection.get("minimum_high_reward", 0.75)) <= 1:
        raise ValueError("reflection.minimum_high_reward必须在0和1之间")
    protected = config["admission"].get(
        "maximum_mean_reward_regression_by_kind", {}
    )
    if not isinstance(protected, dict) or any(float(value) < 0 for value in protected.values()):
        raise ValueError("受保护样本类型的最大平均奖励下降必须是非负数映射")
    for key in ("minimum_baseline_valid_rate", "minimum_candidate_valid_rate"):
        if not 0 <= float(config["admission"].get(key, 1.0)) <= 1:
            raise ValueError(f"admission.{key}必须在0和1之间")
    admission = config["admission"]
    mode = admission.get("selection_metric", "reward_only")
    if mode not in {"reward_only", "reward_or_accuracy"}:
        raise ValueError("admission.selection_metric必须为reward_only或reward_or_accuracy")
    if mode == "reward_or_accuracy":
        if scheme != "case_predictive_weighted_v1":
            raise ValueError("联合准入需要完整动作准确率奖励路线")
        accuracy_gain = float(admission.get("minimum_exact_action_accuracy_improvement", 0))
        if not math.isfinite(accuracy_gain) or not 0 < accuracy_gain <= 1:
            raise ValueError("admission.minimum_exact_action_accuracy_improvement必须在(0,1]内")
    reward_gain = float(admission["minimum_mean_reward_improvement"])
    if not math.isfinite(reward_gain) or reward_gain < 0:
        raise ValueError("admission.minimum_mean_reward_improvement必须是非负有限数")
    return config


@dataclass(frozen=True)
class HybridRewardResult:
    """统一三类奖励的输出结构，便于反思、验证和结果审计。"""

    total: float
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"total": round(self.total, 6), **self.details}


class HybridRewardEvaluator:
    """按样本类型选择本地参考评分器或预测动作排名评分器。"""

    def __init__(
        self,
        training_config: dict[str, Any],
        rag_config: dict[str, Any],
        predictor: CounterfactualPredictor,
    ) -> None:
        self.config = training_config
        self.catalog = PresetActionCatalog(training_config["action_space"], rag_config)
        rag_catalog = PresetActionCatalog(
            rag_config["strategy"].get("preset_actions", []), rag_config
        )
        if self.catalog.prompt_payload() != rag_catalog.prompt_payload():
            raise ValueError(
                "混合训练action_space必须与rag.strategy.preset_actions完全一致，"
                "避免模型可选动作和奖励枚举动作不一致"
            )
        self.reference = ReferenceRewardEvaluator(training_config, rag_config)
        self.predictive = PredictionRewardEvaluator(training_config, rag_config, predictor)
        self._rank_cache: dict[str, list[dict[str, Any]]] = {}
        self._cache_lock = Lock()

    def evaluate(
        self, strategy: dict[str, Any], task: WindowControlTask
    ) -> HybridRewardResult:
        try:
            selected = self.catalog.match_strategy(strategy)
        except ValueError as error:
            return HybridRewardResult(0.0, {
                "valid": False,
                "sample_kind": task.sample_kind,
                "reward_source": "preset_action_validation",
                "error": str(error),
            })

        if task.sample_kind in {"manual_adjustment", "unadjusted_high_pass"}:
            reference_task = ReferenceFeedbackTask(
                task_id=task.task_id,
                sample_kind=task.sample_kind,
                reference=task.reference or {},
                window_context=task.window_context,
            )
            scored = self.reference.evaluate(strategy, reference_task)
            source = (
                "human_effective_adjustment"
                if task.sample_kind == "manual_adjustment"
                else "high_pass_no_adjustment"
            )
            return HybridRewardResult(float(scored["total"]), {
                **{key: value for key, value in scored.items() if key != "total"},
                "sample_kind": task.sample_kind,
                "reward_source": source,
                "selected_action_id": selected.action_id,
            })

        rankings = self._rank_actions(task)
        selected_row = next(item for item in rankings if item["action_id"] == selected.action_id)
        best = rankings[0]
        gap = max(0.0, float(best["predictive_reward"]) - float(selected_row["predictive_reward"]))
        gap_scale = float(self.config["reward"].get("ranking_gap_scale", 0.20))
        total = math.exp(-gap / gap_scale)
        return HybridRewardResult(total, {
            "valid": True,
            "sample_kind": task.sample_kind,
            "reward_source": "counterfactual_predictor_ranking",
            "selected_action_id": selected.action_id,
            "best_action_id": best["action_id"],
            "selected_predictive_reward": selected_row["predictive_reward"],
            "best_predictive_reward": best["predictive_reward"],
            "reward_gap": round(gap, 6),
            "selected_prediction": selected_row["candidate_prediction"],
            "baseline_prediction": selected_row["baseline_prediction"],
            "action_rankings": rankings,
        })

    def _rank_actions(self, task: WindowControlTask) -> list[dict[str, Any]]:
        """在同一低合格率窗口上枚举全部动作，按均值/标准差综合奖励排序。"""

        # 同一窗口的多个大模型候选会并发到达。排名与候选策略无关，只需计算一次；
        # 在锁内完成首次枚举，避免3个候选把12个动作重复预测3遍。
        with self._cache_lock:
            cached = self._rank_cache.get(task.task_id)
            if cached is not None:
                return cached
            rows = [self._score_plan(plan, task) for plan in self.catalog.plans]
            rows.sort(key=lambda item: (-float(item["predictive_reward"]), item["action_id"]))
            for rank, row in enumerate(rows, start=1):
                row["rank"] = rank
            self._rank_cache[task.task_id] = rows
            return rows

    def _score_plan(
        self, plan: PresetActionPlan, task: WindowControlTask
    ) -> dict[str, Any]:
        strategy = {
            "decision": plan.decision,
            "actions": [
                {"parameter": item.parameter, "delta": item.delta}
                for item in plan.actions
            ],
        }
        result = self.predictive.evaluate(strategy, task)
        return {
            "action_id": plan.action_id,
            "description": plan.description,
            "predictive_reward": result.total,
            "deviation_improvement": result.deviation_improvement,
            "std_improvement": result.std_improvement,
            "action_cost": result.action_cost,
            "baseline_prediction": result.baseline_prediction,
            "candidate_prediction": result.candidate_prediction,
        }


class HybridPredictiveTrainingFreeLoop(TrainingFreeLoop):
    """复用候选、反思和版本准入编排，仅替换数据加载与奖励分派。"""

    def __init__(
        self,
        rag_config: dict[str, Any],
        training_config: dict[str, Any],
        knowledge_base: KnowledgeBase,
        predictor: CounterfactualPredictor,
        sampling_client: LlmClient,
        evaluation_client: LlmClient,
        reflection_client: LlmClient,
    ) -> None:
        # 在线RAG可以选择rule_pass_rate以节省调用，但混合训练必须同时学习高合格率
        # no_adjustment、人工动作和低合格率预测排序。在训练配置副本中强制全窗口
        # 判断，不回写configs/rag.yaml的在线决策设置。
        training_rag_config = deepcopy(rag_config)
        training_rag_config["strategy"]["input_mode"] = str(
            training_config["training"].get("input_mode", "llm_full_judgement")
        )
        super().__init__(
            training_rag_config, training_config, knowledge_base, predictor,
            sampling_client, evaluation_client, reflection_client,
        )
        self.weighted_reward = training_config["reward"].get("scheme") == "case_predictive_weighted_v1"
        if self.weighted_reward:
            from .case_predictive_reward import CasePredictiveRewardEvaluator
            self.reward = CasePredictiveRewardEvaluator(training_config, training_rag_config, predictor)
        else:
            self.reward = HybridRewardEvaluator(training_config, training_rag_config, predictor)
        self.predictor = predictor
        # 由数据加载函数原地填充，并最终进入运行报告，记录低合格率样本因道次
        # 不支持、缺少合并文件等原因被排除的数量，便于复核真实训练数据范围。
        self.predictor_eligibility: dict[str, Any] = {}
        self._evaluation_file_prefix = "validation"
        self._reflection_audit_lock = Lock()
        self._training_case_ids = (
            _manual_case_ids_from_path(Path(training_config["dataset"]["train_path"]))
            if training_config["dataset"].get("train_path")
            else set()
        )

    def _load_tasks(self) -> tuple[list[WindowControlTask], list[WindowControlTask]]:
        return load_hybrid_tasks(
            self.training_config,
            predictor=self.predictor,
            diagnostics=self.predictor_eligibility,
        )

    def _evaluate_strategy(self, result: dict[str, Any], task: WindowControlTask) -> Any:
        """新版奖励严格使用同一次调用的RAG证据，不用LLM自报的引用ID替代。"""

        if self.weighted_reward:
            return self.reward.evaluate(result["strategy"], task, result["retrieval"])
        return super()._evaluate_strategy(result, task)

    def _admission_decision(self, baseline, candidate):
        """两类整体奖励之外保留人工来源保护，避免合并后掩盖人工案例退化。"""

        admitted, reason = super()._admission_decision(baseline, candidate)
        if not admitted or not self.weighted_reward:
            return admitted, reason
        limits = self.training_config["admission"].get("maximum_mean_reward_regression_by_source", {})
        for source, limit in limits.items():
            before = baseline.get("by_sample_source", {}).get(source)
            after = candidate.get("by_sample_source", {}).get(source)
            if before is None or after is None:
                return False, f"拒绝：来源{source}缺少评测记录"
            if before["mean_reward"] - after["mean_reward"] > float(limit) + 1e-12:
                return False, f"拒绝：来源{source}奖励退化超过{limit}"
            if self.training_config["admission"].get("selection_metric") == "reward_or_accuracy":
                if "accuracy" not in before or "accuracy" not in after:
                    return False, f"拒绝：来源{source}缺少准确率记录"
                if after["accuracy"] + 1e-12 < before["accuracy"]:
                    return False, f"拒绝：来源{source}准确率下降"
        return True, reason

    def _build_retriever(
        self, task: WindowControlTask, version_id: int
    ) -> _TrainingCaseScopedRetriever:
        """只检索固定训练集人工案例，防止验证/测试案例泄漏进提示词。"""

        excluded = str(
            task.window_context.get("metadata", {}).get("manual_event_id", "")
        ) or None
        return _TrainingCaseScopedRetriever(
            self.kb,
            self.rag_config,
            version_id,
            self._training_case_ids,
            excluded,
        )

    def _validate_reflections(
        self,
        response: dict[str, Any],
        retrieval: dict[str, Any],
        maximum: int,
        evidence_action_ids: set[str] | None = None,
        rejections: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """要求范围经验同时受到完整动作目录和当前高奖励动作的支持。

        ``action_guidance``按参数分别描述方向和范围，容易把一个离散组合误扩写成
        不存在的方向×幅度笛卡尔积。本门禁先将它映射回当前26个预设动作，再与
        当前窗口的高奖励/预测最优动作取交集。支持动作ID保留用于审计，
        聚合阶段不再要求支持证据包含多种不同动作。
        """

        operations = super()._validate_reflections(
            response,
            retrieval,
            maximum,
            evidence_action_ids=evidence_action_ids,
            rejections=rejections,
        )
        evidence = evidence_action_ids or set()
        valid: list[dict[str, Any]] = []
        for operation in operations:
            catalog_matches = _matching_catalog_action_ids(
                operation["action_guidance"], self.reward.catalog
            )
            supported = sorted(catalog_matches & evidence)
            if not supported:
                if rejections is not None:
                    rejections.append({"operation": operation, "reason": "no_matching_action_evidence"})
                continue
            checked = deepcopy(operation)
            checked["_support_action_ids"] = supported
            valid.append(checked)
        return valid

    def run(self) -> dict[str, Any]:
        """执行闭环，并把预测模型的数据适用性审计结果附加到总报告。"""

        self._write_rows("reflection_audit.jsonl", [])
        self._write_rows("aggregation_audit.jsonl", [])
        self._write_rows("sampling_audit.jsonl", [])
        report = super().run()
        report["predictor_eligibility"] = dict(self.predictor_eligibility)
        directory = Path(self.training_config["output"]["directory"])
        report["reflection_audit_path"] = str(directory / "reflection_audit.jsonl")
        report["aggregation_audit_path"] = str(directory / "aggregation_audit.jsonl")
        report["sampling_audit_path"] = str(directory / "sampling_audit.jsonl")
        reasons: Counter[str] = Counter()
        with (directory / "reflection_audit.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                for rejected in json.loads(line).get("rejected", []):
                    reasons[rejected["reason"]] += 1
        report["reflection_rejection_counts"] = dict(reasons)
        with (directory / "sampling_audit.jsonl").open(encoding="utf-8") as handle:
            report["diversity_extra_decision_calls"] = sum(json.loads(line)["extra_decision_calls"] for line in handle)
        with (directory / "aggregation_audit.jsonl").open(encoding="utf-8") as handle:
            report["aggregation_rejection_counts"] = dict(Counter(
                row["reason"] for row in map(json.loads, handle) if row["status"] == "rejected"
            ))
        return report

    def _save_reflection_audit(self, row: dict[str, Any]) -> None:
        self._append_audit("reflection_audit.jsonl", row)

    def _save_sampling_audit(self, row: dict[str, Any]) -> None:
        self._append_audit("sampling_audit.jsonl", row)

    def _append_audit(self, name: str, row: dict[str, Any]) -> None:
        destination = Path(self.training_config["output"]["directory"])
        destination.mkdir(parents=True, exist_ok=True)
        # 非有限数可能来自被拒绝的模型输出，转成文本保留证据，不能导致审计再次失败。
        safe_row = json.loads(json.dumps(row, ensure_ascii=False), parse_constant=str)
        with self._reflection_audit_lock, (destination / name).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(safe_row, ensure_ascii=False, allow_nan=False) + "\n")

    def _save_aggregation_audit(self, rows: list[dict[str, Any]]) -> None:
        self._write_rows("aggregation_audit.jsonl", rows)

    def evaluate_test(self, version_id: int) -> dict[str, Any]:
        """在训练完全结束后，显式评价一次固定测试集。

        普通``run``不会读取测试文件。只有用户单独执行test命令时才进入这里，防止
        测试结果被用于经验准入或超参数选择。
        """

        tasks, readiness = load_hybrid_test_tasks(self.training_config, self.predictor)
        self._evaluation_file_prefix = "test"
        try:
            # 测试集只做一次冻结版本的最终决策，不承担经验版本对比，所以使用独立
            # 采样次数；验证集仍由evaluation_candidates_per_task控制。
            metrics = self._evaluate_version(
                version_id,
                tasks,
                candidates_per_task=int(
                    self.training_config["sampling"].get(
                        "test_candidates_per_task", 1
                    )
                ),
            )
        finally:
            self._evaluation_file_prefix = "validation"
        return {
            "status": "test_completed",
            "experience_version_id": version_id,
            "metrics": metrics,
            "predictor_readiness": readiness,
            "warning": "测试集只用于最终报告；不要根据该结果继续选择经验版本或调参。",
        }

    def revalidate_proposals(
        self,
        proposals: list[dict[str, Any]],
        *,
        expected_base_version_id: int | None = None,
        source_report: str | None = None,
    ) -> dict[str, Any]:
        """跳过训练与反思，仅重新验证已经保存的经验建议。

        API短时故障可能使一次正式运行在离线准入阶段被拒绝，但训练阶段产生的经验
        建议仍然有审计价值。该入口从当前活动版本重新创建一个隔离候选快照，并在
        固定验证集上重新比较基线和候选；它不会读取测试集，也不会重复处理训练窗口。

        ``expected_base_version_id``用于防止旧报告被意外应用到已经变化的经验库。
        只有严格准入门禁全部通过时才会激活新候选，否则当前活动版本保持不变。
        """

        if not proposals:
            raise ValueError("重验证报告中没有可用的经验建议")
        _train_tasks, validation_tasks = self._load_tasks()
        base_version = self.versions.ensure_active_baseline()
        if (
            expected_base_version_id is not None
            and int(expected_base_version_id) != base_version
        ):
            raise ValueError(
                "旧报告的基线经验版本与当前活动版本不一致："
                f"报告={expected_base_version_id}，当前={base_version}。"
                "为避免把旧建议应用到错误基线，本次重验证已停止。"
            )

        candidate_version = self.versions.create_candidate(
            base_version,
            proposals,
            note=(
                f"复用{source_report}中的{len(proposals)}条建议重新执行离线准入"
                if source_report
                else f"复用已有{len(proposals)}条建议重新执行离线准入"
            ),
            source="training_free_revalidation",
        )
        baseline_metrics = self._evaluate_version(base_version, validation_tasks)
        candidate_metrics = self._evaluate_version(candidate_version, validation_tasks)
        admitted, reason = self._admission_decision(
            baseline_metrics, candidate_metrics
        )
        comparison = {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "mean_reward_improvement": round(
                candidate_metrics["mean_reward"] - baseline_metrics["mean_reward"],
                6,
            ),
            "valid_rate_change": round(
                candidate_metrics["valid_rate"] - baseline_metrics["valid_rate"],
                6,
            ),
            "admitted": admitted,
            "reason": reason,
        }
        if admitted:
            self.versions.activate(candidate_version, comparison, note=reason)
            status = "admitted"
        else:
            self.versions.reject(candidate_version, comparison, note=reason)
            status = "rejected"
        return {
            "status": status,
            "operation": "revalidate_saved_proposals",
            "source_report": source_report,
            "base_version_id": base_version,
            "candidate_version_id": candidate_version,
            "validation_tasks": len(validation_tasks),
            "accepted_proposals": len(proposals),
            "proposals": proposals,
            "offline_admission": comparison,
            "predictor_eligibility": dict(self.predictor_eligibility),
            "runtime_errors": dict(self._runtime_errors.most_common()),
        }

    def compare_validation_versions(
        self,
        baseline_version_id: int,
        candidate_version_id: int,
    ) -> dict[str, Any]:
        """在固定验证集上只读比较两个已有经验版本。

        本入口不创建、激活或拒绝经验版本，适合人工设计候选经验后先查看验证表现。
        返回的admission结果只是按照当前门禁计算的建议，不会自动修改知识库状态。
        """

        _train_tasks, validation_tasks = self._load_tasks()
        # 在发起API请求前确认版本存在；空经验基线也是有效快照。
        self.versions.load_items(baseline_version_id)
        self.versions.load_items(candidate_version_id)
        baseline_metrics = self._evaluate_version(
            baseline_version_id, validation_tasks
        )
        candidate_metrics = self._evaluate_version(
            candidate_version_id, validation_tasks
        )
        admitted, reason = self._admission_decision(
            baseline_metrics, candidate_metrics
        )
        return {
            "status": "validation_comparison_completed",
            "operation": "compare_existing_versions_without_mutation",
            "baseline_version_id": baseline_version_id,
            "candidate_version_id": candidate_version_id,
            "validation_tasks": len(validation_tasks),
            "offline_admission_suggestion": {
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "mean_reward_improvement": round(
                    candidate_metrics["mean_reward"]
                    - baseline_metrics["mean_reward"],
                    6,
                ),
                "valid_rate_change": round(
                    candidate_metrics["valid_rate"]
                    - baseline_metrics["valid_rate"],
                    6,
                ),
                "admitted": admitted,
                "reason": reason,
            },
            "predictor_eligibility": dict(self.predictor_eligibility),
            "runtime_errors": dict(self._runtime_errors.most_common()),
            "warning": "该命令只比较，不会自动激活、拒绝或修改任何经验版本。",
        }

    def evaluate_validation_version(self, version_id: int) -> dict[str, Any]:
        """只评价一个已有版本，便于复用已经完成的基线结果。"""

        _train_tasks, validation_tasks = self._load_tasks()
        self.versions.load_items(version_id)
        metrics = self._evaluate_version(version_id, validation_tasks)
        return {
            "status": "validation_version_evaluated",
            "operation": "evaluate_one_existing_version_without_mutation",
            "experience_version_id": version_id,
            "validation_tasks": len(validation_tasks),
            "metrics": metrics,
            "predictor_eligibility": dict(self.predictor_eligibility),
            "runtime_errors": dict(self._runtime_errors.most_common()),
            "warning": "该命令只评价一个版本，不会改变任何经验版本状态。",
        }

    def _save_training_rows(self, rows: list[dict[str, Any]]) -> None:
        self._write_rows("training_trajectories.jsonl", rows)

    def _evaluate_version(
        self,
        version_id: int,
        tasks: list[WindowControlTask],
        *,
        candidates_per_task: int | None = None,
    ) -> dict[str, Any]:
        """根据所选奖励方案生成版本评测。

        新加权路线要求参数、方向和幅度完整一致，并分别汇总人工参考、预测参考和
        不调控标签。旧``legacy_routed``路线继续保留原来的业务方向准确率，供历史
        实验复现；两种口径不可直接混用。
        """

        metrics = super()._evaluate_version(
            version_id, tasks, candidates_per_task=candidates_per_task
        )
        path = (
            Path(self.training_config["output"]["directory"])
            / f"{self._evaluation_file_prefix}_version_{version_id}.jsonl"
        )
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        task_by_id = {task.task_id: task for task in tasks}
        if self.weighted_reward:
            from .case_predictive_reward import exact_evaluation_metrics
            exact = exact_evaluation_metrics(
                rows, tasks, self.reward,
                int(metrics["candidates_per_task"]),
            )
            metrics["exact_action_accuracy"] = exact
            metrics["by_sample_source"] = exact["by_sample_source"]
            metrics["by_reference_source"] = exact["by_reference_source"]
            metrics["reward_scheme"] = "case_predictive_weighted_v1"
            metrics["mean_loss"] = 1.0 - metrics["mean_reward"]
            self._save_validation_rows(version_id, rows)
            if (
                self._evaluation_file_prefix != "test"
                and self.training_config["sampling"].get("show_progress", True)
            ):
                accuracy = f"{exact['accuracy']:.2%}" if exact["attempts"] else "无可评价数据"
                print(
                    f"[验证版本{version_id}] 准确率={accuracy}"
                    f"（{exact['correct_count']}/{exact['attempts']}），"
                    f"合法率={metrics['valid_rate']:.2%}，平均奖励={metrics['mean_reward']:.4f}",
                    file=sys.stderr, flush=True,
                )
            return metrics
        correct_by_kind: Counter[str] = Counter()
        for row in rows:
            task = task_by_id[str(row["task_id"])]
            for trajectory in row.get("trajectories", []):
                actions = trajectory.get("strategy", {}).get("actions", [])
                correct_by_kind[task.sample_kind] += int(
                    _business_strategy_correct(task, actions)
                )

        by_kind: dict[str, Any] = {}
        total_correct = 0
        total_attempts = 0
        for kind, reward_metrics in metrics["by_sample_kind"].items():
            attempts = int(reward_metrics["attempts"])
            correct = int(correct_by_kind[kind])
            by_kind[kind] = {
                "correct_count": correct,
                "attempts": attempts,
                "accuracy": correct / attempts if attempts else 0.0,
            }
            total_correct += correct
            total_attempts += attempts
        metrics["business_direction_accuracy"] = {
            "definition": (
                "人工样本必须调控且参数集合与各参数方向和人工动作一致，忽略幅度；"
                "高合格率必须不调控；低合格率均值低于目标应上调、高于目标应下调，"
                "忽略参数组合和幅度"
            ),
            "correct_count": total_correct,
            "attempts": total_attempts,
            "accuracy": total_correct / total_attempts if total_attempts else 0.0,
            "by_sample_kind": by_kind,
        }
        return metrics

    def _save_validation_rows(
        self, version_id: int, rows: list[dict[str, Any]]
    ) -> None:
        self._write_rows(
            f"{self._evaluation_file_prefix}_version_{version_id}.jsonl", rows
        )

    def _write_rows(self, name: str, rows: list[dict[str, Any]]) -> None:
        """以JSONL保存大对象，避免把全部动作排名塞进最终汇总报告。"""

        destination = Path(self.training_config["output"]["directory"])
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _matching_catalog_action_ids(
    guidance: list[dict[str, Any]], catalog: PresetActionCatalog
) -> set[str]:
    """返回完整参数集合、方向和范围都与经验指导一致的预设动作ID。"""

    by_parameter = {
        str(item["parameter"]): item
        for item in guidance
        if isinstance(item, dict) and item.get("parameter")
    }
    if len(by_parameter) != len(guidance):
        return set()
    matches: set[str] = set()
    for plan in catalog.plans:
        plan_parameters = {action.parameter for action in plan.actions}
        # 不允许把只说明f63的经验套到“f63+任意f64”动作，完整参数集合必须一致。
        if plan_parameters != set(by_parameter):
            continue
        compatible = True
        for action in plan.actions:
            item = by_parameter[action.parameter]
            limits = item["delta_range"]
            delta = float(action.delta)
            direction = "increase" if delta > 0 else "decrease"
            if (
                direction != item["direction"]
                or delta < float(limits["min"]) - 1e-9
                or delta > float(limits["max"]) + 1e-9
            ):
                compatible = False
                break
        if compatible:
            matches.add(plan.action_id)
    return matches


def _strategy_direction(actions: Any) -> str:
    """把具体参数动作折叠为不调控、上调、下调或混合方向。"""

    if not isinstance(actions, list):
        return "invalid"
    deltas: list[float] = []
    for action in actions:
        if not isinstance(action, dict):
            return "invalid"
        try:
            delta = float(action.get("delta", 0.0))
        except (TypeError, ValueError):
            return "invalid"
        if abs(delta) > 1e-12:
            deltas.append(delta)
    if not deltas:
        return "no_adjustment"
    if all(delta > 0 for delta in deltas):
        return "increase"
    if all(delta < 0 for delta in deltas):
        return "decrease"
    return "mixed"


def _business_direction_target(task: WindowControlTask) -> str:
    """返回混合路线三类样本的业务方向标签。"""

    if task.sample_kind == "unadjusted_high_pass":
        return "no_adjustment"
    if task.sample_kind == "manual_adjustment":
        reference = task.reference or {}
        return _strategy_direction(reference.get("actions", []))
    if task.sample_kind != "unadjusted_low_pass":
        raise ValueError(f"不支持计算业务方向标签的样本类型: {task.sample_kind}")
    features = task.window_context.get("case_compatible", {}).get(
        "before_features", {}
    )
    try:
        resistance = float(features["resistance"]["mean"])
        target = float(features["resistance_target"]["mean"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"低合格率任务{task.task_id}缺少吸阻均值或目标值") from error
    # 固定数据集没有均值恰好等于目标的低合格率样本；若以后出现，应显式定义业务
    # 规则后再纳入评价，不能在这里默认为上调或下调。
    if math.isclose(resistance, target, abs_tol=1e-12):
        raise ValueError(f"低合格率任务{task.task_id}吸阻均值等于目标，方向标签未定义")
    return "increase" if resistance < target else "decrease"


def _parameter_direction_map(actions: Any) -> dict[str, str] | None:
    """提取参数及方向，供人工动作严格一致性评价使用。"""

    if not isinstance(actions, list):
        return None
    result: dict[str, str] = {}
    for action in actions:
        if not isinstance(action, dict):
            return None
        parameter = str(action.get("parameter", "")).strip()
        if not parameter or parameter in result:
            return None
        try:
            delta = float(action.get("delta", 0.0))
        except (TypeError, ValueError):
            return None
        if abs(delta) <= 1e-12:
            return None
        result[parameter] = "increase" if delta > 0 else "decrease"
    return result


def _business_strategy_correct(task: WindowControlTask, actions: Any) -> bool:
    """按用户确认的三类业务准确率标准判断单条策略。"""

    if task.sample_kind == "manual_adjustment":
        predicted = _parameter_direction_map(actions)
        expected = _parameter_direction_map((task.reference or {}).get("actions", []))
        # 人工有效样本必须执行调控；两个空动作集合不能被视为正确。
        return bool(predicted) and predicted == expected
    predicted_direction = _strategy_direction(actions)
    return predicted_direction == _business_direction_target(task)


def load_hybrid_tasks(
    config: dict[str, Any],
    predictor: CounterfactualPredictor | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[list[WindowControlTask], list[WindowControlTask]]:
    """读取三类混合数据，并以生产日期为单位执行时序隔离切分。

    仅``unadjusted_low_pass``会枚举动作并调用预测模型，所以只对此类记录执行
    ``predictor.supports``检查。检查发生在日期切分和每类限量之前，避免先取到
    不支持的道次后错误地丢失同一天后续本可使用的窗口。
    """

    dataset = config["dataset"]
    if dataset.get("train_path"):
        return _load_fixed_hybrid_tasks(config, predictor, diagnostics)
    path = Path(dataset["source"])
    if not path.is_file():
        raise FileNotFoundError(f"混合训练数据集不存在: {path}")
    included = set(dataset["included_sample_kinds"])
    unknown = included - SUPPORTED_SAMPLE_KINDS
    if unknown or included != SUPPORTED_SAMPLE_KINDS:
        raise ValueError("混合预测路线必须同时包含人工、高合格率和低合格率三类样本")
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        kind = record.get("dataset_annotation", {}).get("sample_kind")
        if kind not in included:
            continue
        if kind == "manual_adjustment":
            record = project_manual_reference_to_current_action(record)
            if record is None:
                continue
        records.append(record)
    if predictor is not None:
        records, eligibility = _filter_predictor_eligible(records, predictor)
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(eligibility)
    dates = sorted({_date(record) for record in records})
    if len(dates) < 2:
        raise ValueError("混合数据集至少需要两个生产日期才能隔离训练集和验证集")
    fraction = float(dataset["validation_fraction"])
    candidates: list[tuple[float, int]] = []
    total = Counter(_kind(item) for item in records)
    for split in range(1, len(dates)):
        validation_dates = set(dates[split:])
        validation = Counter(_kind(item) for item in records if _date(item) in validation_dates)
        train = total - validation
        if any(train[kind] == 0 or validation[kind] == 0 for kind in included):
            continue
        error = sum((validation[kind] / total[kind] - fraction) ** 2 for kind in included)
        candidates.append((error, split))
    if not candidates:
        raise ValueError("按生产日期无法让三类样本同时出现在训练集和验证集")
    split = min(candidates)[1]
    validation_dates = set(dates[split:])
    train_records = [item for item in records if _date(item) not in validation_dates]
    validation_records = [item for item in records if _date(item) in validation_dates]
    train = _to_tasks(train_records)
    validation = _to_tasks(validation_records)
    train = _limit_per_kind(train, dataset.get("max_train_per_kind"))
    validation = _limit_per_kind(validation, dataset.get("max_validation_per_kind"))
    return train, validation


def load_hybrid_test_tasks(
    config: dict[str, Any], predictor: CounterfactualPredictor
) -> tuple[list[WindowControlTask], dict[str, Any]]:
    """只在显式最终测试命令中读取测试集，普通训练闭环不会调用本函数。"""

    dataset = config["dataset"]
    if not dataset.get("test_path"):
        raise ValueError("当前配置没有固定test_path，不能执行独立测试")
    _validate_fixed_manifest(dataset)
    records = _read_fixed_partition(Path(dataset["test_path"]), "test")
    if config.get("reward", {}).get("scheme") == "case_predictive_weighted_v1":
        records = [normalize_sample(r) for r in records]
    readiness = _require_predictor_ready(records, predictor, "test")
    tasks = _limit_per_kind(_to_tasks(records), dataset.get("max_test_per_kind"))
    return tasks, readiness


def _load_fixed_hybrid_tasks(
    config: dict[str, Any],
    predictor: CounterfactualPredictor | None,
    diagnostics: dict[str, Any] | None,
) -> tuple[list[WindowControlTask], list[WindowControlTask]]:
    """读取固定训练/验证文件，校验哈希、日期隔离和预测输入完整性。"""

    dataset = config["dataset"]
    _validate_fixed_manifest(dataset)
    train_records = _read_fixed_partition(Path(dataset["train_path"]), "train")
    validation_records = _read_fixed_partition(
        Path(dataset["validation_path"]), "validation"
    )
    if config.get("reward", {}).get("scheme") == "case_predictive_weighted_v1":
        train_records = [normalize_sample(r) for r in train_records]
        validation_records = [normalize_sample(r) for r in validation_records]
    train_dates = {_date(item) for item in train_records}
    validation_dates = {_date(item) for item in validation_records}
    overlap = sorted(train_dates & validation_dates)
    if overlap:
        raise ValueError(f"固定训练集和验证集生产日期重叠: {overlap}")
    readiness: dict[str, Any] = {"checked": False}
    if predictor is not None:
        train_ready = _require_predictor_ready(train_records, predictor, "train")
        validation_ready = _require_predictor_ready(
            validation_records, predictor, "validation"
        )
        readiness = {
            "checked": True,
            "train": train_ready,
            "validation": validation_ready,
            "all_ready": train_ready["unsupported"] == 0
            and validation_ready["unsupported"] == 0,
        }
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(readiness)
    train = _limit_per_kind(
        _to_tasks(train_records), dataset.get("max_train_per_kind")
    )
    validation = _limit_per_kind(
        _to_tasks(validation_records), dataset.get("max_validation_per_kind")
    )
    return train, validation


def _read_fixed_partition(path: Path, name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"固定{name}数据集不存在: {path}")
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = Counter(_kind(item) for item in records)
    if set(counts) != SUPPORTED_SAMPLE_KINDS:
        raise ValueError(f"固定{name}数据集没有完整覆盖三类样本: {dict(counts)}")
    return records


def _manual_case_ids_from_path(path: Path) -> set[str]:
    """读取固定训练分区人工案例ID，作为所有训练/验证/测试检索的白名单。"""

    if not path.is_file():
        return set()
    result: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if _kind(record) != "manual_adjustment":
            continue
        external_id = str(record.get("metadata", {}).get("manual_event_id", ""))
        if external_id:
            result.add(external_id)
    return result


def _require_predictor_ready(
    records: list[dict[str, Any]], predictor: CounterfactualPredictor, partition: str
) -> dict[str, Any]:
    """固定集合不允许动态筛除；任一低合格率窗口不支持就整体停止。"""

    reasons: Counter[str] = Counter()
    checked = supported = 0
    for record in records:
        if record["dataset_annotation"].get("sample_kind") not in {"adjust_required", "no_adjustment"} and _kind(record) != "unadjusted_low_pass":
            continue
        checked += 1
        ok, reason = predictor.supports(record)
        if ok:
            supported += 1
        else:
            reasons[str(reason)] += 1
    report = {
        "checked": checked,
        "supported": supported,
        "unsupported": checked - supported,
        "unsupported_reasons": dict(reasons.most_common()),
    }
    if checked != supported:
        summary = "；".join(
            f"{reason}（{count}条）" for reason, count in reasons.most_common(3)
        )
        raise RuntimeError(
            f"固定{partition}集中有{checked - supported}/{checked}条窗口"
            f"缺少预测输入，不能动态删除固定样本：{summary}。请先准备"
            "data/prediction_data/中的对应前轨合并文件。"
        )
    return report


def _validate_fixed_manifest(dataset: dict[str, Any]) -> None:
    """按manifest中的SHA256校验三个文件没有被手工修改或悄悄替换。"""

    path = Path(dataset["manifest_path"])
    if not path.is_file():
        raise FileNotFoundError(f"固定混合数据集manifest不存在: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name in ("train", "validation", "test"):
        data_path = Path(dataset[f"{name}_path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"固定{name}数据集不存在: {data_path}")
        expected = str(manifest["partitions"][name]["sha256"])
        digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(
                f"固定{name}数据集SHA256与manifest不一致；请不要手工编辑JSONL，"
                "需要变更时重新构建并提升dataset.version"
            )


def _filter_predictor_eligible(
    records: list[dict[str, Any]], predictor: CounterfactualPredictor
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """提前筛除预测模型不能评价的低合格率记录并汇总具体原因。"""

    kept: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    low_total = 0
    low_supported = 0
    for record in records:
        if _kind(record) != "unadjusted_low_pass":
            kept.append(record)
            continue
        low_total += 1
        supported, reason = predictor.supports(record)
        if supported:
            low_supported += 1
            kept.append(record)
        else:
            reasons[str(reason)] += 1
    return kept, {
        "low_pass_total": low_total,
        "low_pass_supported": low_supported,
        "low_pass_excluded": low_total - low_supported,
        "excluded_reasons": dict(reasons),
    }


def _to_tasks(records: list[dict[str, Any]]) -> list[WindowControlTask]:
    tasks: list[WindowControlTask] = []
    for index, record in enumerate(records):
        metadata = record.get("metadata", {})
        task_id = "|".join((
            str(metadata.get("group_id", "unknown")),
            str(metadata.get("session_id", "")),
            str(metadata.get("window_index", index)),
        ))
        annotation = record["dataset_annotation"]
        tasks.append(WindowControlTask(
            task_id=task_id,
            window_context=record,
            sample_kind=str(annotation["sample_kind"]),
            reference=annotation.get("reference"),
        ))
    return tasks


def _limit_per_kind(
    tasks: list[WindowControlTask], maximum: int | None
) -> list[WindowControlTask]:
    if maximum is None:
        return tasks
    counts: Counter[str] = Counter()
    selected: list[WindowControlTask] = []
    for task in tasks:
        if counts[task.sample_kind] < int(maximum):
            selected.append(task)
            counts[task.sample_kind] += 1
    return selected


def _kind(record: dict[str, Any]) -> str:
    # 旧分区校验和人工案例白名单按事实来源检查；对外类别由sample_kind保留为两类。
    return sample_source(record)


def _date(record: dict[str, Any]) -> str:
    value = str(record.get("metadata", {}).get("end_time", ""))[:10]
    if not value:
        raise ValueError("混合数据集窗口缺少metadata.end_time，不能按生产日期隔离")
    return value
