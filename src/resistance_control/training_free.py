"""Training-Free多候选采样、奖励反思和离线准入编排。"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .experience_versions import ExperienceVersionManager
from .knowledge_base import KnowledgeBase
from .llm_api import LlmClient, OpenAICompatibleClient, parse_json_response
from .mechanism import build_mechanism_retriever
from .predictor import CounterfactualPredictor
from .rag_decision import RagDecisionService
from .retrieval import RagRetriever
from .rl_common import PredictionRewardEvaluator, WindowControlTask, load_window_tasks


def load_training_free_config(path: str | Path) -> dict[str, Any]:
    """读取第三阶段配置并进行关键正数和比例校验。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for section in ("dataset", "sampling", "reward", "reflection", "admission"):
        if section not in config:
            raise ValueError(f"Training-Free配置缺少必需段: {section}")
    if int(config["sampling"]["candidates_per_task"]) <= 1:
        raise ValueError("多候选采样要求candidates_per_task至少为2")
    if not 0 < float(config["dataset"]["validation_fraction"]) < 1:
        raise ValueError("validation_fraction必须在0和1之间")
    selection_mode = config["dataset"].get("selection_mode", "rag_input_mode")
    if selection_mode not in {
        "rag_input_mode",
        "rule_pass_rate",
        "llm_full_judgement",
        "adjust_required",
    }:
        raise ValueError("dataset.selection_mode不是受支持的窗口选择模式")
    if int(config["reflection"].get("validation_retries", 1)) < 0:
        raise ValueError("reflection.validation_retries不能小于0")
    if int(config["sampling"].get("evaluation_task_retries", 2)) < 0:
        raise ValueError("sampling.evaluation_task_retries不能小于0")
    return config


class TrainingFreeLoop:
    """执行一次完整的经验优化运行。"""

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
        self.rag_config = rag_config
        self.training_config = training_config
        self.kb = knowledge_base
        self.predictor = predictor
        self.sampling_client = sampling_client
        self.evaluation_client = evaluation_client
        self.reflection_client = reflection_client
        # 机理知识由配置集中维护，训练采样和验证决策使用同一份固定先验。
        self.mechanism_retriever = build_mechanism_retriever(rag_config)
        self.versions = ExperienceVersionManager(knowledge_base)
        self.reward = PredictionRewardEvaluator(training_config, rag_config, predictor)
        # API异常过去会被候选采样静默忽略，最终只能看到合法率为0。保留按阶段和
        # 异常摘要聚合的计数，既不暴露请求内容/API密钥，又能定位网络或格式问题。
        self._runtime_errors: Counter[str] = Counter()
        self._runtime_error_lock = threading.Lock()

    def run(self) -> dict[str, Any]:
        """训练采样→反思→候选版本→基线/候选验证→准入或拒绝。"""

        train_tasks, validation_tasks = self._load_tasks()
        base_version = self.versions.ensure_active_baseline()

        def process_training_task(
            task: WindowControlTask,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            trajectories = self._sample_task(
                task,
                version_id=base_version,
                client=self.sampling_client,
                count=int(self.training_config["sampling"]["candidates_per_task"]),
                diversify=True,
            )
            row = {
                "task_id": task.task_id,
                "sample_kind": task.sample_kind,
                "trajectories": trajectories,
            }
            reflections = (
                self._reflect(task, trajectories, base_version) if trajectories else []
            )
            if not trajectories:
                self._save_reflection_audit({
                    "task_id": task.task_id, "status": "skipped_no_valid_trajectories",
                    "accepted": [], "rejected": [{"reason": "no_valid_trajectories"}],
                })
            for proposal in reflections:
                proposal["_support_task_id"] = task.task_id
            return row, reflections

        training_results = self._map_tasks_with_progress(
            stage="训练采样与反思",
            tasks=train_tasks,
            worker=process_training_task,
        )
        training_rows = [item[0] for item in training_results]
        reflections = [
            reflection for _row, local in training_results for reflection in local
        ]
        training_trajectories = sum(
            len(row["trajectories"]) for row in training_rows
        )
        self._save_training_rows(training_rows)

        proposals = self._aggregate_proposals(reflections)
        if not proposals:
            return {
                "status": "no_candidate_created",
                "base_version_id": base_version,
                "train_tasks": len(train_tasks),
                "validation_tasks": len(validation_tasks),
                "training_trajectories": training_trajectories,
                "training_attempts": len(train_tasks) * int(self.training_config["sampling"]["candidates_per_task"]),
                "raw_reflections": len(reflections),
                "accepted_proposals": 0,
                "runtime_errors": dict(self._runtime_errors.most_common()),
            }

        candidate_version = self.versions.create_candidate(
            base_version,
            proposals,
            note=f"Training-Free反思生成，包含{len(proposals)}条经验增改",
        )
        baseline_metrics = self._evaluate_version(base_version, validation_tasks)
        candidate_metrics = self._evaluate_version(candidate_version, validation_tasks)
        admitted, reason = self._admission_decision(baseline_metrics, candidate_metrics)
        comparison = {
            "baseline": baseline_metrics,
            "candidate": candidate_metrics,
            "mean_reward_improvement": round(
                candidate_metrics["mean_reward"] - baseline_metrics["mean_reward"], 6
            ),
            "valid_rate_change": round(candidate_metrics["valid_rate"] - baseline_metrics["valid_rate"], 6),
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
            "base_version_id": base_version,
            "candidate_version_id": candidate_version,
            "train_tasks": len(train_tasks),
            "validation_tasks": len(validation_tasks),
            "training_trajectories": training_trajectories,
            "training_attempts": len(train_tasks) * int(self.training_config["sampling"]["candidates_per_task"]),
            "raw_reflections": len(reflections),
            "accepted_proposals": len(proposals),
            "proposals": proposals,
            "offline_admission": comparison,
            "runtime_errors": dict(self._runtime_errors.most_common()),
        }

    def _map_tasks_with_progress(
        self,
        *,
        stage: str,
        tasks: list[WindowControlTask],
        worker: Any,
    ) -> list[Any]:
        """按配置并发处理不同窗口，同时保持返回顺序与固定数据集一致。

        ``task_max_workers``控制窗口级并发；每个窗口内部仍由
        ``candidate_max_workers``控制候选并发。二者相乘是理论最大API并发数，配置
        时应结合供应商限流。进度写入stderr，最终JSON报告仍可安全重定向stdout。
        """

        if not tasks:
            return []
        sampling = self.training_config["sampling"]
        configured_workers = int(sampling.get("task_max_workers", 1))
        workers = min(max(1, configured_workers), len(tasks))
        enabled = bool(sampling.get("show_progress", True))
        started = time.monotonic()
        ordered: list[Any] = [None] * len(tasks)
        if enabled:
            print(
                f"[{stage}] 开始：0/{len(tasks)}，窗口并发={workers}",
                file=sys.stderr,
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures: dict[Future[Any], int] = {
                executor.submit(worker, task): index
                for index, task in enumerate(tasks)
            }
            completed = 0
            for future in as_completed(futures):
                index = futures[future]
                ordered[index] = future.result()
                completed += 1
                if enabled:
                    elapsed = time.monotonic() - started
                    print(
                        f"[{stage}] 进度：{completed}/{len(tasks)} "
                        f"({100.0 * completed / len(tasks):.1f}%)，已用时={elapsed:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
        return ordered

    def _load_tasks(self) -> tuple[list[WindowControlTask], list[WindowControlTask]]:
        """加载旧版纯预测路线窗口；混合路线通过子类覆盖此数据边界。"""

        dataset = self.training_config["dataset"]
        configured_selection = dataset.get("selection_mode", "rag_input_mode")
        selection_mode = (
            self.rag_config["strategy"]["input_mode"]
            if configured_selection == "rag_input_mode"
            else configured_selection
        )
        return load_window_tasks(
            dataset["window_contexts_path"],
            selection_mode=selection_mode,
            validation_fraction=float(dataset["validation_fraction"]),
            purge_gap_windows=int(dataset.get("purge_gap_windows", 0)),
            max_train_samples=dataset.get("max_train_samples"),
            max_validation_samples=dataset.get("max_validation_samples"),
        )

    def _save_training_rows(self, rows: list[dict[str, Any]]) -> None:
        """运行产物钩子；旧路线保持原行为，混合路线落盘完整动作排名。"""

    def _save_validation_rows(
        self, version_id: int, rows: list[dict[str, Any]]
    ) -> None:
        """验证明细钩子；子类可保存逐窗口结果而不复制闭环编排。"""

    def _sample_task(
        self,
        task: WindowControlTask,
        version_id: int,
        client: LlmClient,
        count: int,
        *,
        diversify: bool = False,
    ) -> list[dict[str, Any]]:
        """并发生成多条独立策略轨迹，并逐条计算可解释奖励。"""

        def one_sample(_: int, hint: str | None = None) -> dict[str, Any] | None:
            retriever = self._build_retriever(task, version_id)
            service = RagDecisionService(
                self.rag_config, retriever, self.mechanism_retriever, client
            )
            try:
                if hint:
                    result = service.decide(deepcopy(task.window_context), sampling_hint=hint)
                else:
                    result = service.decide(deepcopy(task.window_context))
            except Exception as error:
                # 无效JSON、越界动作和API单次失败在离线评价中记为无效轨迹，不中断整轮。
                self._record_runtime_error("candidate", error)
                return None
            reward = self._evaluate_strategy(result, task)
            reward_payload = reward.as_dict()
            # RAG基础校验通过后，训练动作目录仍可能拒绝该策略。此时不能计入
            # 合法率；验证阶段按缺失候选补采，持续非法时由准入门禁拒绝。
            if not reward_payload.get("valid", True):
                self._record_runtime_error(
                    "candidate", ValueError(reward_payload.get("error", "奖励器拒绝非法策略"))
                )
                return None
            return {"strategy": result["strategy"], "reward": reward_payload}

        sampling = self.training_config["sampling"]
        candidate_workers = int(
            sampling.get("candidate_max_workers", sampling.get("max_workers", 1))
        )
        workers = min(max(1, candidate_workers), count)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(one_sample, range(count)))
        results = [result for result in results if result is not None]
        initial_unique = len({_strategy_signature(row["strategy"]) for row in results})
        extra_calls = 0
        exploration_attempts = []
        proposed_action_ids: set[str] = set()
        retries = int(sampling.get("diversity_retries_per_task", 0)) if diversify else 0
        for _ in range(retries):
            if results and all(
                row["strategy"]["decision"] == "no_adjustment"
                and row["reward"]["total"] == 1.0 for row in results
            ):
                break
            seen: set[str] = set()
            duplicate = None
            for index, result in enumerate(results):
                signature = _strategy_signature(result["strategy"])
                if signature in seen:
                    duplicate = index
                    break
                seen.add(signature)
            scores = [row["reward"]["total"] for row in results]
            gap = max(scores) - min(scores) if scores else 0.0
            if duplicate is None and (len(results) < 2 or gap >= float(self.training_config.get("reflection", {}).get("minimum_reward_gap", 0.05))):
                break
            if duplicate is None:
                duplicate = len(results) - 1
            previous = sorted({_strategy_signature(row["strategy"]) for row in results})
            observed_ids = {row["reward"].get("selected_action_id") for row in results}
            rankings = results[0]["reward"].get("action_rankings", []) if results else []
            untried = [row for row in rankings if row.get("action_id") not in observed_ids | proposed_action_ids]
            # 排名只是预测假设；最终必须由LLM返回策略并经同一奖励器评分。
            target = untried[0] if untried else None
            if target and proposed_action_ids:
                observed_predictions = [row["reward"].get("prediction_reward") for row in results]
                observed_predictions = [value for value in observed_predictions if value is not None]
                if observed_predictions:
                    target = max(untried, key=lambda row: min(
                        abs(float(row.get("predictive_reward", 0)) - value) for value in observed_predictions
                    ))
            if target:
                proposed_action_ids.add(target["action_id"])
            hint = (
                "当前窗口已采样以下动作：" + "; ".join(previous)
                + "。请重新独立审查证据，优先探索另一种有证据支持的合法参数组合或幅度。"
                "不要为了不同而强行调控；如果没有合理替代动作，允许保持相同决策。"
                "这是离线反事实探索，不是线上执行指令。请具体审查未尝试动作，"
                "不要仅重复已有经验；允许拒绝不适用的假设并说明理由。仍只输出一个最终决策JSON。"
                "对保持和调控使用同样的证据标准，不能仅因处于规格内或实际重量跟随设定就排除调控。"
                "预测排名仅是待检验假设；按本次评分来源理解已采样奖励，不能把预测偏好当作人工真值。"
            )
            if target:
                hint += "本次待检验的目录动作与预测诊断：" + json.dumps(target, ensure_ascii=False)
            hint += "已采样动作的真实评分：" + json.dumps([
                {"action": _strategy_signature(row["strategy"]), "reward": row["reward"]["total"]}
                for row in results
            ], ensure_ascii=False)
            replacement = one_sample(0, hint)
            extra_calls += 1
            exploration_attempts.append({
                "target_action_id": target.get("action_id") if target else None,
                "response": replacement,
                "accepted": replacement is not None and _strategy_signature(replacement["strategy"]) not in previous,
            })
            if replacement is not None and _strategy_signature(replacement["strategy"]) not in previous:
                results[duplicate] = replacement
        if diversify:
            self._save_sampling_audit({
                "task_id": task.task_id, "requested_candidates": count,
                "extra_decision_calls": extra_calls, "valid_candidates": len(results),
                "initial_distinct_actions": initial_unique,
                "final_distinct_actions": len({_strategy_signature(row["strategy"]) for row in results}),
                "reward_gap": max(row["reward"]["total"] for row in results) - min(row["reward"]["total"] for row in results) if results else 0.0,
                "exploration_attempts": exploration_attempts,
            })
        return results

    def _save_sampling_audit(self, row: dict[str, Any]) -> None:
        """审计钩子；记录训练探索补采的额外调用与动作多样性。"""

    def _save_reflection_audit(self, row: dict[str, Any]) -> None:
        """审计钩子；混合路线保存逐窗口原始反思及筛选原因。"""

    def _save_aggregation_audit(self, rows: list[dict[str, Any]]) -> None:
        """审计钩子；混合路线保存建议分组及独立窗口支持数。"""

    def _evaluate_strategy(self, result: dict[str, Any], task: WindowControlTask) -> Any:
        """奖励扩展点：允许混合路线使用本次真正发送给LLM的检索案例。"""

        return self.reward.evaluate(result["strategy"], task)

    def _build_retriever(
        self, task: WindowControlTask, version_id: int
    ) -> RagRetriever:
        """创建当前任务的检索器；子路线可覆盖它以限制案例数据范围。"""

        return RagRetriever(self.kb, self.rag_config, experience_version_id=version_id)

    def _reflect(
        self,
        task: WindowControlTask,
        trajectories: list[dict[str, Any]],
        version_id: int,
    ) -> list[dict[str, Any]]:
        """让大模型比较高低奖励轨迹，提出少量可泛化经验增改。"""

        retrieval = self._build_retriever(task, version_id).retrieve(task.window_context)
        maximum = int(self.training_config["reflection"]["max_operations_per_task"])
        evidence = self._reflection_action_evidence(trajectories)
        if self.training_config["reflection"].get("require_action_evidence", False) and not evidence:
            self._save_reflection_audit({
                "task_id": task.task_id, "status": "skipped_no_action_evidence",
                "rewards": [item["reward"]["total"] for item in trajectories],
                "accepted": [], "rejected": [{"reason": "no_action_evidence"}],
            })
            return []
        prompt = {
            "task": "根据候选策略的奖励差异或高奖励一致策略，提出可泛化的经验库增改。",
            "requirements": {
                "max_operations": maximum,
                "allowed_operations": ["add", "modify"],
                "rule_max_chinese_chars": 120,
                "experience_semantics": (
                    "调控经验归纳适用状态、完整参数组合、方向和幅度选择依据。允许在证据支持的"
                    "动作范围内提出具体幅度或窄范围候选，但不能把单窗口最优声称为普遍最优，"
                    "跨窗口支持仍须由后续聚合与验证确认。不调控经验归纳保持参数不变的适用条件，"
                    "recommended_decision为no_adjustment且action_guidance为空。"
                ),
                "modify_experience_id_must_come_from": [
                    item["experience_id"] for item in retrieval["experiences"]
                ],
                "allowed_action_ranges": self.rag_config["strategy"]["allowed_actions"],
                # 经验只能概括当前真正可执行的完整动作，不能把单一离散动作扩写成
                # 动作目录中不存在的方向×幅度笛卡尔积。
                "preset_action_catalog": self.rag_config["strategy"].get(
                    "preset_actions", []
                ),
                "reasoning_usage": (
                    "结合奖励分项审查各候选reasoning_summary中的状态判断、证据套用和"
                    "动作理由；只归纳受到窗口统计与奖励共同支持的内容，不把模型自述"
                    "直接视为事实。先区分是否调控、参数集合、方向与幅度的差异，再解释奖励差异。"
                    "特别核对把规格内、偏差小于标准差、趋势不显著、重量跟随设定或证据缺失"
                    "直接当成无需调控依据的判断；也核对无依据调控的反例，不能一律鼓励调控。"
                ),
                "reward_evidence_usage": (
                    "按轨迹中实际提供的评分来源和有效权重解释奖励：人工参考与预测参考不能混同，"
                    "不能用预测最优覆盖人工动作。区分完整动作匹配与部分动作奖励，不能把部分得分"
                    "称为完整正确。同分或近似同分动作不支持断言唯一最优，不夸大微小差异的物理意义；"
                    "未采样或没有支持证据的动作不得声称已验证。"
                ),
                "aggregation_condition_usage": (
                    "所有适用阈值、单位、趋势和辅助变量条件均须写入conditions，不能仅写在rule中。"
                    "仅措辞调整而没有新证据时不要修改已有经验。同一规则跨窗口复用一致表述；"
                    "不得从单窗口推断未经比较的临界阈值。"
                ),
                "supported_action_ids": sorted(evidence),
                "no_adjustment_rule": (
                    "允许总结高奖励一致的不调控策略；必须描述窗口状态和适用条件，不强行创造动作。"
                    "多个相同的不调控输出不等于正确，须核对实际奖励；没有调控对照时，不得声称已证明调控更差。"
                ),
                "no_adjustment_example": {
                    "conditions": {"recommended_decision": "no_adjustment", "resistance_direction": "any"},
                    "action_guidance": [],
                },
            },
            # 反思模型同样只接收带业务语义的变量统计量，不发送窗口追溯信息、
            # 数据质量对象、第一阶段规则判定或变量角色。这里主动过滤role，确保
            # 旧数据集即使仍保存该字段，也不会将其发送给外部大模型。
            "window_variables": [
                {key: value for key, value in variable.items() if key != "role"}
                for variable in task.window_context.get("llm_input", {}).get("variables", [])
                if isinstance(variable, dict)
            ],
            "trajectories": sorted(trajectories, key=lambda item: item["reward"]["total"], reverse=True),
            "retrieved_experiences": retrieval["experiences"],
            "output_schema": {
                "operations": [
                    {
                        "operation": "add或modify",
                        "experience_id": "modify时必填",
                        "rule": "简洁中文经验",
                        "conditions": {"resistance_direction": "high或low或any", "recommended_decision": "adjust或no_adjustment"},
                        "action_guidance": [
                            {
                                "parameter": "白名单参数",
                                "device_field": "设备字段",
                                "direction": "increase或decrease",
                                "delta_range": {"min": -3, "max": -1, "step": 1},
                            }
                        ],
                        "rationale": "该经验如何解释奖励差异",
                    }
                ]
            },
        }
        system = (
            "你是Training-Free经验反思器。根据奖励差异或高奖励一致策略总结"
            "可复用决策规则，不复述单个案例，不编造机理。"
            "经验必须表达候选参数、调节方向和相关规则。"
            "根据实际奖励审查漏调控、误调控以及参数、方向、幅度错误，不把决策理由的措辞当作证据。"
            "不调控经验应明确保持参数不变的条件，并使用空action_guidance。"
            "只输出JSON对象。"
        )
        user_prompt = json.dumps(prompt, ensure_ascii=False, indent=2)
        retries = int(self.training_config["reflection"].get("validation_retries", 1))
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            raw_response = ""
            try:
                raw_response = self.reflection_client.complete(system, user_prompt)
                response = parse_json_response(raw_response)
                rejected: list[dict[str, Any]] = []
                accepted = self._validate_reflections(
                    response,
                    retrieval,
                    maximum,
                    evidence_action_ids=evidence,
                    rejections=rejected,
                )
                if not response.get("operations"):
                    rejected.append({"reason": "model_returned_no_operations"})
                self._save_reflection_audit({
                    "task_id": task.task_id, "attempt": attempt + 1,
                    "status": "processed", "raw_response": raw_response,
                    "supported_action_ids": sorted(evidence),
                    "accepted": accepted, "rejected": rejected,
                })
                return accepted
            except Exception as error:
                last_error = error
                self._save_reflection_audit({
                    "task_id": task.task_id, "attempt": attempt + 1,
                    "status": "response_error", "raw_response": raw_response,
                    "accepted": [], "rejected": [{"reason": "response_error", "error": str(error)[:240]}],
                })
                if attempt < retries:
                    # 只发送简短的格式错误，不回显API密钥或原始完整响应。下一次调用
                    # 仍使用同一窗口证据，要求模型重新输出完整JSON对象。
                    user_prompt = (
                        json.dumps(prompt, ensure_ascii=False, indent=2)
                        + "\n\n上一次反思输出无法解析或未通过结构校验："
                        + " ".join(str(error).split())[:240]
                        + "。请重新只输出符合output_schema的完整JSON对象。"
                    )
        assert last_error is not None
        self._record_runtime_error("reflection", last_error)
        return []

    def _reflection_action_evidence(
        self, trajectories: list[dict[str, Any]]
    ) -> set[str]:
        """提取可支持经验概括的高奖励动作ID和预测最优动作ID。"""

        if not trajectories:
            return set()
        rewards = [float(item["reward"]["total"]) for item in trajectories]
        best_reward = max(rewards)
        tolerance = float(
            self.training_config["reflection"].get("high_reward_tolerance", 0.05)
        )
        minimum = float(
            self.training_config["reflection"].get("minimum_high_reward", 0.75)
        )
        action_ids: set[str] = set()
        minimum_gap = float(self.training_config["reflection"].get("minimum_reward_gap", 0.05))
        relative_evidence = (
            self.training_config["reflection"].get("evidence_mode") == "source_aware"
            and all(item["reward"].get("sample_source") == "unadjusted_low_pass" for item in trajectories)
            and best_reward > 0
            and best_reward - min(rewards) + 1e-12 >= minimum_gap
        )
        for trajectory, reward in zip(trajectories, rewards):
            best_action_id = trajectory["reward"].get("best_action_id")
            if best_action_id:
                action_ids.add(str(best_action_id))
            relative_winner = relative_evidence and reward - min(rewards) + 1e-12 >= minimum_gap
            if (reward >= minimum or relative_winner) and reward > 0 and reward + 1e-12 >= best_reward - tolerance:
                selected = trajectory["reward"].get("selected_action_id")
                if selected:
                    action_ids.add(str(selected))
        return action_ids

    def _record_runtime_error(self, stage: str, error: Exception) -> None:
        """线程安全地聚合异常类型和短消息，避免训练失败仍表现为“没有经验”。"""

        message = " ".join(str(error).split())[:240] or "无错误消息"
        key = f"{stage}:{type(error).__name__}:{message}"
        with self._runtime_error_lock:
            self._runtime_errors[key] += 1

    def _validate_reflections(
        self,
        response: dict[str, Any],
        retrieval: dict[str, Any],
        maximum: int,
        evidence_action_ids: set[str] | None = None,
        rejections: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        operations = response.get("operations", [])
        if not isinstance(operations, list):
            raise ValueError("operations必须为列表")
        valid_ids = {item["experience_id"] for item in retrieval["experiences"]}
        allowed = self.rag_config["strategy"]["allowed_actions"]
        valid: list[dict[str, Any]] = []
        def reject(operation: Any, reason: str) -> None:
            if rejections is not None:
                rejections.append({"operation": operation, "reason": reason})

        for operation in operations[maximum:]:
            reject(operation, "max_operations_exceeded")
        for operation in operations[:maximum]:
            if not isinstance(operation, dict) or operation.get("operation") not in {"add", "modify"}:
                reject(operation, "invalid_operation")
                continue
            if operation["operation"] == "modify" and operation.get("experience_id") not in valid_ids:
                reject(operation, "unknown_experience_id")
                continue
            if not str(operation.get("rule", "")).strip():
                reject(operation, "empty_rule")
                continue
            conditions = operation.get("conditions", {})
            if not isinstance(conditions, dict):
                reject(operation, "invalid_conditions")
                continue
            from .retrieval import validate_experience_conditions
            try:
                validate_experience_conditions(conditions)
            except ValueError:
                reject(operation, "invalid_conditions")
                continue
            decision = conditions.get("recommended_decision", "adjust")
            guidance = operation.get("action_guidance", [])
            if decision == "no_adjustment":
                if guidance != []:
                    reject(operation, "no_adjustment_requires_empty_guidance")
                    continue
                valid.append(operation)
                continue
            if decision != "adjust":
                reject(operation, "invalid_recommended_decision")
                continue
            if not isinstance(guidance, list) or not guidance:
                reject(operation, "adjust_requires_guidance")
                continue
            if any(not _valid_generalized_guidance(item, allowed) for item in guidance):
                reject(operation, "invalid_action_guidance")
                continue
            # 明确拒绝旧版单点幅度字段，防止反思经验重新退化为案例动作复述。
            if any("median_delta" in item or "delta" in item for item in guidance):
                reject(operation, "fixed_delta_field")
                continue
            valid.append(operation)
        return valid

    def _aggregate_proposals(self, reflections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """合并指向同一经验或同一动作模式的建议，并应用最小支持数门槛。"""

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for proposal in reflections:
            proposal = deepcopy(proposal)
            proposal["action_guidance"] = sorted(
                proposal.get("action_guidance", []), key=lambda item: str(item.get("parameter", ""))
            )
            # 旧建议未声明决策时等价于adjust，不能因字段省略而拆成不同分组。
            proposal.setdefault("conditions", {}).setdefault("recommended_decision", "adjust")
            signature = json.dumps(
                {
                    "conditions": proposal.get("conditions", {}),
                    "action_guidance": proposal.get("action_guidance", []),
                    # 文本仍可能包含未结构化的前提；不能把不同规则的窗口数
                    # 当作第一条规则的支持数。仅折叠空白，不猜测语义等价。
                    "rule": " ".join(str(proposal.get("rule", "")).split()),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            if proposal["operation"] == "modify":
                # 同一经验ID可能收到方向或参数完全不同的修改建议。必须连同动作模式
                # 分组，否则会选用第一条规则，却把其他规则的动作证据错误合并进来。
                key = f"modify:{proposal['experience_id']}:{signature}"
            else:
                key = f"add:{signature}"
            groups[key].append(proposal)
        minimum = int(self.training_config["reflection"]["minimum_proposal_support"])
        aggregated: list[dict[str, Any]] = []
        audit: list[dict[str, Any]] = []
        for proposals in groups.values():
            support_tasks = {
                str(proposal.get("_support_task_id", f"legacy-proposal-{index}"))
                for index, proposal in enumerate(proposals)
            }
            audit.append({
                "proposals": proposals, "support_tasks": sorted(support_tasks),
                "support_count": len(support_tasks), "minimum_support": minimum,
                "status": "accepted" if len(support_tasks) >= minimum else "rejected",
                "reason": "supported" if len(support_tasks) >= minimum else "insufficient_distinct_windows",
            })
            if len(support_tasks) < minimum:
                continue
            support_action_ids = sorted({
                str(action_id)
                for proposal in proposals
                for action_id in proposal.get("_support_action_ids", [])
            })
            chosen = deepcopy(proposals[0])
            chosen.pop("_support_action_ids", None)
            chosen.pop("_support_task_id", None)
            chosen["proposal_support"] = len(support_tasks)
            if support_action_ids:
                chosen["support_action_ids"] = support_action_ids
            aggregated.append(chosen)
        # 同一ID的互斥修改不可按输入顺序覆盖：选择支持最多的一组；
        # 并列时全部暂缓，保留原经验，等待更多独立窗口证据。
        modifications: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for proposal in aggregated:
            if proposal["operation"] == "modify":
                modifications[str(proposal["experience_id"])].append(proposal)
        removed = set()
        for identifier, alternatives in modifications.items():
            if len(alternatives) < 2:
                continue
            maximum_support = max(item["proposal_support"] for item in alternatives)
            winners = [item for item in alternatives if item["proposal_support"] == maximum_support]
            winner = winners[0] if len(winners) == 1 else None
            for item in alternatives:
                if item is not winner:
                    removed.add(id(item))
                    audit.append({"status": "rejected", "reason": "conflicting_modification",
                                  "experience_id": identifier, "proposal": item,
                                  "resolution": "support_tie" if winner is None else "lower_support"})
        aggregated = [item for item in aggregated if id(item) not in removed]
        self._save_aggregation_audit(audit)
        return aggregated

    def _evaluate_version(
        self,
        version_id: int,
        tasks: list[WindowControlTask],
        *,
        candidates_per_task: int | None = None,
    ) -> dict[str, Any]:
        """评价一个经验版本，可由测试入口覆盖每个窗口的决策次数。

        默认读取验证集采样次数。测试集需要单次确定性决策时，由调用方显式传入1，
        不临时修改共享配置，避免并发评价时验证和测试互相影响。
        """

        count = int(
            candidates_per_task
            if candidates_per_task is not None
            else self.training_config["sampling"]["evaluation_candidates_per_task"]
        )
        if count < 1:
            raise ValueError("每个评价窗口的候选次数至少为1")
        total_attempts = len(tasks) * count
        rewards: list[float] = []
        valid = 0
        kind_rewards: dict[str, list[float]] = defaultdict(list)
        kind_valid: Counter[str] = Counter()
        kind_attempts: Counter[str] = Counter()
        detail_rows: list[dict[str, Any]] = []
        def evaluate_task(
            task: WindowControlTask,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            trajectories: list[dict[str, Any]] = []
            sampling_attempts = []
            retries = int(
                self.training_config["sampling"].get("evaluation_task_retries", 2)
            )
            # 决策服务内部已有格式修正；这里再对“整个候选最终失败”补采缺失数量。
            # 基线或候选任一侧缺样本都会扭曲奖励比较，因此宁可增加少量API调用，
            # 也不把空响应直接按0分当成经验版本效果。
            for _attempt in range(retries + 1):
                missing = count - len(trajectories)
                if missing <= 0:
                    break
                received = self._sample_task(task, version_id, self.evaluation_client, missing)
                trajectories.extend(received)
                sampling_attempts.append({
                    "phase": "initial", "round": _attempt,
                    "requested": missing, "received": len(received),
                })
            return ({
                "task_id": task.task_id,
                "sample_kind": task.sample_kind,
                "trajectories": trajectories,
                "sampling_attempts": sampling_attempts,
            }, trajectories)

        split_name = "测试" if getattr(self, "_evaluation_file_prefix", "validation") == "test" else "验证"
        evaluation_results = self._map_tasks_with_progress(
            stage=f"{split_name}版本{version_id}",
            tasks=tasks,
            worker=evaluate_task,
        )
        # 等整批请求结束后，仅串行恢复缺失候选，避开首轮的并发压力。
        # 不替换已成功的低分决策；两版本和测试使用相同策略，计分分母保持不变。
        task_by_id = {task.task_id: task for task in tasks}
        sampling = self.training_config["sampling"]
        missing_before = sum(count - len(items) for _, items in evaluation_results)
        recovery_rounds = int(sampling.get("evaluation_recovery_rounds", 0))
        recovery_delay = float(sampling.get("evaluation_recovery_delay_seconds", 1.0))
        for recovery_round in range(recovery_rounds):
            pending = [(row, items) for row, items in evaluation_results if len(items) < count]
            if not pending:
                break
            if sampling.get("show_progress", True):
                print(
                    f"[{split_name}版本{version_id}] 收尾补采 {recovery_round + 1}/{recovery_rounds}："
                    f"缺失{sum(count - len(items) for _, items in pending)}条，串行请求",
                    file=sys.stderr, flush=True,
                )
            for row, items in pending:
                # 每个缺失位置最多在本轮请求一次，包含失败请求之间的冷却。
                for _ in range(count - len(items)):
                    time.sleep(min(30.0, recovery_delay * (2 ** min(recovery_round, 5))))
                    received = self._sample_task(
                        task_by_id[row["task_id"]], version_id, self.evaluation_client, 1
                    )
                    items.extend(received)
                    row["sampling_attempts"].append({
                        "phase": "recovery", "round": recovery_round + 1,
                        "requested": 1, "received": len(received),
                    })
        missing_after = sum(count - len(items) for _, items in evaluation_results)
        for row, trajectories in evaluation_results:
            detail_rows.append(row)
            valid += len(trajectories)
            local_rewards = [item["reward"]["total"] for item in trajectories]
            local_rewards.extend([0.0] * (count - len(trajectories)))
            rewards.extend(local_rewards)
            kind = str(row["sample_kind"])
            kind_rewards[kind].extend(local_rewards)
            kind_valid[kind] += len(trajectories)
            kind_attempts[kind] += count
        self._save_validation_rows(version_id, detail_rows)
        return {
            "version_id": version_id,
            "task_count": len(tasks),
            "candidates_per_task": count,
            "attempts": total_attempts,
            "valid_count": valid,
            "sampling_recovery": {
                "missing_before_recovery": missing_before,
                "recovered_count": missing_before - missing_after,
                "missing_count": missing_after,
                "requested_candidates": sum(
                    attempt["requested"] for row, _ in evaluation_results
                    for attempt in row["sampling_attempts"]
                ),
            },
            "valid_rate": valid / total_attempts if total_attempts else 0.0,
            "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
            "by_sample_kind": {
                kind: {
                    "attempts": kind_attempts[kind],
                    "valid_count": kind_valid[kind],
                    "valid_rate": (
                        kind_valid[kind] / kind_attempts[kind]
                        if kind_attempts[kind] else 0.0
                    ),
                    "mean_reward": (
                        sum(values) / len(values) if values else 0.0
                    ),
                }
                for kind, values in sorted(kind_rewards.items())
            },
        }

    def _admission_decision(
        self, baseline: dict[str, Any], candidate: dict[str, Any]
    ) -> tuple[bool, str]:
        admission = self.training_config["admission"]
        minimum_baseline_valid = float(
            admission.get("minimum_baseline_valid_rate", 1.0)
        )
        minimum_candidate_valid = float(
            admission.get("minimum_candidate_valid_rate", 1.0)
        )
        if float(baseline["valid_rate"]) < minimum_baseline_valid:
            return False, (
                f"拒绝：基线验证合法率{float(baseline['valid_rate']):.4f}低于"
                f"最低要求{minimum_baseline_valid:.4f}，版本比较可能受API失败污染"
            )
        if float(candidate["valid_rate"]) < minimum_candidate_valid:
            return False, (
                f"拒绝：候选验证合法率{float(candidate['valid_rate']):.4f}低于"
                f"最低要求{minimum_candidate_valid:.4f}"
            )
        improvement = candidate["mean_reward"] - baseline["mean_reward"]
        valid_regression = baseline["valid_rate"] - candidate["valid_rate"]
        selection_metric = admission.get("selection_metric", "reward_only")
        accuracy_improvement = None
        if selection_metric == "reward_or_accuracy":
            before = baseline.get("exact_action_accuracy", {})
            after = candidate.get("exact_action_accuracy", {})
            if not before or not after or before.get("attempts", 0) <= 0 or before.get("attempts") != after.get("attempts"):
                return False, "拒绝：联合准入需要基线与候选具有相同且非零的准确率评价次数"
            accuracy_improvement = float(after["accuracy"]) - float(before["accuracy"])
            if not math.isfinite(accuracy_improvement) or not math.isfinite(improvement):
                return False, "拒绝：联合准入指标不是有限数"
            if improvement < -1e-12 or accuracy_improvement < -1e-12:
                return False, "拒绝：联合准入要求总体奖励和准确率均不下降"
            reward_passed = improvement + 1e-12 >= float(admission["minimum_mean_reward_improvement"])
            accuracy_passed = accuracy_improvement + 1e-12 >= float(admission["minimum_exact_action_accuracy_improvement"])
            if not (reward_passed or accuracy_passed):
                return False, (
                    f"拒绝：奖励提升{improvement:.6f}未达到{float(admission['minimum_mean_reward_improvement']):.4f}，"
                    f"准确率提升{accuracy_improvement * 100:.2f}个百分点未达到"
                    f"{float(admission['minimum_exact_action_accuracy_improvement']) * 100:.2f}个百分点"
                )
        elif selection_metric == "reward_only":
            if improvement < float(admission["minimum_mean_reward_improvement"]):
                return False, f"拒绝：平均奖励提升{improvement:.4f}未达到准入阈值"
        else:
            raise ValueError(f"未知准入指标: {selection_metric}")
        if valid_regression > float(admission["maximum_valid_rate_regression"]):
            return False, f"拒绝：合法策略率下降{valid_regression:.4f}超过允许值"
        protected = admission.get("maximum_mean_reward_regression_by_kind", {})
        for kind, maximum_regression in protected.items():
            baseline_kind = baseline.get("by_sample_kind", {}).get(kind)
            candidate_kind = candidate.get("by_sample_kind", {}).get(kind)
            if baseline_kind is None or candidate_kind is None:
                return False, f"拒绝：受保护样本类型{kind}缺少基线或候选验证结果"
            regression = (
                float(baseline_kind["mean_reward"])
                - float(candidate_kind["mean_reward"])
            )
            if regression > float(maximum_regression) + 1e-12:
                return False, (
                    f"拒绝：受保护样本类型{kind}平均奖励下降{regression:.4f}，"
                    f"超过允许值{float(maximum_regression):.4f}"
                )
            if accuracy_improvement is not None:
                before = baseline["exact_action_accuracy"].get("by_sample_kind", {}).get(kind)
                after = candidate["exact_action_accuracy"].get("by_sample_kind", {}).get(kind)
                if not before or not after:
                    return False, f"拒绝：受保护样本类型{kind}缺少准确率记录"
                if float(after["accuracy"]) + 1e-12 < float(before["accuracy"]):
                    return False, f"拒绝：受保护样本类型{kind}准确率下降"
        if accuracy_improvement is not None:
            return True, (
                f"准入：奖励提升{improvement:.6f}，准确率提升{accuracy_improvement * 100:.2f}个百分点；"
                f"{'奖励' if reward_passed else '准确率'}提升达到阈值，其他保护条件满足要求"
            )
        return True, f"准入：平均奖励提升{improvement:.4f}且合法策略率满足要求"


def _strategy_signature(strategy: dict[str, Any]) -> str:
    return json.dumps({
        "decision": strategy["decision"],
        "actions": sorted(
            [(item["parameter"], float(item["delta"])) for item in strategy.get("actions", [])]
        ),
    }, ensure_ascii=False, sort_keys=True)


def _valid_generalized_guidance(
    guidance: Any,
    allowed_actions: dict[str, dict[str, Any]],
) -> bool:
    """校验反思经验中的“参数×方向×范围”是否落在动作白名单内。"""

    if not isinstance(guidance, dict):
        return False
    parameter = guidance.get("parameter")
    if parameter not in allowed_actions:
        return False
    constraint = allowed_actions[parameter]
    if guidance.get("device_field") != constraint["device_field"]:
        return False
    direction = guidance.get("direction")
    if direction not in {"increase", "decrease"}:
        return False
    delta_range = guidance.get("delta_range")
    if not isinstance(delta_range, dict):
        return False
    try:
        lower = float(delta_range["min"])
        upper = float(delta_range["max"])
        step = float(delta_range["step"])
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (lower, upper, step)) or lower > upper or step <= 0:
        return False
    if lower < float(constraint["min_delta"]) or upper > float(constraint["max_delta"]):
        return False
    if abs(step - float(constraint["step"])) > 1e-9:
        return False
    if direction == "increase" and lower <= 0:
        return False
    if direction == "decrease" and upper >= 0:
        return False
    return True


def build_training_clients(
    rag_config: dict[str, Any], training_config: dict[str, Any]
) -> tuple[OpenAICompatibleClient, OpenAICompatibleClient, OpenAICompatibleClient]:
    """为训练采样、确定性验证和经验反思创建独立API客户端。"""

    sampling = OpenAICompatibleClient.from_config(rag_config)
    evaluation = OpenAICompatibleClient.from_config(rag_config)
    reflection = OpenAICompatibleClient.from_config(rag_config)
    sampling.temperature = float(training_config["sampling"]["training_temperature"])
    reflection.temperature = float(training_config["sampling"]["training_temperature"])
    evaluation.temperature = float(training_config["sampling"]["evaluation_temperature"])
    return sampling, evaluation, reflection
