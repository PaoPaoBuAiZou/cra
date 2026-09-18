"""第二阶段RAG配置读取与校验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


# RAG决策支持的两种窗口输入模式。集中定义可以让配置校验、命令行参数和决策
# 服务共享同一组合法值，防止不同模块出现名称不一致。
SUPPORTED_INPUT_MODES = {"rule_pass_rate", "llm_full_judgement"}


def load_rag_config(path: str | Path, *, llm: dict[str, Any]) -> dict[str, Any]:
    """读取RAG配置，并检查检索、模型和动作约束必需段。

    这里只检查无需连接外部系统即可确定的问题。API密钥允许暂时为空，以便用户
    先执行知识库构建和检索预览；真正运行``decide``时由API客户端再次校验。
    """

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(llm, dict):
        raise ValueError("config.yaml的llm必须是配置对象")
    config["llm"] = dict(llm)
    for section in ("retrieval", "llm", "strategy"):
        if section not in config:
            raise ValueError(f"RAG配置缺少必需段: {section}")
    strategy = config["strategy"]
    retrieval = config["retrieval"]
    llm = config["llm"]
    mechanism = config.get("mechanism", {})
    prompt_statistics = config.get("prompt", {}).get("window_statistics", {})
    minimum_reasoning_chars = int(strategy.get("reasoning_summary_min_chars", 100))
    maximum_reasoning_chars = int(strategy.get("reasoning_summary_max_chars", 1000))
    if minimum_reasoning_chars < 1 or maximum_reasoning_chars < minimum_reasoning_chars:
        raise ValueError(
            "strategy.reasoning_summary字符限制必须满足1<=min_chars<=max_chars"
        )
    if mechanism:
        knowledge = mechanism.get("knowledge", [])
        if bool(mechanism.get("enabled", False)) and not knowledge:
            raise ValueError("mechanism.enabled=true时knowledge不能为空")
        if not isinstance(knowledge, list):
            raise ValueError("mechanism.knowledge必须是数组")
        mechanism_ids: set[str] = set()
        required = {
            "mechanism_id", "title", "prompt_summary", "statement", "decision_implication",
            "applicability", "evidence_level", "related_variables",
        }
        for index, item in enumerate(knowledge):
            if not isinstance(item, dict) or not required.issubset(item):
                raise ValueError(
                    f"mechanism.knowledge[{index}]必须包含{sorted(required)}"
                )
            # 机理条目只能解释关系和证据边界。可执行参数、方向和幅度必须留在经验
            # 与动作空间中，防止绕过经验版本控制和动作奖励直接暗示LLM。
            forbidden = {
                "action_guidance", "recommended_action", "direction", "delta_range"
            }
            if forbidden & set(item):
                raise ValueError(
                    f"mechanism.knowledge[{index}]不能包含具体调控字段"
                )
            mechanism_id = str(item["mechanism_id"]).strip()
            if not mechanism_id or mechanism_id in mechanism_ids:
                raise ValueError("机理知识ID不能为空或重复")
            mechanism_ids.add(mechanism_id)
            if not str(item["prompt_summary"]).strip():
                raise ValueError(
                    f"mechanism.knowledge[{index}].prompt_summary不能为空"
                )
            related_variables = item["related_variables"]
            if not isinstance(related_variables, list) or not related_variables or any(
                not isinstance(variable, str) or not variable.strip()
                for variable in related_variables
            ):
                raise ValueError(
                    f"mechanism.knowledge[{index}].related_variables必须是非空字符串数组"
                )
            sources = item.get("sources", [])
            if not isinstance(sources, list) or any(
                not isinstance(source, dict)
                or not str(source.get("name", "")).strip()
                or not str(source.get("url", "")).strip()
                for source in sources
            ):
                raise ValueError(
                    f"mechanism.knowledge[{index}].sources必须是name/url对象数组"
                )
    if prompt_statistics:
        significant_digits = int(prompt_statistics.get("significant_digits", 4))
        if not 1 <= significant_digits <= 10:
            raise ValueError(
                "prompt.window_statistics.significant_digits必须在1到10之间"
            )
        default_statistics = prompt_statistics.get("default_statistics")
        if (
            not isinstance(default_statistics, list)
            or not default_statistics
            or any(not isinstance(item, str) or not item for item in default_statistics)
        ):
            raise ValueError(
                "prompt.window_statistics.default_statistics必须是非空字符串数组"
            )
        assigned_variables: set[str] = set()
        for index, profile in enumerate(prompt_statistics.get("profiles", [])):
            if not isinstance(profile, dict):
                raise ValueError(f"窗口统计配置profiles[{index}]必须是对象")
            variables = profile.get("variables")
            statistics = profile.get("statistics")
            if (
                not isinstance(variables, list)
                or not variables
                or any(not isinstance(item, str) or not item for item in variables)
            ):
                raise ValueError(f"窗口统计配置profiles[{index}].variables不能为空")
            if (
                not isinstance(statistics, list)
                or not statistics
                or any(not isinstance(item, str) or not item for item in statistics)
            ):
                raise ValueError(f"窗口统计配置profiles[{index}].statistics不能为空")
            duplicates = assigned_variables & set(variables)
            if duplicates:
                raise ValueError(f"窗口统计变量不能重复分组: {sorted(duplicates)}")
            assigned_variables.update(str(item) for item in variables)
    for key in ("base_url", "api_key", "model", "timeout_seconds", "temperature", "max_tokens"):
        if key not in llm:
            raise ValueError(f"RAG配置的llm段缺少参数: {key}")
    if int(llm["timeout_seconds"]) <= 0 or int(llm["max_tokens"]) <= 0:
        raise ValueError("llm.timeout_seconds和llm.max_tokens必须大于0")
    if not 0 <= float(llm["temperature"]) <= 2:
        raise ValueError("llm.temperature必须在0到2之间")
    if int(retrieval["positive_case_top_k"]) <= 0 or int(retrieval["experience_top_k"]) <= 0:
        raise ValueError("案例和经验Top-K必须大于0")
    minimum_similarity = float(retrieval["minimum_similarity_score"])
    if not 0 <= minimum_similarity <= 1:
        raise ValueError("retrieval.minimum_similarity_score必须在[0, 1]内")
    if int(retrieval.get("minimum_matched_statistics", 1)) <= 0:
        raise ValueError("retrieval.minimum_matched_statistics必须大于0")
    numeric_features = retrieval.get("numeric_features")
    if not isinstance(numeric_features, dict) or not numeric_features:
        raise ValueError("retrieval.numeric_features必须是非空对象")
    action_policy = retrieval.get("case_action_policy", {})
    if action_policy:
        for key in ("decision_parameter", "decision_device_field", "linked_device_fields"):
            if key not in action_policy:
                raise ValueError(f"retrieval.case_action_policy缺少参数: {key}")
        if not isinstance(action_policy["linked_device_fields"], list):
            raise ValueError("retrieval.case_action_policy.linked_device_fields必须是数组")
        if float(action_policy.get("delta_tolerance", 1e-6)) < 0:
            raise ValueError("retrieval.case_action_policy.delta_tolerance不能小于0")
        decision_parameter = str(action_policy["decision_parameter"])
        if decision_parameter not in strategy["allowed_actions"]:
            raise ValueError(
                "retrieval.case_action_policy.decision_parameter必须位于动作白名单"
            )
    for feature, statistics in numeric_features.items():
        if not isinstance(statistics, dict) or not statistics:
            raise ValueError(f"检索特征{feature}必须配置至少一个统计量")
        for statistic, definition in statistics.items():
            if not isinstance(definition, dict):
                raise ValueError(f"检索项{feature}.{statistic}必须是对象")
            if float(definition.get("weight", 0)) <= 0:
                raise ValueError(f"检索项{feature}.{statistic}.weight必须大于0")
            if float(definition.get("scale", 0)) <= 0:
                raise ValueError(f"检索项{feature}.{statistic}.scale必须大于0")
    input_mode = strategy.get("input_mode")
    if input_mode not in SUPPORTED_INPUT_MODES:
        choices = "、".join(sorted(SUPPORTED_INPUT_MODES))
        raise ValueError(f"strategy.input_mode必须是以下值之一: {choices}")
    if int(strategy["max_actions"]) <= 0:
        raise ValueError("strategy.max_actions必须大于0")
    if not isinstance(strategy.get("enforce_preset_action_catalog", True), bool):
        raise ValueError("strategy.enforce_preset_action_catalog必须是布尔值")
    # 每个动作都必须具备设备字段、单位、上下限和离散步长，供输出校验使用。
    for parameter, constraint in strategy["allowed_actions"].items():
        for key in ("device_field", "unit", "min_delta", "max_delta", "step"):
            if key not in constraint:
                raise ValueError(f"动作{parameter}缺少约束字段: {key}")
        if float(constraint["min_delta"]) > float(constraint["max_delta"]):
            raise ValueError(f"参数{parameter}的min_delta不能大于max_delta")
        if float(constraint["step"]) <= 0:
            raise ValueError(f"参数{parameter}的step必须大于0")
    # 配置了离散动作目录时在启动阶段完成交叉校验，避免运行到API返回后才发现
    # 动作ID重复、幅度越界或策略内容重复。
    if strategy.get("preset_action_grid"):
        from .action_space import expand_action_grid

        strategy["preset_actions"] = expand_action_grid(strategy["preset_action_grid"])
    if strategy.get("preset_actions"):
        from .action_space import PresetActionCatalog

        PresetActionCatalog(strategy["preset_actions"], config)
    return config
