"""RAG提示词构建、大模型调用和最终调控策略硬约束校验。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .llm_api import LlmClient, parse_json_response
from .mechanism import MechanismRetriever
from .retrieval import RagRetriever
from .action_space import PresetActionCatalog


class StrategyValidationError(ValueError):
    """模型输出违反结构或动作安全约束。"""


@dataclass(frozen=True)
class LlmInputEligibility:
    """一个窗口是否应调用大模型，以及做出该结论的可审计原因。

    ``eligible`` 为False不一定表示数据错误。例如在规则门控方案中，吸阻合格率
    已达标的正常窗口会以 ``pass_rate_satisfied`` 原因跳过；只有
    ``data_invalid`` 才表示关键数据质量不足。
    """

    eligible: bool
    reason: str


def assess_llm_input(window_context: dict[str, Any], config: dict[str, Any]) -> LlmInputEligibility:
    """按照配置判断窗口是否应进入RAG大模型。

    两种方案共用严格的数据质量门禁：第一阶段已经标记为``data_invalid``，或者
    ``quality_assessment.data_valid``明确为False的窗口，一律不调用模型。这样
    “全部输入大模型”表示全部有效生产窗口，而不是把缺失关键测量的数据也交给
    模型猜测。
    """

    decision = window_context.get("decision", {})
    quality = window_context.get("quality_assessment", {})
    if decision.get("status") == "data_invalid" or quality.get("data_valid") is False:
        return LlmInputEligibility(False, "data_invalid")

    input_mode = config["strategy"]["input_mode"]
    if input_mode == "llm_full_judgement":
        return LlmInputEligibility(True, "all_valid_windows")

    # 规则门控模式只使用“单支吸阻合格率是否达标”作为调用条件，不依赖第一阶段
    # 的status字段。
    pass_rate = _optional_finite_float(decision.get("pass_rate"))
    minimum = _optional_finite_float(decision.get("min_pass_rate"))
    if pass_rate is None or minimum is None:
        return LlmInputEligibility(False, "missing_pass_rate")
    if pass_rate < minimum:
        return LlmInputEligibility(True, "pass_rate_below_threshold")
    return LlmInputEligibility(False, "pass_rate_satisfied")


class RagDecisionService:
    """把当前窗口、检索证据和大模型组合成一次最终策略决策。"""

    def __init__(
        self,
        config: dict[str, Any],
        retriever: RagRetriever,
        mechanism_retriever: MechanismRetriever,
        llm_client: LlmClient,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.mechanism_retriever = mechanism_retriever
        self.llm_client = llm_client

    def decide(self, window_context: dict[str, Any], *, sampling_hint: str | None = None) -> dict[str, Any]:
        """检索证据并让大模型直接生成一个通过硬约束的最优策略。"""

        eligibility = assess_llm_input(window_context, self.config)
        if not eligibility.eligible:
            raise ValueError(f"当前窗口不满足大模型输入条件: {eligibility.reason}")

        retrieval = self.retriever.retrieve(window_context)
        mechanisms = self.mechanism_retriever.retrieve(window_context)
        system_prompt, user_prompt = build_prompts(window_context, retrieval, mechanisms, self.config)
        if sampling_hint:
            payload = json.loads(user_prompt)
            payload["训练探索提示"] = sampling_hint
            user_prompt = json.dumps(payload, ensure_ascii=False)
        complete_retrieval = {**retrieval, "mechanisms": mechanisms}
        retries = int(self.config["llm"].get("validation_retries", 1))
        errors: list[str] = []
        raw_response = ""
        for attempt in range(retries + 1):
            if attempt:
                user_prompt += (
                    "\n\n上一次输出未通过系统校验。请根据以下错误修正并重新只输出JSON：\n- "
                    + "\n- ".join(errors)
                )
            raw_response = self.llm_client.complete(system_prompt, user_prompt)
            try:
                strategy = parse_json_response(raw_response)
                validate_strategy(strategy, window_context, complete_retrieval, self.config)
                # 只有显式启用预设目录约束时，才把实际动作匹配为内部动作ID。
                # 当前实验关闭该开关，因此RAG模型可以在基础字段、范围和步长内输出
                # 动作，而不会再被26动作组合目录拒绝。
                preset_definitions = self.config["strategy"].get("preset_actions")
                if (
                    self.config["strategy"].get(
                        "enforce_preset_action_catalog", True
                    )
                    and preset_definitions
                ):
                    matched = PresetActionCatalog(
                        preset_definitions, self.config
                    ).match_strategy(strategy)
                    strategy["selected_action_id"] = matched.action_id
                return {
                    "metadata": window_context.get("metadata", {}),
                    "input_decision": window_context.get("decision", {}),
                    "retrieval": complete_retrieval,
                    "strategy": strategy,
                    "decision_source": "llm_rag_direct",
                    # 同时记录采用的输入方案和触发原因，后续比较两种方案时无需
                    # 依赖运行时配置或根据结果反推。
                    "input_mode": self.config["strategy"]["input_mode"],
                    "input_trigger": eligibility.reason,
                    "human_confirmation_required": False,
                }
            except (ValueError, StrategyValidationError, json.JSONDecodeError) as error:
                errors = [str(error)]
        raise StrategyValidationError(
            f"大模型在{retries + 1}次尝试后仍未生成合法策略: {'; '.join(errors)}; 最后输出={raw_response[:1000]}"
        )


def build_prompts(
    window_context: dict[str, Any],
    retrieval: dict[str, Any],
    mechanisms: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[str, str]:
    """构造强调证据边界、唯一策略和严格JSON格式的提示词。"""

    action_description = _action_constraints_for_llm(config)
    input_mode = config["strategy"]["input_mode"]
    schema_example = {
        "decision": "adjust",
        "actions": [
            {
                "parameter": "weight_nominal_target",
                "device_field": "f63",
                "current_value": 323.0,
                "delta": -1.0,
                "recommended_value": 322.0,
                "unit": "mg",
            },
            {
                "parameter": "weight_internal_target",
                "device_field": "f64",
                "current_value": 395.0,
                "delta": -1.0,
                "recommended_value": 394.0,
                "unit": "mg",
            },
        ],
        "confidence": 0.75,
        "expected_effect": "吸阻均值向目标值靠近，并尽量不恶化波动和辅助质量指标",
        "reasoning_summary": (
            "先比较吸阻均值、目标值、波动和趋势，再说明重量及其他关键变量的状态；"
            "随后核对相似案例、经验和机理知识的适用性；比较保持与有依据的调控方案，"
            "解释参数组合、方向与幅度的选择依据，并说明主要风险和不确定性。"
        ),
        "evidence": {"case_ids": [1], "experience_ids": [2], "mechanism_ids": []},
        "risk_notes": ["历史案例相关不等于严格因果"],
    }
    if input_mode == "rule_pass_rate":
        decision_instruction = (
            "当前窗口的数据质量有效，并且规则系统确认单支吸阻合格率低于要求。"
            "请基于窗口统计量和检索证据输出最优策略；如果证据不足以支持安全动作，"
            "仍可明确返回no_adjustment。"
        )
    else:
        decision_instruction = (
            "当前窗口仅通过了数据质量门禁，规则系统没有预先决定是否需要调控。"
            "请先根据带业务描述的窗口变量统计量及检索证据自主判断，"
            "需要调控时输出adjust和动作，不需要时输出no_adjustment和空actions。"
        )

    system_prompt = f"""你是香烟卷接机吸阻调控决策模型。{decision_instruction}
你的任务是基于当前窗口统计量、吸阻调控机理、相似成功案例和经验，判断如何使吸阻接近目标并兼顾波动与其他质量约束。比较保持与有依据的合法调控方案后，只输出一个最终决策，不输出候选集。

必须遵守：
1. 只能按照以下中文动作约束选择变量、方向和幅度；不需要输出内部动作ID：
   {json.dumps(action_description, ensure_ascii=False, separators=(',', ':'))}
2. 区分过程目标与个体规格界限。均值在规格内、偏差小于标准差或趋势不显著，均不能单独
   证明无需调控；稳定的过程也可能持续偏离目标。实际重量跟随设定只说明执行跟踪正常，
   不能单独证明设定最优。反之，偏离目标也不自动意味着需要调控，须结合适用证据与风险判断。
3. 对称比较保持与调控：保持需说明偏差可接受、适用保持经验或具体调控风险等依据；调控需
   说明适用案例、经验或本次提供的其他证据如何支持该动作。没有召回案例或经验只表示证据缺失，
   不等于已证明无需调控。若仍无足够依据支持任何合法调控方案，可选择no_adjustment，
   并说明尚缺何种依据，不把未知收益说成调控必然无效。
4. 当前知识库只包含成功案例；案例只提供类比证据，不得把相关性表述为确定因果或成功率保证。
   先核对经验条件、当前设定及案例状态。适用的经验可支持动作选择，但不保证效果；如要否决，
   应指出当前输入中的具体冲突、适用范围不符或执行约束。通用的“关系复杂、因果未证实”
   不单独构成反对某个动作的证据。机理只能引用本次提供的条目；通风、漏气、水分或离群点
   可作为竞争解释和风险，未提供定量依据时不得断言它们已排除重量调节的作用。
5. 按完整参数组合比较方向和幅度，不能仅凭吸阻偏高或偏低机械决定所有参数同向变化。
   经验中的范围是候选边界；在边界内根据证据选择幅度，不默认取1步或范围下限。
   只有预期收益和证据支持相近时，才优先较小幅度；若更大合法幅度有更充分支持，应说明依据。
   没有量化灵敏度时，不得直接用重量调节量与吸阻偏差的数字大小判断补偿是否足够，
   不得编造单位换算、作用系数、预测收益或未提供的动作评分。
6. evidence中的ID必须来自本次检索结果。
7. decision必须为adjust或no_adjustment；no_adjustment时actions必须为空并解释原因。
8. reasoning_summary不是一句话结论，而是一段可审计的详细决策依据，必须按以下顺序覆盖：
   （1）吸阻均值相对目标的位置、波动和趋势；
   （2）重量设定、实际重量以及其他真正影响本次判断的变量，未发现有效证据时明确说明；
   （3）相似案例、调控经验和机理知识的具体适用性、支持或冲突，引用对应ID；
   （4）保持与最有依据的合法调控方案（如有）各自的支持和限制，说明最终取舍；
        若调控，解释参数组合、方向和幅度的证据；若保持，区分有保持依据与调控证据仍不足；
   （5）主要风险、不确定性及证据边界。
   只陈述可由输入和检索证据核查的判断，不虚构因果，不输出隐藏的逐Token思维链。
   字符数应在{int(config['strategy'].get('reasoning_summary_min_chars', 100))}～{int(config['strategy'].get('reasoning_summary_max_chars', 1000))}之间。
9. 只输出一个JSON对象，不要Markdown或JSON之外的其他文字。

输出结构示例（其中动作、数值与ID只演示格式，不是当前窗口的推荐）：
{json.dumps(schema_example, ensure_ascii=False, indent=2)}"""
    # 只白名单提取task和variables。即使输入是旧版window_contexts.jsonl，里面的
    # window_context、quality_assessment和decision_baseline也不会进入API请求。
    current_window = _extract_llm_current_window(window_context, config)
    user_payload = {
        # 这些键只存在于发给LLM的用户消息，不参与本地业务解析，因此采用中文提升
        # 人工审计可读性。input_mode取值和变量规范名仍保留英文，确保实验口径稳定。
        "输入模式": input_mode,
        "当前窗口": current_window,
        # 检索结果中的historical_actions保存原始设备动作，只用于本地审计。模型只
        # 能看到已经投影到当前动作空间的action，避免再次把f64等字段误当成候选。
        "相似成功案例": [
            _case_evidence_for_llm(item) for item in retrieval["positive_cases"]
        ],
        "调控经验": [
            _experience_evidence_for_llm(item) for item in retrieval["experiences"]
        ],
        # 证据等级和因果限制对全部机理相同，集中声明一次，避免每条重复发送。
        "机理知识说明": (
            "以下知识仅用于解释变量关系和约束推理，不直接指定调控动作；"
            "定量方向与系数需经当前牌号和现场数据验证，相关性不得表述为确定因果。"
            "一般性不确定性不等于具体反证；应结合当前变量和适用条件核对其是否限制某个动作。"
        ),
        # 当前配置型机理不是按窗口相似度召回，而是每次完整、固定地注入Prompt。
        # 使用独立字段明确它属于决策先验，不与案例或训练经验混为一类。
        "机理知识": [_mechanism_evidence_for_llm(item) for item in mechanisms],
    }
    # 外部API只需要语义完整的JSON，不需要便于人工阅读的换行和多层缩进。使用紧凑
    # 分隔符可以在不删除任何字段、不降低数值精度的前提下显著减少上下文字符和Token。
    # 调用结果中的retrieval和window_context仍以结构化对象保留，必要时可在本地重新
    # indent=2格式化查看，因此API传输格式不会损失审计能力。
    return system_prompt, json.dumps(
        user_payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _action_constraints_for_llm(config: dict[str, Any]) -> dict[str, Any]:
    """生成只含中文业务说明的紧凑动作约束。

    这里刻意不把26条内部动作ID逐项发送给大模型。两个可调变量分别说明设备字段、
    中文名称、允许幅度和步长。按照当前实验要求，暂不向模型展示完整动作组合限制；
    RAG决策当前也暂时关闭 :class:`PresetActionCatalog` 的完整组合硬校验，只保留
    字段、幅度、步长等基础安全校验。训练侧仍可独立使用26个动作进行预测枚举。
    """

    strategy = config["strategy"]
    variables: list[dict[str, Any]] = []
    for _parameter, constraint in strategy["allowed_actions"].items():
        field = str(constraint["device_field"])
        minimum = float(constraint["min_delta"])
        maximum = float(constraint["max_delta"])
        step = float(constraint["step"])
        variables.append({
            "设备字段": field,
            "中文名称": str(constraint.get("name", field)),
            "允许调节幅度": _describe_delta_range(minimum, maximum, step),
            "调节步长": f"{_format_prompt_number(step)} {constraint['unit']}",
        })

    return {"可调变量": variables}


def _describe_delta_range(minimum: float, maximum: float, step: float) -> str:
    """把数值上下限转换为易读的中文幅度说明。"""

    parts: list[str] = []
    if minimum < 0:
        parts.append(f"下调{_format_prompt_number(abs(minimum))}以内")
    if maximum > 0:
        parts.append(f"上调{_format_prompt_number(maximum)}以内")
    if not parts:
        return "不可调节"
    return "或".join(parts) + f"，按{_format_prompt_number(step)}递增"


def _format_prompt_number(value: float) -> str:
    """去除提示词数值中无意义的小数点和尾零。"""

    return f"{value:g}"


def _case_evidence_for_llm(case: dict[str, Any]) -> dict[str, Any]:
    """生成案例的精简Prompt视图，同时保留完整检索结果供本地审计。

    相似度已经在本地用全部配置统计项算完，模型无需再次接收机台、道次、文件路径、
    距离权重、归一化尺度和完整22变量表。跨API只发送真正帮助类比决策的六部分：
    案例ID、相似度、关键调控前状态、可执行历史动作、调控效果及前三项主要差异。
    这样不会改变Top-K检索结果，也不会削弱最终结果中完整案例证据的可追溯性。
    """

    key_features = (
        "resistance",
        "resistance_target",
        "actual_weight",
        "weight_nominal_target",
        "weight_internal_target",
    )
    before_features = case.get("before_features", {})
    compact_features: dict[str, dict[str, Any]] = {}
    if isinstance(before_features, dict):
        for feature in key_features:
            statistics = before_features.get(feature)
            if not isinstance(statistics, dict):
                continue
            statistic_names = {
                "mean": "均值",
                "std": "标准差",
                "normalized_slope": "归一化趋势斜率",
            }
            compact_statistics = {
                statistic_names[statistic]: statistics[statistic]
                for statistic in ("mean", "std", "normalized_slope")
                if statistics.get(statistic) is not None
            }
            if compact_statistics:
                feature_name = _EXPERIENCE_VARIABLE_NAMES.get(feature, feature)
                compact_features[feature_name] = compact_statistics

    actions = []
    for action in case.get("action", []):
        if not isinstance(action, dict):
            continue
        parameter = str(action.get("parameter", ""))
        actions.append({
            "参数名称": _EXPERIENCE_VARIABLE_NAMES.get(parameter, parameter),
            "设备字段": action.get("device_field"),
            # 数据库案例使用before/after，运行期候选动作使用
            # current_value/recommended_value；同时兼容两种结构。
            "调控前值": action.get("current_value", action.get("before")),
            "调节量": action.get("delta"),
            "调控后值": action.get("recommended_value", action.get("after")),
            "单位": action.get("unit") or (
                "mg" if parameter in {"weight_nominal_target", "weight_internal_target"}
                else None
            ),
        })

    effect_names = {
        "resistance_deviation_improvement": "吸阻偏差改善量",
        "resistance_std_improvement": "吸阻标准差改善量",
        "resistance_pass_rate_before": "调控前合格率",
        "resistance_pass_rate_after": "调控后合格率",
        "auxiliary_deteriorated": "辅助质量是否恶化",
        # 兼容早期案例导入器可能使用的旧键名。
        "pass_rate_before": "调控前合格率",
        "pass_rate_after": "调控后合格率",
        "auxiliary_quality_worsened": "辅助质量是否恶化",
        "effect_score": "效果评分",
    }
    raw_effect = case.get("effect", {})
    if not isinstance(raw_effect, dict):
        raw_effect = {}
    effects = {
        effect_names.get(key, key): value
        for key, value in raw_effect.items()
        if key in effect_names and value is not None
    }

    differences = []
    for item in case.get("largest_statistic_differences", [])[:3]:
        if not isinstance(item, dict):
            continue
        feature = str(item.get("feature", ""))
        statistic = str(item.get("statistic", ""))
        differences.append({
            "变量": _EXPERIENCE_VARIABLE_NAMES.get(feature, feature),
            "统计量": {
                "mean": "均值",
                "std": "标准差",
                "normalized_slope": "归一化趋势斜率",
            }.get(statistic, statistic),
            "当前窗口值": item.get("query"),
            "历史案例值": item.get("case"),
            "绝对差值": item.get("absolute_difference"),
        })

    # case_id保留英文，因为模型输出evidence.case_ids必须原样引用机器标识。
    return {
        "case_id": case["case_id"],
        "相似度": case.get("similarity_score"),
        "调控前关键状态": compact_features,
        "历史有效动作": actions,
        "调控效果": effects,
        "主要差异": differences,
    }


def _experience_evidence_for_llm(experience: dict[str, Any]) -> dict[str, Any]:
    """生成精简、中文化的经验Prompt视图。

    检索分、类型、来源、版本和底层支持证据已经完成本地筛选、排序及版本管理，继续
    发送只会重复占用上下文。成功数在当前正样本路线中也与支持数高度重复，因此模型
    只接收规则、适用条件、动作指导、支持数和置信度。``experience_id``必须保留，
    供最终结果的``evidence.experience_ids``引用和程序校验。
    """

    rule = str(experience.get("rule", ""))
    # 旧经验正文可能直接包含规范英文参数名；只改变Prompt展示，不迁移数据库原文。
    # 先替换较长名称，避免resistance先把resistance_target改成“吸阻值_target”。
    for canonical_name, chinese_name in sorted(
        _EXPERIENCE_VARIABLE_NAMES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        rule = rule.replace(canonical_name, chinese_name)
    return {
        "experience_id": experience["experience_id"],
        "经验规则": rule,
        "适用条件": _experience_conditions_for_llm(experience.get("conditions", {})),
        "动作指导": [
            _experience_action_for_llm(action)
            for action in experience.get("action_guidance", [])
            if isinstance(action, dict)
        ],
        "支持数": experience.get("support_count"),
        "置信度": experience.get("confidence"),
    }


_EXPERIENCE_VARIABLE_NAMES = {
    "resistance_target": "吸阻标准值",
    "resistance": "吸阻值",
    "actual_weight": "烟条实际重量",
    "weight_nominal_target": "烟条额定重量",
    "weight_internal_target": "烟条内部额定重量",
    "speed": "机器生产速度",
    "moisture": "烟丝水分",
    "chamber_pressure": "VE风室负压",
    "circulation_pressure": "VE循环风压",
    "first_selection_pressure": "VE一次风选压力",
    "ventilation": "通风度",
    "ventilation_target": "通风度标准值",
    "leakage": "漏气值",
    "needle_compensation": "针辊补偿",
    "feed_coefficient": "针辊供丝量系数",
    "weight_long_sd": "重量长期标准偏差指标",
    "weight_short_sd": "重量短期标准偏差指标",
    "segment_weight_1": "分段重量1",
    "segment_weight_2": "分段重量2",
    "segment_weight_3": "分段重量3",
    "segment_weight_4": "分段重量4",
    "segment_weight_5": "分段重量5",
}


def _experience_conditions_for_llm(conditions: Any) -> dict[str, Any]:
    """把检索器实际执行的经验条件转换为紧凑中文结构。"""

    if not isinstance(conditions, dict):
        return {}
    result: dict[str, Any] = {}
    if "resistance_direction" in conditions:
        result["吸阻方向"] = {
            "high": "偏高", "low": "偏低", "any": "任意"
        }.get(conditions["resistance_direction"], conditions["resistance_direction"])
    if "pass_rate" in conditions:
        result["吸阻合格率"] = _experience_bounds_for_llm(conditions["pass_rate"])
    if "absolute_mean_deviation" in conditions:
        result["吸阻均值绝对偏差"] = _experience_bounds_for_llm(
            conditions["absolute_mean_deviation"]
        )
    feature_bounds = conditions.get("feature_bounds")
    if isinstance(feature_bounds, dict) and feature_bounds:
        result["变量统计边界"] = {
            _EXPERIENCE_VARIABLE_NAMES.get(str(feature), str(feature)): {
                {"mean": "均值", "std": "标准差", "normalized_slope": "归一化趋势斜率"}.get(
                    str(statistic), str(statistic)
                ): _experience_bounds_for_llm(bounds)
                for statistic, bounds in statistics.items()
            }
            for feature, statistics in feature_bounds.items()
            if isinstance(statistics, dict)
        }
    return result


def _experience_bounds_for_llm(bounds: Any) -> dict[str, Any]:
    """只保留有效上下界，并使用中文键。"""

    if not isinstance(bounds, dict):
        return {}
    return {
        chinese_key: bounds[english_key]
        for english_key, chinese_key in (("min", "下限"), ("max", "上限"))
        if bounds.get(english_key) is not None
    }


def _experience_action_for_llm(action: dict[str, Any]) -> dict[str, Any]:
    """中文化经验动作；设备字段f63/f64继续作为稳定接口保留。"""

    parameter = str(action.get("parameter", ""))
    direction = {"increase": "上调", "decrease": "下调"}.get(
        action.get("direction"), action.get("direction")
    )
    delta_range = action.get("delta_range", {})
    translated_range = _experience_bounds_for_llm(delta_range)
    if isinstance(delta_range, dict) and delta_range.get("step") is not None:
        translated_range["步长"] = delta_range["step"]
    return {
        "参数名称": _EXPERIENCE_VARIABLE_NAMES.get(parameter, parameter),
        "设备字段": action.get("device_field"),
        "调节方向": direction,
        "安全调节范围": translated_range,
    }


def _mechanism_evidence_for_llm(mechanism: dict[str, Any]) -> dict[str, Any]:
    """生成面向API的精炼机理视图，完整原文仍保存在本地配置中。

    ``mechanism_id``供模型输出证据引用。文献URL和逐条证据等级只用于本地审计；
    statement与decision_implication由人工审核的prompt_summary合并表达，避免把两段
    含义重叠的长文本重复发送给模型。
    """

    return {
        "mechanism_id": mechanism["mechanism_id"],
        "标题": mechanism["title"],
        "知识内容": mechanism["prompt_summary"],
        "适用范围": mechanism["applicability"],
        "相关变量": mechanism["related_variables"],
    }


def _extract_llm_current_window(
    window_context: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    """按白名单提取并校验调控模型允许接收的当前窗口字段。

    不直接复制``llm_input``是有意的安全边界：以后即使外层或llm_input新增设备、
    文件路径、规则标签等字段，也不会在未审查的情况下自动进入外部API请求。
    """

    llm_input = window_context.get("llm_input")
    if not isinstance(llm_input, dict):
        raise ValueError("窗口缺少对象类型的llm_input")
    task = str(llm_input.get("task", "")).strip()
    if not task:
        raise ValueError("llm_input.task不能为空")
    variables = llm_input.get("variables")
    if not isinstance(variables, list) or not variables:
        raise ValueError("llm_input.variables必须是非空数组")
    for index, variable in enumerate(variables):
        if not isinstance(variable, dict):
            raise ValueError(f"llm_input.variables[{index}]必须是对象")
        if not str(variable.get("canonical_name", "")).strip():
            raise ValueError(f"llm_input.variables[{index}]缺少canonical_name")
        if not isinstance(variable.get("statistics"), dict):
            raise ValueError(f"llm_input.variables[{index}].statistics必须是对象")
    translated_variables = []
    allowed_actions = set(config["strategy"]["allowed_actions"])
    for variable in variables:
        # Prompt优先使用中文变量名称和中文统计量。只有f63/f64可调变量额外保留英文
        # 调控参数名，供模型严格填写actions.parameter；其他变量不再重复发送
        # canonical_name。真实动作权限仍只由系统Prompt中的动作白名单控制。
        canonical_name = str(variable["canonical_name"])
        selected_statistics = _prompt_statistics_for_variable(
            canonical_name, variable["statistics"], config
        )
        prompt_variable = {
            "设备字段": variable.get("field") or (
                config["strategy"]["allowed_actions"][canonical_name]["device_field"]
                if canonical_name in allowed_actions else None
            ),
            "变量名称": variable.get("name") or _EXPERIENCE_VARIABLE_NAMES.get(
                canonical_name, canonical_name
            ),
            "单位": variable.get("unit"),
            "含义": variable.get("description"),
            "统计量": selected_statistics,
        }
        if canonical_name in allowed_actions:
            prompt_variable["调控参数名"] = canonical_name
        translated_variables.append(prompt_variable)
    return {"任务": task, "变量统计": translated_variables}


def _prompt_statistics_for_variable(
    canonical_name: str,
    complete_statistics: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """只压缩API展示字段，不修改数据集或本地检索使用的完整统计量。

    按配置顺序返回统计量，使不同运行的Prompt稳定可比。配置中列出但当前窗口缺失的
    统计量会跳过；如果一个变量最终没有任何可用项则立即报错，防止静默发送空对象。
    """

    section = config.get("prompt", {}).get("window_statistics", {})
    selected_names = section.get("default_statistics")
    for profile in section.get("profiles", []):
        if canonical_name in profile.get("variables", []):
            selected_names = profile.get("statistics")
            break
    # 兼容未配置压缩规则的旧配置和单元测试配置：继续发送完整统计量。
    if not selected_names:
        return dict(complete_statistics)
    significant_digits = int(section.get("significant_digits", 4))
    selected = {
        _PROMPT_STATISTIC_NAMES.get(name, name): _significant_digits(
            complete_statistics[name], significant_digits
        )
        for name in selected_names
        if name in complete_statistics and complete_statistics[name] is not None
    }
    if not selected:
        raise ValueError(f"变量{canonical_name}没有可发送的统计量")
    return selected


_PROMPT_STATISTIC_NAMES = {
    "count": "有效数量",
    "missing_rate": "缺失率",
    "mean": "均值",
    "std": "标准差",
    "min": "最小值",
    "q01": "1%分位数",
    "q05": "5%分位数",
    "q25": "25%分位数",
    "median": "中位数",
    "q75": "75%分位数",
    "q95": "95%分位数",
    "q99": "99%分位数",
    "max": "最大值",
    "range": "极差",
    "iqr": "四分位距",
    "cv": "变异系数",
    "mad": "中位数绝对偏差",
    "rms": "均方根",
    "skewness": "偏度",
    "kurtosis": "峰度",
    "first": "首值",
    "last": "末值",
    "change": "首尾变化",
    "normalized_slope": "归一化趋势斜率",
    "trend_r2": "趋势拟合R²",
    "iqr_outlier_rate": "离群率",
}


def _significant_digits(value: Any, digits: int) -> Any:
    """按配置压缩Prompt浮点测量值的有效数字，不改变原始统计对象。

    有效数量等整数保持原值；布尔值不是测量数值，也不参与格式化。先格式化为字符串
    再转回float，使JSON输出仍是数值而不是文本，科学计数法的小量也能保留4位有效数。
    """

    if isinstance(value, bool) or isinstance(value, int) or not isinstance(value, float):
        return value
    if not math.isfinite(value):
        return value
    if value == 0:
        return 0.0
    return float(format(value, f".{digits}g"))


def validate_strategy(
    strategy: dict[str, Any],
    window_context: dict[str, Any],
    retrieval: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """校验模型输出结构、动作白名单、幅度、步长、算术关系和证据ID。"""

    decision = strategy.get("decision")
    if decision not in {"adjust", "no_adjustment"}:
        raise StrategyValidationError("decision必须是adjust或no_adjustment")
    actions = strategy.get("actions")
    if not isinstance(actions, list):
        raise StrategyValidationError("actions必须是数组")
    if decision == "no_adjustment" and actions:
        raise StrategyValidationError("no_adjustment时actions必须为空")
    if decision == "adjust" and not actions:
        raise StrategyValidationError("adjust时至少需要一个动作")
    if len(actions) > int(config["strategy"]["max_actions"]):
        raise StrategyValidationError("动作数量超过max_actions")

    allowed = config["strategy"]["allowed_actions"]
    current_features = window_context["case_compatible"]["before_features"]
    seen: set[str] = set()
    for action in actions:
        if not isinstance(action, dict):
            raise StrategyValidationError("每个动作必须是JSON对象")
        parameter = action.get("parameter")
        if parameter not in allowed:
            raise StrategyValidationError(f"参数{parameter!r}不在动作白名单")
        if parameter in seen:
            raise StrategyValidationError(f"参数{parameter}重复出现")
        seen.add(parameter)
        constraint = allowed[parameter]
        if action.get("device_field") != constraint["device_field"]:
            raise StrategyValidationError(f"参数{parameter}的device_field不正确")
        delta = _finite_float(action.get("delta"), f"{parameter}.delta")
        minimum, maximum = float(constraint["min_delta"]), float(constraint["max_delta"])
        if delta < minimum - 1e-9 or delta > maximum + 1e-9 or abs(delta) < 1e-12:
            raise StrategyValidationError(f"参数{parameter}的delta={delta}越界或为0")
        step = float(constraint["step"])
        if not math.isclose(delta / step, round(delta / step), abs_tol=1e-8):
            raise StrategyValidationError(f"参数{parameter}的delta不符合步长{step}")
        expected_current = _finite_float(current_features[parameter]["mean"], f"{parameter}当前均值")
        current = _finite_float(action.get("current_value"), f"{parameter}.current_value")
        recommended = _finite_float(action.get("recommended_value"), f"{parameter}.recommended_value")
        if not math.isclose(current, expected_current, abs_tol=max(step / 2, 1e-6)):
            raise StrategyValidationError(f"参数{parameter}的current_value与窗口统计值不一致")
        if not math.isclose(recommended, current + delta, abs_tol=1e-8):
            raise StrategyValidationError(f"参数{parameter}不满足recommended_value=current_value+delta")
        if action.get("unit") != constraint["unit"]:
            raise StrategyValidationError(f"参数{parameter}的unit不正确")

    # 先完成参数白名单和数值字段校验，再检查完整策略目录。这样错误信息优先指出
    # 最具体的设备安全问题，而不是笼统报告“目录外策略”。
    preset_definitions = config["strategy"].get("preset_actions")
    if (
        config["strategy"].get("enforce_preset_action_catalog", True)
        and preset_definitions
    ):
        try:
            PresetActionCatalog(preset_definitions, config).match_strategy(strategy)
        except ValueError as error:
            raise StrategyValidationError(str(error)) from error

    confidence = _finite_float(strategy.get("confidence"), "confidence")
    if not 0 <= confidence <= 1:
        raise StrategyValidationError("confidence必须在0到1之间")
    reasoning_summary = str(strategy.get("reasoning_summary", "")).strip()
    if not reasoning_summary:
        raise StrategyValidationError("reasoning_summary不能为空")
    minimum_reasoning_chars = int(
        config["strategy"].get("reasoning_summary_min_chars", 100)
    )
    maximum_reasoning_chars = int(
        config["strategy"].get("reasoning_summary_max_chars", 1000)
    )
    if len(reasoning_summary) < minimum_reasoning_chars:
        raise StrategyValidationError(
            f"reasoning_summary过短，至少需要{minimum_reasoning_chars}个字符"
        )
    if len(reasoning_summary) > maximum_reasoning_chars:
        raise StrategyValidationError(
            f"reasoning_summary过长，最多允许{maximum_reasoning_chars}个字符"
        )
    evidence = strategy.get("evidence")
    if not isinstance(evidence, dict):
        raise StrategyValidationError("evidence必须是对象")
    valid_case_ids = {item["case_id"] for item in retrieval["positive_cases"]}
    valid_experience_ids = {item["experience_id"] for item in retrieval["experiences"]}
    if not set(evidence.get("case_ids", [])).issubset(valid_case_ids):
        raise StrategyValidationError("evidence.case_ids包含本次未检索到的案例")
    if not set(evidence.get("experience_ids", [])).issubset(valid_experience_ids):
        raise StrategyValidationError("evidence.experience_ids包含本次未检索到的经验")
    valid_mechanism_ids = {
        item["mechanism_id"] for item in retrieval.get("mechanisms", [])
    }
    if not set(evidence.get("mechanism_ids", [])).issubset(valid_mechanism_ids):
        raise StrategyValidationError("evidence.mechanism_ids包含本次未提供的机理知识")


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise StrategyValidationError(f"{name}必须是数值") from error
    if not math.isfinite(result):
        raise StrategyValidationError(f"{name}必须是有限数值")
    return result


def _optional_finite_float(value: Any) -> float | None:
    """把可选值转换成有限浮点数；缺失或非法时返回None用于输入门控。"""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None
