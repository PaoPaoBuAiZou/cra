"""Training-Free使用的离散预设调控动作空间。

大模型只负责从配置好的动作中选择，不能临时创造工艺参数或幅度。动作目录与
``rag.yaml``中的设备白名单同时校验：前者规定本次实验允许比较哪些完整策略，
后者仍负责设备字段、单位、上下限和步长等底层安全约束。
"""

from __future__ import annotations

import math
from itertools import product
from dataclasses import dataclass
from typing import Any

from .predictor import CandidateAction


def expand_action_grid(grid: dict[str, Any]) -> list[dict[str, Any]]:
    """把紧凑的二维/多维离散网格展开为标准预设动作目录。

    每个参数的delta列表允许包含0，0表示该完整策略中不修改该参数；所有参数均为0
    的组合统一生成唯一``no_adjustment``。展开顺序完全由配置参数顺序和delta顺序
    决定，因此RAG与训练配置可独立声明同一网格并进行严格相等校验。
    """

    parameters = grid.get("parameters")
    if not isinstance(parameters, list) or not parameters:
        raise ValueError("action_grid.parameters必须是非空数组")
    normalized: list[tuple[str, str, list[float]]] = []
    for index, item in enumerate(parameters):
        if not isinstance(item, dict):
            raise ValueError(f"action_grid.parameters[{index}]必须是对象")
        parameter = str(item.get("parameter", "")).strip()
        code = str(item.get("code", "")).strip()
        deltas = item.get("deltas")
        if not parameter or not code or not isinstance(deltas, list) or not deltas:
            raise ValueError(f"action_grid.parameters[{index}]缺少parameter/code/deltas")
        values = [float(value) for value in deltas]
        if len(set(values)) != len(values) or any(not math.isfinite(v) for v in values):
            raise ValueError(f"action_grid参数{parameter}的deltas重复或包含非有限数")
        if 0.0 not in values:
            raise ValueError(f"action_grid参数{parameter}的deltas必须包含0以支持独立调节")
        normalized.append((parameter, code, values))

    filters = grid.get("filters", {}) or {}
    if not isinstance(filters, dict):
        raise ValueError("action_grid.filters必须是对象")
    excluded_single = {
        str(value) for value in filters.get("exclude_single_parameter_actions", [])
    }
    known_parameters = {item[0] for item in normalized}
    if excluded_single - known_parameters:
        raise ValueError("exclude_single_parameter_actions包含未知参数")
    always_include = _normalize_included_combinations(
        filters.get("always_include_combinations", []), normalized
    )
    exclude_opposite = bool(filters.get("exclude_opposite_direction_combinations", False))

    definitions: list[dict[str, Any]] = []
    for combination in product(*(item[2] for item in normalized)):
        signature = tuple(float(value) for value in combination)
        actions = [
            {"parameter": normalized[index][0], "delta": delta}
            for index, delta in enumerate(combination) if abs(delta) > 1e-12
        ]
        explicitly_included = signature in always_include
        if (
            not explicitly_included
            and len(actions) == 1
            and actions[0]["parameter"] in excluded_single
        ):
            continue
        nonzero = [float(value) for value in combination if abs(value) > 1e-12]
        if (
            not explicitly_included
            and exclude_opposite
            and any(left * right < 0 for index, left in enumerate(nonzero)
                    for right in nonzero[index + 1:])
        ):
            continue
        if not actions:
            definitions.append({
                "action_id": "no_adjustment",
                "description": "保持f63与f64不变",
                "actions": [],
            })
            continue
        tokens = [
            f"{normalized[index][1]}_{_delta_token(delta)}"
            for index, delta in enumerate(combination)
        ]
        descriptions = [
            f"{normalized[index][1]}{_delta_description(delta)}"
            for index, delta in enumerate(combination)
        ]
        definitions.append({
            "action_id": "__".join(tokens),
            "description": "，".join(descriptions),
            "actions": actions,
        })
    return definitions


def _normalize_included_combinations(
    rows: Any, normalized: list[tuple[str, str, list[float]]]
) -> set[tuple[float, ...]]:
    """校验并规范化需要越过通用过滤规则保留的历史动作组合。"""

    if not isinstance(rows, list):
        raise ValueError("always_include_combinations必须是数组")
    parameters = [item[0] for item in normalized]
    valid_values = {item[0]: set(item[2]) for item in normalized}
    result: set[tuple[float, ...]] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != set(parameters):
            raise ValueError(
                f"always_include_combinations[{index}]必须完整包含{parameters}"
            )
        values = tuple(float(row[parameter]) for parameter in parameters)
        if any(value not in valid_values[parameter]
               for parameter, value in zip(parameters, values)):
            raise ValueError(f"always_include_combinations[{index}]包含网格外幅度")
        result.add(values)
    return result


def _delta_token(delta: float) -> str:
    if abs(delta) <= 1e-12:
        return "0"
    return ("up" if delta > 0 else "down") + f"{abs(delta):g}"


def _delta_description(delta: float) -> str:
    if abs(delta) <= 1e-12:
        return "不调"
    return ("上调" if delta > 0 else "下调") + f"{abs(delta):g}"


@dataclass(frozen=True)
class PresetActionPlan:
    """一条可以被大模型选择、预测模型模拟和本地评分器审计的完整策略。"""

    action_id: str
    description: str
    actions: tuple[CandidateAction, ...]

    @property
    def decision(self) -> str:
        return "adjust" if self.actions else "no_adjustment"


class PresetActionCatalog:
    """读取并校验离散动作目录，提供策略与动作ID之间的确定性映射。"""

    def __init__(self, definitions: list[dict[str, Any]], rag_config: dict[str, Any]) -> None:
        if not isinstance(definitions, list) or not definitions:
            raise ValueError("action_space必须是非空数组")
        allowed = rag_config["strategy"]["allowed_actions"]
        maximum = int(rag_config["strategy"]["max_actions"])
        plans: list[PresetActionPlan] = []
        ids: set[str] = set()
        signatures: set[tuple[tuple[str, float], ...]] = set()
        for index, definition in enumerate(definitions):
            action_id = str(definition.get("action_id", "")).strip()
            if not action_id or action_id in ids:
                raise ValueError(f"action_space[{index}].action_id为空或重复")
            raw_actions = definition.get("actions", [])
            if not isinstance(raw_actions, list) or len(raw_actions) > maximum:
                raise ValueError(f"动作{action_id}的actions不是数组或超过max_actions")
            actions: list[CandidateAction] = []
            for raw in raw_actions:
                parameter = str(raw.get("parameter", ""))
                if parameter not in allowed:
                    raise ValueError(f"动作{action_id}包含非白名单参数{parameter!r}")
                delta = float(raw.get("delta"))
                constraint = allowed[parameter]
                step = float(constraint["step"])
                if not math.isfinite(delta) or abs(delta) < 1e-12:
                    raise ValueError(f"动作{action_id}的{parameter}.delta必须是非零有限数")
                if not float(constraint["min_delta"]) <= delta <= float(constraint["max_delta"]):
                    raise ValueError(f"动作{action_id}的{parameter}.delta超出设备白名单")
                if not math.isclose(delta / step, round(delta / step), abs_tol=1e-8):
                    raise ValueError(f"动作{action_id}的{parameter}.delta不符合步长{step}")
                actions.append(CandidateAction(parameter=parameter, delta=delta))
            if len({item.parameter for item in actions}) != len(actions):
                raise ValueError(f"动作{action_id}包含重复参数")
            signature = _signature(actions)
            if signature in signatures:
                raise ValueError(f"动作{action_id}与另一预设动作内容重复")
            ids.add(action_id)
            signatures.add(signature)
            plans.append(PresetActionPlan(
                action_id=action_id,
                description=str(definition.get("description", action_id)),
                actions=tuple(actions),
            ))
        if sum(not plan.actions for plan in plans) != 1:
            raise ValueError("action_space必须且只能包含一个不调控动作")
        self._plans = tuple(plans)
        self._by_id = {plan.action_id: plan for plan in plans}
        self._by_signature = {_signature(plan.actions): plan for plan in plans}
        self._device_fields = {
            str(parameter): str(constraint["device_field"])
            for parameter, constraint in allowed.items()
        }
        if len(set(self._device_fields.values())) != len(self._device_fields):
            raise ValueError("动作白名单的device_field必须唯一，才能生成紧凑动作目录")

    @property
    def plans(self) -> tuple[PresetActionPlan, ...]:
        return self._plans

    def get(self, action_id: str) -> PresetActionPlan:
        try:
            return self._by_id[action_id]
        except KeyError as error:
            raise ValueError(f"未知预设动作ID: {action_id}") from error

    def match_strategy(self, strategy: dict[str, Any]) -> PresetActionPlan:
        """把模型策略映射到唯一预设动作；目录外策略直接拒绝。"""

        decision = strategy.get("decision")
        raw_actions = strategy.get("actions", [])
        if decision not in {"adjust", "no_adjustment"} or not isinstance(raw_actions, list):
            raise ValueError("策略decision/actions结构不合法")
        if (decision == "adjust") != bool(raw_actions):
            raise ValueError("adjust必须包含动作，no_adjustment必须使用空动作列表")
        try:
            signature = _signature(
                CandidateAction(str(item["parameter"]), float(item["delta"]))
                for item in raw_actions
            )
            plan = self._by_signature[signature]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("大模型策略不属于本次实验预设动作空间") from error
        selected = strategy.get("selected_action_id")
        if selected is not None and str(selected) != plan.action_id:
            raise ValueError("selected_action_id与actions实际内容不一致")
        return plan

    def prompt_payload(self) -> list[dict[str, Any]]:
        """返回可直接放入提示词、但不包含内部对象的动作目录。"""

        return [
            {
                "action_id": plan.action_id,
                "description": plan.description,
                "decision": plan.decision,
                "actions": [
                    {"parameter": item.parameter, "delta": item.delta}
                    for item in plan.actions
                ],
            }
            for plan in self.plans
        ]

def _signature(actions: Any) -> tuple[tuple[str, float], ...]:
    """动作顺序不影响策略身份；浮点数舍入用于消除JSON表示误差。"""

    return tuple(sorted((item.parameter, round(float(item.delta), 9)) for item in actions))
