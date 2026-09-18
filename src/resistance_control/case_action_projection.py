"""把历史案例动作转换为当前大模型可执行的动作语义。

历史案例记录的是工程师当时真正修改的全部设备字段。本模块提供可配置的动作投影与
兼容性门禁：当前二维f63/f64策略空间已能直接表达全部历史组合，因此正式配置关闭
投影；如果未来再次收紧为固定联动模式，可重新启用严格检查而无需改动检索链路。
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any


DEFAULT_POLICY: dict[str, Any] = {
    "enabled": True,
    "decision_parameter": "weight_nominal_target",
    "decision_device_field": "f63",
    "linked_device_fields": ["f64"],
    "require_linked_actions": True,
    "require_same_delta": True,
    "delta_tolerance": 1e-6,
}


def project_case_actions(
    actions: Any,
    policy: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """返回当前动作空间中的案例动作及可审计的投影说明。

    返回值第一项为投影后的动作；``None``表示案例与当前执行语义不兼容，不应作为
    大模型的动作证据。第二项始终给出原因和原始动作摘要，便于检索报告统计。

    当策略被显式关闭时不做过滤，用于当前可完整表达历史动作的二维策略空间，
    也可用于历史实验复现。严格策略仍作为可选兼容模式保留：启用后必须恰好存在
    一个``f63``动作，并且``f64``存在且delta与``f63``一致。
    """

    configured = {**DEFAULT_POLICY, **(policy or {})}
    if not isinstance(actions, list):
        return None, _projection_metadata(configured, "invalid_action_payload")
    historical = deepcopy(actions)
    if not bool(configured["enabled"]):
        # 关闭投影时不要写入默认策略中的“f63为唯一决策字段”等信息，否则纯f64或
        # f63/f64异步案例的审计记录会产生误导。这里只记录真实保留的设备字段。
        preserved_fields = sorted({
            str(action.get("device_field", ""))
            for action in historical
            if isinstance(action, dict) and str(action.get("device_field", ""))
        })
        return historical, {
            "mode": "no_projection",
            "compatible": True,
            "reason": "policy_disabled",
            "preserved_device_fields": preserved_fields,
        }

    parameter = str(configured["decision_parameter"])
    device_field = str(configured["decision_device_field"])
    decision_actions = [
        action
        for action in historical
        if isinstance(action, dict)
        and (
            str(action.get("parameter", "")) == parameter
            or str(action.get("device_field", "")) == device_field
        )
    ]
    if not decision_actions:
        return None, _projection_metadata(configured, "missing_decision_action")
    if len(decision_actions) != 1:
        return None, _projection_metadata(configured, "multiple_decision_actions")

    decision = decision_actions[0]
    decision_delta = _finite_float(decision.get("delta"))
    if decision_delta is None or abs(decision_delta) <= float(configured["delta_tolerance"]):
        return None, _projection_metadata(configured, "invalid_decision_delta")

    linked_deltas: dict[str, float] = {}
    missing_linked: list[str] = []
    mismatched_linked: list[str] = []
    tolerance = float(configured["delta_tolerance"])
    for linked_field in configured.get("linked_device_fields", []):
        matches = [
            action for action in historical
            if isinstance(action, dict)
            and str(action.get("device_field", "")) == str(linked_field)
        ]
        if len(matches) != 1:
            missing_linked.append(str(linked_field))
            continue
        linked_delta = _finite_float(matches[0].get("delta"))
        if linked_delta is None:
            missing_linked.append(str(linked_field))
            continue
        linked_deltas[str(linked_field)] = linked_delta
        if bool(configured["require_same_delta"]) and abs(linked_delta - decision_delta) > tolerance:
            mismatched_linked.append(str(linked_field))

    if bool(configured["require_linked_actions"]) and missing_linked:
        return None, _projection_metadata(
            configured,
            "missing_linked_action",
            decision_delta=decision_delta,
            linked_deltas=linked_deltas,
            details={"missing_linked_device_fields": missing_linked},
        )
    if mismatched_linked:
        return None, _projection_metadata(
            configured,
            "linked_delta_mismatch",
            decision_delta=decision_delta,
            linked_deltas=linked_deltas,
            details={"mismatched_linked_device_fields": mismatched_linked},
        )

    projected = [deepcopy(decision)]
    return projected, _projection_metadata(
        configured,
        "compatible",
        compatible=True,
        decision_delta=decision_delta,
        linked_deltas=linked_deltas,
    )


def _projection_metadata(
    policy: dict[str, Any],
    reason: str,
    *,
    compatible: bool = False,
    decision_delta: float | None = None,
    linked_deltas: dict[str, float] | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成稳定的投影审计结构，避免把整份配置重复写入每条案例。"""

    result: dict[str, Any] = {
        "mode": "current_action_space_projection",
        "compatible": compatible,
        "reason": reason,
        "decision_parameter": str(policy["decision_parameter"]),
        "decision_device_field": str(policy["decision_device_field"]),
        "linked_device_fields": [str(item) for item in policy.get("linked_device_fields", [])],
        "require_linked_actions": bool(policy["require_linked_actions"]),
        "require_same_delta": bool(policy["require_same_delta"]),
    }
    if decision_delta is not None:
        result["decision_delta"] = decision_delta
    if linked_deltas:
        result["linked_deltas"] = linked_deltas
    if details:
        result.update(details)
    return result


def _finite_float(value: Any) -> float | None:
    """把动作幅度安全转换为有限浮点数。"""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
