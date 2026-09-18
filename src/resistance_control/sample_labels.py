"""两类业务标签与三个事实来源的转换；来源用于审计及选择独立评测答案。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


SOURCE_TO_CLASS = {
    "manual_adjustment": "adjust_required",
    "unadjusted_low_pass": "adjust_required",
    "unadjusted_high_pass": "no_adjustment",
}
CLASS_NAMES = {"adjust_required": "需要调控", "no_adjustment": "不需要调控"}


def sample_source(context: dict[str, Any]) -> str:
    """兼容旧数据集，但拒绝缺少来源的两类样本，防止丢失人工参考答案。"""

    annotation = context.get("dataset_annotation", {})
    source = str(annotation.get("sample_source", annotation.get("sample_kind", "")))
    if source not in SOURCE_TO_CLASS:
        raise ValueError(f"未知样本来源: {source}")
    declared = annotation.get("sample_kind")
    if declared in CLASS_NAMES and declared != SOURCE_TO_CLASS[source]:
        raise ValueError(f"业务类别与样本来源不一致: {declared}/{source}")
    return source


def normalize_sample(context: dict[str, Any]) -> dict[str, Any]:
    """只更新标注，完整保留窗口统计、事件身份和人工动作；不读取原始CSV。"""

    result = deepcopy(context)
    source = sample_source(result)
    kind = SOURCE_TO_CLASS[source]
    result["dataset_annotation"].update(
        sample_kind=kind, sample_class_name=CLASS_NAMES[kind], sample_source=source,
    )
    if source == "manual_adjustment":
        reference = result["dataset_annotation"].get("reference") or {}
        if reference.get("decision") != "adjust" or not reference.get("actions"):
            raise ValueError("人工有效案例必须保留非空真实动作参考")
    return result
