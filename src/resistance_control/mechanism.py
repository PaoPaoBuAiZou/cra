"""机理知识接口和配置型实现。

当前项目规模较小，机理知识直接在RAG配置中维护并随每次Prompt发送。接口仍保持
独立，以后迁移到知识图谱、文档向量库或规则引擎时，无需修改决策服务。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any


class MechanismRetriever(ABC):
    """机理知识检索器协议。"""

    @abstractmethod
    def retrieve(self, window_context: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
        """返回与当前窗口相关的机理知识条目。"""

        raise NotImplementedError


class EmptyMechanismRetriever(MechanismRetriever):
    """关闭机理知识时使用的空实现，测试和兼容旧配置时仍可显式选择。"""

    def retrieve(self, window_context: dict[str, Any], top_k: int = 5) -> list[dict[str, Any]]:
        return []


class ConfiguredMechanismRetriever(MechanismRetriever):
    """返回配置文件中经过人工审查的固定机理知识。

    当前要求“直接放入Prompt”，因此不根据窗口做相似度截断。``window_context``和
    ``top_k``保留在协议中供将来的条件检索实现使用。返回深拷贝，防止下游为生成
    Prompt临时加工字段时污染全局配置。
    """

    def __init__(self, config: dict[str, Any]) -> None:
        section = config.get("mechanism", {})
        self.enabled = bool(section.get("enabled", False))
        self.items = list(section.get("knowledge", []))

    def retrieve(
        self, window_context: dict[str, Any], top_k: int = 5
    ) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        return deepcopy(self.items)


def build_mechanism_retriever(config: dict[str, Any]) -> MechanismRetriever:
    """按配置选择机理实现；没有配置时保持旧项目的空实现行为。"""

    if bool(config.get("mechanism", {}).get("enabled", False)):
        return ConfiguredMechanismRetriever(config)
    return EmptyMechanismRetriever()
