"""调控结果预测模型的反事实接口和LightGBM加载入口。

第一阶段不加载具体模型，仅定义稳定的数据契约。预测器实现此接口后，
策略模块就能用相同方式比较
“不调整”和多个候选调整动作的预期效果。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CandidateAction:
    """待预测模型评估的单参数动作。

    ``parameter=None, delta=0`` 明确表示“不调整”基线动作。参数名建议使用
    配置中的canonical_name，而不是设备原始字段，以便跨机型复用。
    """

    parameter: str | None
    delta: float = 0.0


@dataclass(frozen=True)
class PredictionResult:
    """执行候选动作后的质量预测。

    Attributes:
        resistance_mean: 必需的未来吸阻均值预测。
        resistance_std: 必需的未来吸阻标准差预测。
    """

    resistance_mean: float
    resistance_std: float


class CounterfactualPredictor(ABC):
    """反事实预测器抽象基类。

    “反事实”表示在相同当前状态下，仅替换候选动作并预测不同结果。如果现有
    模型只预测自然演化、输入中没有动作参数，它不能直接实现有效的策略排序。
    """

    @abstractmethod
    def predict(self, state: dict[str, Any], actions: list[CandidateAction]) -> PredictionResult:
        """预测给定窗口状态执行一个或多个候选动作后的结果。

        ``actions=[]``表示保持所有参数不变，是计算奖励时必须使用的反事实基线。
        """

        raise NotImplementedError

    def close(self) -> None:
        """释放预测器资源；无持久资源的实现无需额外操作。"""


    def supports(self, state: dict[str, Any]) -> tuple[bool, str]:
        """声明预测器是否能够评价指定窗口。

        通用预测器默认支持所有满足其输入契约的窗口。若模型只覆盖特定机台、
        道次或生产日期，应覆盖本方法并执行不产生预测结果的轻量静态检查。
        Training-Free数据加载器会利用该接口提前排除不可预测的低合格率样本，
        避免长时间调用大模型后才在奖励计算阶段失败。
        """

        return True, "supported"


def load_predictor(path: str | Path) -> CounterfactualPredictor:
    """从YAML配置加载当前LightGBM预测器，其他阶段无需安装预测依赖。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    backend = config.get("predictor", {}).get("backend")
    if backend != "lightgbm_post_decision":
        raise ValueError(
            f"当前仅支持lightgbm_post_decision预测后端，收到: {backend!r}"
        )
    from .lightgbm_post_decision_predictor import LightGbmPostDecisionPredictor

    return LightGbmPostDecisionPredictor(config)
