"""案例库和经验库的SQLite持久化、导入及自动经验归纳。

案例保留“调控前状态—实际动作—调控后效果”完整链路；经验不是案例文本副本，
而是对同类案例分组后的统计结论，并明确记录支持数、成功率和置信度。
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .case_action_projection import project_case_actions
from .database import ManagedConnection


# 与历史案例提取项目effect_label保持一致。当前阶段按用户要求只把effective视为
# 正样本；部分有效、无效和恶化案例不进入知识库，也不参与经验归纳。
POSITIVE_LABELS = {"effective"}
# 设备原始字段到本项目规范参数名的映射。后续增加可调参数时需同时更新RAG配置
# 的动作白名单，数据库导入本身不会赋予参数下发权限。
PARAMETER_MAP = {
    "f63": "weight_nominal_target",
    "f64": "weight_internal_target",
    "f14": "needle_compensation",
    "f197": "feed_coefficient",
}


class KnowledgeBase:
    """RAG知识库访问对象；每次操作使用短生命周期SQLite连接。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        """创建可按列名访问结果的数据库连接。"""

        connection = sqlite3.connect(self.path, factory=ManagedConnection)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self, rebuild: bool = False) -> None:
        """创建表结构；rebuild为真时只清空本项目管理的表数据。"""

        with self.connect() as connection:
            connection.executescript(SCHEMA_SQL)
            if rebuild:
                # 知识库重建会改变经验内容，旧快照不再具有相同基线语义。
                connection.execute("DELETE FROM experience_version_items")
                connection.execute("DELETE FROM experience_versions")
                connection.execute("DELETE FROM cases")
                connection.execute("DELETE FROM experiences")
                connection.execute("DELETE FROM kb_meta")

    def import_cases(
        self,
        csv_path: str | Path,
        machine_id: str = "ZJ116B",
        accepted_labels: set[str] | None = None,
    ) -> int:
        """导入指定效果标签的案例，并按来源和事件ID幂等更新。

        ``accepted_labels``默认仅包含``effective``。过滤发生在写入数据库之前，
        因此当前案例库本身就是纯正样本库，而不只是检索阶段临时忽略负样本。
        """

        source = str(Path(csv_path).resolve())
        accepted_labels = accepted_labels or POSITIVE_LABELS
        imported = 0
        with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle, self.connect() as connection:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "event_id" not in reader.fieldnames:
                raise ValueError("案例CSV缺少event_id列，不是预期的historical_cases.csv")
            for row in reader:
                # historical_cases通常已只含可用案例；仍保留显式过滤以兼容候选事件表。
                if "is_usable_case" in row and not _as_bool(row.get("is_usable_case")):
                    continue
                if row.get("effect_label") not in accepted_labels:
                    continue
                record = _case_record(row, source, machine_id)
                connection.execute(CASE_UPSERT_SQL, record)
                imported += 1
            _set_meta(connection, "case_source", source)
            _set_meta(connection, "case_count", str(imported))
            _set_meta(connection, "last_build_at", _utc_now())
        return imported

    def import_experience_json(self, json_path: str | Path) -> int:
        """导入Training-Free项目的字符串经验，作为无条件通用原则。"""

        source = str(Path(json_path).resolve())
        with Path(json_path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        items: Iterable[tuple[str, str]]
        if isinstance(payload, dict):
            items = ((str(key), str(value)) for key, value in payload.items())
        elif isinstance(payload, list):
            items = ((str(index + 1), str(value)) for index, value in enumerate(payload))
        else:
            raise ValueError("经验JSON必须是对象或字符串数组")

        imported = 0
        with self.connect() as connection:
            for external_id, rule in items:
                experience_key = f"external:{source}:{external_id}"
                _upsert_experience(
                    connection,
                    experience_key=experience_key,
                    rule=rule,
                    experience_type="principle",
                    conditions={},
                    action_guidance=[],
                    evidence={"external_id": external_id},
                    support_count=1,
                    success_count=0,
                    confidence=0.5,
                    status="published",
                    source=source,
                )
                imported += 1
            _set_meta(connection, "external_experience_source", source)
        return imported

    def derive_case_experiences(
        self,
        minimum_support: int = 3,
        minimum_direction_consistency: float = 0.6,
        allowed_actions: dict[str, dict[str, Any]] | None = None,
        case_action_policy: dict[str, Any] | None = None,
    ) -> int:
        """按“吸阻方向×调节参数”归纳具有通用性的方向经验。

        推荐经验不再复述某一种案例动作组合，也不再把中位动作幅度当成确定答案。
        对同一吸阻方向下的每个候选参数，本方法统计成功案例中上调、下调各自的
        支持数，只保留占优且一致性达到门槛的方向。调节范围优先取动作白名单中
        与该方向一致的安全范围；未提供白名单时，才退化为成功案例的观测范围。

        当前案例库只包含effective正样本，因此``direction_consistency``仅表示成功
        案例内部对调节方向的一致程度，不应解释为动作的真实成功概率。
        """

        if minimum_support < 1:
            raise ValueError("minimum_support至少为1")
        if not 0.5 < minimum_direction_consistency <= 1:
            raise ValueError("minimum_direction_consistency必须在(0.5, 1]内")

        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        with self.connect() as connection:
            # 重建派生经验，避免旧版本中由正负混合样本生成的avoid经验残留。
            connection.execute("DELETE FROM experiences WHERE source='derived_from_cases'")
            rows = connection.execute("SELECT * FROM cases").fetchall()
            for row in rows:
                before = json.loads(row["before_json"])
                historical_action = json.loads(row["action_json"])
                action, _projection = project_case_actions(
                    historical_action, case_action_policy
                )
                # 派生经验必须与在线执行语义一致。当前策略允许完整二维动作，因此
                # policy关闭时f63、f64同步/异步及单参数案例都会参与各参数方向统计。
                if action is None:
                    continue
                resistance = _feature_mean(before, "resistance")
                target = _feature_mean(before, "resistance_target")
                direction = "high" if resistance is not None and target is not None and resistance > target else "low"
                effect = json.loads(row["effect_json"])
                for item in action:
                    delta = _as_float(item.get("delta"))
                    parameter = str(item.get("parameter", "")).strip()
                    if not parameter or delta is None or abs(delta) <= 1e-12:
                        continue
                    # 提供动作白名单时，只归纳当前仍可执行参数的经验。历史案例事实
                    # 仍完整保存在cases表，但f64等停用参数不会继续生成推荐动作。
                    if allowed_actions is not None and parameter not in allowed_actions:
                        continue
                    groups[(direction, parameter)].append(
                        {
                            "id": int(row["id"]),
                            "device_field": str(item.get("device_field", "")),
                            "delta": delta,
                            "direction": "increase" if delta > 0 else "decrease",
                            "effect": effect,
                        }
                    )

            created = 0
            for (direction, parameter), actions in sorted(groups.items()):
                by_direction: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for item in actions:
                    by_direction[item["direction"]].append(item)
                ranked = sorted(
                    by_direction.items(), key=lambda pair: (-len(pair[1]), pair[0])
                )
                recommended_direction, supporting_actions = ranked[0]
                opposite_support = len(actions) - len(supporting_actions)
                consistency = len(supporting_actions) / len(actions)
                if (
                    len(supporting_actions) < minimum_support
                    or consistency < minimum_direction_consistency
                ):
                    continue

                improvements = [
                    _as_float(item["effect"].get("resistance_deviation_improvement"))
                    for item in supporting_actions
                ]
                improvements = [value for value in improvements if value is not None]
                mean_improvement = sum(improvements) / len(improvements) if improvements else None
                constraint = (allowed_actions or {}).get(parameter)
                delta_range = _directional_delta_range(
                    recommended_direction,
                    [item["delta"] for item in supporting_actions],
                    constraint,
                )
                device_field = (
                    str(constraint.get("device_field", ""))
                    if constraint
                    else supporting_actions[0]["device_field"]
                )
                guidance = [{
                    "parameter": parameter,
                    "device_field": device_field,
                    "direction": recommended_direction,
                    "delta_range": delta_range,
                }]
                # Wilson下界在这里衡量“方向一致性”的保守下界，而不是成功率。
                confidence = _wilson_lower_bound(len(supporting_actions), len(actions))
                rule = _directional_experience_rule(
                    direction=direction,
                    parameter=parameter,
                    recommended_direction=recommended_direction,
                    delta_range=delta_range,
                    direction_support=len(supporting_actions),
                    total_support=len(actions),
                )
                key = f"derived:{direction}:{parameter}"
                _upsert_experience(
                    connection,
                    experience_key=key,
                    rule=rule,
                    experience_type="recommended",
                    conditions={"resistance_direction": direction},
                    action_guidance=guidance,
                    evidence={
                        "case_ids": [item["id"] for item in supporting_actions],
                        "mean_deviation_improvement": mean_improvement,
                        "recommended_direction_support": len(supporting_actions),
                        "opposite_direction_support": opposite_support,
                        "direction_consistency": consistency,
                        "confidence_semantics": "successful_case_direction_consistency_lower_bound",
                    },
                    support_count=len(supporting_actions),
                    success_count=len(supporting_actions),
                    confidence=confidence,
                    status="published",
                    source="derived_from_cases",
                )
                created += 1
            _set_meta(connection, "derived_experience_count", str(created))
        return created

    def counts(self) -> dict[str, int]:
        """返回当前案例数和已发布经验数。"""

        with self.connect() as connection:
            return {
                "cases": int(connection.execute("SELECT COUNT(*) FROM cases").fetchone()[0]),
                "experiences": int(connection.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]),
            }

    def delete_experiences_by_source(self, source: str) -> int:
        """删除指定来源的活动经验并返回删除数量。

        该接口主要用于关闭旧的案例机械聚合路线。历史版本快照不在这里改写，保证
        已完成实验仍可审计；调用方随后可建立一个与当前经验表一致的新活动基线。
        """

        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM experiences WHERE source=?", (source,)
            )
            return int(cursor.rowcount)


def _case_record(row: dict[str, str], source: str, machine_id: str) -> dict[str, Any]:
    """把历史案例CSV的一行转换成数据库记录。"""

    before: dict[str, dict[str, Any]] = {}
    # 兼容历史案例项目已有的均值/标准差/样本数，并接收新版案例导出中的归一化
    # 趋势斜率。旧案例没有趋势列时保持缺失，检索器会跳过而不会伪造为0。
    suffixes = ("_before_normalized_slope", "_before_mean", "_before_std", "_before_n")
    statistic_names = {
        "_before_normalized_slope": "normalized_slope",
        "_before_mean": "mean",
        "_before_std": "std",
        "_before_n": "count",
    }
    for column, value in row.items():
        for suffix in suffixes:
            if column.endswith(suffix):
                canonical = column[: -len(suffix)]
                statistic = statistic_names[suffix]
                before.setdefault(canonical, {})[statistic] = _number_or_original(value)
                break

    actions: list[dict[str, Any]] = []
    for device_field, canonical in PARAMETER_MAP.items():
        delta = _as_float(row.get(f"{device_field}_delta"))
        if delta is None or abs(delta) < 1e-12:
            continue
        actions.append(
            {
                "parameter": canonical,
                "device_field": device_field,
                "before": _as_float(row.get(f"{device_field}_before")),
                "after": _as_float(row.get(f"{device_field}_after")),
                "delta": delta,
            }
        )

    effect = {
        key: _number_or_original(row.get(key))
        for key in (
            "resistance_deviation_before",
            "resistance_deviation_after",
            "resistance_deviation_improvement",
            "resistance_std_improvement",
            "resistance_pass_rate_before",
            "resistance_pass_rate_after",
            "auxiliary_deteriorated",
            "effect_score",
        )
    }
    context = {
        "machine_id": machine_id,
        "shift": _number_or_original(row.get("shift")),
        "rod": _number_or_original(row.get("rod")),
        "adjustment_time": row.get("adjustment_time"),
        "source_file": row.get("source_file"),
    }
    label = row.get("effect_label") or "unknown"
    description = row.get("chinese_description") or ""
    sensor_changes = row.get("chinese_sensor_changes") or ""
    return {
        "external_key": f"{source}:{row.get('event_id')}",
        "source": source,
        "external_id": row.get("event_id"),
        "machine_id": machine_id,
        "rod": _as_float(row.get("rod")),
        "shift": _as_float(row.get("shift")),
        "effect_label": label,
        "context_json": _json(context),
        "before_json": _json(before),
        "action_json": _json(actions),
        "effect_json": _json(effect),
        "description": description,
        "search_text": f"{description} {sensor_changes} 效果:{label}",
        "updated_at": _utc_now(),
    }


def _upsert_experience(connection: sqlite3.Connection, **values: Any) -> None:
    values = values.copy()
    for key in ("conditions", "action_guidance", "evidence"):
        values[f"{key}_json"] = _json(values.pop(key))
    values["updated_at"] = _utc_now()
    connection.execute(EXPERIENCE_UPSERT_SQL, values)


def _directional_delta_range(
    direction: str,
    observed_deltas: list[float],
    constraint: dict[str, Any] | None,
) -> dict[str, float]:
    """生成方向一致的调节范围，白名单安全边界优先于案例具体幅度。

    使用白名单范围可以避免“所有历史案例都恰好调1”时，经验再次退化为单点动作。
    若调用方没有提供白名单，则保留观测最小值和最大值以维持向后兼容。
    """

    if not observed_deltas:
        raise ValueError("生成调节范围至少需要一个历史动作")
    if constraint is None:
        return {
            "min": min(observed_deltas),
            "max": max(observed_deltas),
            "step": 0.0,
        }

    lower = float(constraint["min_delta"])
    upper = float(constraint["max_delta"])
    step = float(constraint["step"])
    if direction == "increase":
        lower = max(lower, step)
    else:
        upper = min(upper, -step)
    if lower > upper:
        raise ValueError(f"动作白名单不存在{direction}方向的有效调节范围")
    return {"min": lower, "max": upper, "step": step}


def _directional_experience_rule(
    direction: str,
    parameter: str,
    recommended_direction: str,
    delta_range: dict[str, float],
    direction_support: int,
    total_support: int,
) -> str:
    """生成强调参数、方向和范围，而非固定幅度的中文推荐经验。"""

    direction_cn = "偏高" if direction == "high" else "偏低或等于目标"
    action_cn = "上调" if recommended_direction == "increase" else "下调"
    return (
        f"吸阻{direction_cn}时，可将{parameter}作为候选调节参数并优先考虑{action_cn}；"
        f"安全调节范围为[{delta_range['min']:g}, {delta_range['max']:g}]，"
        f"步长{delta_range['step']:g}。该方向得到{direction_support}/{total_support}条"
        "相关成功案例支持；具体幅度应根据当前偏差、波动、趋势及最相似案例确定。"
    )


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """计算二项成功率95% Wilson区间下界，样本少时自动降低置信度。"""

    if total == 0:
        return 0.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = rate + z * z / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return max(0.0, (center - margin) / denominator)


def _feature_mean(features: dict[str, Any], name: str) -> float | None:
    """从案例嵌套特征中安全读取某变量均值。"""

    value = features.get(name, {}).get("mean")
    return _as_float(value)


def _number_or_original(value: Any) -> Any:
    """优先规范为数值/布尔值，无法解析时保留原始文本。"""

    number = _as_float(value)
    if number is not None:
        return int(number) if number.is_integer() else number
    if value in (None, "", "nan", "NaN"):
        return None
    if str(value).lower() in {"true", "false"}:
        return str(value).lower() == "true"
    return value


def _as_float(value: Any) -> float | None:
    """安全转换有限浮点数，空值、NaN和Inf均返回None。"""

    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> bool:
    """解析案例CSV中常见的真值文本。"""

    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _json(value: Any) -> str:
    """生成紧凑、保留中文且禁止NaN的数据库JSON文本。"""

    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _utc_now() -> str:
    """返回带时区的UTC ISO时间，用于知识库版本追溯。"""

    return datetime.now(timezone.utc).isoformat()


def _set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    """幂等写入知识库构建元数据。"""

    connection.execute(
        "INSERT INTO kb_meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


# cases保存完整事实，experiences保存聚合结论，kb_meta保存构建来源与数量。
# JSON列让第一阶段后续增加统计量时无需频繁修改数据库表结构；常用过滤字段
# machine_id、rod和effect_label仍单独成列并建立索引。
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_key TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    machine_id TEXT,
    rod REAL,
    shift REAL,
    effect_label TEXT NOT NULL,
    context_json TEXT NOT NULL,
    before_json TEXT NOT NULL,
    action_json TEXT NOT NULL,
    effect_json TEXT NOT NULL,
    description TEXT NOT NULL,
    search_text TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_effect ON cases(effect_label);
CREATE INDEX IF NOT EXISTS idx_cases_machine_rod ON cases(machine_id, rod);

CREATE TABLE IF NOT EXISTS experiences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experience_key TEXT NOT NULL UNIQUE,
    rule TEXT NOT NULL,
    experience_type TEXT NOT NULL,
    conditions_json TEXT NOT NULL,
    action_guidance_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    support_count INTEGER NOT NULL,
    success_count INTEGER NOT NULL,
    confidence REAL NOT NULL,
    status TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiences_status ON experiences(status, experience_type);

CREATE TABLE IF NOT EXISTS kb_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experience_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id INTEGER,
    status TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    activated_at TEXT,
    FOREIGN KEY(parent_id) REFERENCES experience_versions(id)
);
CREATE INDEX IF NOT EXISTS idx_experience_versions_status ON experience_versions(status);

CREATE TABLE IF NOT EXISTS experience_version_items (
    version_id INTEGER NOT NULL,
    experience_id INTEGER NOT NULL,
    experience_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY(version_id, experience_id),
    FOREIGN KEY(version_id) REFERENCES experience_versions(id) ON DELETE CASCADE
);
"""

# external_key由“绝对来源路径+事件ID”构成，同一文件重复导入只更新、不重复插入。
CASE_UPSERT_SQL = """
INSERT INTO cases(
    external_key, source, external_id, machine_id, rod, shift, effect_label,
    context_json, before_json, action_json, effect_json, description, search_text, updated_at
) VALUES (
    :external_key, :source, :external_id, :machine_id, :rod, :shift, :effect_label,
    :context_json, :before_json, :action_json, :effect_json, :description, :search_text, :updated_at
)
ON CONFLICT(external_key) DO UPDATE SET
    machine_id=excluded.machine_id, rod=excluded.rod, shift=excluded.shift,
    effect_label=excluded.effect_label, context_json=excluded.context_json,
    before_json=excluded.before_json, action_json=excluded.action_json,
    effect_json=excluded.effect_json, description=excluded.description,
    search_text=excluded.search_text, updated_at=excluded.updated_at
"""

# 经验键相同但内容重新聚合时version自动加1，为后续效果回溯和回滚保留版本号。
EXPERIENCE_UPSERT_SQL = """
INSERT INTO experiences(
    experience_key, rule, experience_type, conditions_json, action_guidance_json,
    evidence_json, support_count, success_count, confidence, status, source, updated_at
) VALUES (
    :experience_key, :rule, :experience_type, :conditions_json, :action_guidance_json,
    :evidence_json, :support_count, :success_count, :confidence, :status, :source, :updated_at
)
ON CONFLICT(experience_key) DO UPDATE SET
    rule=excluded.rule, experience_type=excluded.experience_type,
    conditions_json=excluded.conditions_json, action_guidance_json=excluded.action_guidance_json,
    evidence_json=excluded.evidence_json, support_count=excluded.support_count,
    success_count=excluded.success_count, confidence=excluded.confidence,
    status=excluded.status, version=experiences.version + 1,
    source=excluded.source, updated_at=excluded.updated_at
"""
