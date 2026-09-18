"""经验库快照版本、候选隔离、准入激活和回滚。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .knowledge_base import KnowledgeBase


EXPERIENCE_COLUMNS = (
    "id",
    "experience_key",
    "rule",
    "experience_type",
    "conditions_json",
    "action_guidance_json",
    "evidence_json",
    "support_count",
    "success_count",
    "confidence",
    "status",
    "version",
    "source",
    "updated_at",
)


class ExperienceVersionManager:
    """管理经验快照，候选版本在准入前不会修改线上``experiences``表。"""

    def __init__(self, knowledge_base: KnowledgeBase) -> None:
        self.kb = knowledge_base

    def ensure_active_baseline(self) -> int:
        """保证活动快照与当前经验表一致，必要时建立新的迁移基线。

        正常情况下活动版本与``experiences``表完全一致。若知识库重建或经验结构
        升级直接更新了经验表，则旧活动快照不能再作为Training-Free基线；此时归档
        旧版本，并以当前经验表建立可追溯的新基线。
        """

        active = self.active_version_id()
        with self.kb.connect() as connection:
            rows = connection.execute("SELECT * FROM experiences ORDER BY id").fetchall()
            items = [dict(row) for row in rows]
            if active is not None:
                active_items = self.load_items(active)
                if _items_fingerprint(active_items) == _items_fingerprint(items):
                    return active
                connection.execute(
                    "UPDATE experience_versions SET status='archived' WHERE id=?",
                    (active,),
                )
            version_id = self._insert_version(
                connection,
                items=items,
                parent_id=active,
                status="active",
                metrics={},
                note=(
                    "首次Training-Free运行前的经验库基线快照"
                    if active is None
                    else "经验结构或内容更新后，从当前经验表建立的新基线快照"
                ),
                activated=True,
            )
        return version_id

    def active_version_id(self) -> int | None:
        with self.kb.connect() as connection:
            row = connection.execute(
                "SELECT id FROM experience_versions WHERE status='active' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return int(row[0]) if row else None

    def create_candidate(
        self,
        base_version_id: int,
        proposals: list[dict[str, Any]],
        note: str,
        source: str = "training_free_reflection",
    ) -> int:
        """在基线快照副本上应用经验增改，保存为隔离的candidate版本。"""

        modified_ids = [int(p["experience_id"]) for p in proposals if p["operation"] == "modify"]
        if len(modified_ids) != len(set(modified_ids)):
            raise ValueError("同一经验存在多条修改，必须先解决修改冲突再创建候选版本")
        from .retrieval import validate_experience_conditions
        for proposal in proposals:
            validate_experience_conditions(proposal.get("conditions", {}))
        items = self.load_items(base_version_id)
        by_id = {int(item["id"]): item for item in items}
        next_id = max(by_id, default=0) + 1
        for proposal in proposals:
            operation = proposal["operation"]
            if operation == "modify":
                experience_id = int(proposal["experience_id"])
                if experience_id not in by_id:
                    raise ValueError(f"反思建议修改不存在的经验ID: {experience_id}")
                item = by_id[experience_id]
                _apply_proposal(item, proposal, source)
                item["version"] = int(item["version"]) + 1
                item["source"] = source
                item["updated_at"] = _utc_now()
            elif operation == "add":
                key_material = json.dumps(proposal, ensure_ascii=False, sort_keys=True)
                digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
                item = _new_experience(
                    next_id, f"training_free:{digest}", proposal, source=source
                )
                by_id[next_id] = item
                next_id += 1
            else:
                raise ValueError(f"不支持的经验操作: {operation}")

        with self.kb.connect() as connection:
            return self._insert_version(
                connection,
                items=[by_id[key] for key in sorted(by_id)],
                parent_id=base_version_id,
                status="candidate",
                metrics={},
                note=note,
                activated=False,
            )

    def load_items(self, version_id: int) -> list[dict[str, Any]]:
        """读取版本快照；存在但为空的版本是合法的从零学习基线。"""

        with self.kb.connect() as connection:
            version = connection.execute(
                "SELECT id FROM experience_versions WHERE id=?", (version_id,)
            ).fetchone()
            if version is None:
                raise ValueError(f"经验版本{version_id}不存在")
            rows = connection.execute(
                "SELECT payload_json FROM experience_version_items WHERE version_id=? ORDER BY experience_id",
                (version_id,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def activate(self, version_id: int, metrics: dict[str, Any], note: str = "离线准入通过") -> None:
        """原子替换活动经验表，并把候选版本标记为active。"""

        items = self.load_items(version_id)
        with self.kb.connect() as connection:
            row = connection.execute("SELECT status FROM experience_versions WHERE id=?", (version_id,)).fetchone()
            if not row:
                raise ValueError(f"经验版本{version_id}不存在")
            connection.execute("UPDATE experience_versions SET status='archived' WHERE status='active'")
            connection.execute("DELETE FROM experiences")
            placeholders = ",".join("?" for _ in EXPERIENCE_COLUMNS)
            sql = f"INSERT INTO experiences({','.join(EXPERIENCE_COLUMNS)}) VALUES({placeholders})"
            for item in items:
                connection.execute(sql, tuple(item[column] for column in EXPERIENCE_COLUMNS))
            connection.execute(
                "UPDATE experience_versions SET status='active', metrics_json=?, note=?, activated_at=? WHERE id=?",
                (_json(metrics), note, _utc_now(), version_id),
            )

    def reject(self, version_id: int, metrics: dict[str, Any], note: str) -> None:
        """标记候选版本拒绝，保留快照用于审计，不修改活动经验表。"""

        with self.kb.connect() as connection:
            connection.execute(
                "UPDATE experience_versions SET status='rejected', metrics_json=?, note=? WHERE id=? AND status='candidate'",
                (_json(metrics), note, version_id),
            )

    def rollback(self, target_version_id: int, note: str = "人工执行版本回滚") -> int:
        """从历史快照创建新版本并激活，保证回滚操作本身也有审计记录。"""

        target_items = self.load_items(target_version_id)
        current = self.active_version_id()
        with self.kb.connect() as connection:
            rollback_id = self._insert_version(
                connection,
                items=target_items,
                parent_id=current,
                status="candidate",
                metrics={"rollback_target": target_version_id},
                note=note,
                activated=False,
            )
        self.activate(rollback_id, {"rollback_target": target_version_id}, note)
        return rollback_id

    def list_versions(self) -> list[dict[str, Any]]:
        with self.kb.connect() as connection:
            rows = connection.execute(
                "SELECT id,parent_id,status,metrics_json,note,created_at,activated_at "
                "FROM experience_versions ORDER BY id DESC"
            ).fetchall()
        return [
            {
                "id": row["id"],
                "parent_id": row["parent_id"],
                "status": row["status"],
                "metrics": json.loads(row["metrics_json"]),
                "note": row["note"],
                "created_at": row["created_at"],
                "activated_at": row["activated_at"],
            }
            for row in rows
        ]

    def _insert_version(
        self,
        connection: Any,
        items: list[dict[str, Any]],
        parent_id: int | None,
        status: str,
        metrics: dict[str, Any],
        note: str,
        activated: bool,
    ) -> int:
        cursor = connection.execute(
            "INSERT INTO experience_versions(parent_id,status,metrics_json,note,created_at,activated_at) "
            "VALUES(?,?,?,?,?,?)",
            (parent_id, status, _json(metrics), note, _utc_now(), _utc_now() if activated else None),
        )
        version_id = int(cursor.lastrowid)
        for item in items:
            payload = {column: item[column] for column in EXPERIENCE_COLUMNS}
            connection.execute(
                "INSERT INTO experience_version_items(version_id,experience_id,experience_key,payload_json) "
                "VALUES(?,?,?,?)",
                (version_id, int(item["id"]), item["experience_key"], _json(payload)),
            )
        return version_id


def _apply_proposal(
    item: dict[str, Any], proposal: dict[str, Any], source: str
) -> None:
    conditions_only = proposal.get("revision_mode") == "conditions_only"
    # 重审已有样本可以修正规则/动作，但不代表获得了新的独立支持证据。
    preserve_statistics = proposal.get("revision_mode") in {"conditions_only", "review_only"}
    if conditions_only and (
        item["rule"] != proposal["rule"]
        or json.loads(item["action_guidance_json"]) != proposal.get("action_guidance", [])
    ):
        raise ValueError("仅条件修订不能同时修改规则文字或动作指导")
    item["rule"] = proposal["rule"]
    item["conditions_json"] = _json(proposal.get("conditions", {}))
    item["action_guidance_json"] = _json(proposal.get("action_guidance", []))
    evidence = json.loads(item["evidence_json"])
    evidence["training_free_reflection"] = proposal.get("rationale", "")
    if not preserve_statistics:
        evidence["proposal_support"] = proposal.get("proposal_support", 1)
    if proposal.get("support_action_ids"):
        evidence["support_action_ids"] = list(proposal["support_action_ids"])
    # 二次凝练产生的来源窗口、变量组评估和排除条件全部保存在JSON证据中，既无需
    # 修改SQLite表结构，也能随经验快照一起参与版本回滚。
    if isinstance(proposal.get("evidence"), dict):
        evidence["reference_feedback_condensation"] = proposal["evidence"]
    item["evidence_json"] = _json(evidence)
    # 只修订适用边界不代表增加了新样本；避免重复利用同一批样本而提高检索权重。
    if not preserve_statistics:
        item["support_count"] = int(item["support_count"]) + int(proposal.get("proposal_support", 1))
        item["confidence"] = min(1.0, float(item["confidence"]) + 0.02)


def _new_experience(
    experience_id: int,
    key: str,
    proposal: dict[str, Any],
    source: str = "training_free_reflection",
) -> dict[str, Any]:
    support = int(proposal.get("proposal_support", 1))
    return {
        "id": experience_id,
        "experience_key": key,
        "rule": proposal["rule"],
        "experience_type": str(proposal.get("experience_type", "recommended")),
        "conditions_json": _json(proposal.get("conditions", {})),
        "action_guidance_json": _json(proposal.get("action_guidance", [])),
        "evidence_json": _json({
            "training_free_reflection": proposal.get("rationale", ""),
            "proposal_support": support,
            "support_action_ids": list(proposal.get("support_action_ids", [])),
            "reference_feedback_condensation": proposal.get("evidence", {}),
        }),
        "support_count": support,
        "success_count": support,
        "confidence": min(0.8, 0.4 + 0.05 * support),
        "status": "published",
        "version": 1,
        "source": source,
        "updated_at": _utc_now(),
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _items_fingerprint(items: list[dict[str, Any]]) -> str:
    """计算经验快照内容指纹，用于发现经验表与活动版本发生漂移。"""

    normalized = [
        {column: item[column] for column in EXPERIENCE_COLUMNS}
        for item in sorted(items, key=lambda value: int(value["id"]))
    ]
    payload = json.dumps(
        normalized, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
