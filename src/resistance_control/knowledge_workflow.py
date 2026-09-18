"""隔离训练工作库与只读测试基准，不改写原有经验。"""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile

from .knowledge_base import KnowledgeBase
from .database import ManagedConnection
from .experience_versions import ExperienceVersionManager


class ReadOnlyKnowledgeBase(KnowledgeBase):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"知识库不存在：{self.path}")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, factory=ManagedConnection)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection


def prepare_training_database(source: Path, target: Path, *, resume: bool) -> KnowledgeBase:
    source, target = source.resolve(), target.resolve()
    if source == target or (target.exists() and os.path.samefile(source, target)):
        raise ValueError("训练库不能与现有经验基准库相同")
    baseline = ReadOnlyKnowledgeBase(source)
    if target.exists():
        if not resume:
            raise FileExistsError("训练库已存在；继续训练请设置 train.resume: true，重新训练请设置新的库路径")
        kb = KnowledgeBase(target)
        with closing(kb.connect()) as connection:
            marker = connection.execute(
                "SELECT value FROM kb_meta WHERE key='training_baseline'"
            ).fetchone()
            if marker is None or marker[0] != str(source):
                raise ValueError("已有数据库不是从当前基准创建的训练工作库，拒绝写入")
        return kb

    target.parent.mkdir(parents=True, exist_ok=True)
    # 在同目录暂存；完全初始化后以不覆盖已有目标的方式发布。
    with tempfile.TemporaryDirectory(prefix=".training-init-", dir=target.parent) as directory:
        staged = KnowledgeBase(Path(directory) / "training.db")
        staged.initialize()
        with closing(baseline.connect()) as original, closing(staged.connect()) as destination:
            rows = original.execute("SELECT * FROM cases ORDER BY id").fetchall()
            if not rows:
                raise ValueError("基准库没有历史案例，无法初始化训练库")
            columns = rows[0].keys()
            names = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
            placeholders = ", ".join("?" for _ in columns)
            with destination:
                destination.executemany(
                    f"INSERT INTO cases ({names}) VALUES ({placeholders})", [tuple(row) for row in rows]
                )
                destination.execute("INSERT INTO kb_meta VALUES (?, ?)", ("training_baseline", str(source)))
        ExperienceVersionManager(staged).ensure_active_baseline()
        os.link(staged.path, target)
    return KnowledgeBase(target)


def require_version(kb: ReadOnlyKnowledgeBase, version: int) -> None:
    with closing(kb.connect()) as connection:
        row = connection.execute("SELECT id FROM experience_versions WHERE id=?", (version,)).fetchone()
        if row is None:
            raise ValueError(f"知识库中没有经验版本 {version}，测试不会自动创建或切换版本")
