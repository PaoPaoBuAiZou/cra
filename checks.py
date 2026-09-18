"""直接运行的本地安全检查，不调用模型服务、不修改正式知识库。"""

from contextlib import closing
import hashlib
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run_checks() -> None:
    source_path = str(ROOT / "src")
    sys.path.insert(0, source_path)
    try:
        from resistance_control.knowledge_workflow import ReadOnlyKnowledgeBase, prepare_training_database, require_version
        original = ROOT / "data/ctrl_knowledge.db"
        before = hashlib.sha256(original.read_bytes()).hexdigest()
        kb = ReadOnlyKnowledgeBase(original)
        require_version(kb, 1)
        with closing(kb.connect()) as connection:
            cases = [tuple(row) for row in connection.execute("SELECT * FROM cases ORDER BY id")]
            try:
                connection.execute("DELETE FROM experiences")
            except sqlite3.OperationalError:
                pass
            else:
                raise AssertionError("只读连接允许了写入")

        def rejects(error_type, operation):
            try:
                operation()
            except error_type:
                return
            raise AssertionError(f"没有拒绝操作：{error_type.__name__}")

        with tempfile.TemporaryDirectory(prefix="ctrl-check-") as directory:
            target = Path(directory) / "training.db"
            rejects(ValueError, lambda: prepare_training_database(original, original, resume=True))
            fresh = prepare_training_database(original, target, resume=False)
            with closing(fresh.connect()) as connection:
                assert [tuple(row) for row in connection.execute("SELECT * FROM cases ORDER BY id")] == cases
                assert connection.execute("SELECT COUNT(*) FROM experiences").fetchone()[0] == 0
                assert connection.execute("SELECT COUNT(*) FROM experience_version_items").fetchone()[0] == 0
                assert connection.execute("SELECT id,status FROM experience_versions").fetchall()[0][1] == "active"
            rejects(FileExistsError, lambda: prepare_training_database(original, target, resume=False))
            assert prepare_training_database(original, target, resume=True).path == target
            rejects(ValueError, lambda: require_version(kb, 999999))
            rejects(FileNotFoundError, lambda: ReadOnlyKnowledgeBase(Path(directory) / "missing.db"))

        for name in ("train", "test"):
            importlib.import_module(name)
        assert hashlib.sha256(original.read_bytes()).hexdigest() == before
        print("检查通过：案例完整复制、空经验基线、禁止覆盖、显式续训、只读测试、缺失版本拒绝、入口导入无执行；原库未改变。")
    finally:
        sys.path.remove(source_path)


if __name__ == "__main__":
    run_checks()
