"""SQLite连接的事务与生命周期管理。"""

import sqlite3


class ManagedConnection(sqlite3.Connection):
    """保留SQLite原生提交/回滚语义，退出上下文后确定关闭连接。"""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
