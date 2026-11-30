"""An OS-released local lock prevents two servers replaying the same web jobs."""

import os
from pathlib import Path

from src.storage.artifacts import StorageError


class WorkspaceOwnership:
    def __init__(self, root):
        self.stream = (Path(root)/'.workspace.lock').open('a+b')
        if self.stream.seek(0,2)==0:
            self.stream.write(b'1');self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise StorageError('workspace_busy','该文档库已有网页服务运行，请使用现有服务或选择其他数据目录。') from None

    def close(self):
        if not self.stream.closed:
            self.stream.close()  # OS releases the advisory lock, including after a crash.
