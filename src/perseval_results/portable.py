from __future__ import annotations

import errno
import os

O_BINARY = getattr(os, 'O_BINARY', 0)
O_NONBLOCK = getattr(os, 'O_NONBLOCK', 0)
O_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)


def open_fd(path, flags, mode=0o777, *, nofollow=False):
    if nofollow:
        if O_NOFOLLOW:
            flags |= O_NOFOLLOW
        elif os.path.islink(path):
            raise OSError(errno.ELOOP, 'refusing to follow a symbolic link', os.fspath(path))
    return os.open(path, flags | O_BINARY, mode)


def open_read(path, *, nofollow=False):
    return open_fd(path, os.O_RDONLY | O_NONBLOCK, nofollow=nofollow)