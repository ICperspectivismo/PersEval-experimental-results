"""Skip helpers for tests that need POSIX-only filesystem features."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path


def _can_symlink() -> bool:
    with tempfile.TemporaryDirectory() as directory:
        try:
            (Path(directory)/'link').symlink_to(Path(directory)/'target')
            return True
        except (OSError, NotImplementedError):
            return False


requires_symlinks = unittest.skipUnless(
    _can_symlink(), 'creating symlinks needs extra privileges here (on Windows, enable Developer Mode)')
requires_fifo = unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFOs exist only on POSIX systems')