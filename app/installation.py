"""Publish a staged installation on the same volume as its target."""
import os
import shutil
from contextlib import suppress
from glob import escape
from pathlib import Path
from uuid import uuid4


def _discard(path: Path) -> None:
    with suppress(OSError):
        if path.is_junction():
            path.rmdir()
        elif path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)


def publish_installation(staged: Path, target: Path) -> None:
    with suppress(OSError):
        for stale in target.parent.glob(escape(target.name) + ".incomplete-*"):
            _discard(stale)
    if not os.path.lexists(target):
        staged.rename(target)
        return
    # Outside the temporary tree so failed rollback cannot lose the original.
    previous = target.with_name(f"{target.name}.incomplete-{uuid4().hex}")
    target.rename(previous)
    try:
        staged.rename(target)
    except OSError:
        previous.rename(target)
        raise
    _discard(previous)
