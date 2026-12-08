"""Commit validated config bytes without ever exposing a partially written YAML file."""

import os
import tempfile
from pathlib import Path


def _stage_bytes(destination: Path, data: bytes) -> Path:
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return temp
    except BaseException:
        if temp is not None:
            temp.unlink(missing_ok=True)
        raise


def commit_config_bytes(target: Path, original: bytes | None, candidate: bytes) -> None:
    if original == candidate:
        return
    staged = _stage_bytes(target, candidate)
    try:
        if original is not None:
            backup = target.with_suffix(".yaml.bak")
            staged_backup = _stage_bytes(backup, original)
            try:
                staged_backup.replace(backup)
            finally:
                staged_backup.unlink(missing_ok=True)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
