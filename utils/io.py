"""Atomic file I/O, process memory measurement, and Colab Drive-to-SSD sync helpers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

import psutil


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json_atomic(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Atomically write JSON data to disk via a temporary sibling file."""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def read_json(path: str | Path) -> Any:
    """Read JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Atomically write an iterable of dicts as UTF-8 JSON Lines."""
    target = Path(path)
    ensure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSON Lines file into a list of dicts."""
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def get_process_rss_mb(include_children: bool = False) -> float:
    """Return current process RSS memory in MiB."""
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss
    if include_children:
        for child in proc.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except psutil.Error:
                pass
    return rss / (1024.0 * 1024.0)


def sync_file_atomic(src: str | Path, dst: str | Path) -> Path:
    """Copy a file to dst atomically via a temp file in dst.parent."""
    src_p = Path(src)
    dst_p = Path(dst)
    ensure_dir(dst_p.parent)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst_p.parent), prefix=f".{dst_p.name}.", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copy2(src_p, tmp_name)
        os.replace(tmp_name, dst_p)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst_p


def sync_dir_to_local_cache(src_dir: str | Path, cache_dir: str | Path, subdirs: tuple[str, ...] = ()) -> Path:
    """Mirror selected files/subdirs from Drive to local NVMe cache if missing or outdated."""
    src_p = Path(src_dir)
    cache_p = ensure_dir(cache_dir)
    if src_p.resolve() == cache_p.resolve():
        return src_p

    items = list(subdirs) if subdirs else [p.name for p in src_p.iterdir()]
    for name in items:
        s = src_p / name
        d = cache_p / name
        if not s.exists():
            continue
        if s.is_dir():
            ensure_dir(d)
            for child in s.rglob("*"):
                if child.is_file():
                    rel = child.relative_to(s)
                    target = d / rel
                    if not target.exists() or target.stat().st_size != child.stat().st_size:
                        sync_file_atomic(child, target)
        else:
            if not d.exists() or d.stat().st_size != s.stat().st_size:
                sync_file_atomic(s, d)
    return cache_p
