"""Storage helpers for local/Colab/Google Drive workflows.

The OCR pipeline itself works on a local filesystem path.  In Colab, large
videos should be staged from Google Drive into /content before frame-by-frame
processing, then outputs can be synchronized back to Drive.
"""
from __future__ import annotations
import os, shutil
from pathlib import Path


def validate_file(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Input video not found: {p}")
    return {"path": str(p), "bytes": p.stat().st_size}


def stage_to_local(src: str, local_dir: str = "/content/wickettracker_work", overwrite: bool = False) -> str:
    src_p = Path(src)
    validate_file(str(src_p))
    dst_dir = Path(local_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src_p.name
    if dst.exists() and not overwrite:
        if dst.stat().st_size == src_p.stat().st_size:
            return str(dst)
        raise RuntimeError(f"Existing staged file has a different size: {dst}")
    shutil.copy2(src_p, dst)
    if dst.stat().st_size != src_p.stat().st_size:
        raise IOError("Staged video size does not match source")
    return str(dst)


def sync_tree(local_dir: str, destination_dir: str) -> str:
    src = Path(local_dir)
    dst = Path(destination_dir)
    if not src.exists():
        raise FileNotFoundError(src)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    return str(dst)
