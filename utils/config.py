"""Configuration loader and path resolution utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(env_path: str | Path | None = None) -> None:
    """Load environment variables from .env if present (without overriding existing env)."""
    if env_path is not None:
        candidate = Path(env_path)
    else:
        drive_env = Path(os.environ.get("DRIVE_PROJECT_DIR", "/content/drive/MyDrive/agentic_rl_prm")) / ".env"
        repo_env = REPO_ROOT / ".env"
        candidate = repo_env if repo_env.exists() else drive_env
    if candidate.exists():
        load_dotenv(dotenv_path=candidate, override=False)


def resolve_project_root(cfg: dict[str, Any] | None = None) -> Path:
    """Return active project storage root: Google Drive if mounted, else local repo root."""
    drive_dir_str = (cfg or {}).get("drive_project_dir") or os.environ.get(
        "DRIVE_PROJECT_DIR", "/content/drive/MyDrive/agentic_rl_prm"
    )
    drive_path = Path(drive_dir_str)
    # On Colab, /content/drive/MyDrive exists once Drive is mounted.
    if drive_path.parent.exists():
        drive_path.mkdir(parents=True, exist_ok=True)
        return drive_path
    return REPO_ROOT


def resolve_artifacts_dir(cfg: dict[str, Any] | None = None) -> Path:
    """Return artifacts directory under active project root."""
    drive_dir_str = (cfg or {}).get("drive_project_dir") or os.environ.get(
        "DRIVE_PROJECT_DIR", "/content/drive/MyDrive/agentic_rl_prm"
    )
    drive_path = Path(drive_dir_str)
    if drive_path.parent.exists():
        art = drive_path / "artifacts"
        art.mkdir(parents=True, exist_ok=True)
        return art

    local_rel = (cfg or {}).get("artifacts_dir", "./artifacts")
    local_path = Path(local_rel)
    if not local_path.is_absolute():
        local_path = (REPO_ROOT / local_path).resolve()
    local_path.mkdir(parents=True, exist_ok=True)
    return local_path


def load_config(config_path: str | Path, load_env: bool = True) -> dict[str, Any]:
    """Load YAML config and optionally load .env variables."""
    if load_env:
        load_env_file()
    path = Path(config_path)
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg
