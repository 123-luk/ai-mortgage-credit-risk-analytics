"""Versioned prompt loading and deterministic manifest utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_llm_config(project_root: Path) -> dict:
    return json.loads((Path(project_root) / "config" / "llm.json").read_text(encoding="utf-8"))


def load_prompt_bundle(project_root: Path, config: dict) -> dict:
    root = Path(project_root)
    prompts = {}
    for role, relative in config["prompts"].items():
        path = root / relative
        content = path.read_text(encoding="utf-8")
        first_lines = dict(
            line.split(":", 1) for line in content.splitlines()[:3] if ":" in line
        )
        prompts[role] = {
            "path": relative.replace("\\", "/"), "version": first_lines["Version"].strip(),
            "purpose": first_lines["Purpose"].strip(), "created_utc": first_lines["Created-UTC"].strip(),
            "sha256": sha256_file(path), "content": content,
        }
    return prompts


def prompt_manifest(project_root: Path, config: dict) -> dict:
    prompts = load_prompt_bundle(project_root, config)
    return {
        "manifest_version": "phase7_prompt_manifest_v1",
        "prompts": {
            name: {key: value for key, value in item.items() if key != "content"}
            for name, item in prompts.items()
        },
        "config_path": "config/llm.json",
        "config_sha256": sha256_file(Path(project_root) / "config" / "llm.json"),
    }
