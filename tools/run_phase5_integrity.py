"""Verify and record the frozen Phase 4 source model before any SHAP computation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import shap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability import verify_source_artifacts  # noqa: E402


FREEZE_PATH = PROJECT_ROOT / "outputs" / "phase4" / "xgboost_freeze_manifest.json"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase5" / "source_model_integrity.json"


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()


def main() -> None:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    record = verify_source_artifacts(PROJECT_ROOT, freeze, git_head(), shap.__version__)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
