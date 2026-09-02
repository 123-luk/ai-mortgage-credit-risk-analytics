from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tools.validate_public_release import (
    broken_markdown_links,
    find_loan_identifier_files,
    find_secret_files,
    validate_dashboard_manifest,
)


def test_secret_scan_allows_placeholders_and_flags_values(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("DEEPSEEK_API_KEY=your_api_key\n", encoding="utf-8")
    (tmp_path / "unsafe.env").write_text("OPENAI_API_KEY=actual_private_value_123\n", encoding="utf-8")
    files = [".env.example", "unsafe.env"]
    assert find_secret_files(tmp_path, files) == ["unsafe.env"]


def test_identifier_scan_is_scoped_to_public_outputs(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    (tmp_path / "docs").mkdir()
    identifier = "F20Q10000001"
    (tmp_path / "outputs/case.csv").write_text(identifier, encoding="utf-8")
    (tmp_path / "docs/note.md").write_text(identifier, encoding="utf-8")
    assert find_loan_identifier_files(tmp_path, ["outputs/case.csv", "docs/note.md"]) == ["outputs/case.csv"]


def test_markdown_link_check(tmp_path: Path) -> None:
    (tmp_path / "target.md").write_text("ok", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "[good](target.md) [web](https://example.com) [bad](missing.md)", encoding="utf-8",
    )
    assert broken_markdown_links(tmp_path, ["README.md", "target.md"]) == ["README.md -> missing.md"]


def test_dashboard_manifest_hash_validation(tmp_path: Path) -> None:
    asset = tmp_path / "outputs/evidence.csv"
    asset.parent.mkdir(parents=True)
    asset.write_text("metric,value\nauc,0.7\n", encoding="utf-8")
    digest = hashlib.sha256(asset.read_bytes()).hexdigest()
    manifest_path = tmp_path / "outputs/phase9/demo_asset_manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"assets": [{"path": "outputs/evidence.csv", "required": True, "sha256": digest}]}),
        encoding="utf-8",
    )
    assert validate_dashboard_manifest(tmp_path) == (True, "1 asset hash(es) verified")
