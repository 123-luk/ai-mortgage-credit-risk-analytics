"""Community Cloud smoke test: run with requirements.txt + pytest only."""

import subprocess
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.dashboard_data import load_demo_manifest, validate_demo_assets
from src.dashboard_scoring import LIVE_UNAVAILABLE_MESSAGE, live_artifact_status


def test_manifest_assets_are_tracked_and_hash_valid():
    manifest = load_demo_manifest()
    tracked = set(subprocess.check_output(
        ["git", "ls-files"], cwd=PROJECT_ROOT, text=True,
    ).splitlines())
    assert all(asset["path"] in tracked for asset in manifest["assets"])
    result = validate_demo_assets(manifest)
    assert result.ok, result.message
    assert result.checked == len(manifest["assets"])


def test_all_pages_and_case_widgets_without_network(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with patch("socket.socket.connect", side_effect=AssertionError("Public demo attempted network access")):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        assert not app.exception
        assert app.title
        for page in sorted((PROJECT_ROOT / "pages").glob("*.py")):
            app.switch_page(page.relative_to(PROJECT_ROOT).as_posix()).run(timeout=30)
            assert not app.exception, page.name
            assert app.title, page.name
            assert not app.button, "Public mode must not offer scoring or provider requests"
            if page.name == "07_case_explorer.py":
                for case in app.selectbox[0].options:
                    app.selectbox[0].select(case).run(timeout=30)
                    assert not app.exception, case
            if page.name == "08_live_risk_analyzer.py":
                assert any(LIVE_UNAVAILABLE_MESSAGE in info.value for info in app.info)
                assert not app.number_input


def test_release_checkout_has_no_private_runtime_inputs():
    for path in ["data/raw", "data/processed", ".env", ".streamlit/secrets.toml"]:
        assert not (PROJECT_ROOT / path).exists(), path
    assert not live_artifact_status().available
