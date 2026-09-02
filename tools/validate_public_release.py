"""Validate the repository's public-release safety contract.

The validator is intentionally read-only.  It inspects the Git release
candidate (tracked files plus non-ignored untracked files), not ignored local
build inputs.  Run it from any working directory with::

    python -m tools.validate_public_release
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_PUBLIC_FILE_BYTES = 5 * 1024 * 1024
EXPECTED_LICENSE_SHA256 = "a948cceb35553915d21cf1c6b5d1652e19dc6e4f1154beafdd002e2aebbeb0ea"

REQUIRED_RELEASE_FILES = (
    "README.md",
    "LICENSE",
    "NOTICE.md",
    "CITATION.cff",
    "VERSION",
    "CHANGELOG.md",
)

FORBIDDEN_RELEASE_PREFIXES = (
    "data/raw/",
    "data/processed/",
    "raw data/",
    "model_artifacts/",
)

FORBIDDEN_RELEASE_SUFFIXES = (".zip", ".joblib", ".pkl", ".parquet")

LOAN_IDENTIFIER_RE = re.compile(r"\bF\d{2}Q[1-4]\d{7}\b", re.IGNORECASE)
ABSOLUTE_WINDOWS_PATH_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Z]:\\(?:Users|FINANCIAL ENGINEERING|Python)\\")
MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")

# Values are reported only by file name; the validator never prints a possible
# secret.  Placeholders and environment-variable references are permitted.
SECRET_ASSIGNMENT_RE = re.compile(
    r"(?m)^[ \t]*(?:export[ \t]+)?"
    r"(DEEPSEEK_API_KEY|OPENAI_API_KEY|API_KEY|ACCESS_TOKEN|SECRET_KEY)"
    r"[ \t]*[:=][ \t]*['\"]?([^\s'\"#]*)"
)
SECRET_LITERAL_RE = re.compile(
    r"\b(?:sk-(?:proj|svcacct)-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|sk-or-v1-[A-Za-z0-9]{20,})\b"
)
SAFE_SECRET_VALUES = {
    "",
    "changeme",
    "example",
    "placeholder",
    "replace_me",
    "your_api_key",
    "your-key-here",
    "none",
    "null",
}

TEXT_SUFFIXES = {
    ".cff", ".cfg", ".csv", ".env", ".gitignore", ".html", ".ini",
    ".ipynb", ".json", ".md", ".py", ".rst", ".toml", ".tsv",
    ".txt", ".yaml", ".yml",
}


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _git(*args: str, root: Path = PROJECT_ROOT, text: bool = True):
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=text,
        encoding="utf-8" if text else None,
    ).stdout


def release_candidate_files(root: Path = PROJECT_ROOT) -> list[str]:
    """Return tracked and non-ignored untracked files, excluding staged deletions."""
    if (root / ".git").exists():
        raw = _git(
            "ls-files", "-z", "--cached", "--others", "--exclude-standard",
            root=root, text=False,
        )
        paths = raw.decode("utf-8", errors="surrogateescape").split("\0")
        return sorted(path for path in paths if path and (root / path).is_file())

    excluded_parts = {".git", ".idea", ".pytest_cache", "__pycache__", ".venv", "venv"}
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not (set(path.relative_to(root).parts) & excluded_parts)
    )


def _read_text(path: Path) -> str | None:
    if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
        ".env.example", ".gitignore", "LICENSE", "VERSION",
    }:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def _is_placeholder(value: str) -> bool:
    normalized = value.strip().strip("{}<>[]").lower()
    return (
        normalized in SAFE_SECRET_VALUES
        or normalized.startswith(("${", "$env:", "os.getenv", "env["))
        or any(token in normalized for token in ("example", "placeholder", "your_", "replace"))
    )


def find_secret_files(root: Path, files: list[str]) -> list[str]:
    findings: set[str] = set()
    for relative in files:
        text = _read_text(root / relative)
        if text is None:
            continue
        if SECRET_LITERAL_RE.search(text):
            findings.add(relative)
            continue
        for match in SECRET_ASSIGNMENT_RE.finditer(text):
            if not _is_placeholder(match.group(2)):
                findings.add(relative)
                break
    return sorted(findings)


def find_loan_identifier_files(root: Path, files: list[str]) -> list[str]:
    findings: list[str] = []
    for relative in files:
        # Public narrative may discuss identifier governance; only public output
        # assets are prohibited from carrying actual loan identifiers.
        if not relative.startswith("outputs/"):
            continue
        text = _read_text(root / relative)
        if text is not None and (
            LOAN_IDENTIFIER_RE.search(text)
            or "loan_sequence_number" in text.lower()
        ):
            findings.append(relative)
    return findings


def find_absolute_path_files(root: Path, files: list[str]) -> list[str]:
    findings: list[str] = []
    for relative in files:
        text = _read_text(root / relative)
        if text is not None and ABSOLUTE_WINDOWS_PATH_RE.search(text):
            findings.append(relative)
    return findings


def broken_markdown_links(root: Path, files: list[str]) -> list[str]:
    findings: list[str] = []
    for relative in files:
        if not relative.lower().endswith(".md"):
            continue
        text = (root / relative).read_text(encoding="utf-8")
        for target in MARKDOWN_LINK_RE.findall(text):
            target = target.strip().strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            local = target.split("#", 1)[0]
            if not local:
                continue
            if not ((root / relative).parent / local).resolve().exists():
                findings.append(f"{relative} -> {target}")
    return sorted(set(findings))


def validate_dashboard_manifest(root: Path) -> tuple[bool, str]:
    manifest_path = root / "outputs/phase9/demo_asset_manifest.json"
    if not manifest_path.is_file():
        return False, "manifest missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assets = manifest["assets"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return False, "manifest unreadable or malformed"

    failures: list[str] = []
    root_resolved = root.resolve()
    for asset in assets:
        relative = str(asset.get("path", ""))
        pure = PurePosixPath(relative)
        if not relative or pure.is_absolute() or ".." in pure.parts:
            failures.append(relative or "<empty path>")
            continue
        candidate = (root / relative).resolve()
        if root_resolved not in candidate.parents:
            failures.append(relative)
            continue
        if not candidate.is_file():
            if bool(asset.get("required", False)):
                failures.append(relative)
            continue
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest != str(asset.get("sha256", "")):
            failures.append(relative)
    if failures:
        return False, f"{len(failures)} missing, unsafe, or hash-mismatched asset(s)"
    return True, f"{len(assets)} asset hash(es) verified"


def run_checks(root: Path = PROJECT_ROOT) -> list[Check]:
    files = release_candidate_files(root)
    file_set = set(files)

    missing_required = [name for name in REQUIRED_RELEASE_FILES if name not in file_set]
    checks = [Check(
        "release metadata",
        not missing_required,
        "all required files present" if not missing_required else "missing: " + ", ".join(missing_required),
    )]

    if (root / ".git").exists():
        env_ignored = subprocess.run(
            ["git", "check-ignore", "-q", ".env"], cwd=root, check=False,
        ).returncode == 0
    else:
        ignore_rules = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        env_ignored = ".env" in {rule.strip() for rule in ignore_rules}
    checks.append(Check(".env ignored", env_ignored, ".env is ignored" if env_ignored else ".env is not ignored"))

    forbidden = [
        path for path in files
        if path == ".env"
        or path.lower().endswith(FORBIDDEN_RELEASE_SUFFIXES)
        or path.lower().startswith(FORBIDDEN_RELEASE_PREFIXES)
    ]
    checks.append(Check(
        "no raw/processed/model artifacts",
        not forbidden,
        "none found" if not forbidden else f"{len(forbidden)} prohibited file(s)",
    ))

    secret_files = find_secret_files(root, files)
    checks.append(Check(
        "no credential values",
        not secret_files,
        "none found" if not secret_files else "possible value(s) in: " + ", ".join(secret_files),
    ))

    identifier_files = find_loan_identifier_files(root, files)
    checks.append(Check(
        "no loan identifiers in public outputs",
        not identifier_files,
        "none found" if not identifier_files else "found in: " + ", ".join(identifier_files),
    ))

    absolute_path_files = find_absolute_path_files(root, files)
    checks.append(Check(
        "no absolute local Windows paths",
        not absolute_path_files,
        "none found" if not absolute_path_files else "found in: " + ", ".join(absolute_path_files),
    ))

    oversized = [path for path in files if (root / path).stat().st_size > MAX_PUBLIC_FILE_BYTES]
    checks.append(Check(
        "no unexpected file over 5 MiB",
        not oversized,
        "none found" if not oversized else "found: " + ", ".join(oversized),
    ))

    dashboard_ok, dashboard_detail = validate_dashboard_manifest(root)
    checks.append(Check("dashboard asset manifest", dashboard_ok, dashboard_detail))

    bad_links = broken_markdown_links(root, files)
    checks.append(Check(
        "Markdown local links",
        not bad_links,
        "all targets resolve" if not bad_links else f"{len(bad_links)} broken link(s): " + "; ".join(bad_links[:5]),
    ))

    try:
        current_license = (root / "LICENSE").read_text(encoding="utf-8")
        normalized_license = current_license.replace("\r\n", "\n").encode("utf-8")
        license_ok = hashlib.sha256(normalized_license).hexdigest() == EXPECTED_LICENSE_SHA256
        license_detail = "unchanged from upstream baseline" if license_ok else "differs from upstream baseline"
    except (subprocess.CalledProcessError, OSError):
        license_ok, license_detail = False, "could not compare with upstream baseline"
    checks.append(Check("LICENSE unchanged", license_ok, license_detail))

    return checks


def main() -> int:
    checks = run_checks()
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.detail}")
    passed = sum(check.passed for check in checks)
    print(f"\nPublic release validation: {passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
