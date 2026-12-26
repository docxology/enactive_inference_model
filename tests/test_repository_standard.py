"""Repository-standard contract tests for the enactive_inference_model fork.

These checks read the tracked metadata, documentation, and manuscript sources;
they do not invoke the model or mock any artifact.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "docs" / "manuscript"
PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}|<<[A-Z][A-Z0-9_]+>>")


def _yaml_block(text: str, key: str) -> str:
    """Return the body of a top-level YAML key (handles unindented sequence items)."""
    match = re.search(
        rf"^{re.escape(key)}:[ \t]*\n((?:[ \t]+.*\n|- .*\n|\n)*)", text, re.MULTILINE
    )
    return match.group(1) if match else ""


def _config_files(text: str) -> list[str]:
    return re.findall(r"^\s*-\s*(\S+)\s*$", _yaml_block(text, "files"), re.MULTILINE)


def _paper_version(text: str) -> str | None:
    match = re.search(r'^\s+version:\s*["\']?([^"\'\s#]+)', _yaml_block(text, "paper"), re.MULTILINE)
    return match.group(1) if match else None


def test_required_standard_surfaces_exist() -> None:
    for rel in (
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "CHANGELOG.md",
        "AGENTS.md",
        "CONTRIBUTING.md",
        "pyproject.toml",
        "codemeta.json",
        "compliance_profile.yaml",
        "docs/README.md",
        "docs/documentation-index.md",
        "docs/repository-standard.md",
        "docs/verification.md",
        "docs/manuscript/README.md",
        "docs/manuscript/config.yaml",
        "docs/manuscript/references.bib",
        "docs/api/README.md",
        "docs/api/index.md",
    ):
        path = ROOT / rel
        assert path.is_file() and path.stat().st_size > 0, rel
    guides = sorted((ROOT / "docs" / "guides").glob("*.md"))
    assert len(guides) >= 2


def test_manuscript_config_lists_real_sections_without_placeholders() -> None:
    config_text = (MANUSCRIPT / "config.yaml").read_text(encoding="utf-8")
    files = _config_files(config_text)
    assert files == ["companion.md", "reproduction.md", "figure_map.md", "references.md"]
    for name in files:
        section = MANUSCRIPT / name
        assert section.is_file() and section.stat().st_size > 0, name
        assert not PLACEHOLDER.search(section.read_text(encoding="utf-8")), name
    bib = (MANUSCRIPT / "references.bib").read_text(encoding="utf-8")
    assert "@misc{enactive_inference_model," in bib
    assert "@misc{kavi2026mindwandering," in bib
    assert "docxology/enactive_inference_model" in bib
    assert "compliance-enactive_inference_model" not in bib
    assert _paper_version(config_text) == "1.0.0"
    assert re.search(r"^\s*-\s*name:", _yaml_block(config_text, "authors"), re.MULTILINE)


def test_version_is_consistent_across_metadata() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "1.0.0"
    assert set(pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]) == {
        "model",
        "utils",
        "viz",
    }
    for package in ("model", "utils", "viz"):
        assert (ROOT / package).is_dir(), package
    init_text = (ROOT / "__init__.py").read_text(encoding="utf-8")
    assert re.search(r'^__version__\s*=\s*["\']1\.0\.0["\']', init_text, re.M)
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r'^version:\s*"?1\.0\.0"?$', citation, re.MULTILINE)
    assert re.search(r'^license:\s*"?Apache-2\.0"?$', citation, re.MULTILINE)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.0.0]" in changelog and "## [Unreleased]" in changelog
    config_text = (MANUSCRIPT / "config.yaml").read_text(encoding="utf-8")
    assert _paper_version(config_text) == "1.0.0"


def test_license_and_readme_surface() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Apache License")
    assert "Version 2.0, January 2004" in license_text
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for token in ("docs/", "test", "license", "citation"):
        assert token in readme, token
    assert "apache license" in readme
    assert "[companion.md](companion.md)" in (ROOT / "docs" / "manuscript" / "README.md").read_text(
        encoding="utf-8"
    )
