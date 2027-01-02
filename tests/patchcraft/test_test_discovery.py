from __future__ import annotations

import json
from pathlib import Path

from patchcraft.codebase.test_discovery import ProjectTestDiscoverer


def test_discover_python_src_pytest_and_maven_and_node_and_go(tmp_path: Path) -> None:
    # 1. Python src-layout + pyproject.toml pytest
    py_repo = tmp_path / "py_proj"
    (py_repo / "src" / "pkg").mkdir(parents=True)
    (py_repo / "tests").mkdir(parents=True)
    (py_repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths = ['tests']\n", encoding="utf-8")
    rep_py = ProjectTestDiscoverer(py_repo).discover()
    assert rep_py.primary_command == "pytest -q"
    assert rep_py.profiles[0].framework == "pytest"
    assert rep_py.profiles[0].env_hints.get("PYTHONPATH") == "src"
    assert "[TEST DISCOVERY]" in rep_py.format_text()

    # 2. Multi-module Maven Java project
    java_repo = tmp_path / "java_proj"
    (java_repo / "mod-a" / "src" / "test" / "java").mkdir(parents=True)
    (java_repo / "pom.xml").write_text("<project><modules><module>mod-a</module></modules></project>", encoding="utf-8")
    rep_java = ProjectTestDiscoverer(java_repo).discover()
    assert rep_java.primary_command == "mvn test"
    assert "mod-a/src/test/java" in rep_java.profiles[0].test_roots

    # 3. TypeScript Vitest project
    ts_repo = tmp_path / "ts_proj"
    ts_repo.mkdir()
    (ts_repo / "package.json").write_text(
        json.dumps({"scripts": {"test": "vitest run"}, "devDependencies": {"typescript": "^5", "vitest": "^2"}}),
        encoding="utf-8",
    )
    rep_ts = ProjectTestDiscoverer(ts_repo).discover()
    assert rep_ts.profiles[0].language == "typescript"
    assert rep_ts.profiles[0].framework == "vitest"

    # 4. Go module
    go_repo = tmp_path / "go_proj"
    go_repo.mkdir()
    (go_repo / "go.mod").write_text("module example.com/demo\ngo 1.22\n", encoding="utf-8")
    rep_go = ProjectTestDiscoverer(go_repo).discover()
    assert rep_go.primary_command == "go test ./..."
