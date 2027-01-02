"""Multi-language project test runner auto-discoverer.

Inspects build/config manifests (`pyproject.toml`, `pytest.ini`, `setup.cfg`,
`pom.xml`, `build.gradle`, `package.json`, `go.mod`) and repository layout
(`src/` vs flat package, multi-module Maven) to recommend the exact,
zero-guesswork command to run all tests or a single targeted test file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field


class TestRunnerProfile(BaseModel):
    language: str
    framework: str
    run_all_command: str
    run_single_template: str
    env_hints: dict[str, str] = Field(default_factory=dict)
    test_roots: list[str] = Field(default_factory=list)
    config_files: list[str] = Field(default_factory=list)
    confidence: str = "HIGH"


class TestDiscoveryReport(BaseModel):
    repo_root: str
    primary_command: str = ""
    profiles: list[TestRunnerProfile] = Field(default_factory=list)

    def format_text(self) -> str:
        if not self.profiles:
            return f"[TEST DISCOVERY] No recognized test configuration found under {self.repo_root}"
        lines = [
            f"[TEST DISCOVERY] primary=`{self.primary_command}` ({len(self.profiles)} runner(s) detected)"
        ]
        for p in self.profiles:
            env_str = (
                " | env=" + ", ".join(f"{k}={v}" for k, v in p.env_hints.items())
                if p.env_hints
                else ""
            )
            lines.append(
                f"  - [{p.confidence}] {p.language}/{p.framework}: `{p.run_all_command}` "
                f"(single: `{p.run_single_template}`{env_str})"
            )
            if p.test_roots:
                lines.append(f"    test_roots: {', '.join(p.test_roots[:5])}")
        return "\n".join(lines)


class ProjectTestDiscoverer:
    """Zero-dependency repository test command auto-detector for Python, Java, TS/JS, and Go."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()

    def discover(self) -> TestDiscoveryReport:
        profiles: list[TestRunnerProfile] = []
        py_prof = self._detect_python()
        if py_prof is not None:
            profiles.append(py_prof)
        java_prof = self._detect_java()
        if java_prof is not None:
            profiles.append(java_prof)
        node_prof = self._detect_node()
        if node_prof is not None:
            profiles.append(node_prof)
        go_prof = self._detect_go()
        if go_prof is not None:
            profiles.append(go_prof)

        primary = profiles[0].run_all_command if profiles else ""
        return TestDiscoveryReport(
            repo_root=str(self.repo_root),
            primary_command=primary,
            profiles=profiles,
        )

    def _detect_python(self) -> TestRunnerProfile | None:
        cfg_files: list[str] = []
        uses_pytest = False
        has_src_layout = (self.repo_root / "src").is_dir()
        test_roots: list[str] = []
        for candidate in ("tests", "test", "testing"):
            if (self.repo_root / candidate).is_dir():
                test_roots.append(candidate)

        pyproject = self.repo_root / "pyproject.toml"
        if pyproject.is_file():
            cfg_files.append("pyproject.toml")
            txt = pyproject.read_text(encoding="utf-8", errors="replace")
            if "[tool.pytest" in txt or "pytest" in txt.lower():
                uses_pytest = True

        pytest_ini = self.repo_root / "pytest.ini"
        if pytest_ini.is_file():
            cfg_files.append("pytest.ini")
            uses_pytest = True

        setup_cfg = self.repo_root / "setup.cfg"
        if setup_cfg.is_file():
            cfg_files.append("setup.cfg")
            if "[tool:pytest]" in setup_cfg.read_text(encoding="utf-8", errors="replace"):
                uses_pytest = True

        if (self.repo_root / "conftest.py").is_file() or any(
            (self.repo_root / tr / "conftest.py").is_file() for tr in test_roots
        ):
            uses_pytest = True

        has_py_files = bool(cfg_files) or bool(test_roots) or any(self.repo_root.glob("*.py"))
        if not has_py_files:
            return None

        # Check if pytest tests exist even without explicit ini
        if not uses_pytest and test_roots:
            for tr in test_roots:
                if any((self.repo_root / tr).rglob("test_*.py")):
                    uses_pytest = True
                    break

        env_hints: dict[str, str] = {}
        if has_src_layout:
            env_hints["PYTHONPATH"] = "src"

        if uses_pytest:
            return TestRunnerProfile(
                language="python",
                framework="pytest",
                run_all_command="pytest -q",
                run_single_template="pytest -q <test_file>",
                env_hints=env_hints,
                test_roots=test_roots,
                config_files=cfg_files,
                confidence="HIGH" if cfg_files else "MEDIUM",
            )
        return TestRunnerProfile(
            language="python",
            framework="unittest",
            run_all_command="python -m unittest discover -q",
            run_single_template="python -m unittest <module_or_file>",
            env_hints=env_hints,
            test_roots=test_roots,
            config_files=cfg_files,
            confidence="MEDIUM",
        )

    def _detect_java(self) -> TestRunnerProfile | None:
        pom = self.repo_root / "pom.xml"
        if pom.is_file():
            txt = pom.read_text(encoding="utf-8", errors="replace")
            modules = re.findall(r"<module>\s*([^<]+?)\s*</module>", txt)
            test_roots = [f"{m}/src/test/java" for m in modules if (self.repo_root / m / "src/test/java").is_dir()]
            if not test_roots and (self.repo_root / "src/test/java").is_dir():
                test_roots.append("src/test/java")
            mvn_bin = "./mvnw" if (self.repo_root / "mvnw").is_file() else "mvn"
            return TestRunnerProfile(
                language="java",
                framework="maven",
                run_all_command=f"{mvn_bin} test",
                run_single_template=f"{mvn_bin} -Dtest=<TestClassName> test",
                test_roots=test_roots,
                config_files=["pom.xml"],
                confidence="HIGH",
            )
        for gradle in ("build.gradle", "build.gradle.kts"):
            if (self.repo_root / gradle).is_file():
                gr_bin = "./gradlew" if (self.repo_root / "gradlew").is_file() else "gradle"
                roots = ["src/test/java"] if (self.repo_root / "src/test/java").is_dir() else []
                return TestRunnerProfile(
                    language="java",
                    framework="gradle",
                    run_all_command=f"{gr_bin} test",
                    run_single_template=f"{gr_bin} test --tests <TestClassName>",
                    test_roots=roots,
                    config_files=[gradle],
                    confidence="HIGH",
                )
        return None

    def _detect_node(self) -> TestRunnerProfile | None:
        pkg = self.repo_root / "package.json"
        if not pkg.is_file():
            return None
        try:
            data = json.loads(pkg.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            return None
        scripts = data.get("scripts") or {}
        deps = {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})}
        test_script = str(scripts.get("test") or "")
        framework = "npm-test"
        single_tpl = "npm test -- <test_file>"
        if "vitest" in deps or "vitest" in test_script:
            framework = "vitest"
            single_tpl = "npx vitest run <test_file>"
        elif "jest" in deps or "jest" in test_script:
            framework = "jest"
            single_tpl = "npx jest <test_file>"
        roots = [d for d in ("tests", "test", "__tests__") if (self.repo_root / d).is_dir()]
        return TestRunnerProfile(
            language="typescript" if "typescript" in deps else "javascript",
            framework=framework,
            run_all_command="npm test" if test_script else f"npx {framework}",
            run_single_template=single_tpl,
            test_roots=roots,
            config_files=["package.json"],
            confidence="HIGH" if test_script else "MEDIUM",
        )

    def _detect_go(self) -> TestRunnerProfile | None:
        if not (self.repo_root / "go.mod").is_file():
            return None
        return TestRunnerProfile(
            language="go",
            framework="go-test",
            run_all_command="go test ./...",
            run_single_template="go test -v -run <TestRegex> ./<pkg>",
            test_roots=["."],
            config_files=["go.mod"],
            confidence="HIGH",
        )
