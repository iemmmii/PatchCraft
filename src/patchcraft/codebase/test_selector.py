from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from patchcraft.codebase.repo_map import RepoMapGenerator
from patchcraft.eval.verifier import is_test_path


@dataclass(frozen=True)
class SelectedTest:
    rel_path: str
    language: str
    score: float
    reasons: list[str] = field(default_factory=list)
    maven_module: str | None = None
    java_class_name: str | None = None


@dataclass(frozen=True)
class TestSelectionResult:
    changed_files: list[str]
    selected_tests: list[SelectedTest]
    suggested_commands: list[str]

    def format_text(self) -> str:
        if not self.changed_files:
            return "[TEST SELECTOR] No changed source files detected."
        lines = [f"[TEST SELECTOR] Changed files ({len(self.changed_files)}): {', '.join(self.changed_files)}"]
        if not self.selected_tests:
            lines.append("No matching test files found via AST reference graph or naming heuristics.")
            return "\n".join(lines)
        lines.append(f"Targeted tests ({len(self.selected_tests)}):")
        for item in self.selected_tests:
            reason_str = "; ".join(item.reasons[:3])
            lines.append(f"- {item.rel_path} (score={item.score:.1f}) [{reason_str}]")
        if self.suggested_commands:
            lines.append("Suggested minimal verify commands:")
            for cmd in self.suggested_commands:
                lines.append(f"  $ {cmd}")
        return "\n".join(lines)


class AffectedTestSelector:
    """Computes targeted impacted test files & minimal verify commands from changed source files
    using Tree-sitter AST symbol/reference outlines and multi-module Maven/Python heuristics.
    """

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()
        self._repo_map = RepoMapGenerator()

    def detect_changed_files(self) -> list[str]:
        if not (self.repo_root / ".git").exists():
            return []
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            return []
        changed: list[str] = []
        for line in res.stdout.splitlines():
            if len(line) >= 4:
                rel = line[3:].strip()
                if " -> " in rel:
                    rel = rel.split(" -> ", 1)[1].strip()
                norm = rel.replace("\\", "/")
                if norm and not norm.startswith((".patchcraft_", "__pycache__", ".pytest_cache")):
                    changed.append(norm)
        return sorted(set(changed))

    def select(
        self,
        changed_files: list[str] | None = None,
        *,
        max_tests: int = 8,
    ) -> TestSelectionResult:
        raw_changed = changed_files if changed_files is not None else self.detect_changed_files()
        normalized_changed = [p.replace("\\", "/").lstrip("./") for p in raw_changed if p.strip()]
        if not normalized_changed:
            return TestSelectionResult(changed_files=[], selected_tests=[], suggested_commands=[])

        outlines = self._repo_map.scan_repository(self.repo_root)
        outline_by_path = {o.rel_path.replace("\\", "/"): o for o in outlines}

        # Collect symbols defined in changed production files + stems
        changed_symbols: set[str] = set()
        changed_stems: set[str] = set()
        directly_changed_tests: set[str] = set()

        for rel in normalized_changed:
            stem = Path(rel).stem.lower()
            if stem and len(stem) >= 2:
                changed_stems.add(stem)
            if is_test_path(rel):
                directly_changed_tests.add(rel)
            outline = outline_by_path.get(rel)
            if outline is not None:
                for sym in outline.symbols:
                    if len(sym.name) >= 3:
                        changed_symbols.add(sym.name)

        # Also expand 1-hop reverse dependents (production file B referencing symbol from changed file A)
        impacted_symbols = set(changed_symbols)
        for outline in outlines:
            rel = outline.rel_path.replace("\\", "/")
            if is_test_path(rel) or rel in normalized_changed:
                continue
            if outline.references & changed_symbols:
                for sym in outline.symbols:
                    if sym.kind in ("class", "interface", "record", "enum", "def") and len(sym.name) >= 3:
                        impacted_symbols.add(sym.name)

        scored: list[SelectedTest] = []
        for outline in outlines:
            rel = outline.rel_path.replace("\\", "/")
            if not is_test_path(rel):
                continue

            score = 0.0
            reasons: list[str] = []
            test_stem = Path(rel).stem.lower()

            if rel in directly_changed_tests:
                score += 10.0
                reasons.append("test file modified directly")

            # Direct symbol reference hit via Tree-sitter / AST
            direct_refs = sorted(outline.references & changed_symbols)
            if direct_refs:
                score += 5.0 + min(4.0, 0.8 * len(direct_refs))
                reasons.append(f"references changed symbol(s): {', '.join(direct_refs[:3])}")

            # 1-hop transitive symbol reference hit
            transitive_only = sorted((outline.references & impacted_symbols) - changed_symbols)
            if transitive_only:
                score += 2.0 + min(2.0, 0.4 * len(transitive_only))
                reasons.append(f"1-hop dependent symbol(s): {', '.join(transitive_only[:2])}")

            # Naming convention match (e.g. WarmSandboxPool -> WarmSandboxPoolConcurrencyTest, editor -> test_editor_...)
            for stem in changed_stems:
                if len(stem) >= 4 and stem in test_stem:
                    score += 4.0
                    reasons.append(f"filename matches '{stem}'")
                    break

            if score > 0:
                maven_mod = self._detect_maven_module(rel) if outline.language == "java" else None
                java_cls = Path(rel).stem if outline.language == "java" else None
                scored.append(
                    SelectedTest(
                        rel_path=rel,
                        language=outline.language,
                        score=round(score, 2),
                        reasons=reasons,
                        maven_module=maven_mod,
                        java_class_name=java_cls,
                    )
                )

        scored.sort(key=lambda s: (-s.score, s.rel_path))
        top_tests = scored[:max_tests]
        commands = self._build_suggested_commands(top_tests)
        return TestSelectionResult(
            changed_files=normalized_changed,
            selected_tests=top_tests,
            suggested_commands=commands,
        )

    def _detect_maven_module(self, rel_path: str) -> str | None:
        current = (self.repo_root / rel_path).parent
        while current != self.repo_root and self.repo_root in current.parents:
            if (current / "pom.xml").is_file():
                return current.relative_to(self.repo_root).as_posix()
            current = current.parent
        return None

    def _build_suggested_commands(self, tests: list[SelectedTest]) -> list[str]:
        cmds: list[str] = []
        py_tests = [t.rel_path for t in tests if t.language == "python"]
        if py_tests:
            cmds.append("pytest -q " + " ".join(py_tests))

        java_tests = [t for t in tests if t.language == "java" and t.java_class_name]
        if java_tests:
            by_mod: dict[str | None, list[str]] = {}
            for jt in java_tests:
                by_mod.setdefault(jt.maven_module, []).append(jt.java_class_name or "")
            for mod, classes in by_mod.items():
                unique_classes = ",".join(dict.fromkeys(classes))
                if mod:
                    cmds.append(f"mvn -pl {mod} -Dtest={unique_classes} test")
                else:
                    cmds.append(f"mvn -Dtest={unique_classes} test")

        ts_tests = [t.rel_path for t in tests if t.language == "typescript"]
        if ts_tests:
            cmds.append("npx vitest run " + " ".join(ts_tests))
        return cmds
