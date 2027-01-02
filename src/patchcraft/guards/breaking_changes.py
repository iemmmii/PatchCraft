from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.codebase.treesitter_extractor import _load_ts_language, _node_text


class PublicSignature(BaseModel):
    qual_name: str
    kind: str
    required_params: list[str] = Field(default_factory=list)
    optional_params: list[str] = Field(default_factory=list)
    has_varargs: bool = False
    line: int = 1


class BreakingChangeFinding(BaseModel):
    file_path: str
    symbol: str
    kind: str
    severity: str = "BREAKING"
    detail: str


class BreakingChangeReport(BaseModel):
    repo_root: str
    files_checked: int = 0
    breaking_count: int = 0
    compatible_changes: int = 0
    clean: bool = True
    findings: list[BreakingChangeFinding] = Field(default_factory=list)

    def format_text(self) -> str:
        verdict = "CLEAN" if self.clean else f"BREAKING ({self.breaking_count})"
        lines = [
            f"[API BREAKING-CHANGE CHECK: {verdict}] (files={self.files_checked}, compatible_evolutions={self.compatible_changes})"
        ]
        if not self.findings:
            lines.append("  No public signature removals or incompatible parameter breaks detected.")
            return "\n".join(lines)
        for f in self.findings:
            lines.append(f"  - [{f.severity}] {f.file_path} :: {f.symbol} ({f.kind}) — {f.detail}")
        return "\n".join(lines)

    def render_markdown(self) -> str:
        verdict = "CLEAN" if self.clean else "BREAKING"
        lines = [
            f"## PatchCraft Public API Breaking-Change Audit — **{verdict}**",
            (
                f"- **Files Audited**: `{self.files_checked}` | **Breaking Findings**: `{self.breaking_count}` | "
                f"**Backwards-Compatible Additions**: `{self.compatible_changes}`"
            ),
        ]
        if self.findings:
            lines.extend(["", "| File | Symbol | Kind | Detail |", "| :--- | :--- | :---: | :--- |"])
            for f in self.findings:
                lines.append(f"| `{f.file_path}` | `{f.symbol}` | `{f.kind}` | {f.detail} |")
        return "\n".join(lines)


class ApiBreakingChangeDetector:
    """Compares public Python & Java function/method signatures between Git HEAD and the
    working tree (or supplied before/after file pairs) to flag breaking API changes before submission."""

    @staticmethod
    def extract_python_public_signatures(source: str) -> dict[str, PublicSignature]:
        out: dict[str, PublicSignature] = {}
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return out

        def _visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str) -> None:
            if fn.name.startswith("_"):
                return
            args = fn.args
            pos_all = list(args.posonlyargs) + list(args.args)
            if prefix and pos_all and pos_all[0].arg in ("self", "cls"):
                pos_all = pos_all[1:]
            n_defaults = len(args.defaults)
            split_idx = len(pos_all) - n_defaults
            req = [a.arg for a in pos_all[:split_idx]]
            opt = [a.arg for a in pos_all[split_idx:]]
            for kw, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if kw_def is None:
                    req.append(f"kw:{kw.arg}")
                else:
                    opt.append(f"kw:{kw.arg}")
            qual = f"{prefix}.{fn.name}" if prefix else fn.name
            out[qual] = PublicSignature(
                qual_name=qual,
                kind="method" if prefix else "function",
                required_params=req,
                optional_params=opt,
                has_varargs=bool(args.vararg or args.kwarg),
                line=fn.lineno,
            )

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_fn(node, "")
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _visit_fn(item, node.name)
        return out

    @staticmethod
    def extract_java_public_signatures(source: str) -> dict[str, PublicSignature]:
        out: dict[str, PublicSignature] = {}
        ts_lang = _load_ts_language("java")
        if ts_lang is None:
            return out
        from tree_sitter import Parser

        src = source.encode("utf-8")
        tree = Parser(ts_lang).parse(src)

        def _walk(node: Any, current_type: str | None) -> None:
            nt = node.type
            if nt in {"class_declaration", "interface_declaration", "record_declaration"}:
                name_n = node.child_by_field_name("name")
                cls = _node_text(src, name_n) if name_n is not None else current_type
                for ch in node.children:
                    _walk(ch, cls)
                return
            if nt == "method_declaration":
                header = _node_text(src, node).split("{", 1)[0]
                if "private " in header or "protected " in header:
                    return
                if "public " not in header and current_type is None:
                    return
                name_n = node.child_by_field_name("name")
                params_n = node.child_by_field_name("parameters")
                if name_n is not None:
                    mname = _node_text(src, name_n)
                    params: list[str] = []
                    if params_n is not None:
                        for ch in params_n.children:
                            if ch.type in ("formal_parameter", "spread_parameter"):
                                t_node = ch.child_by_field_name("type")
                                params.append(_node_text(src, t_node) if t_node is not None else _node_text(src, ch))
                    qual = f"{current_type}.{mname}({len(params)})" if current_type else f"{mname}({len(params)})"
                    out[qual] = PublicSignature(
                        qual_name=qual,
                        kind="java_method",
                        required_params=params,
                        line=node.start_point[0] + 1,
                    )
                return
            for ch in node.children:
                _walk(ch, current_type)

        _walk(tree.root_node, None)
        return out

    def compare_sources(
        self,
        rel_path: str,
        old_source: str,
        new_source: str,
    ) -> tuple[list[BreakingChangeFinding], int]:
        ext = Path(rel_path).suffix.lower()
        if ext == ".py":
            old_sigs = self.extract_python_public_signatures(old_source)
            new_sigs = self.extract_python_public_signatures(new_source)
        elif ext == ".java":
            old_sigs = self.extract_java_public_signatures(old_source)
            new_sigs = self.extract_java_public_signatures(new_source)
        else:
            return [], 0

        findings: list[BreakingChangeFinding] = []
        compat = 0
        for qual, old_s in sorted(old_sigs.items()):
            new_s = new_sigs.get(qual)
            if new_s is None:
                findings.append(
                    BreakingChangeFinding(
                        file_path=rel_path,
                        symbol=qual,
                        kind="SYMBOL_REMOVED",
                        detail=f"Public {old_s.kind} `{qual}` removed or renamed (previously at L{old_s.line})",
                    )
                )
                continue
            if ext == ".py":
                old_req_pos = [p for p in old_s.required_params if not p.startswith("kw:")]
                new_req_pos = [p for p in new_s.required_params if not p.startswith("kw:")]
                old_all_names = {p.removeprefix("kw:") for p in old_s.required_params + old_s.optional_params}
                new_all_names = {p.removeprefix("kw:") for p in new_s.required_params + new_s.optional_params}

                if len(new_req_pos) > len(old_req_pos):
                    findings.append(
                        BreakingChangeFinding(
                            file_path=rel_path,
                            symbol=qual,
                            kind="REQUIRED_PARAM_ADDED",
                            detail=f"Required positional params grew from {len(old_req_pos)} ({old_req_pos}) to {len(new_req_pos)} ({new_req_pos}); add a default value to keep callers compatible",
                        )
                    )
                elif not new_s.has_varargs and not old_all_names.issubset(new_all_names):
                    dropped = sorted(old_all_names - new_all_names)
                    findings.append(
                        BreakingChangeFinding(
                            file_path=rel_path,
                            symbol=qual,
                            kind="PARAM_REMOVED_OR_RENAMED",
                            detail=f"Public parameter(s) {dropped} removed/renamed (breaks keyword callers)",
                        )
                    )
                elif new_s.required_params != old_s.required_params or new_s.optional_params != old_s.optional_params:
                    compat += 1
            elif ext == ".java":
                if new_s.required_params != old_s.required_params:
                    findings.append(
                        BreakingChangeFinding(
                            file_path=rel_path,
                            symbol=qual,
                            kind="SIGNATURE_TYPE_CHANGED",
                            detail=f"Java parameter types changed from {old_s.required_params} to {new_s.required_params}",
                        )
                    )
        return findings, compat

    def check_working_tree(self, repo_root: Path | str, *, base_ref: str = "HEAD") -> BreakingChangeReport:
        root = Path(repo_root).resolve()
        if not (root / ".git").exists():
            return BreakingChangeReport(repo_root=str(root))
        diff_names = subprocess.run(
            ["git", "diff", "--name-only", base_ref],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if diff_names.returncode != 0:
            return BreakingChangeReport(repo_root=str(root))

        findings: list[BreakingChangeFinding] = []
        files_checked = 0
        compat_total = 0
        for raw_rel in sorted(set(line.strip() for line in diff_names.stdout.splitlines() if line.strip())):
            rel = raw_rel.replace("\\", "/")
            if Path(rel).suffix.lower() not in (".py", ".java"):
                continue
            low = rel.lower()
            if "/tests/" in low or low.startswith("tests/") or Path(rel).name.startswith("test_") or low.endswith("test.java"):
                continue
            old_proc = subprocess.run(
                ["git", "show", f"{base_ref}:{rel}"],
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if old_proc.returncode != 0:
                continue
            cur_file = root / rel
            new_src = cur_file.read_text(encoding="utf-8", errors="replace") if cur_file.is_file() else ""
            files_checked += 1
            f_list, c_cnt = self.compare_sources(rel, old_proc.stdout, new_src)
            findings.extend(f_list)
            compat_total += c_cnt

        return BreakingChangeReport(
            repo_root=str(root),
            files_checked=files_checked,
            breaking_count=len(findings),
            compatible_changes=compat_total,
            clean=len(findings) == 0,
            findings=findings,
        )
