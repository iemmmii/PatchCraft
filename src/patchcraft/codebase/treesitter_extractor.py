from __future__ import annotations

import re
from typing import Any

from patchcraft.codebase.models import FileOutline, SymbolDef

_JAVA_TX_ANNOTATION_RE = re.compile(r"@Transactional(?:\(([^)]*)\))?")
_JAVA_VISIBILITY_RE = re.compile(r"\b(public|protected|private)\b")
_JAVA_REPO_WRITE_RE = re.compile(
    r"\b([a-zA-Z_][a-zA-Z0-9_]*(?:Repo|Repository|Dao|Mapper)\.[a-zA-Z_][a-zA-Z0-9_]*)\s*\("
)
_JAVA_SELF_CALL_RE = re.compile(r"\bthis\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")


def _extract_java_tx_summary(node_text: str, *, include_writes: bool = False) -> str:
    """D4 minimal Java transaction boundary summary directly grounded in AST source text."""
    parts: list[str] = []
    header = node_text.split("{", 1)[0]
    tx_m = _JAVA_TX_ANNOTATION_RE.search(header)
    if tx_m:
        args = " ".join((tx_m.group(1) or "").split())
        parts.append(f"@Transactional({args})" if args else "@Transactional")
        vis_m = _JAVA_VISIBILITY_RE.search(header)
        if vis_m and vis_m.group(1) != "public":
            parts.append(f"visibility={vis_m.group(1)}[non-proxyable]")
    if include_writes and "{" in node_text:
        body = node_text.split("{", 1)[1]
        writes: list[str] = []
        for wm in _JAVA_REPO_WRITE_RE.finditer(body):
            call = wm.group(1)
            if call not in writes:
                writes.append(call)
        if writes:
            parts.append("writes=" + ",".join(writes[:4]))
        if tx_m:
            self_calls = list(dict.fromkeys(_JAVA_SELF_CALL_RE.findall(body)))
            if self_calls:
                parts.append("self_call=" + ",".join(self_calls[:2]))
    return f" [{'; '.join(parts)}]" if parts else ""

_LANGUAGE_CACHE: dict[str, Any] = {}


def _load_ts_language(lang_name: str) -> Any | None:
    """Lazily load a tree-sitter Language object if the optional parser package is installed."""
    if lang_name in _LANGUAGE_CACHE:
        return _LANGUAGE_CACHE[lang_name]
    try:
        from tree_sitter import Language

        if lang_name == "python":
            import tree_sitter_python

            lang = Language(tree_sitter_python.language())
        elif lang_name == "java":
            import tree_sitter_java

            lang = Language(tree_sitter_java.language())
        elif lang_name == "typescript":
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_typescript())
        elif lang_name == "tsx":
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_tsx())
        else:
            lang = None
    except Exception:
        lang = None

    _LANGUAGE_CACHE[lang_name] = lang
    return lang


def is_treesitter_available(lang_name: str) -> bool:
    return _load_ts_language(lang_name) is not None


def _node_text(source_bytes: bytes, node: Any) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _first_line(text: str, max_len: int = 120) -> str:
    compact = " ".join(text.strip().splitlines()[0].split()) if text.strip() else ""
    return compact[:max_len]


def extract_with_treesitter(rel_path: str, source: str, lang_name: str) -> FileOutline | None:
    """Parse source code with real tree-sitter AST for Java, Python, or TypeScript/TSX.

    Returns None if tree-sitter parser for `lang_name` is unavailable so callers can fall back gracefully.
    """
    lang = _load_ts_language(lang_name)
    if lang is None:
        return None

    from tree_sitter import Parser

    parser = Parser(lang)
    src_bytes = source.encode("utf-8")
    tree = parser.parse(src_bytes)
    outline = FileOutline(rel_path=rel_path, language=lang_name)

    if lang_name == "java":
        _walk_java(tree.root_node, src_bytes, outline, current_type=None)
    elif lang_name == "python":
        _walk_python(tree.root_node, src_bytes, outline, current_class=None)
    elif lang_name in {"typescript", "tsx"}:
        _walk_typescript(tree.root_node, src_bytes, outline, current_class=None)

    return outline


def _walk_java(node: Any, src: bytes, outline: FileOutline, current_type: str | None) -> None:
    ntype = node.type

    if ntype in {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}:
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            name = _node_text(src, name_node)
            kind = ntype.replace("_declaration", "")
            full_text = _node_text(src, node)
            header = full_text.split("{", 1)[0]
            sig = " ".join(header.split())[:120]
            tx_tag = _extract_java_tx_summary(full_text, include_writes=False)
            if tx_tag and "@Transactional" not in sig:
                sig = f"{sig}{tx_tag}"
            outline.symbols.append(
                SymbolDef(
                    kind=kind,
                    name=name,
                    signature=sig or f"{kind} {name}",
                    line=node.start_point.row + 1,
                    parent=current_type,
                    end_line=node.end_point.row + 1,
                )
            )
            for child in node.children:
                _walk_java(child, src, outline, current_type=name)
            return

    elif ntype in {"method_declaration", "constructor_declaration"}:
        name_node = node.child_by_field_name("name")
        params_node = node.child_by_field_name("parameters")
        ret_node = node.child_by_field_name("type")
        if name_node is not None:
            mname = _node_text(src, name_node)
            params = " ".join(_node_text(src, params_node).split())[:80] if params_node else "()"
            ret = " ".join(_node_text(src, ret_node).split()) if ret_node else ""
            tx_tag = _extract_java_tx_summary(_node_text(src, node), include_writes=True)
            sig = f"{ret} {mname}{params}{tx_tag}".strip()
            outline.symbols.append(
                SymbolDef(
                    kind="method",
                    name=mname,
                    signature=sig,
                    line=node.start_point.row + 1,
                    parent=current_type,
                    end_line=node.end_point.row + 1,
                )
            )

    elif ntype == "type_identifier":
        ident = _node_text(src, node)
        if ident and ident != current_type:
            outline.references.add(ident)

    elif ntype == "import_declaration":
        imp_text = _node_text(src, node).rstrip(";").strip()
        if "." in imp_text:
            last = imp_text.rsplit(".", 1)[-1].strip()
            if last and last != "*":
                outline.references.add(last)

    for child in node.children:
        _walk_java(child, src, outline, current_type=current_type)


def _walk_python(node: Any, src: bytes, outline: FileOutline, current_class: str | None) -> None:
    ntype = node.type

    if ntype == "class_definition":
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            cname = _node_text(src, name_node)
            header = _node_text(src, node).split(":", 1)[0]
            sig = " ".join(header.split())[:120]
            start_row = node.parent.start_point.row + 1 if node.parent is not None and node.parent.type == "decorated_definition" else node.start_point.row + 1
            outline.symbols.append(
                SymbolDef(
                    kind="class",
                    name=cname,
                    signature=sig,
                    line=start_row,
                    parent=current_class,
                    end_line=node.end_point.row + 1,
                )
            )
            for child in node.children:
                _walk_python(child, src, outline, current_class=cname)
            return

    elif ntype == "function_definition":
        name_node = node.child_by_field_name("name")
        params_node = node.child_by_field_name("parameters")
        if name_node is not None:
            fname = _node_text(src, name_node)
            params = " ".join(_node_text(src, params_node).split())[:80] if params_node else "()"
            sig = f"def {fname}{params}"
            start_row = node.parent.start_point.row + 1 if node.parent is not None and node.parent.type == "decorated_definition" else node.start_point.row + 1
            outline.symbols.append(
                SymbolDef(
                    kind="method" if current_class else "def",
                    name=fname,
                    signature=sig,
                    line=start_row,
                    parent=current_class,
                    end_line=node.end_point.row + 1,
                )
            )

    elif ntype == "identifier":
        ident = _node_text(src, node)
        if len(ident) >= 3:
            outline.references.add(ident)

    for child in node.children:
        _walk_python(child, src, outline, current_class=current_class)


def _walk_typescript(node: Any, src: bytes, outline: FileOutline, current_class: str | None) -> None:
    ntype = node.type

    if ntype in {"class_declaration", "interface_declaration", "type_alias_declaration"}:
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            name = _node_text(src, name_node)
            kind = "class" if ntype == "class_declaration" else ("interface" if ntype == "interface_declaration" else "type")
            sig = _first_line(_node_text(src, node).split("{", 1)[0])
            outline.symbols.append(
                SymbolDef(
                    kind=kind,
                    name=name,
                    signature=sig or f"{kind} {name}",
                    line=node.start_point.row + 1,
                    parent=current_class,
                    end_line=node.end_point.row + 1,
                )
            )
            for child in node.children:
                _walk_typescript(child, src, outline, current_class=name if kind == "class" else current_class)
            return

    elif ntype in {"function_declaration", "method_definition", "method_signature"}:
        name_node = node.child_by_field_name("name")
        params_node = node.child_by_field_name("parameters")
        if name_node is not None:
            fname = _node_text(src, name_node)
            params = " ".join(_node_text(src, params_node).split())[:80] if params_node else "()"
            sig = f"{fname}{params}"
            outline.symbols.append(
                SymbolDef(
                    kind="method" if current_class else "def",
                    name=fname,
                    signature=sig,
                    line=node.start_point.row + 1,
                    parent=current_class,
                    end_line=node.end_point.row + 1,
                )
            )

    elif ntype in {"type_identifier", "identifier"}:
        ident = _node_text(src, node)
        if len(ident) >= 3 and ident != current_class:
            outline.references.add(ident)

    for child in node.children:
        _walk_typescript(child, src, outline, current_class=current_class)
