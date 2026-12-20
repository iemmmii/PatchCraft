from __future__ import annotations

import base64
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.codebase.failure_parser import FailureDiagnosticsParser
from patchcraft.contracts.checkpoint import ExternalizedOutputRef

_ERROR_SIGNAL_RE = re.compile(
    r"(?:ERROR|FATAL|CRITICAL|Exception|Traceback|AssertionError|FAILED|FAIL:|Caused by:|"
    r"SyntaxError|TypeError|ValueError|ImportError|NullPointerException|Compilation failure|"
    r"\[ERROR\]|^\s*at\s+[\w.$]+\([^)]+:\d+\))",
    re.IGNORECASE,
)


class ExternalizerConfig(BaseModel):
    """Thresholds and formatting options for externalizing oversized tool outputs."""

    max_chars: int = Field(default=4000, ge=200)
    max_lines: int = Field(default=120, ge=10)
    head_lines: int = Field(default=30, ge=1)
    tail_lines: int = Field(default=40, ge=1)
    max_error_highlights: int = Field(default=20, ge=0)
    storage_dir_in_sandbox: str = "/tmp/patchcraft_outputs"
    local_mirror_dir: Path | None = None


class OutputExternalizer:
    """Externalizes long tool outputs out of the LLM context window while preserving high-signal summaries."""

    def __init__(self, config: ExternalizerConfig | None = None) -> None:
        self.config = config or ExternalizerConfig()
        self._counter = 0

    def should_externalize(self, text: str) -> bool:
        if len(text) > self.config.max_chars:
            return True
        if text.count("\n") + 1 > self.config.max_lines:
            return True
        return False

    def _extract_error_highlights(self, lines: list[str], start_idx: int, end_idx: int) -> list[str]:
        if self.config.max_error_highlights <= 0 or start_idx >= end_idx:
            return []
        highlights: list[str] = []
        for idx in range(start_idx, end_idx):
            line = lines[idx]
            if _ERROR_SIGNAL_RE.search(line):
                highlights.append(f"L{idx + 1}: {line[:240]}")
                if len(highlights) >= self.config.max_error_highlights:
                    break
        return highlights

    def externalize(
        self,
        output: dict[str, Any],
        *,
        step_count: int,
        sandbox_writer: Callable[[str, str], None] | None = None,
        workspace_root: Path | str | None = None,
    ) -> tuple[dict[str, Any], ExternalizedOutputRef | None]:
        """Inspect a tool execution output dict; externalize if oversized.

        Returns:
            (possibly_compacted_output_dict, ExternalizedOutputRef or None if untouched)
        """
        raw_text = str(output.get("output", ""))
        if not self.should_externalize(raw_text):
            return output, None

        self._counter += 1
        ref_id = f"out_step_{step_count:04d}_{self._counter:02d}"
        sandbox_path = f"{self.config.storage_dir_in_sandbox.rstrip('/')}/{ref_id}.log"

        if sandbox_writer is not None:
            sandbox_writer(sandbox_path, raw_text)

        if self.config.local_mirror_dir is not None:
            mirror_dir = Path(self.config.local_mirror_dir)
            mirror_dir.mkdir(parents=True, exist_ok=True)
            (mirror_dir / f"{ref_id}.log").write_text(raw_text, encoding="utf-8")

        lines = raw_text.splitlines()
        total_lines = len(lines)
        total_chars = len(raw_text)

        head_end = min(self.config.head_lines, total_lines)
        tail_start = max(head_end, total_lines - self.config.tail_lines)
        omitted_lines = max(0, tail_start - head_end)

        head_block = "\n".join(lines[:head_end])
        tail_block = "\n".join(lines[tail_start:]) if tail_start < total_lines else ""
        error_highlights = self._extract_error_highlights(lines, head_end, tail_start)
        structured_block = ""
        structured_frame_count = 0
        # Parse failure locations when returncode != 0 OR when error signals appear in output
        # (handles bash pipelines like `pytest ... | tail -100` that mask non-zero exit codes!)
        if int(output.get("returncode", 0)) != 0 or _ERROR_SIGNAL_RE.search(raw_text):
            diag_report = FailureDiagnosticsParser(workspace_root).parse(raw_text, max_frames=8)
            structured_frame_count = len(diag_report.frames)
            if structured_frame_count > 0:
                structured_block = diag_report.format_compact(max_frames=8)

        parts: list[str] = [
            f"[OUTPUT EXTERNALIZED: ref_id={ref_id} | {total_lines} lines, {total_chars} chars]",
            f"Full output saved to: {sandbox_path}",
            f"Inspect slices via: sed -n 'START,ENDp' {sandbox_path}  (or grep -n PATTERN {sandbox_path})",
        ]
        if structured_block:
            parts.append(structured_block)
        parts.extend(
            [
                f"--- HEAD (lines 1-{head_end}) ---",
                head_block,
            ]
        )

        if omitted_lines > 0:
            parts.append(f"... [{omitted_lines} middle lines omitted from context] ...")

        if error_highlights:
            parts.append("--- KEY ERROR SIGNALS IN OMITTED MIDDLE ---")
            parts.extend(error_highlights)

        if tail_block:
            parts.append(f"--- TAIL (lines {tail_start + 1}-{total_lines}) ---")
            parts.append(tail_block)

        compact_text = "\n".join(parts)
        summary_line = (
            f"{total_lines} lines ({total_chars} chars), {len(error_highlights)} middle error signals, "
            f"returncode={output.get('returncode', -1)}"
        )

        ref = ExternalizedOutputRef(
            ref_id=ref_id,
            path_in_sandbox=sandbox_path,
            total_lines=total_lines,
            total_chars=total_chars,
            summary=summary_line,
        )

        compacted = dict(output)
        compacted["output"] = compact_text
        extra = dict(compacted.get("extra") or {})
        extra["externalized_ref"] = ref.model_dump(mode="json")
        extra["original_chars"] = total_chars
        extra["compacted_chars"] = len(compact_text)
        extra["structured_failure_frames"] = structured_frame_count
        compacted["extra"] = extra
        return compacted, ref


def build_local_workspace_file_writer(workspace_root: Path | str) -> Callable[[str, str], None]:
    """Create a sandbox_writer callback that persists externalized outputs inside a local workspace directory."""
    root = Path(workspace_root).resolve()

    def _write(path_in_sandbox: str, content: str) -> None:
        rel = path_in_sandbox.lstrip("/\\")
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Refusing to write externalized output outside workspace root: {path_in_sandbox}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    return _write


def build_sandbox_file_writer(env: Any) -> Callable[[str, str], None]:
    """Create a sandbox_writer callback that safely writes UTF-8 text into a container via base64."""

    def _write(path_in_sandbox: str, content: str) -> None:
        parent = path_in_sandbox.rsplit("/", 1)[0]
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        cmd = (
            f"mkdir -p '{parent}' && "
            f"python3 -c \"import base64, pathlib; pathlib.Path('{path_in_sandbox}').write_bytes(base64.b64decode('{encoded}'))\" "
            f"2>/dev/null || (printf '%s' '{encoded}' | base64 -d > '{path_in_sandbox}')"
        )
        env.execute({"command": cmd})

    return _write
