"""Structured test-feedback replanning advisor for PatchCraftAgent (PROJECT_REVIEW §4.1).

Observes transitions across `[edit -> test/build]` cycles and emits concise, KV-Cache-safe
tail guidance when a fix attempt:
  1. Introduces a compilation/syntax/import error (`COMPILE_REGRESSION`),
  2. Leaves the exact same failure signature unchanged (`SAME_FAILURE_AFTER_EDIT`), or
  3. Shifts the failure to a different test/error signature (`NEW_REGRESSION_INTRODUCED`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from patchcraft.guards.doom_loop import DoomLoopDetector

_TEST_OR_BUILD_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|mvn|gradle|javac|tsc|vitest|jest|go\s+test|cargo\s+test|npm\s+test|pnpm\s+test)\b",
    re.IGNORECASE,
)
_COMPILE_ERROR_RE = re.compile(
    r"(?:SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|NameError|"
    r"cannot find symbol|error:\s*incompatible types|error TS\d+|Compilation failure)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FeedbackDecision:
    category: str
    advisory: str
    prev_signature: str
    current_signature: str


class FeedbackReplanAdvisor:
    """Tracks test error signatures across edit boundaries to drive concrete replanning."""

    def __init__(self) -> None:
        self._edited_since_last_test: bool = False
        self._last_error_sig: str | None = None
        self._seen_signatures: list[str] = []

    @staticmethod
    def is_test_or_build_command(command: str) -> bool:
        return bool(_TEST_OR_BUILD_CMD_RE.search(command or ""))

    def mark_workspace_edited(self) -> None:
        self._edited_since_last_test = True

    def observe(self, command: str, *, returncode: int, output_text: str) -> FeedbackDecision | None:
        if not self.is_test_or_build_command(command):
            return None

        edited = self._edited_since_last_test
        self._edited_since_last_test = False

        if returncode == 0:
            self._last_error_sig = None
            return None

        cur_sig = DoomLoopDetector.compute_error_signature(output_text, returncode)
        prev_sig = self._last_error_sig
        self._last_error_sig = cur_sig
        self._seen_signatures.append(cur_sig)
        if len(self._seen_signatures) > 12:
            self._seen_signatures = self._seen_signatures[-12:]

        if not edited:
            return None

        if _COMPILE_ERROR_RE.search(output_text or ""):
            return FeedbackDecision(
                category="COMPILE_REGRESSION",
                prev_signature=prev_sig or "",
                current_signature=cur_sig,
                advisory=(
                    "[TEST FEEDBACK: COMPILE_REGRESSION] Your latest edit introduced a syntax/compile/import error. "
                    "Restore a clean build first (inspect the exact line/symbol above or revert with `patchcraft-rollback` "
                    "before trying another change)."
                ),
            )

        if prev_sig is not None and cur_sig == prev_sig:
            return FeedbackDecision(
                category="SAME_FAILURE_AFTER_EDIT",
                prev_signature=prev_sig,
                current_signature=cur_sig,
                advisory=(
                    f"[TEST FEEDBACK: SAME_FAILURE_AFTER_EDIT] Failure signature `{cur_sig}` is unchanged after your edit. "
                    "Your current hypothesis did not address the root cause. Compare the traceback against callers "
                    "(e.g. `patchcraft-call-graph` or `patchcraft-read-symbol`), roll back ineffective edits if needed, "
                    "and revise your repair plan."
                ),
            )

        if prev_sig is not None and cur_sig != prev_sig:
            return FeedbackDecision(
                category="NEW_REGRESSION_INTRODUCED",
                prev_signature=prev_sig,
                current_signature=cur_sig,
                advisory=(
                    f"[TEST FEEDBACK: NEW_REGRESSION_INTRODUCED] Failure signature changed (`{prev_sig}` -> `{cur_sig}`) "
                    "after your edit. Verify whether the original bug is resolved and a secondary failure/regression was "
                    "exposed; trace impacted callers and keep the patch minimal."
                ),
            )

        return None
