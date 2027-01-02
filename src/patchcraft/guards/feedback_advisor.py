"""Workspace-revision-aware structured test-feedback replanning advisor (PROJECT_REVIEW §4.1, WAVE2 §3 D1/§4.2, F27/F37/F38).

Tracks three explicit workspace invariants:
  1. `base_commit`: immutable starting commit across the task.
  2. `workspace_revision`: monotonically increasing integer that increments ONLY when real non-ignored
     workspace files change (including A -> B -> A rollbacks: revisions 1, 2, 3 with identical fingerprints
     at 1 and 3 while preserving rev 2's failed observations; F38).
  3. `content_fingerprint`: deterministic SHA-256 digest of source/test files excluding build/cache/log artifacts.

Observations are keyed by `(workspace_revision, check_kind)` where `check_kind` is one of
`compile`, `target_test`, or `regression`, so an edit followed by a passing `javac`/`mvn compile`
NEVER clears edit attribution for the subsequent failing `java Test`/`pytest` run (F37).
Full state serializes cleanly into `CheckpointState.context_state` for cross-worker resume (F27).
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from patchcraft.guards.doom_loop import DoomLoopDetector

_COMPILE_CMD_RE = re.compile(
    r"(?:\bjavac\b|\btsc\b|\bgo\s+build\b|\bcargo\s+check\b|\bpy_compile\b|"
    r"\bmvn\b[^\n]*\b(?:compile|test-compile)\b|\bgradle(?:w)?\b[^\n]*\bcompileJava\b)",
    re.IGNORECASE,
)
_TEST_CMD_RE = re.compile(
    r"(?:\b(?:pytest|py\.test|unittest|vitest|jest|go\s+test|cargo\s+test|npm\s+test|pnpm\s+test)\b|"
    r"\bmvn\b[^\n]*\b(?:test|verify)\b|\bgradle(?:w)?\b[^\n]*\btest\b|(?<![.\w/\\-])\bjava(?:\.exe)?\s+)",
    re.IGNORECASE,
)
_REGRESSION_HINT_RE = re.compile(
    r"(?:regression|concurren|integration|multitx|multi_tx|holdout|full[_-]?suite)",
    re.IGNORECASE,
)
_COMPILE_ERROR_RE = re.compile(
    r"(?:SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError|NameError|"
    r"cannot find symbol|error:\s*incompatible types|error TS\d+|Compilation failure|"
    r"error:\s*';' expected|error:\s*class, interface)",
    re.IGNORECASE,
)

_IGNORED_DIR_NAMES = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "target",
    "build",
    "out",
    "dist",
    ".gradle",
    ".idea",
    ".venv",
    "venv",
    ".patchcraft_tmp",
})
_IGNORED_SUFFIXES = (".pyc", ".pyo", ".class", ".log", ".tmp", ".swp")


def compute_workspace_fingerprint(workspace_root: Path | str) -> tuple[str, list[str]]:
    """Compute a deterministic SHA-256 content fingerprint of workspace source/config files,
    excluding build outputs, caches, and logs (F38)."""
    root = Path(workspace_root).resolve()
    if not root.is_dir():
        return "", []
    hasher = hashlib.sha256()
    rel_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIR_NAMES)
        for fname in sorted(filenames):
            if fname.endswith(_IGNORED_SUFFIXES):
                continue
            fpath = Path(dirpath) / fname
            try:
                rel = fpath.relative_to(root).as_posix()
                data = fpath.read_bytes()
            except OSError:
                continue
            rel_paths.append(rel)
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(hashlib.sha256(data).digest())
            hasher.update(b"\n")
    return hasher.hexdigest(), rel_paths


@dataclass
class RevisionRecord:
    revision: int
    fingerprint: str
    file_count: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "fingerprint": self.fingerprint,
            "file_count": self.file_count,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RevisionRecord:
        return cls(
            revision=int(data.get("revision", 0)),
            fingerprint=str(data.get("fingerprint", "")),
            file_count=int(data.get("file_count", 0)),
            note=str(data.get("note", "")),
        )


@dataclass
class ExecutionObservation:
    workspace_revision: int
    content_fingerprint: str
    check_kind: str
    command: str
    returncode: int
    error_signature: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_revision": self.workspace_revision,
            "content_fingerprint": self.content_fingerprint,
            "check_kind": self.check_kind,
            "command": self.command[:240],
            "returncode": self.returncode,
            "error_signature": self.error_signature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExecutionObservation:
        return cls(
            workspace_revision=int(data.get("workspace_revision", 0)),
            content_fingerprint=str(data.get("content_fingerprint", "")),
            check_kind=str(data.get("check_kind", "target_test")),
            command=str(data.get("command", "")),
            returncode=int(data.get("returncode", 0)),
            error_signature=str(data.get("error_signature", "")),
        )


class WorkspaceChangeTracker:
    """Tracks monotonic workspace revisions and deterministic content fingerprints (D1, F38).

    A -> B -> A rollback yields revisions 1 -> 2 -> 3 where rev 1 and rev 3 share the exact same
    `content_fingerprint`, while rev 2's observations remain intact in history.
    """

    def __init__(self, *, base_commit: str | None = None) -> None:
        self.base_commit: str | None = base_commit
        self.workspace_revision: int = 0
        self.content_fingerprint: str = ""
        self.revision_history: list[RevisionRecord] = []

    def sync(self, workspace_root: Path | str | None, *, note: str = "") -> tuple[int, str, bool]:
        """Inspect actual workspace files; increment revision ONLY when content fingerprint changed."""
        if workspace_root is None:
            return self.workspace_revision, self.content_fingerprint, False
        fp, files = compute_workspace_fingerprint(workspace_root)
        if not fp:
            return self.workspace_revision, self.content_fingerprint, False
        if not self.content_fingerprint:
            # First baseline snapshot captures rev 1 (initial workspace state)
            self.workspace_revision = 1
            self.content_fingerprint = fp
            self.revision_history.append(
                RevisionRecord(revision=1, fingerprint=fp, file_count=len(files), note=note or "initial")
            )
            return self.workspace_revision, self.content_fingerprint, False
        if fp != self.content_fingerprint:
            self.workspace_revision += 1
            self.content_fingerprint = fp
            self.revision_history.append(
                RevisionRecord(
                    revision=self.workspace_revision,
                    fingerprint=fp,
                    file_count=len(files),
                    note=note or "modified",
                )
            )
            if len(self.revision_history) > 32:
                self.revision_history = self.revision_history[-32:]
            return self.workspace_revision, self.content_fingerprint, True
        return self.workspace_revision, self.content_fingerprint, False

    def mark_synthetic_edit(self, *, note: str = "synthetic_edit") -> int:
        """Advance revision when running without a local filesystem workspace root (e.g. unit/mock envs)."""
        self.workspace_revision += 1
        synthetic_fp = f"synthetic_rev_{self.workspace_revision}"
        self.content_fingerprint = synthetic_fp
        self.revision_history.append(
            RevisionRecord(revision=self.workspace_revision, fingerprint=synthetic_fp, note=note)
        )
        if len(self.revision_history) > 32:
            self.revision_history = self.revision_history[-32:]
        return self.workspace_revision

    def export_state(self) -> dict[str, Any]:
        return {
            "base_commit": self.base_commit,
            "workspace_revision": self.workspace_revision,
            "content_fingerprint": self.content_fingerprint,
            "revision_history": [r.to_dict() for r in self.revision_history[-32:]],
        }

    def restore_state(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if data.get("base_commit"):
            self.base_commit = str(data["base_commit"])
        self.workspace_revision = int(data.get("workspace_revision", 0))
        self.content_fingerprint = str(data.get("content_fingerprint", ""))
        raw_hist = data.get("revision_history") or []
        if isinstance(raw_hist, list):
            self.revision_history = [RevisionRecord.from_dict(x) for x in raw_hist if isinstance(x, dict)]


@dataclass(frozen=True)
class FeedbackDecision:
    category: str
    advisory: str
    prev_signature: str
    current_signature: str
    workspace_revision: int = 0
    content_fingerprint: str = ""
    check_kind: str = "target_test"


class FeedbackReplanAdvisor:
    """Tracks compile/target/regression observations per workspace revision to drive concrete replanning (F27/F37/F38)."""

    def __init__(self, *, base_commit: str | None = None) -> None:
        self.tracker = WorkspaceChangeTracker(base_commit=base_commit)
        self._observations: list[ExecutionObservation] = []
        self._last_observed_revision_by_kind: dict[str, int] = {}
        self._last_error_sig_by_kind: dict[str, str] = {}
        self._last_any_error_sig: str | None = None
        self._last_any_error_revision: int = -1

    @staticmethod
    def classify_check_kind(command: str) -> str | None:
        """Classify command into `compile`, `regression`, `target_test`, or None if non-check command."""
        cmd = (command or "").strip()
        if not cmd:
            return None
        # Combined `javac ... && java ...` executes a test after compiling -> classify as test/regression!
        has_test = bool(_TEST_CMD_RE.search(cmd))
        has_compile = bool(_COMPILE_CMD_RE.search(cmd))
        if has_compile and not has_test:
            return "compile"
        if has_test:
            # Exclude bare `java -version` or `python -c` non-test commands unless pytest/unittest present
            if re.search(r"\bjava\s+-version\b", cmd, re.IGNORECASE):
                return None
            if _REGRESSION_HINT_RE.search(cmd):
                return "regression"
            return "target_test"
        return None

    @staticmethod
    def is_test_or_build_command(command: str) -> bool:
        return FeedbackReplanAdvisor.classify_check_kind(command) is not None

    @property
    def workspace_revision(self) -> int:
        return self.tracker.workspace_revision

    @property
    def content_fingerprint(self) -> str:
        return self.tracker.content_fingerprint

    @property
    def observations(self) -> list[ExecutionObservation]:
        return list(self._observations)

    def sync_workspace(self, workspace_root: Path | str | None, *, note: str = "") -> bool:
        """Sync tracker against real workspace files; returns True if content changed."""
        _, _, changed = self.tracker.sync(workspace_root, note=note)
        return changed

    def mark_workspace_edited(self, workspace_root: Path | str | None = None) -> None:
        """Record a workspace mutation (using real file fingerprint when available, synthetic rev otherwise)."""
        if workspace_root is not None:
            _, _, changed = self.tracker.sync(workspace_root, note="edited")
            if changed:
                return
        self.tracker.mark_synthetic_edit(note="edited")

    def observe(
        self,
        command: str,
        *,
        returncode: int,
        output_text: str,
        workspace_root: Path | str | None = None,
    ) -> FeedbackDecision | None:
        check_kind = self.classify_check_kind(command)
        if check_kind is None:
            return None

        if workspace_root is not None:
            self.tracker.sync(workspace_root, note="pre_observe")

        rev = self.tracker.workspace_revision
        fp = self.tracker.content_fingerprint
        cur_sig = "" if returncode == 0 else DoomLoopDetector.compute_error_signature(output_text, returncode)

        prev_kind_rev = self._last_observed_revision_by_kind.get(check_kind, -1)
        prev_kind_sig = self._last_error_sig_by_kind.get(check_kind)
        prev_any_sig = self._last_any_error_sig

        # Workspace was edited since the last check of THIS kind if current revision advanced past prev_kind_rev
        # (and at least one modification occurred: rev > 0, or if initial snapshot was rev 1 then rev > 1 when prev_kind_rev == -1)
        if prev_kind_rev >= 0:
            edited_for_this_kind = rev > prev_kind_rev
        else:
            # First time running THIS check_kind: edited if tracker saw a mutation after initial state
            edited_for_this_kind = rev > 1 or (rev > 0 and fp.startswith("synthetic_rev_"))

        self._observations.append(
            ExecutionObservation(
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                command=command,
                returncode=returncode,
                error_signature=cur_sig,
            )
        )
        if len(self._observations) > 32:
            self._observations = self._observations[-32:]

        self._last_observed_revision_by_kind[check_kind] = rev

        if returncode == 0:
            self._last_error_sig_by_kind.pop(check_kind, None)
            if check_kind != "compile":
                self._last_any_error_sig = None
            return None

        self._last_error_sig_by_kind[check_kind] = cur_sig
        self._last_any_error_sig = cur_sig
        self._last_any_error_revision = rev

        if not edited_for_this_kind:
            return None

        # Compare against same check_kind first (avoiding false regressions when switching test suites),
        # falling back to overall prior failure signature when appropriate.
        baseline_sig = prev_kind_sig if prev_kind_sig is not None else prev_any_sig

        if check_kind == "compile" or _COMPILE_ERROR_RE.search(output_text or ""):
            return FeedbackDecision(
                category="COMPILE_REGRESSION",
                prev_signature=baseline_sig or "",
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                advisory=(
                    f"[TEST FEEDBACK: COMPILE_REGRESSION | rev={rev} | check={check_kind}] "
                    "Your latest edit introduced a syntax/compile/import error. "
                    "Restore a clean build first (inspect the exact line/symbol above or revert with `patchcraft-rollback` "
                    "before trying another change)."
                ),
            )

        if baseline_sig is not None and cur_sig == baseline_sig:
            return FeedbackDecision(
                category="SAME_FAILURE_AFTER_EDIT",
                prev_signature=baseline_sig,
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                advisory=(
                    f"[TEST FEEDBACK: SAME_FAILURE_AFTER_EDIT | rev={rev} | check={check_kind}] "
                    f"Failure signature `{cur_sig}` is unchanged after editing workspace to revision {rev}. "
                    "Your current hypothesis did not address the root cause. Compare the traceback against callers "
                    "and transaction/persistence boundaries (e.g. `patchcraft-call-graph` or `patchcraft-read-symbol`), "
                    "roll back ineffective edits if needed, and revise your repair plan."
                ),
            )

        if baseline_sig is not None and cur_sig != baseline_sig:
            return FeedbackDecision(
                category="NEW_REGRESSION_INTRODUCED",
                prev_signature=baseline_sig,
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                advisory=(
                    f"[TEST FEEDBACK: NEW_REGRESSION_INTRODUCED | rev={rev} | check={check_kind}] "
                    f"Failure signature changed (`{baseline_sig}` -> `{cur_sig}`) at workspace revision {rev}. "
                    "Verify whether the original bug is resolved and a secondary failure/regression was exposed; "
                    "trace impacted callers and keep the patch minimal."
                ),
            )

        return None

    def export_state(self) -> dict[str, Any]:
        return {
            "tracker": self.tracker.export_state(),
            "observations": [o.to_dict() for o in self._observations[-32:]],
            "last_observed_revision_by_kind": dict(self._last_observed_revision_by_kind),
            "last_error_sig_by_kind": dict(self._last_error_sig_by_kind),
            "last_any_error_sig": self._last_any_error_sig,
            "last_any_error_revision": self._last_any_error_revision,
        }

    def restore_state(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self.tracker.restore_state(data.get("tracker"))
        raw_obs = data.get("observations") or []
        if isinstance(raw_obs, list):
            self._observations = [ExecutionObservation.from_dict(x) for x in raw_obs if isinstance(x, dict)]
        raw_revs = data.get("last_observed_revision_by_kind") or {}
        if isinstance(raw_revs, dict):
            self._last_observed_revision_by_kind = {str(k): int(v) for k, v in raw_revs.items()}
        raw_sigs = data.get("last_error_sig_by_kind") or {}
        if isinstance(raw_sigs, dict):
            self._last_error_sig_by_kind = {str(k): str(v) for k, v in raw_sigs.items()}
        self._last_any_error_sig = data.get("last_any_error_sig")
        self._last_any_error_revision = int(data.get("last_any_error_revision", -1))
