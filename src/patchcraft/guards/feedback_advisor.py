"""Workspace-revision-aware structured test-feedback replanning advisor (Wave 2 & Wave 2.5B; F27, F37-F38, F51-F52).

Tracks three explicit workspace invariants:
  1. `base_commit`: immutable starting commit across the task.
  2. `workspace_revision`: monotonically increasing integer incrementing ONLY when real non-ignored
     workspace files change (including A -> B -> A rollbacks: revisions 1, 2, 3 with identical fingerprints
     at 1 and 3 while preserving rev 2's failed observations; F38).
  3. `content_fingerprint`: deterministic SHA-256 digest of source/test files excluding build/cache/log artifacts.

Wave 2.5B (§4.1, F51-F52):
  - Maps observations into explicit structured replanning actions (`FIX_COMPILATION`, `RELOCALIZE`,
    `EXPAND_CONTEXT`, `REVERT_PATCH`, `TRY_ALTERNATIVE`, `RUN_REGRESSION`, `REQUEST_HUMAN`).
  - Records causal `ReplanTransition` chains linking `(observation -> failure_category -> recommended_action
    -> workspace_revision_before -> next_tool_action -> workspace_revision_after -> outcome_returncode)`
    and serializes full state into `CheckpointState.context_state` for cross-worker resume and replay audit!
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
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
_CONCURRENCY_ERROR_RE = re.compile(
    r"(?:concurrent|race|deadlock|optimistic|restock\s+once|exactly\s+1|independent\s+transaction|"
    r"duplicate\s+cancel|staleobjectstate|lockacquisition|could not serialize|barrier\s+failed|timeoutexception)",
    re.IGNORECASE,
)
_MASKED_TEST_FAILURE_RE = re.compile(
    r"(?:\[INFO\]\s+BUILD\s+FAILURE|Failures:\s*[1-9]\d*|Errors:\s*[1-9]\d*|"
    r"\b\d+\s+failed\b|<<<\s+FAILURE!|<<<\s+ERROR!|AssertionError:|AssertionFailedError:)",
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


@dataclass
class ReplanTransition:
    """Auditable causal record: observation -> failure_category -> recommended_action -> tool -> test outcome (F52)."""

    transition_id: int
    category: str
    recommended_action: str
    check_kind: str
    failed_command: str
    error_signature: str
    workspace_revision_before: int
    prior_action: str = ""
    next_tool_action: str = ""
    workspace_revision_after: int | None = None
    outcome_check_kind: str = ""
    outcome_returncode: int | None = None
    resolved: bool = False
    step_count: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "category": self.category,
            "recommended_action": self.recommended_action,
            "check_kind": self.check_kind,
            "failed_command": self.failed_command[:200],
            "error_signature": self.error_signature,
            "workspace_revision_before": self.workspace_revision_before,
            "prior_action": self.prior_action[:200],
            "next_tool_action": self.next_tool_action[:200],
            "workspace_revision_after": self.workspace_revision_after,
            "outcome_check_kind": self.outcome_check_kind,
            "outcome_returncode": self.outcome_returncode,
            "resolved": self.resolved,
            "step_count": self.step_count,
            "cost_usd": round(self.cost_usd, 6),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplanTransition:
        return cls(
            transition_id=int(data.get("transition_id", 0)),
            category=str(data.get("category", "")),
            recommended_action=str(data.get("recommended_action", "")),
            check_kind=str(data.get("check_kind", "target_test")),
            failed_command=str(data.get("failed_command", "")),
            error_signature=str(data.get("error_signature", "")),
            workspace_revision_before=int(data.get("workspace_revision_before", 0)),
            prior_action=str(data.get("prior_action", "")),
            next_tool_action=str(data.get("next_tool_action", "")),
            workspace_revision_after=data.get("workspace_revision_after"),
            outcome_check_kind=str(data.get("outcome_check_kind", "")),
            outcome_returncode=data.get("outcome_returncode"),
            resolved=bool(data.get("resolved", False)),
            step_count=int(data.get("step_count", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


class WorkspaceChangeTracker:
    """Tracks monotonic workspace revisions and deterministic content fingerprints (D1, F38)."""

    def __init__(self, *, base_commit: str | None = None) -> None:
        self.base_commit: str | None = base_commit
        self.workspace_revision: int = 0
        self.content_fingerprint: str = ""
        self.revision_history: list[RevisionRecord] = []

    def sync(self, workspace_root: Path | str | None, *, note: str = "") -> tuple[int, str, bool]:
        if workspace_root is None:
            return self.workspace_revision, self.content_fingerprint, False
        fp, files = compute_workspace_fingerprint(workspace_root)
        if not fp:
            return self.workspace_revision, self.content_fingerprint, False
        if not self.content_fingerprint:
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
    recommended_action: str = "RELOCALIZE"
    consecutive_same_failures: int = 0
    failed_command: str = ""


class FeedbackReplanAdvisor:
    """Tracks compile/target/regression observations per workspace revision and logs causal replan transitions."""

    def __init__(
        self,
        *,
        base_commit: str | None = None,
        expected_regression_command: str | None = None,
        human_escalation_threshold: int = 3,
    ) -> None:
        self.tracker = WorkspaceChangeTracker(base_commit=base_commit)
        self.expected_regression_command: str | None = (
            expected_regression_command.strip() if expected_regression_command else None
        )
        self.human_escalation_threshold: int = max(2, int(human_escalation_threshold))
        self._observations: list[ExecutionObservation] = []
        self._replan_transitions: list[ReplanTransition] = []
        self._last_observed_revision_by_kind: dict[str, int] = {}
        self._last_error_sig_by_kind: dict[str, str] = {}
        self._same_failure_streak_by_kind: dict[str, int] = {}
        self._last_any_error_sig: str | None = None
        self._last_any_error_revision: int = -1
        self._last_action_preview: str = ""

    @staticmethod
    def classify_check_kind(command: str) -> str | None:
        cmd = (command or "").strip()
        if not cmd:
            return None
        has_test = bool(_TEST_CMD_RE.search(cmd))
        has_compile = bool(_COMPILE_CMD_RE.search(cmd))
        if has_compile and not has_test:
            return "compile"
        if has_test:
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

    @property
    def replan_transitions(self) -> list[ReplanTransition]:
        return list(self._replan_transitions)

    def record_action(self, action_preview: str) -> None:
        """Record the agent's latest tool/edit action and bind it to any open ReplanTransition (F52)."""
        clean = (action_preview or "").strip()[:200]
        if not clean:
            return
        if self._replan_transitions:
            last = self._replan_transitions[-1]
            if not last.next_tool_action and last.outcome_returncode is None:
                last.next_tool_action = clean
                last.workspace_revision_after = self.workspace_revision
        self._last_action_preview = clean

    def sync_workspace(self, workspace_root: Path | str | None, *, note: str = "") -> bool:
        _, _, changed = self.tracker.sync(workspace_root, note=note)
        if changed and self._replan_transitions:
            last = self._replan_transitions[-1]
            if last.outcome_returncode is None:
                last.workspace_revision_after = self.workspace_revision
        return changed

    def mark_workspace_edited(self, workspace_root: Path | str | None = None) -> None:
        if workspace_root is not None:
            _, _, changed = self.tracker.sync(workspace_root, note="edited")
            if changed:
                if self._replan_transitions and self._replan_transitions[-1].outcome_returncode is None:
                    self._replan_transitions[-1].workspace_revision_after = self.workspace_revision
                return
        self.tracker.mark_synthetic_edit(note="edited")
        if self._replan_transitions and self._replan_transitions[-1].outcome_returncode is None:
            self._replan_transitions[-1].workspace_revision_after = self.workspace_revision

    def _close_open_transition_with_check(self, check_kind: str, returncode: int, rev: int) -> ReplanTransition | None:
        if not self._replan_transitions:
            return None
        last = self._replan_transitions[-1]
        if last.outcome_returncode is None and rev >= last.workspace_revision_before:
            # Close when a subsequent check runs after a recorded follow-up action or revision advance
            if last.next_tool_action or rev > last.workspace_revision_before:
                last.workspace_revision_after = rev
                last.outcome_check_kind = check_kind
                last.outcome_returncode = returncode
                last.resolved = (returncode == 0)
                return last
        return None

    def observe(
        self,
        command: str,
        *,
        returncode: int,
        output_text: str,
        workspace_root: Path | str | None = None,
        step_count: int = 0,
        cost_usd: float = 0.0,
    ) -> FeedbackDecision | None:
        check_kind = self.classify_check_kind(command)
        if check_kind is None:
            return None

        if workspace_root is not None:
            self.tracker.sync(workspace_root, note="pre_observe")

        rev = self.tracker.workspace_revision
        fp = self.tracker.content_fingerprint
        # Detect pipe-masked test failures (e.g. `mvn test 2>&1 | tail` returning rc=0 while output shows BUILD FAILURE)
        effective_rc = returncode
        if effective_rc == 0 and _MASKED_TEST_FAILURE_RE.search(output_text or ""):
            effective_rc = 1
        cur_sig = "" if effective_rc == 0 else DoomLoopDetector.compute_error_signature(output_text, effective_rc)

        self._close_open_transition_with_check(check_kind, effective_rc, rev)

        prev_kind_rev = self._last_observed_revision_by_kind.get(check_kind, -1)
        prev_kind_sig = self._last_error_sig_by_kind.get(check_kind)
        prev_any_sig = self._last_any_error_sig

        if prev_kind_rev >= 0:
            edited_for_this_kind = rev > prev_kind_rev
        else:
            edited_for_this_kind = rev > 1 or (rev > 0 and fp.startswith("synthetic_rev_"))

        self._observations.append(
            ExecutionObservation(
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                command=command,
                returncode=effective_rc,
                error_signature=cur_sig,
            )
        )
        if len(self._observations) > 32:
            self._observations = self._observations[-32:]

        self._last_observed_revision_by_kind[check_kind] = rev

        if effective_rc == 0:
            self._last_error_sig_by_kind.pop(check_kind, None)
            self._same_failure_streak_by_kind.pop(check_kind, None)
            if check_kind != "compile":
                self._last_any_error_sig = None
            # §4.1: Target test passed after an edit while a mandatory regression check has not yet run on this revision
            if (
                check_kind == "target_test"
                and edited_for_this_kind
                and self.expected_regression_command
                and self._last_observed_revision_by_kind.get("regression", -1) < rev
            ):
                decision = FeedbackDecision(
                    category="TARGET_PASSED_RUN_REGRESSION",
                    recommended_action="RUN_REGRESSION",
                    prev_signature="",
                    current_signature="",
                    workspace_revision=rev,
                    content_fingerprint=fp,
                    check_kind=check_kind,
                    consecutive_same_failures=0,
                    failed_command=command[:200],
                    advisory=(
                        f"[TEST FEEDBACK: TARGET_PASSED_RUN_REGRESSION | action=RUN_REGRESSION | rev={rev}] "
                        f"Target test passed at workspace revision {rev}. Before submitting, execute the required "
                        f"regression suite (`{self.expected_regression_command}`) to verify concurrency/regression safety."
                    ),
                )
                self._append_transition(decision, step_count=step_count, cost_usd=cost_usd)
                return decision
            return None

        self._last_error_sig_by_kind[check_kind] = cur_sig
        self._last_any_error_sig = cur_sig
        self._last_any_error_revision = rev

        if not edited_for_this_kind:
            return None

        baseline_sig = prev_kind_sig if prev_kind_sig is not None else prev_any_sig
        is_concurrency_failure = (
            check_kind == "regression" or bool(_CONCURRENCY_ERROR_RE.search(output_text or ""))
        )

        # 1. Compilation failure -> FIX_COMPILATION
        if check_kind == "compile" or _COMPILE_ERROR_RE.search(output_text or ""):
            decision = FeedbackDecision(
                category="COMPILE_REGRESSION",
                recommended_action="FIX_COMPILATION",
                prev_signature=baseline_sig or "",
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                consecutive_same_failures=0,
                failed_command=command[:200],
                advisory=(
                    f"[TEST FEEDBACK: COMPILE_REGRESSION | action=FIX_COMPILATION | rev={rev} | check={check_kind}] "
                    "Your latest edit introduced a syntax/compile/import error. "
                    "Restore a clean build first (inspect the exact line/symbol above or revert with `patchcraft-rollback` "
                    "before trying another change)."
                ),
            )
            self._append_transition(decision, step_count=step_count, cost_usd=cost_usd)
            return decision

        # 2. Same failure signature after editing -> RELOCALIZE / EXPAND_CONTEXT / TRY_ALTERNATIVE / REQUEST_HUMAN
        if baseline_sig is not None and cur_sig == baseline_sig:
            streak = self._same_failure_streak_by_kind.get(check_kind, 0) + 1
            self._same_failure_streak_by_kind[check_kind] = streak
            if streak >= self.human_escalation_threshold:
                rec_action = "REQUEST_HUMAN"
                guidance = (
                    f"Failure `{cur_sig}` persisted across {streak} distinct edit revisions with no new evidence. "
                    "Preserve the best candidate diff, summarize the concrete blocker, and stop repeating blind edits."
                )
            elif is_concurrency_failure:
                rec_action = "TRY_ALTERNATIVE"
                guidance = (
                    "The current approach failed the concurrency/multi-transaction requirement with the same signature. "
                    "Abandon in-memory/single-JVM locking and switch to an alternative database-level atomic or "
                    "transactional strategy, then re-run the concurrency test."
                )
            elif streak >= 2:
                rec_action = "EXPAND_CONTEXT"
                guidance = (
                    "The same failure persisted across multiple edits. Expand context to callers, repository queries, "
                    "and transaction/proxy boundaries (`patchcraft-call-graph` / `patchcraft-read-symbol`) before editing again."
                )
            else:
                rec_action = "RELOCALIZE"
                guidance = (
                    "Your current hypothesis did not address the root cause. Compare the traceback against callers "
                    "and transaction/persistence boundaries (`patchcraft-call-graph` / `patchcraft-read-symbol`), "
                    "roll back ineffective edits if needed, and revise your repair plan."
                )
            decision = FeedbackDecision(
                category="SAME_FAILURE_AFTER_EDIT",
                recommended_action=rec_action,
                prev_signature=baseline_sig,
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                consecutive_same_failures=streak,
                failed_command=command[:200],
                advisory=(
                    f"[TEST FEEDBACK: SAME_FAILURE_AFTER_EDIT | action={rec_action} | rev={rev} | "
                    f"check={check_kind} | streak={streak}] {guidance}"
                ),
            )
            self._append_transition(decision, step_count=step_count, cost_usd=cost_usd)
            return decision

        # 3. Concurrency/regression failure after editing (even if first time running regression after edit!) -> TRY_ALTERNATIVE
        if is_concurrency_failure and baseline_sig is None:
            decision = FeedbackDecision(
                category="CONCURRENCY_REQUIREMENT_UNMET",
                recommended_action="TRY_ALTERNATIVE",
                prev_signature="",
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                consecutive_same_failures=1,
                failed_command=command[:200],
                advisory=(
                    f"[TEST FEEDBACK: CONCURRENCY_REQUIREMENT_UNMET | action=TRY_ALTERNATIVE | rev={rev} | check={check_kind}] "
                    "The current fix did not satisfy the concurrency/regression requirement. Switch to a substantively "
                    "different synchronization/database-atomicity strategy and re-run the failing concurrency test."
                ),
            )
            self._append_transition(decision, step_count=step_count, cost_usd=cost_usd)
            return decision

        # 4. New failure signature introduced after edit -> REVERT_PATCH (or TRY_ALTERNATIVE for concurrency)
        if baseline_sig is not None and cur_sig != baseline_sig:
            self._same_failure_streak_by_kind[check_kind] = 0
            rec_action = "TRY_ALTERNATIVE" if is_concurrency_failure else "REVERT_PATCH"
            decision = FeedbackDecision(
                category="NEW_REGRESSION_INTRODUCED",
                recommended_action=rec_action,
                prev_signature=baseline_sig,
                current_signature=cur_sig,
                workspace_revision=rev,
                content_fingerprint=fp,
                check_kind=check_kind,
                consecutive_same_failures=0,
                failed_command=command[:200],
                advisory=(
                    f"[TEST FEEDBACK: NEW_REGRESSION_INTRODUCED | action={rec_action} | rev={rev} | check={check_kind}] "
                    f"Failure signature changed (`{baseline_sig}` -> `{cur_sig}`) at workspace revision {rev}. "
                    "Check whether your edit introduced a regression (revert offending hunks via `patchcraft-rollback` "
                    "while keeping valid fixes) and verify impacted callers."
                ),
            )
            self._append_transition(decision, step_count=step_count, cost_usd=cost_usd)
            return decision

        return None

    def _append_transition(self, decision: FeedbackDecision, *, step_count: int = 0, cost_usd: float = 0.0) -> None:
        tid = len(self._replan_transitions) + 1
        self._replan_transitions.append(
            ReplanTransition(
                transition_id=tid,
                category=decision.category,
                recommended_action=decision.recommended_action,
                check_kind=decision.check_kind,
                failed_command=decision.failed_command,
                error_signature=decision.current_signature,
                workspace_revision_before=decision.workspace_revision,
                prior_action=self._last_action_preview,
                step_count=step_count,
                cost_usd=cost_usd,
            )
        )
        if len(self._replan_transitions) > 32:
            self._replan_transitions = self._replan_transitions[-32:]

    def export_state(self) -> dict[str, Any]:
        return {
            "tracker": self.tracker.export_state(),
            "expected_regression_command": self.expected_regression_command,
            "observations": [o.to_dict() for o in self._observations[-32:]],
            "replan_transitions": [t.to_dict() for t in self._replan_transitions[-32:]],
            "last_observed_revision_by_kind": dict(self._last_observed_revision_by_kind),
            "last_error_sig_by_kind": dict(self._last_error_sig_by_kind),
            "same_failure_streak_by_kind": dict(self._same_failure_streak_by_kind),
            "last_any_error_sig": self._last_any_error_sig,
            "last_any_error_revision": self._last_any_error_revision,
            "last_action_preview": self._last_action_preview,
        }

    def restore_state(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        self.tracker.restore_state(data.get("tracker"))
        if data.get("expected_regression_command"):
            self.expected_regression_command = str(data["expected_regression_command"])
        raw_obs = data.get("observations") or []
        if isinstance(raw_obs, list):
            self._observations = [ExecutionObservation.from_dict(x) for x in raw_obs if isinstance(x, dict)]
        raw_trans = data.get("replan_transitions") or []
        if isinstance(raw_trans, list):
            self._replan_transitions = [ReplanTransition.from_dict(x) for x in raw_trans if isinstance(x, dict)]
        raw_revs = data.get("last_observed_revision_by_kind") or {}
        if isinstance(raw_revs, dict):
            self._last_observed_revision_by_kind = {str(k): int(v) for k, v in raw_revs.items()}
        raw_sigs = data.get("last_error_sig_by_kind") or {}
        if isinstance(raw_sigs, dict):
            self._last_error_sig_by_kind = {str(k): str(v) for k, v in raw_sigs.items()}
        raw_streaks = data.get("same_failure_streak_by_kind") or {}
        if isinstance(raw_streaks, dict):
            self._same_failure_streak_by_kind = {str(k): int(v) for k, v in raw_streaks.items()}
        self._last_any_error_sig = data.get("last_any_error_sig")
        self._last_any_error_revision = int(data.get("last_any_error_revision", -1))
        self._last_action_preview = str(data.get("last_action_preview", ""))
