from __future__ import annotations

import difflib
import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field

_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_DURATION_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?\s*(?:ms|s)\b", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_ERROR_LINE_RE = re.compile(
    r"(?:Error|Exception|FAILED|AssertionError|Caused by:|Traceback|\[ERROR\]|SyntaxError|cannot find symbol)",
    re.IGNORECASE,
)


class DoomLoopTrigger(str, Enum):
    REPEATED_COMMAND = "REPEATED_COMMAND"
    NEAR_DUPLICATE_COMMAND = "NEAR_DUPLICATE_COMMAND"
    REPEATED_ERROR = "REPEATED_ERROR"
    OSCILLATION = "OSCILLATION"


class DoomLoopConfig(BaseModel):
    repeat_command_threshold: int = Field(default=3, ge=2)
    near_duplicate_similarity: float = Field(default=0.78, gt=0.5, le=0.99)
    repeat_error_threshold: int = Field(default=3, ge=2)
    window_size: int = Field(default=8, ge=4)
    enable_oscillation_check: bool = True


@dataclass(frozen=True)
class DoomLoopAlert:
    triggered: bool
    trigger_type: DoomLoopTrigger | None = None
    signature: str = ""
    count: int = 0
    nudge_message: str = ""


class DoomLoopDetector:
    """Detects repetitive, oscillating, or non-converging failure loops and produces corrective nudges."""

    def __init__(self, config: DoomLoopConfig | None = None) -> None:
        self.config = config or DoomLoopConfig()
        self._recent_commands: list[str] = []
        self._recent_error_sigs: list[str] = []

    @staticmethod
    def normalize_command(command: str) -> str:
        return _WHITESPACE_RE.sub(" ", command.strip())

    @classmethod
    def command_similarity(cls, a: str, b: str) -> float:
        na, nb = cls.normalize_command(a), cls.normalize_command(b)
        if not na or not nb:
            return 0.0
        if na == nb:
            return 1.0
        return difflib.SequenceMatcher(None, na, nb).ratio()

    def reset_command_streak(self) -> None:
        """Clear consecutive command history after a workspace-mutating edit so post-edit re-verification is not flagged."""
        self._recent_commands.clear()

    @staticmethod
    def compute_error_signature(output_text: str, returncode: int) -> str:
        lines = [line.strip() for line in output_text.splitlines() if line.strip()]
        error_lines = [line for line in lines if _ERROR_LINE_RE.search(line)]
        focus = error_lines[-6:] if error_lines else lines[-6:]
        joined = "\n".join(focus)
        cleaned = _TIMESTAMP_RE.sub("<TS>", joined)
        cleaned = _HEX_ADDR_RE.sub("<ADDR>", cleaned)
        cleaned = _DURATION_RE.sub("in <DUR>", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        digest = hashlib.sha256(f"rc={returncode}|{cleaned}".encode("utf-8")).hexdigest()[:12]
        return f"err_{returncode}_{digest}"

    def record_and_check(self, command: str, *, returncode: int, output_text: str) -> DoomLoopAlert:
        norm_cmd = self.normalize_command(command)
        self._recent_commands.append(norm_cmd)
        if len(self._recent_commands) > self.config.window_size:
            self._recent_commands = self._recent_commands[-self.config.window_size :]

        err_sig: str | None = None
        if returncode != 0:
            err_sig = self.compute_error_signature(output_text, returncode)
            self._recent_error_sigs.append(err_sig)
            if len(self._recent_error_sigs) > self.config.window_size:
                self._recent_error_sigs = self._recent_error_sigs[-self.config.window_size :]

        # 1. Consecutive identical or near-duplicate incremental-probe command check
        thresh_cmd = self.config.repeat_command_threshold
        if len(self._recent_commands) >= thresh_cmd:
            tail = self._recent_commands[-thresh_cmd:]
            if len(set(tail)) == 1:
                cmd_hash = hashlib.sha256(norm_cmd.encode("utf-8")).hexdigest()[:10]
                return DoomLoopAlert(
                    triggered=True,
                    trigger_type=DoomLoopTrigger.REPEATED_COMMAND,
                    signature=f"cmd_{cmd_hash}",
                    count=thresh_cmd,
                    nudge_message=(
                        f"[DOOM LOOP WARNING: REPEATED_COMMAND] You executed the exact same command "
                        f"{thresh_cmd} times in a row without changing state. Stop repeating it; inspect the "
                        f"underlying files, revise your hypothesis, or run a targeted diagnostic instead."
                    ),
                )
            if all(len(c) >= 16 for c in tail):
                pair_sims = [self.command_similarity(tail[i], tail[i + 1]) for i in range(len(tail) - 1)]
                min_sim = min(pair_sims)
                if min_sim >= self.config.near_duplicate_similarity:
                    cmd_hash = hashlib.sha256(tail[0][:80].encode("utf-8")).hexdigest()[:10]
                    return DoomLoopAlert(
                        triggered=True,
                        trigger_type=DoomLoopTrigger.NEAR_DUPLICATE_COMMAND,
                        signature=f"near_{cmd_hash}",
                        count=thresh_cmd,
                        nudge_message=(
                            f"[DOOM LOOP WARNING: NEAR_DUPLICATE_COMMAND] You executed {thresh_cmd} consecutive "
                            f"near-duplicate commands (similarity={min_sim * 100:.0f}%) without advancing state. "
                            f"Stop incremental probes; apply your code fix now or adopt a fundamentally different command."
                        ),
                    )

        # 2. A-B-A-B oscillation check
        if self.config.enable_oscillation_check and len(self._recent_commands) >= 4:
            a1, b1, a2, b2 = self._recent_commands[-4:]
            if a1 == a2 and b1 == b2 and a1 != b1:
                osc_hash = hashlib.sha256(f"{a1}||{b1}".encode("utf-8")).hexdigest()[:10]
                return DoomLoopAlert(
                    triggered=True,
                    trigger_type=DoomLoopTrigger.OSCILLATION,
                    signature=f"osc_{osc_hash}",
                    count=2,
                    nudge_message=(
                        "[DOOM LOOP WARNING: OSCILLATION] You are alternating between the same two commands "
                        "(A -> B -> A -> B) without converging. Step back, re-read the failing test/code, "
                        "and adopt a fundamentally different strategy."
                    ),
                )

        # 3. Repeated identical error signature within window
        if err_sig is not None:
            counts = Counter(self._recent_error_sigs)
            err_count = counts[err_sig]
            if err_count >= self.config.repeat_error_threshold:
                return DoomLoopAlert(
                    triggered=True,
                    trigger_type=DoomLoopTrigger.REPEATED_ERROR,
                    signature=err_sig,
                    count=err_count,
                    nudge_message=(
                        f"[DOOM LOOP WARNING: REPEATED_ERROR] The same failure signature ({err_sig}) "
                        f"occurred {err_count} times in recent steps. Your current edits are not addressing "
                        f"the root cause. Re-examine the stack trace, callers, and assumptions before editing again."
                    ),
                )

        return DoomLoopAlert(triggered=False)

    def export_error_signatures(self) -> list[str]:
        return list(self._recent_error_sigs)

    def restore_error_signatures(self, signatures: list[str]) -> None:
        self._recent_error_sigs = list(signatures[-self.config.window_size :])
