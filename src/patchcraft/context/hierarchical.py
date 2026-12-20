from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from minisweagent.context._utils import (
    N_PRESERVED_MESSAGES,
    estimate_context_tokens,
    estimate_tokens,
    is_assistant_message,
)

from patchcraft.contracts.events import EventType

HIERARCHICAL_COMPACTION_PROMPT = """\
Summarize the older portion of this software engineering session into a concise, high-precision handoff memory.
Do NOT repeat instructions from the system prompt. Focus only on concrete verified facts so the agent can continue seamlessly:

1. Goal & Constraints: exact bug/feature target and acceptance criteria.
2. Files Inspected / Modified: exact file paths, line ranges, and what changed or was learned.
3. Hypotheses & Decisions: root-cause findings, verified facts, and approaches already ruled out.
4. Externalized Output Pointers: ref_id and sandbox file paths worth revisiting if needed.
5. Current Blockers & Test Status: latest failing/passing test commands and exact error signatures.
6. Immediate Next Step: what to do next without redoing completed work.

Respond with the structured summary only. Do not invoke any tools.\
"""

HIERARCHICAL_SUMMARY_WRAPPER = """\
[Hierarchical Context Summary #{compaction_num}]
Earlier execution steps were compacted to preserve context budget while keeping the most recent turns verbatim.
Workspace files and repository state remain unchanged.

<working_memory>
{summary}
</working_memory>\
"""


class HierarchicalContextConfig(BaseModel):
    """KV-Cache friendly hierarchical context manager configuration."""

    threshold: float = Field(default=0.65, gt=0.05, le=0.98)
    """Trigger compaction when estimated tokens exceed this fraction of model.context_window."""
    token_threshold: int | None = Field(default=None, ge=100)
    """Optional explicit token cap override (useful for deterministic budget control & testing)."""
    keep_recent_turns: int = Field(default=3, ge=1)
    """Number of most-recent assistant-observation turns preserved verbatim (never compacted)."""
    min_messages_to_compact: int = Field(default=4, ge=2)
    """Minimum number of older messages required before invoking LLM summarization."""
    preserve_prefix_count: int = Field(default=N_PRESERVED_MESSAGES, ge=1)
    """Number of leading static prefix messages (system + initial task) kept byte-identical for KV Cache hits."""
    prompt_template: str = HIERARCHICAL_COMPACTION_PROMPT


class HierarchicalContextManager:
    """Prefix-cache friendly, turn-boundary-safe context manager with rolling verbatim tail.

    Key upgrades over upstream CompactContext:
    1. Preserves `[0 : preserve_prefix_count]` untouched so Prompt Prefix Cache stays warm.
    2. Preserves the latest `keep_recent_turns` complete turns verbatim so active debugging never suffers amnesia.
    3. Always cuts strictly before an assistant turn boundary so tool-result messages are never orphaned.
    4. Supports an optional cheaper `compressor_model` and emits structured CONTEXT_COMPACTED metrics.
    """

    def __init__(self, *, compressor_model: Any | None = None, **kwargs: Any) -> None:
        self.config = HierarchicalContextConfig(**kwargs)
        self.compressor_model = compressor_model
        self.summary_message: dict[str, Any] | None = None
        self.tail_start: int = self.config.preserve_prefix_count
        self.n_compactions: int = 0
        self.total_tokens_saved: int = 0

    def _estimate_messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        reported = estimate_context_tokens(messages)
        if reported is not None:
            return reported
        return sum(estimate_tokens(m) for m in messages)

    def _build_active_view(self, all_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prefix = all_messages[: self.config.preserve_prefix_count]
        tail = all_messages[self.tail_start :]
        if self.summary_message is not None:
            return [*prefix, self.summary_message, *tail]
        return [*prefix, *tail]

    def _find_safe_cut_index(self, all_messages: list[dict[str, Any]]) -> int | None:
        """Find index in `all_messages` to split older turns vs recent verbatim tail.

        Always returns an index pointing to an assistant message (never mid-tool-call)
        while preserving `keep_recent_turns` most recent assistant turns.
        """
        assistant_indices = [
            idx
            for idx in range(self.tail_start, len(all_messages))
            if is_assistant_message(all_messages[idx])
        ]
        if len(assistant_indices) <= self.config.keep_recent_turns:
            return None
        cut_idx = assistant_indices[-self.config.keep_recent_turns]
        if cut_idx - self.tail_start < self.config.min_messages_to_compact:
            return None
        return cut_idx

    def _format_extra_state_hint(self, agent: Any) -> str:
        lines: list[str] = []
        todo_items = getattr(agent, "todo_items", None) or []
        if todo_items:
            lines.append("Current Todo Items:")
            for item in todo_items:
                lines.append(f"- [{item.status.value}] {item.content}")
        ext_outputs = getattr(agent, "externalized_outputs", None) or {}
        if ext_outputs:
            lines.append("Externalized Outputs Available in Sandbox:")
            for ref in ext_outputs.values():
                lines.append(f"- {ref.ref_id}: {ref.path_in_sandbox} ({ref.summary})")
        return "\n".join(lines)

    def __call__(self, agent: Any) -> list[dict[str, Any]]:
        all_messages = agent.messages
        if len(all_messages) <= self.config.preserve_prefix_count:
            return list(all_messages)

        active_view = self._build_active_view(all_messages)
        tokens_before = self._estimate_messages_tokens(active_view)
        limit = (
            self.config.token_threshold
            if self.config.token_threshold is not None
            else int(self.config.threshold * agent.model.context_window)
        )
        if tokens_before < limit:
            return active_view

        cut_idx = self._find_safe_cut_index(all_messages)
        if cut_idx is None:
            return active_view

        older_slice = all_messages[self.tail_start : cut_idx]
        summarize_input: list[dict[str, Any]] = list(all_messages[: self.config.preserve_prefix_count])
        if self.summary_message is not None:
            summarize_input.append(self.summary_message)
        summarize_input.extend(older_slice)

        state_hint = self._format_extra_state_hint(agent)
        prompt_text = self.config.prompt_template
        if state_hint:
            prompt_text = f"{prompt_text}\n\nAdditional tracked state:\n{state_hint}"

        compressor = self.compressor_model or agent.model
        request_msg = compressor.format_message(role="user", content=prompt_text)
        response = compressor.query_text([*summarize_input, request_msg])
        agent.n_calls += 1
        agent.cost += response.get("extra", {}).get("cost", 0.0)

        summary_text = (response.get("content") or "").strip()
        if not summary_text:
            agent.logger.warning("Compressor returned empty summary; skipping hierarchical compaction.")
            return active_view

        self.n_compactions += 1
        self.summary_message = agent.model.format_message(
            role="user",
            content=HIERARCHICAL_SUMMARY_WRAPPER.format(
                compaction_num=self.n_compactions,
                summary=summary_text,
            ),
            extra={
                "hierarchical_compaction": {
                    "compaction_num": self.n_compactions,
                    "compacted_range": [self.tail_start, cut_idx],
                }
            },
        )
        self.tail_start = cut_idx

        new_view = self._build_active_view(all_messages)
        tokens_after = self._estimate_messages_tokens(new_view)
        tokens_saved = max(0, tokens_before - tokens_after)
        self.total_tokens_saved += tokens_saved

        if hasattr(agent, "metrics"):
            agent.metrics.compaction_count = self.n_compactions
        if hasattr(agent, "emit_event"):
            agent.emit_event(
                EventType.CONTEXT_COMPACTED,
                {
                    "compaction_num": self.n_compactions,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "tokens_saved": tokens_saved,
                    "summarized_messages": len(older_slice),
                    "kept_recent_messages": len(all_messages) - cut_idx,
                },
            )
        return new_view

    def export_state(self) -> dict[str, Any]:
        """Export pure-JSON compaction cursor and summary state for CheckpointState persistence."""
        return {
            "tail_start": self.tail_start,
            "n_compactions": self.n_compactions,
            "total_tokens_saved": self.total_tokens_saved,
            "summary_message": self.summary_message,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore compaction cursor and summary state after stateless worker checkpoint resume."""
        if not state:
            return
        self.tail_start = int(state.get("tail_start", self.config.preserve_prefix_count))
        self.n_compactions = int(state.get("n_compactions", 0))
        self.total_tokens_saved = int(state.get("total_tokens_saved", 0))
        summary = state.get("summary_message")
        self.summary_message = dict(summary) if isinstance(summary, dict) else None

    def serialize(self) -> dict[str, Any]:
        return {
            "info": {
                "context": {
                    "context_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "tail_start": self.tail_start,
                    "n_compactions": self.n_compactions,
                    "total_tokens_saved": self.total_tokens_saved,
                    "has_summary": self.summary_message is not None,
                }
            }
        }
