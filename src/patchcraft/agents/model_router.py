from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from minisweagent import Model

_ESCALATION_SIGNALS_RE = re.compile(
    r"(DOOM LOOP WARNING|SUBMISSION GUARD BLOCKED|STRUCTURED FAILURE LOCATIONS|"
    r"Traceback \(most recent call last\)|BUILD FAILURE|AssertionError|SyntaxError|"
    r"error TS\d+|cannot find symbol|DIAGNOSTIC WARNINGS|ROLLED BACK|\b\d+\s+failed\b|\bFAILED\b|"
    r"returncode['\"]?\s*[:=]\s*[1-9]|<returncode>\s*[1-9]\d*\s*</returncode>)",
    re.IGNORECASE,
)

_ROUTINE_NAV_COMMANDS = (
    "patchcraft-read-symbol",
    "patchcraft-find-symbol",
    "patchcraft-find-refs",
    "patchcraft-grep",
    "patchcraft-view",
    "patchcraft-select-tests",
    "patchcraft-diff",
    "patchcraft-snapshot list",
    "patchcraft-todo",
    "git status",
    "git diff",
    "ls",
)


class ModelRouterConfig(BaseModel):
    """Configuration for dual-tier (primary_model + fast_model) cost-aware LLM routing."""

    mode: Literal["task_phase", "adaptive_turn"] = "task_phase"
    escalate_after_chars: int = Field(default=24_000, ge=2_000)
    fast_tier_max_consecutive_steps: int = Field(default=3, ge=1)
    sticky_primary_after_escalation: bool = False


class RoutingDecision(BaseModel):
    turn_index: int
    tier: Literal["primary", "fast"]
    reason: str
    context_chars: int = 0


class CostAwareModelRouter:
    """Dual-tier Model proxy matching `TaskCommand.llm_config.{primary_model, fast_model}`.

    Two explicit strategies:
      - `task_phase` (KV-Cache optimal, default): pins the main coding trajectory to `primary_model`
        so provider KV-Cache prefix pools stay warm (>85% hit rate), while routing isolated side calls
        (`query_text` context summarization & read-only exploration subagents) to `fast_model`.
      - `adaptive_turn` (cost-aggressive): routes initial inspection and clean read-only navigation
        turns to `fast_model`, and escalates immediately to `primary_model` on errors, stack traces,
        doom-loop alerts, submission-guard rejections, or oversized multi-file context.
    """

    def __init__(
        self,
        primary_model: Model,
        fast_model: Model,
        *,
        config: ModelRouterConfig | None = None,
    ) -> None:
        self.primary_model = primary_model
        self.fast_model = fast_model
        self.config = config or ModelRouterConfig()
        self.decisions: list[RoutingDecision] = []
        self._consecutive_fast: int = 0
        self._escalated_sticky: bool = False
        self._side_fast_calls: int = 0
        self._accumulated_cost_usd: float = 0.0

    @property
    def context_window(self) -> int:
        return int(getattr(self.primary_model, "context_window", 64_000))

    @property
    def n_calls(self) -> int:
        return len(self.decisions) + self._side_fast_calls

    @property
    def cost(self) -> float:
        model_cost = float(getattr(self.primary_model, "cost", 0.0)) + float(getattr(self.fast_model, "cost", 0.0))
        return max(self._accumulated_cost_usd, model_cost)

    def _estimate_chars(self, messages: list[dict[str, Any]]) -> int:
        return sum(len(str(m.get("content", ""))) for m in messages)

    def _last_command(self, messages: list[dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                acts = (msg.get("extra") or {}).get("actions") or []
                if acts:
                    return str(acts[-1].get("command", "")).strip()
                tcs = msg.get("tool_calls") or []
                if tcs and isinstance(tcs[-1], dict):
                    fn = tcs[-1].get("function") or {}
                    raw_args = fn.get("arguments", "")
                    if isinstance(raw_args, str) and '"command"' in raw_args:
                        import json

                        try:
                            return str(json.loads(raw_args).get("command", "")).strip()
                        except Exception:
                            pass
                break
        return ""

    def _last_observation(self, messages: list[dict[str, Any]]) -> dict[str, Any] | None:
        # Match both OpenAI/LiteLLM `role="tool"` observations and text-mode `role="user"` observations (skipping initial task prompt)
        for idx in range(len(messages) - 1, 1, -1):
            msg = messages[idx]
            if msg.get("role") in ("tool", "user"):
                return msg
        return None

    def _select_tier(self, messages: list[dict[str, Any]]) -> tuple[Literal["primary", "fast"], str]:
        ctx_chars = self._estimate_chars(messages)
        if self.config.mode == "task_phase":
            return "primary", "kv_cache_pinned_main_loop"

        if self._escalated_sticky:
            return "primary", "sticky_primary_after_escalation"

        if ctx_chars >= self.config.escalate_after_chars:
            self._escalated_sticky = self.config.sticky_primary_after_escalation
            return "primary", f"context_chars({ctx_chars})>=threshold({self.config.escalate_after_chars})"

        last_obs = self._last_observation(messages)
        obs_text = str(last_obs.get("content", "")) if last_obs else ""
        obs_rc = last_obs.get("returncode") if last_obs else None
        if obs_rc is None and last_obs and isinstance(last_obs.get("extra"), dict):
            obs_rc = last_obs["extra"].get("returncode")
        if obs_rc not in (None, 0) or _ESCALATION_SIGNALS_RE.search(obs_text):
            self._escalated_sticky = self.config.sticky_primary_after_escalation
            return "primary", "error_or_guard_escalation"

        turn_num = len(self.decisions) + 1
        last_cmd = self._last_command(messages)
        is_routine_nav = bool(last_cmd) and any(last_cmd.startswith(prefix) for prefix in _ROUTINE_NAV_COMMANDS)

        if turn_num == 1:
            return "fast", "initial_discovery_turn"

        if is_routine_nav and self._consecutive_fast < self.config.fast_tier_max_consecutive_steps:
            return "fast", "clean_readonly_navigation"

        return "primary", "patch_reasoning_or_edit_turn"

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        ctx_chars = self._estimate_chars(messages)
        tier, reason = self._select_tier(messages)
        if tier == "fast":
            self._consecutive_fast += 1
            chosen = self.fast_model
        else:
            self._consecutive_fast = 0
            chosen = self.primary_model

        decision = RoutingDecision(
            turn_index=len(self.decisions) + 1,
            tier=tier,
            reason=reason,
            context_chars=ctx_chars,
        )
        self.decisions.append(decision)
        resp = chosen.query(messages, **kwargs)
        extra = dict(resp.get("extra") or {})
        self._accumulated_cost_usd += float(extra.get("cost") or 0.0)
        extra["routed_tier"] = tier
        extra["routing_reason"] = reason
        resp = {**resp, "extra": extra}
        return resp

    def query_text(self, prompt: str, **kwargs: Any) -> str:
        """Route standalone summarization/distillation prompts to `fast_model` to protect primary budget."""
        self._side_fast_calls += 1
        fn = getattr(self.fast_model, "query_text", None)
        if callable(fn):
            return str(fn(prompt, **kwargs))
        resp = self.fast_model.query([{"role": "user", "content": prompt}], **kwargs)
        return str(resp.get("content", ""))

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return self.primary_model.format_message(**kwargs)

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self.primary_model.format_observation_messages(message, outputs, template_vars=template_vars)

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        base = dict(self.primary_model.get_template_vars(**kwargs))
        base["routing_mode"] = self.config.mode
        return base

    def serialize(self) -> dict[str, Any]:
        return {
            "router_mode": self.config.mode,
            "stats": self.stats(),
            "primary_model": self.primary_model.serialize() if hasattr(self.primary_model, "serialize") else {},
            "fast_model": self.fast_model.serialize() if hasattr(self.fast_model, "serialize") else {},
        }

    def stats(self) -> dict[str, Any]:
        primary_turns = sum(1 for d in self.decisions if d.tier == "primary")
        fast_turns = sum(1 for d in self.decisions if d.tier == "fast")
        total = len(self.decisions)
        fast_share_pct = round((fast_turns / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "mode": self.config.mode,
            "total_main_turns": total,
            "primary_turns": primary_turns,
            "fast_turns": fast_turns,
            "fast_share_pct": fast_share_pct,
            "side_fast_calls": self._side_fast_calls,
            "total_cost_usd": round(self.cost, 6),
        }
