from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ContextBudgetConfig(BaseModel):
    """Configuration for KV-Cache-safe proactive budget & context-window monitoring."""

    enabled: bool = True
    context_window_tokens: int = Field(default=128_000, ge=1024)
    warn_step_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    warn_cost_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    warn_window_ratio: float = Field(default=0.75, gt=0.0, le=1.0)
    critical_ratio: float = Field(default=0.92, gt=0.0, le=1.0)
    advisory_cooldown_steps: int = Field(default=2, ge=1)


class BudgetSnapshot(BaseModel):
    """Point-in-time telemetry snapshot for step, USD cost, context window, and KV-Cache efficiency."""

    step: int = 0
    step_limit: int = 0
    steps_remaining: int | None = None
    cost_usd: float = 0.0
    cost_limit: float = 0.0
    cost_burn_pct: float = 0.0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    total_completion_tokens: int = 0
    last_prompt_tokens: int = 0
    context_window_tokens: int = 128_000
    window_fill_pct: float = 0.0
    kv_cache_hit_pct: float = 0.0
    pressure_level: Literal["NORMAL", "WARNING", "CRITICAL"] = "NORMAL"
    advisory_triggers: list[str] = Field(default_factory=list)


class ContextBudgetMonitor:
    """Tracks per-turn token/cost/KV-cache utilization and emits tail-only advisories.

    Design invariant: advisories are appended strictly to the tail tool observation message and
    NEVER mutate the immutable System/Task prefix, preserving 100% KV-Cache prefix stability.
    """

    def __init__(self, config: ContextBudgetConfig | None = None) -> None:
        self.config = config or ContextBudgetConfig()
        self.last_prompt_tokens: int = 0
        self.last_cached_tokens: int = 0
        self.turn_samples: list[dict[str, float | int]] = []
        self._last_advisory_step: int = -1000
        self._last_advisory_level: str = "NORMAL"

    @staticmethod
    def extract_cached_tokens(usage: dict[str, Any] | None) -> int:
        if not isinstance(usage, dict):
            return 0
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict) and prompt_details.get("cached_tokens") is not None:
            return max(0, int(prompt_details.get("cached_tokens") or 0))
        if usage.get("prompt_cache_hit_tokens") is not None:
            return max(0, int(usage.get("prompt_cache_hit_tokens") or 0))
        return 0

    def record_turn(
        self,
        usage: dict[str, Any] | None,
        *,
        step: int,
        cost_usd: float,
    ) -> None:
        if not isinstance(usage, dict):
            return
        prompt_tok = max(0, int(usage.get("prompt_tokens") or 0))
        comp_tok = max(0, int(usage.get("completion_tokens") or 0))
        cached_tok = self.extract_cached_tokens(usage)
        if prompt_tok > 0:
            self.last_prompt_tokens = prompt_tok
            self.last_cached_tokens = min(cached_tok, prompt_tok)
        self.turn_samples.append(
            {
                "step": int(step),
                "prompt_tokens": prompt_tok,
                "cached_tokens": min(cached_tok, prompt_tok) if prompt_tok > 0 else cached_tok,
                "completion_tokens": comp_tok,
                "cost_usd": round(float(cost_usd), 6),
            }
        )

    def snapshot(
        self,
        *,
        step: int,
        step_limit: int,
        cost_usd: float,
        cost_limit: float,
        total_prompt_tokens: int,
        total_cached_tokens: int,
        total_completion_tokens: int,
    ) -> BudgetSnapshot:
        steps_remaining = max(0, step_limit - step) if step_limit > 0 else None
        step_ratio = (step / step_limit) if step_limit > 0 else 0.0
        cost_ratio = (cost_usd / cost_limit) if cost_limit > 0 else 0.0
        window_tokens = max(1, self.config.context_window_tokens)
        window_ratio = self.last_prompt_tokens / window_tokens
        kv_cache_pct = (
            round((total_cached_tokens * 100.0) / total_prompt_tokens, 2)
            if total_prompt_tokens > 0
            else 0.0
        )

        triggers: list[str] = []
        critical = False
        if step_limit > 0 and step_ratio >= self.config.warn_step_ratio:
            triggers.append(f"steps={step}/{step_limit}")
            if step_ratio >= self.config.critical_ratio or (steps_remaining is not None and steps_remaining <= 1):
                critical = True
        if cost_limit > 0 and cost_ratio >= self.config.warn_cost_ratio:
            triggers.append(f"cost=${cost_usd:.4f}/${cost_limit:.4f}")
            if cost_ratio >= self.config.critical_ratio:
                critical = True
        if window_ratio >= self.config.warn_window_ratio:
            triggers.append(f"context={self.last_prompt_tokens}/{window_tokens} ({window_ratio * 100:.1f}%)")
            if window_ratio >= self.config.critical_ratio:
                critical = True

        pressure: Literal["NORMAL", "WARNING", "CRITICAL"] = (
            "CRITICAL" if critical else ("WARNING" if triggers else "NORMAL")
        )
        return BudgetSnapshot(
            step=step,
            step_limit=step_limit,
            steps_remaining=steps_remaining,
            cost_usd=round(float(cost_usd), 6),
            cost_limit=round(float(cost_limit), 6),
            cost_burn_pct=round(cost_ratio * 100.0, 2) if cost_limit > 0 else 0.0,
            total_prompt_tokens=total_prompt_tokens,
            total_cached_tokens=total_cached_tokens,
            total_completion_tokens=total_completion_tokens,
            last_prompt_tokens=self.last_prompt_tokens,
            context_window_tokens=window_tokens,
            window_fill_pct=round(window_ratio * 100.0, 2),
            kv_cache_hit_pct=kv_cache_pct,
            pressure_level=pressure,
            advisory_triggers=triggers,
        )

    def maybe_render_advisory(self, snap: BudgetSnapshot) -> str:
        """Return a concise tail advisory when crossing warning/critical thresholds (with cooldown)."""
        if not self.config.enabled or snap.pressure_level == "NORMAL":
            return ""
        escalated = snap.pressure_level == "CRITICAL" and self._last_advisory_level != "CRITICAL"
        if not escalated and (snap.step - self._last_advisory_step) < self.config.advisory_cooldown_steps:
            return ""

        self._last_advisory_step = snap.step
        self._last_advisory_level = snap.pressure_level
        triggers = ", ".join(snap.advisory_triggers)
        guidance = (
            "Final turns remaining: stop exploratory commands, verify targeted tests immediately, and submit your patch."
            if snap.pressure_level == "CRITICAL"
            else "Approaching budget limit: focus strictly on fixing root cause, running targeted tests, and preparing final submission."
        )
        return (
            f"[BUDGET ADVISORY: {snap.pressure_level}] ({triggers} | kv_cache={snap.kv_cache_hit_pct:.1f}%)\n"
            f"Guidance: {guidance}"
        )

    @staticmethod
    def format_status_report(snap: BudgetSnapshot) -> str:
        step_str = f"{snap.step}/{snap.step_limit}" if snap.step_limit > 0 else str(snap.step)
        cost_str = f"${snap.cost_usd:.5f}/${snap.cost_limit:.2f} ({snap.cost_burn_pct:.1f}%)" if snap.cost_limit > 0 else f"${snap.cost_usd:.5f}"
        return (
            f"[PATCHCRAFT BUDGET STATUS: {snap.pressure_level}]\n"
            f"  Steps          : {step_str} (remaining={snap.steps_remaining if snap.steps_remaining is not None else 'unlimited'})\n"
            f"  Cost           : {cost_str}\n"
            f"  Context Window : {snap.last_prompt_tokens}/{snap.context_window_tokens} tokens ({snap.window_fill_pct:.1f}%)\n"
            f"  Tokens Total   : prompt={snap.total_prompt_tokens}, cached={snap.total_cached_tokens}, completion={snap.total_completion_tokens}\n"
            f"  KV-Cache Hit   : {snap.kv_cache_hit_pct:.2f}%"
        )

    def export_state(self) -> dict[str, Any]:
        return {
            "last_prompt_tokens": self.last_prompt_tokens,
            "last_cached_tokens": self.last_cached_tokens,
            "last_advisory_step": self._last_advisory_step,
            "last_advisory_level": self._last_advisory_level,
            "turn_samples": list(self.turn_samples[-64:]),
        }

    def restore_state(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        self.last_prompt_tokens = int(state.get("last_prompt_tokens") or 0)
        self.last_cached_tokens = int(state.get("last_cached_tokens") or 0)
        self._last_advisory_step = int(state.get("last_advisory_step") or -1000)
        self._last_advisory_level = str(state.get("last_advisory_level") or "NORMAL")
        raw_samples = state.get("turn_samples")
        if isinstance(raw_samples, list):
            self.turn_samples = [s for s in raw_samples if isinstance(s, dict)]
