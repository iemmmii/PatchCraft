from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PlanStepKind = Literal["INVESTIGATE", "EDIT", "VERIFY", "REVIEW"]
PlanStepStatus = Literal["PENDING", "IN_PROGRESS", "DONE", "SKIPPED"]


class PlanStep(BaseModel):
    step_id: str
    kind: PlanStepKind = "EDIT"
    title: str
    status: PlanStepStatus = "PENDING"
    evidence: str = ""


class ExecutionPlan(BaseModel):
    hypothesis: str = ""
    target_files: list[str] = Field(default_factory=list)
    verification_command: str = ""
    steps: list[PlanStep] = Field(default_factory=list)


class PatchPlanManager:
    """KV-Cache-safe structured execution plan manager with scope-drift verification.

    Stores root-cause hypothesis, explicit planned target files, target verification command,
    and typed steps inside CheckpointState.context_state so plans survive stateless worker
    resume and Time-Travel forks without mutating the immutable System/Task prefix.
    """

    def __init__(self) -> None:
        self.plan: ExecutionPlan | None = None

    @staticmethod
    def _normalize_path(raw: str) -> str:
        return raw.strip().replace("\\", "/").lstrip("./")

    def set_plan(
        self,
        *,
        hypothesis: str = "",
        target_files: list[str] | None = None,
        verification_command: str = "",
        steps: list[dict[str, Any] | PlanStep] | None = None,
    ) -> ExecutionPlan:
        norm_targets: list[str] = []
        for f in target_files or []:
            clean = self._normalize_path(str(f))
            if clean and clean not in norm_targets:
                norm_targets.append(clean)

        parsed_steps: list[PlanStep] = []
        for idx, item in enumerate(steps or [], start=1):
            if isinstance(item, PlanStep):
                parsed_steps.append(item)
            elif isinstance(item, dict):
                sid = str(item.get("step_id") or item.get("id") or f"s{idx}")
                raw_kind = str(item.get("kind", "EDIT")).upper()
                kind: PlanStepKind = raw_kind if raw_kind in ("INVESTIGATE", "EDIT", "VERIFY", "REVIEW") else "EDIT"  # type: ignore[assignment]
                raw_st = str(item.get("status", "PENDING")).upper()
                status: PlanStepStatus = raw_st if raw_st in ("PENDING", "IN_PROGRESS", "DONE", "SKIPPED") else "PENDING"  # type: ignore[assignment]
                parsed_steps.append(
                    PlanStep(
                        step_id=sid,
                        kind=kind,
                        title=str(item.get("title") or item.get("description") or f"Step {idx}"),
                        status=status,
                        evidence=str(item.get("evidence") or ""),
                    )
                )

        self.plan = ExecutionPlan(
            hypothesis=hypothesis.strip(),
            target_files=norm_targets,
            verification_command=verification_command.strip(),
            steps=parsed_steps,
        )
        return self.plan

    def update_step(self, step_id: str, status: str, *, evidence: str = "") -> PlanStep:
        if self.plan is None:
            raise ValueError("No active execution plan; initialize with `patchcraft-plan set {...}` first.")
        norm_st = status.strip().upper()
        if norm_st not in ("PENDING", "IN_PROGRESS", "DONE", "SKIPPED"):
            raise ValueError(f"Invalid plan step status '{status}'; use PENDING|IN_PROGRESS|DONE|SKIPPED.")
        for step in self.plan.steps:
            if step.step_id == step_id:
                step.status = norm_st  # type: ignore[assignment]
                if evidence:
                    step.evidence = evidence.strip()
                return step
        raise KeyError(f"Plan step '{step_id}' not found.")

    def check_drift(self, actual_touched_files: list[str]) -> dict[str, Any]:
        actual_norm = sorted({self._normalize_path(f) for f in actual_touched_files if f and f.strip()})
        if self.plan is None:
            return {
                "has_plan": False,
                "planned_files": [],
                "actual_files": actual_norm,
                "unplanned_files": [],
                "untouched_planned_files": [],
                "completed_steps": 0,
                "total_steps": 0,
                "has_drift": False,
            }
        planned = list(self.plan.target_files)
        planned_set = set(planned)
        actual_set = set(actual_norm)
        unplanned = sorted(actual_set - planned_set) if planned_set else []
        untouched = sorted(planned_set - actual_set)
        done_cnt = sum(1 for s in self.plan.steps if s.status in ("DONE", "SKIPPED"))
        return {
            "has_plan": True,
            "planned_files": planned,
            "actual_files": actual_norm,
            "unplanned_files": unplanned,
            "untouched_planned_files": untouched,
            "completed_steps": done_cnt,
            "total_steps": len(self.plan.steps),
            "has_drift": bool(unplanned),
        }

    def format_plan(self) -> str:
        if self.plan is None:
            return "[EXECUTION PLAN] No active plan yet. Create one with `patchcraft-plan set {...}`."
        done = sum(1 for s in self.plan.steps if s.status == "DONE")
        lines = [f"[EXECUTION PLAN] ({done}/{len(self.plan.steps)} steps DONE)"]
        if self.plan.hypothesis:
            lines.append(f"  Hypothesis   : {self.plan.hypothesis}")
        if self.plan.target_files:
            lines.append(f"  Target Files : {', '.join(self.plan.target_files)}")
        if self.plan.verification_command:
            lines.append(f"  Verify Cmd   : {self.plan.verification_command}")
        for step in self.plan.steps:
            ev = f" — {step.evidence}" if step.evidence else ""
            lines.append(f"  - [{step.status}] ({step.step_id}/{step.kind}) {step.title}{ev}")
        return "\n".join(lines)

    def format_drift_report(self, actual_touched_files: list[str]) -> str:
        report = self.check_drift(actual_touched_files)
        if not report["has_plan"]:
            return "[PLAN CHECK] No active plan registered; cannot compute scope drift."
        status = "SCOPE DRIFT WARNING" if report["has_drift"] else "ALIGNED"
        lines = [
            f"[PLAN CHECK: {status}] steps={report['completed_steps']}/{report['total_steps']}",
            f"  Planned Files   : {', '.join(report['planned_files']) or '(unspecified)'}",
            f"  Actual Modified : {', '.join(report['actual_files']) or '(none)'}",
        ]
        if report["unplanned_files"]:
            lines.append(f"  Unplanned Edits : {', '.join(report['unplanned_files'])} (review for unintended scope creep!)")
        if report["untouched_planned_files"]:
            lines.append(f"  Pending Targets : {', '.join(report['untouched_planned_files'])}")
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return self.plan.model_dump(mode="json") if self.plan is not None else {}

    def restore_state(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or not state:
            self.plan = None
            return
        self.plan = ExecutionPlan.model_validate(state)
