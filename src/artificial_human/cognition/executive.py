from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from artificial_human.brain.planner import GoalPlan, Planner


@dataclass(frozen=True, slots=True)
class ExecutiveState:
    goal: str
    plan: GoalPlan
    approval_required: bool


@dataclass(frozen=True, slots=True)
class ExecutiveTask:
    task_id: str
    goal: str
    steps: tuple[str, ...]
    current_step: int = 0
    retries: int = 0
    status: str = "active"  # active | blocked | completed | failed


@dataclass(frozen=True, slots=True)
class InhibitionDecision:
    proposed_action: str
    permitted: bool
    selected_action: str
    reason: str


@dataclass(frozen=True, slots=True)
class ResourceAllocation:
    attention_share: float
    working_memory_slots: int
    exploration_share: float
    consolidation_share: float
    mode: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutiveControlSystem:
    """Coordinates goal decomposition, inhibition, task switching, resource allocation & recovery."""

    def __init__(self, planner: Planner | None = None, *, switch_cooldown: int = 2) -> None:
        self.planner = planner or Planner()
        self.switch_cooldown = max(0, switch_cooldown)
        self._active_task: ExecutiveTask | None = None
        self._suspended_stack: deque[ExecutiveTask] = deque(maxlen=16)
        self._switch_count = 0
        self._steps_since_switch = switch_cooldown
        self._inhibitions = 0
        self._replans = 0

    def prepare(self, goal: str) -> ExecutiveState:
        plan = self.planner.plan(goal)
        return ExecutiveState(
            goal=goal,
            plan=plan,
            approval_required=any(step.requires_approval for step in plan.steps),
        )

    def start_task(self, task_id: str, goal: str, steps: tuple[str, ...] = ()) -> ExecutiveTask:
        """Activate a multi-step task, decomposing from Planner if steps are omitted."""
        resolved_steps = steps or tuple(s.description for s in self.planner.plan(goal).steps)
        task = ExecutiveTask(task_id=task_id.strip(), goal=goal.strip(), steps=resolved_steps)
        if self._active_task is not None and self._active_task.status == "active":
            self._suspended_stack.append(self._active_task)
            self._switch_count += 1
        self._steps_since_switch = 0
        self._active_task = task
        return task

    def switch_task(self, new_task_id: str, goal: str, steps: tuple[str, ...], *, urgent: bool = False) -> tuple[bool, str]:
        """Switch active task while suppressing rapid thrashing unless urgent."""
        if self._active_task is not None and not urgent and self._steps_since_switch < self.switch_cooldown:
            return False, "Task switch inhibited by hysteresis cooldown to prevent thrashing."
        self.start_task(new_task_id, goal, steps)
        return True, f"Switched active focus to {new_task_id} (switch_count={self._switch_count})."

    def record_step_outcome(self, *, success: bool, recovery_steps: tuple[str, ...] = ()) -> ExecutiveTask | None:
        """Advance multi-step execution or trigger mistake recovery / replanning."""
        task = self._active_task
        if task is None:
            return None
        self._steps_since_switch += 1
        if success:
            nxt = task.current_step + 1
            if nxt >= len(task.steps):
                done = ExecutiveTask(
                    task_id=task.task_id,
                    goal=task.goal,
                    steps=task.steps,
                    current_step=len(task.steps),
                    retries=task.retries,
                    status="completed",
                )
                self._active_task = self._suspended_stack.pop() if self._suspended_stack else done
                return done
            updated = ExecutiveTask(
                task_id=task.task_id,
                goal=task.goal,
                steps=task.steps,
                current_step=nxt,
                retries=task.retries,
                status="active",
            )
            self._active_task = updated
            return updated

        # Replan / recover on failure up to bounded retries.
        self._replans += 1
        if task.retries >= 2:
            failed = ExecutiveTask(
                task_id=task.task_id,
                goal=task.goal,
                steps=task.steps,
                current_step=task.current_step,
                retries=task.retries + 1,
                status="failed",
            )
            self._active_task = failed
            return failed
        inserted = recovery_steps or (f"Verify & recover: {task.steps[task.current_step]}",)
        new_steps = task.steps[: task.current_step] + inserted + task.steps[task.current_step :]
        recovered = ExecutiveTask(
            task_id=task.task_id,
            goal=task.goal,
            steps=new_steps,
            current_step=task.current_step,
            retries=task.retries + 1,
            status="active",
        )
        self._active_task = recovered
        return recovered

    def check_inhibition(
        self,
        proposed_action: str,
        *,
        confidence: float,
        caution_bias: float = 0.2,
        safety_risk: bool = False,
        should_abstain: bool = False,
    ) -> InhibitionDecision:
        """Inhibit risky, impulsive, or overly uncertain actions before execution."""
        if safety_risk:
            self._inhibitions += 1
            return InhibitionDecision(proposed_action, False, "hold", "Inhibited by safety boundary.")
        if should_abstain or confidence < max(0.15, 0.45 * caution_bias):
            self._inhibitions += 1
            return InhibitionDecision(
                proposed_action,
                False,
                "verify",
                f"Inhibited low-confidence action ({confidence:.2f}) under caution ({caution_bias:.2f}).",
            )
        return InhibitionDecision(proposed_action, True, proposed_action, "Approved by executive gate.")

    def allocate_resources(self, *, recovery_need: float = 0.0, task_complexity: float = 0.5) -> ResourceAllocation:
        """Allocate bounded cognitive capacity across attention, working memory, exploration & sleep."""
        rec = min(1.0, max(0.0, recovery_need))
        comp = min(1.0, max(0.0, task_complexity))
        consolidation = round(0.1 + 0.65 * rec, 4)
        exploration = round(max(0.05, 0.35 * (1.0 - rec) * (1.0 - 0.5 * comp)), 4)
        attention = round(max(0.2, 1.0 - consolidation - 0.5 * exploration), 4)
        wm_slots = 4 if rec >= 0.7 else (7 if comp >= 0.6 else 5)
        mode = "consolidate" if rec >= 0.7 else ("focus" if comp >= 0.6 else "explore")
        return ResourceAllocation(
            attention_share=attention,
            working_memory_slots=wm_slots,
            exploration_share=exploration,
            consolidation_share=consolidation,
            mode=mode,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_task": asdict(self._active_task) if self._active_task else None,
            "suspended_tasks": len(self._suspended_stack),
            "switch_count": self._switch_count,
            "inhibitions": self._inhibitions,
            "replans": self._replans,
        }
