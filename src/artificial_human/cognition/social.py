"""Social cognition: multi-agent perspective tracking, false-belief separation & action prediction.

Models external agents strictly from observed actions and visibility events in RAM.
Enables explicit computational Theory-of-Mind (goal inference & belief divergence)
without delegating social state solely to an LLM prompt.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AgentMentalModel:
    """Bounded in-memory model of an external agent's beliefs, goals & cooperativeness."""

    agent_id: str
    beliefs: dict[str, str] = field(default_factory=dict)
    goal_posteriors: dict[str, float] = field(default_factory=dict)
    recent_actions: deque[int] = field(default_factory=lambda: deque(maxlen=32))
    cooperativeness: float = 0.5
    last_position: float = 0.0
    observation_count: int = 0
    predictions_made: int = 0
    predictions_correct: int = 0

    def as_dict(self) -> dict[str, Any]:
        acc = (
            round(self.predictions_correct / self.predictions_made, 4)
            if self.predictions_made
            else 0.0
        )
        return {
            "agent_id": self.agent_id,
            "beliefs": dict(self.beliefs),
            "goal_posteriors": {k: round(v, 4) for k, v in self.goal_posteriors.items()},
            "cooperativeness": round(self.cooperativeness, 4),
            "last_position": round(self.last_position, 4),
            "observation_count": self.observation_count,
            "prediction_accuracy": acc,
        }


class SocialCognitionEngine:
    """Explicit Bayesian-style intention inference, perspective separation & social prediction."""

    def __init__(self, *, max_agents: int = 32) -> None:
        self.max_agents = max(1, max_agents)
        self._world_facts: dict[str, str] = {}
        self._agents: dict[str, AgentMentalModel] = {}

    def _get_or_create(self, agent_id: str) -> AgentMentalModel:
        aid = agent_id.strip()
        if not aid:
            raise ValueError("agent_id cannot be empty")
        if aid not in self._agents:
            if len(self._agents) >= self.max_agents:
                oldest = next(iter(self._agents))
                self._agents.pop(oldest)
            self._agents[aid] = AgentMentalModel(agent_id=aid)
        return self._agents[aid]

    def update_world_fact(
        self,
        key: str,
        value: str,
        *,
        witnessed_by: tuple[str, ...] = (),
    ) -> None:
        """Update objective world state and selectively update only observing agents' beliefs.

        Supports computational false-belief tracking (Sally-Anne paradigm): agents not in
        ``witnessed_by`` retain their previous belief about ``key`` rather than silently
        receiving omniscient knowledge.
        """
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key:
            raise ValueError("fact key must be non-empty")
        self._world_facts[clean_key] = clean_val
        for agent_id in witnessed_by:
            model = self._get_or_create(agent_id)
            model.beliefs[clean_key] = clean_val

    def infer_false_belief_divergence(self, agent_id: str, key: str) -> dict[str, Any]:
        """Compare true world value vs agent's attributed belief for perspective-taking."""
        model = self._get_or_create(agent_id)
        truth = self._world_facts.get(key)
        believed = model.beliefs.get(key)
        return {
            "agent_id": agent_id,
            "fact_key": key,
            "true_value": truth,
            "agent_believed_value": believed,
            "has_false_belief": truth is not None and believed is not None and truth != believed,
        }

    def observe_agent_action(
        self,
        *,
        agent_id: str,
        position: float,
        action: int,
        candidate_goals: dict[str, float],
        cooperative: bool | None = None,
    ) -> AgentMentalModel:
        """Update goal posteriors & action-prediction calibration from one observed step."""
        model = self._get_or_create(agent_id)
        if not candidate_goals:
            raise ValueError("candidate_goals cannot be empty")

        if model.observation_count > 0:
            predicted_action, _ = self.predict_next_action(agent_id, candidate_goals)
            model.predictions_made += 1
            if predicted_action == action:
                model.predictions_correct += 1

        # Initialize uniform prior over supplied candidate goals if unset.
        if set(model.goal_posteriors) != set(candidate_goals):
            uniform = 1.0 / len(candidate_goals)
            model.goal_posteriors = {k: uniform for k in candidate_goals}

        # Bayesian likelihood update: actions pointing toward goal_pos have high likelihood.
        unnorm: dict[str, float] = {}
        for goal_name, goal_pos in candidate_goals.items():
            direction = goal_pos - position
            expected = 1 if direction > 0.05 else (-1 if direction < -0.05 else 0)
            likelihood = 0.85 if action == expected else (0.12 if abs(action - expected) == 1 else 0.03)
            unnorm[goal_name] = model.goal_posteriors[goal_name] * likelihood
        total = sum(unnorm.values()) or 1.0
        model.goal_posteriors = {k: v / total for k, v in unnorm.items()}

        model.last_position = float(position)
        model.recent_actions.append(int(action))
        model.observation_count += 1
        if cooperative is not None:
            target = 1.0 if cooperative else 0.0
            model.cooperativeness = max(0.0, min(1.0, model.cooperativeness + 0.2 * (target - model.cooperativeness)))
        return model

    def predict_next_action(
        self,
        agent_id: str,
        candidate_goals: dict[str, float],
    ) -> tuple[int, float]:
        """Predict an agent's likely next discrete action {-1, 0, +1} & confidence."""
        model = self._get_or_create(agent_id)
        if not candidate_goals:
            return 0, 0.0
        if not model.goal_posteriors:
            return 0, round(1.0 / max(1, len(candidate_goals)), 4)
        top_goal = max(model.goal_posteriors, key=lambda g: model.goal_posteriors[g])
        top_prob = model.goal_posteriors[top_goal]
        target_pos = candidate_goals.get(top_goal, model.last_position)
        diff = target_pos - model.last_position
        action = 1 if diff > 0.05 else (-1 if diff < -0.05 else 0)
        return action, round(float(top_prob), 4)

    def recommend_interaction_stance(self, agent_id: str) -> str:
        """Select cooperative, cautious, or exploratory social coordination posture."""
        model = self._get_or_create(agent_id)
        if model.cooperativeness >= 0.65:
            return "cooperative"
        if model.cooperativeness <= 0.35:
            return "cautious"
        return "observational"

    def snapshot(self) -> dict[str, Any]:
        total_preds = sum(a.predictions_made for a in self._agents.values())
        correct_preds = sum(a.predictions_correct for a in self._agents.values())
        return {
            "tracked_agents": len(self._agents),
            "social_prediction_accuracy": round(correct_preds / total_preds, 4) if total_preds else 0.0,
            "agents": {aid: model.as_dict() for aid, model in self._agents.items()},
        }
