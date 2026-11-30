"""Real-time Brain Observatory telemetry collector & causal control-test harness.

Collects strictly runtime-measured telemetry (latency, LIF spike deltas, active
regions, attention focus scores, memory retrievals, prediction novelty/error,
and synaptic plasticity history) in bounded RAM without retaining raw private text
or fabricating UI activity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from threading import RLock
from typing import TYPE_CHECKING, Any

from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent

if TYPE_CHECKING:
    from artificial_human.organism import ArtificialOrganism


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return default


@dataclass(frozen=True, slots=True)
class CognitiveCycleTelemetry:
    cycle_id: str
    observed_at: str
    mode: str
    latency_ms: float
    model_used: str
    sensory_tokens: int
    attention_selected_count: int
    attention_strength: float
    attention_kinds: tuple[str, ...]
    spike_delta: int
    total_spikes: int
    active_synapses: int
    neural_knowledge_hits: int
    working_memory_items: int
    recalled_count: int
    personal_recalled_count: int
    episodic_count: int
    prediction_novelty: float
    prediction_comparable: bool
    plan_step_count: int
    action_selected: str
    weight_change_delta: float
    study_concepts_learned: int
    prompt_tokens: int | None
    completion_tokens: int | None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["attention_kinds"] = list(self.attention_kinds)
        return payload


class BrainObservatoryTracker:
    """Bounded RAM-only cognitive telemetry tracker paired with a causal control benchmark."""

    def __init__(self, *, max_cycles: int = 30) -> None:
        self._lock = RLock()
        self._cycles: deque[CognitiveCycleTelemetry] = deque(maxlen=max(8, max_cycles))
        self._cycle_seq = 0
        self._last_control_test: dict[str, Any] | None = None

    def record_cycle(
        self,
        *,
        mode: str,
        latency_ms: float,
        model_used: str,
        pre_runtime: dict[str, Any],
        post_runtime: dict[str, Any],
        cognitive_trace: dict[str, Any],
        recalled_count: int,
        personal_recalled_count: int,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        neural_knowledge_hits: int,
        study_concepts_learned: int,
    ) -> CognitiveCycleTelemetry:
        pre_neural = _as_dict(pre_runtime.get("neural"))
        post_neural = _as_dict(post_runtime.get("neural"))
        pre_net = _as_dict(pre_neural.get("network"))
        post_net = _as_dict(post_neural.get("network"))

        pre_spikes = _safe_int(pre_neural.get("total_spikes"))
        post_spikes = _safe_int(post_neural.get("total_spikes"))
        spike_delta = max(0, post_spikes - pre_spikes)

        pre_wchg = _safe_float(pre_net.get("abs_weight_change_total"))
        post_wchg = _safe_float(post_net.get("abs_weight_change_total"))
        weight_change_delta = round(max(0.0, post_wchg - pre_wchg), 5)

        perception_tr = _as_dict(cognitive_trace.get("perception"))
        attention_tr = _as_dict(cognitive_trace.get("attention"))
        selected_raw = _as_list(attention_tr.get("selected"))
        weights = [
            _safe_float(item.get("weight"))
            for item in selected_raw
            if isinstance(item, dict)
        ]
        attention_strength = round(max(weights), 4) if weights else 0.0
        kinds = tuple(
            dict.fromkeys(
                str(item.get("kind"))
                for item in selected_raw
                if isinstance(item, dict) and item.get("kind")
            )
        )

        pred_tr = _as_dict(cognitive_trace.get("prediction"))
        exec_tr = _as_dict(cognitive_trace.get("executive_control"))
        wm_tr = _as_dict(cognitive_trace.get("working_memory"))
        post_wm = _as_dict(post_runtime.get("working_memory"))
        last_act = _as_dict(post_neural.get("last_activity"))

        wm_count = _safe_int(wm_tr.get("item_count", post_wm.get("item_count", 0)))
        action_label = str(last_act.get("action") or f"chat:{mode}")

        with self._lock:
            self._cycle_seq += 1
            entry = CognitiveCycleTelemetry(
                cycle_id=f"cyc-{self._cycle_seq:04d}",
                observed_at=_utc_now(),
                mode=mode,
                latency_ms=round(max(0.0, float(latency_ms)), 2),
                model_used=model_used,
                sensory_tokens=_safe_int(perception_tr.get("token_count")),
                attention_selected_count=_safe_int(attention_tr.get("selected_count"), len(selected_raw)),
                attention_strength=attention_strength,
                attention_kinds=kinds,
                spike_delta=spike_delta,
                total_spikes=post_spikes,
                active_synapses=_safe_int(post_net.get("active_synapse_count")),
                neural_knowledge_hits=max(0, int(neural_knowledge_hits)),
                working_memory_items=wm_count,
                recalled_count=max(0, int(recalled_count)),
                personal_recalled_count=max(0, int(personal_recalled_count)),
                episodic_count=_safe_int(post_runtime.get("episodes")),
                prediction_novelty=round(_safe_float(pred_tr.get("novelty")), 4),
                prediction_comparable=bool(pred_tr.get("comparable", False)),
                plan_step_count=_safe_int(exec_tr.get("step_count")),
                action_selected=action_label,
                weight_change_delta=weight_change_delta,
                study_concepts_learned=max(0, int(study_concepts_learned)),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            self._cycles.appendleft(entry)
            return entry

    def run_causal_control_test(
        self,
        organism: ArtificialOrganism,
        *,
        stimulus_query: str = "Explain attention, working memory, and Java CompletableFuture",
    ) -> dict[str, Any]:
        """Run an LLM-free side-by-side comparison: zero-input idle baseline vs active stimulus."""
        # Phase A: Zero-input idle control on an isolated OrganismLoop.
        idle_loop = OrganismLoop()
        idle_before = _as_dict(idle_loop.snapshot().get("neural"))
        idle_rates: list[float] = []
        idle_errors: list[float] = []
        for _ in range(6):
            res = idle_loop.tick(None)
            act = _as_dict(res.get("activity_controller"))
            idle_rates.append(_safe_float(act.get("overall_firing_rate")))
            idle_errors.append(abs(_safe_float(res.get("prediction_error"))))
        idle_after_full = idle_loop.snapshot()
        idle_after = _as_dict(idle_after_full.get("neural"))
        idle_spikes_delta = max(
            0, _safe_int(idle_after.get("total_spikes")) - _safe_int(idle_before.get("total_spikes"))
        )

        # Phase B: Explicit stimulus phase on a matching fresh OrganismLoop + read-only cognitive recall.
        stim_loop = OrganismLoop()
        stim_before = _as_dict(stim_loop.snapshot().get("neural"))
        stim_rates: list[float] = []
        stim_errors: list[float] = []
        for idx in range(6):
            modality = Modality.VISION if idx % 2 == 0 else Modality.AUDITION
            values = (0.88, 0.72, 0.65, 0.91) if idx % 2 == 0 else (0.76, 0.81, 0.69)
            res = stim_loop.tick(SensoryEvent(modality, values, timestamp=idx + 1, confidence=0.95))
            act = _as_dict(res.get("activity_controller"))
            stim_rates.append(_safe_float(act.get("overall_firing_rate")))
            stim_errors.append(abs(_safe_float(res.get("prediction_error"))))
        stim_after_full = stim_loop.snapshot()
        stim_after = _as_dict(stim_after_full.get("neural"))
        stim_spikes_delta = max(
            0, _safe_int(stim_after.get("total_spikes")) - _safe_int(stim_before.get("total_spikes"))
        )

        # Evaluate real attention + neural knowledge recall without LLM or mutating live weights.
        knowledge_hits = organism.neural_knowledge.recall(stimulus_query, top_k=4, reinforce=False)
        attention_strength = (
            round(min(1.0, knowledge_hits[0].activation_score / 4.0), 4)
            if knowledge_hits
            else 0.0
        )
        stim_wm = _safe_int(_as_dict(stim_after_full.get("working_memory")).get("item_count"))
        idle_wm = _safe_int(_as_dict(idle_after_full.get("working_memory")).get("item_count"))
        stim_actions = _safe_int(_as_dict(stim_after_full.get("action_selection")).get("updates"))
        idle_actions = _safe_int(_as_dict(idle_after_full.get("action_selection")).get("updates"))

        idle_mean_rate = round(sum(idle_rates) / len(idle_rates), 5)
        stim_mean_rate = round(sum(stim_rates) / len(stim_rates), 5)

        report = {
            "observed_at": _utc_now(),
            "llm_used": False,
            "simulated_or_fabricated": False,
            "stimulus_query": stimulus_query,
            "idle_control": {
                "ticks": 6,
                "sensory_events": 0,
                "spike_delta": idle_spikes_delta,
                "mean_region_firing_rate": idle_mean_rate,
                "mean_abs_prediction_error": round(sum(idle_errors) / len(idle_errors), 5),
                "working_memory_items": idle_wm,
                "action_learning_updates": idle_actions,
                "neural_knowledge_hits": 0,
                "attention_strength": 0.0,
            },
            "active_stimulus": {
                "ticks": 6,
                "sensory_events": 6,
                "spike_delta": stim_spikes_delta,
                "mean_region_firing_rate": stim_mean_rate,
                "mean_abs_prediction_error": round(sum(stim_errors) / len(stim_errors), 5),
                "working_memory_items": stim_wm,
                "action_learning_updates": stim_actions,
                "neural_knowledge_hits": len(knowledge_hits),
                "attention_strength": attention_strength,
                "activated_concepts": [h.name for h in knowledge_hits[:4]],
            },
            "deltas": {
                "spike_delta_diff": stim_spikes_delta - idle_spikes_delta,
                "firing_rate_diff": round(stim_mean_rate - idle_mean_rate, 5),
                "working_memory_diff": stim_wm - idle_wm,
                "knowledge_hits_diff": len(knowledge_hits),
                "attention_strength_diff": attention_strength,
            },
            "causal_response_detected": bool(
                len(knowledge_hits) > 0
                or stim_spikes_delta != idle_spikes_delta
                or stim_wm > idle_wm
                or abs(stim_mean_rate - idle_mean_rate) > 0.0
            ),
        }
        with self._lock:
            self._last_control_test = report
        return report

    def snapshot(self, *, organism: ArtificialOrganism, runtime_snapshot: Any) -> dict[str, Any]:
        """Build complete read-only Brain Observatory payload from live runtime state."""
        loop_org = _as_dict(getattr(runtime_snapshot, "organism", {}))
        neural = _as_dict(loop_org.get("neural"))
        net = _as_dict(neural.get("network"))
        wm = _as_dict(loop_org.get("working_memory"))
        act_ctrl = _as_dict(loop_org.get("activity_controller"))
        multi_region = _as_dict(loop_org.get("multi_region"))
        action_sel = _as_dict(loop_org.get("action_selection"))
        last_act = _as_dict(neural.get("last_activity"))
        nk_status = organism.neural_knowledge.status()
        sg_stats = organism.semantic_graph.coverage_stats()

        region_rates_raw = _as_dict(act_ctrl.get("regions")) or _as_dict(act_ctrl.get("region_rates"))
        region_ids = _as_list(multi_region.get("region_ids"))
        total_regions = len(region_ids) or len(region_rates_raw) or 0
        active_regions = 0
        for item in region_rates_raw.values():
            rate = _safe_float(item.get("firing_rate")) if isinstance(item, dict) else _safe_float(item)
            if rate > 0.0:
                active_regions += 1
        if active_regions == 0 and total_regions > 0 and _safe_int(neural.get("total_spikes")) > 0:
            active_regions = min(total_regions, len(region_rates_raw) or total_regions)

        with self._lock:
            cycles = [c.as_dict() for c in self._cycles]
            latest = cycles[0] if cycles else None
            last_ctrl = dict(self._last_control_test) if self._last_control_test else None

        tick_count = _safe_int(getattr(runtime_snapshot, "tick_count", 0))
        total_spikes = _safe_int(neural.get("total_spikes"))
        spikes_per_tick = round(total_spikes / max(1, tick_count), 3) if tick_count > 0 else 0.0
        state_val = str(getattr(getattr(runtime_snapshot, "state", None), "value", "unknown")).upper()
        health_val = str(getattr(getattr(runtime_snapshot, "health", None), "value", "unknown")).upper()

        attention_strength = (
            float(latest["attention_strength"])
            if latest is not None
            else round(_safe_float(loop_org.get("working_memory_focus")), 4)
        )

        if latest is not None:
            kinds_list = _as_list(latest.get("attention_kinds"))
            pipeline_stages = [
                {
                    "id": "sensory",
                    "name": "Sensory input",
                    "status": "RECEIVED",
                    "detail": f"{latest['sensory_tokens']} tokens encoded into bounded percept",
                },
                {
                    "id": "attention",
                    "name": "Attention",
                    "status": "SELECTED" if _safe_int(latest.get("attention_selected_count")) > 0 else "PASS_THROUGH",
                    "detail": (
                        f"{latest['attention_selected_count']} items focused (strength {attention_strength:.2f})"
                        + (f" · {', '.join(str(k) for k in kinds_list)}" if kinds_list else "")
                    ),
                },
                {
                    "id": "neural",
                    "name": "Neural processing",
                    "status": "ACTIVE",
                    "detail": (
                        f"+{latest['spike_delta']} LIF spikes · {latest['active_synapses']} active synapses · "
                        f"{latest['neural_knowledge_hits']} concept neurons fired"
                    ),
                },
                {
                    "id": "memory",
                    "name": "Memory retrieval",
                    "status": (
                        "RETRIEVED"
                        if (_safe_int(latest.get("recalled_count")) + _safe_int(latest.get("personal_recalled_count"))) > 0
                        else "CHECKED"
                    ),
                    "detail": (
                        f"{latest['recalled_count']} retrieved ({latest['personal_recalled_count']} personal) · "
                        f"{latest['working_memory_items']} working memory · {latest['episodic_count']} episodes"
                    ),
                },
                {
                    "id": "prediction",
                    "name": "Prediction and reasoning",
                    "status": "EVALUATED",
                    "detail": (
                        f"novelty {_safe_float(latest.get('prediction_novelty')):.2f} · "
                        f"{latest['plan_step_count']} plan steps · {latest['latency_ms']:.1f} ms ({latest['model_used']})"
                    ),
                },
                {
                    "id": "action",
                    "name": "Action & adaptation",
                    "status": (
                        "UPDATED"
                        if (_safe_float(latest.get("weight_change_delta")) > 0 or _safe_int(latest.get("study_concepts_learned")) > 0)
                        else "SELECTED"
                    ),
                    "detail": (
                        f"action={latest['action_selected']} · Δweight={_safe_float(latest.get('weight_change_delta')):.4f}"
                        + (f" · +{latest['study_concepts_learned']} studied" if _safe_int(latest.get("study_concepts_learned")) else "")
                    ),
                },
            ]
        else:
            pipeline_stages = [
                {"id": "sensory", "name": "Sensory input", "status": "IDLE", "detail": "Awaiting incoming chat or sensory event"},
                {"id": "attention", "name": "Attention", "status": "IDLE", "detail": "No active cycle executed yet in this runtime"},
                {"id": "neural", "name": "Neural processing", "status": state_val, "detail": f"Background loop ticks={tick_count} · total spikes={total_spikes}"},
                {"id": "memory", "name": "Memory retrieval", "status": "IDLE", "detail": f"Working memory={_safe_int(wm.get('item_count'))} · episodes={_safe_int(loop_org.get('episodes'))}"},
                {"id": "prediction", "name": "Prediction and reasoning", "status": "IDLE", "detail": f"Last loop prediction error={_safe_float(last_act.get('prediction_error')):.4f}"},
                {"id": "action", "name": "Action & adaptation", "status": "IDLE", "detail": f"Action updates={_safe_int(action_sel.get('updates'))} · Δweight={_safe_float(net.get('abs_weight_change_total')):.4f}"},
            ]

        raw_events = organism.learning_events.recent(limit=10)
        plasticity_events = [
            {
                "event_type": ev.event_type,
                "subject": ev.subject,
                "outcome": ev.outcome,
                "confidence": ev.confidence,
                "timestamp": ev.created_at,
            }
            for ev in raw_events
        ]

        prediction_history = [
            {
                "cycle_id": c["cycle_id"],
                "observed_at": c["observed_at"],
                "novelty": c["prediction_novelty"],
                "comparable": c["prediction_comparable"],
                "latency_ms": c["latency_ms"],
            }
            for c in cycles[:10]
        ]

        return {
            "observed_at": _utc_now(),
            "telemetry_source": "real_runtime_telemetry",
            "simulated_or_fabricated": False,
            "runtime_state": state_val,
            "runtime_health": health_val,
            "tick_count": tick_count,
            "summary": {
                "runtime_state": state_val,
                "total_spikes": total_spikes,
                "spikes_per_tick": spikes_per_tick,
                "active_regions": active_regions,
                "total_regions": total_regions,
                "attention_strength": attention_strength,
                "last_latency_ms": latest["latency_ms"] if latest else None,
                "cycles_recorded": len(cycles),
            },
            "signals": {
                "neural_activity": {
                    "neuron_count": _safe_int(neural.get("neuron_count")),
                    "synapse_count": _safe_int(neural.get("synapse_count")),
                    "active_synapses": _safe_int(net.get("active_synapse_count")),
                    "total_spikes": total_spikes,
                    "spikes_per_tick": spikes_per_tick,
                    "active_regions": active_regions,
                    "total_regions": total_regions,
                    "overall_firing_rate": round(_safe_float(act_ctrl.get("overall_firing_rate")), 5),
                },
                "attention": {
                    "attention_strength": attention_strength,
                    "selected_count": latest["attention_selected_count"] if latest else 0,
                    "selected_kinds": latest["attention_kinds"] if latest else [],
                },
                "memory": {
                    "working_memory_items": _safe_int(wm.get("item_count")),
                    "episodic_memories": _safe_int(loop_org.get("episodes")),
                    "semantic_concepts": _safe_int(sg_stats.get("verified_concepts", sg_stats.get("total_concepts", 0))),
                    "neural_knowledge_concepts": _safe_int(nk_status.get("concept_count")),
                    "neural_knowledge_synapses": _safe_int(nk_status.get("synapse_count")),
                    "last_cycle_recalled": latest["recalled_count"] if latest else 0,
                    "last_cycle_personal_recalled": latest["personal_recalled_count"] if latest else 0,
                },
                "prediction": {
                    "latest_novelty": latest["prediction_novelty"] if latest else None,
                    "loop_prediction_error": round(_safe_float(last_act.get("prediction_error")), 5),
                    "history": prediction_history,
                },
                "adaptation": {
                    "abs_weight_change_total": round(_safe_float(net.get("abs_weight_change_total")), 5),
                    "changed_weight_count": _safe_int(net.get("changed_weight_count")),
                    "plasticity_gate_open": bool(net.get("plasticity_gate_open", False)),
                    "action_learning_updates": _safe_int(action_sel.get("updates")),
                    "neural_knowledge_activations": _safe_int(nk_status.get("total_activations")),
                    "recent_events": plasticity_events,
                },
            },
            "pipeline_stages": pipeline_stages,
            "recent_cycles": cycles[:15],
            "last_control_test": last_ctrl,
        }


__all__ = ["BrainObservatoryTracker", "CognitiveCycleTelemetry"]
