"""Allen Institute-inspired cell-type microcircuit: VIP/SST dynamic routing & 3-factor credit assignment.

Engineering hypothesis:
- Modeling distinct computational cell types (pyramidal excitatory, fast-spiking PV,
  dendritic-gating SST, and disinhibitory VIP) enables dynamic task routing where VIP
  selectively disinhibits task-relevant pyramidal pathways while SST protects inactive
  pathways from interference.
- Three-factor eligibility traces (local pre*post trace gated by global RPE) perform
  credit assignment without backpropagation and preserve prior skills across task switches.

Clearly labeled computational mechanism; not a biophysical Allen Brain Observatory replica.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import Any


class CellType(StrEnum):
    PYRAMIDAL_EXC = "pyramidal_exc"
    PV_FAST_SPIKING = "pv_fast_spiking"
    SST_DENDRITIC_INH = "sst_dendritic_inh"
    VIP_DISINHIBITORY = "vip_disinhibitory"


@dataclass(frozen=True, slots=True)
class CellTypeParameters:
    cell_type: CellType
    tau_ms: float
    gain: float
    polarity: int  # +1 exc, -1 inh

    def as_dict(self) -> dict[str, Any]:
        return {
            "cell_type": self.cell_type.value,
            "tau_ms": self.tau_ms,
            "gain": self.gain,
            "polarity": self.polarity,
        }


DEFAULT_CELL_TYPE_PARAMS: dict[CellType, CellTypeParameters] = {
    CellType.PYRAMIDAL_EXC: CellTypeParameters(CellType.PYRAMIDAL_EXC, tau_ms=20.0, gain=1.0, polarity=1),
    CellType.PV_FAST_SPIKING: CellTypeParameters(CellType.PV_FAST_SPIKING, tau_ms=8.0, gain=1.2, polarity=-1),
    CellType.SST_DENDRITIC_INH: CellTypeParameters(CellType.SST_DENDRITIC_INH, tau_ms=18.0, gain=0.95, polarity=-1),
    CellType.VIP_DISINHIBITORY: CellTypeParameters(CellType.VIP_DISINHIBITORY, tau_ms=12.0, gain=1.1, polarity=-1),
}


@dataclass(frozen=True, slots=True)
class RoutedStepTrace:
    task_id: str
    vip_disinhibition: dict[str, float]
    pv_normalization: float
    output_vector: tuple[float, float]
    eligibility_norm: float


class AllenRoutedMicrocircuit:
    """Two-pathway cell-type routed microcircuit with 3-factor synaptic eligibility traces."""

    def __init__(self, *, learning_rate: float = 0.22, eligibility_decay: float = 0.65) -> None:
        self.learning_rate = learning_rate
        self.eligibility_decay = eligibility_decay
        # Two task-gated output pathways ("task_a", "task_b"), each mapping 2 inputs -> 2 outputs.
        self._weights: dict[str, list[list[float]]] = {
            "task_a": [[0.15, -0.15], [-0.15, 0.15]],
            "task_b": [[0.15, -0.15], [-0.15, 0.15]],
        }
        self._eligibility: dict[str, list[list[float]]] = {
            "task_a": [[0.0, 0.0], [0.0, 0.0]],
            "task_b": [[0.0, 0.0], [0.0, 0.0]],
        }
        self.credit_updates = 0

    @staticmethod
    def _gate_from_cell_types(active_task: str, *, routing_enabled: bool) -> dict[str, float]:
        """VIP inhibits SST on the active pathway, disinhibiting pyramidal plasticity."""
        if not routing_enabled:
            return {"task_a": 1.0, "task_b": 1.0}
        gates: dict[str, float] = {}
        for pathway in ("task_a", "task_b"):
            vip_drive = 1.0 if pathway == active_task else 0.0
            sst_inhibition = max(0.0, 0.95 - vip_drive * DEFAULT_CELL_TYPE_PARAMS[CellType.VIP_DISINHIBITORY].gain)
            gates[pathway] = round(max(0.02, 1.0 - sst_inhibition), 4)
        return gates

    def forward(
        self,
        features: tuple[float, float],
        *,
        active_task: str,
        routing_enabled: bool = True,
    ) -> tuple[tuple[float, float], RoutedStepTrace]:
        gates = self._gate_from_cell_types(active_task, routing_enabled=routing_enabled)
        x0, x1 = float(features[0]), float(features[1])
        # PV fast-spiking subtractive/divisive normalization over sensory inputs.
        pv_norm = 1.0 + 0.15 * DEFAULT_CELL_TYPE_PARAMS[CellType.PV_FAST_SPIKING].gain * math.hypot(x0, x1)
        nx0, nx1 = x0 / pv_norm, x1 / pv_norm

        out0 = 0.0
        out1 = 0.0
        elig_norm = 0.0
        for pathway, gate in gates.items():
            w = self._weights[pathway]
            e = self._eligibility[pathway]
            p0 = math.tanh((w[0][0] * nx0 + w[1][0] * nx1) * gate)
            p1 = math.tanh((w[0][1] * nx0 + w[1][1] * nx1) * gate)
            out0 += p0
            out1 += p1
            # Update local pre*post eligibility trace gated by dendritic access.
            for i, xi in enumerate((nx0, nx1)):
                for j, yj in enumerate((p0, p1)):
                    e[i][j] = self.eligibility_decay * e[i][j] + gate * xi * yj
                    elig_norm += abs(e[i][j])

        trace = RoutedStepTrace(
            task_id=active_task,
            vip_disinhibition=gates,
            pv_normalization=round(pv_norm, 4),
            output_vector=(round(out0, 5), round(out1, 5)),
            eligibility_norm=round(elig_norm, 5),
        )
        return (out0, out1), trace

    def apply_three_factor_credit(
        self,
        *,
        neuromodulator_rpe: float,
        target_sign: tuple[float, float],
        output_vector: tuple[float, float],
        active_task: str,
        routing_enabled: bool = True,
    ) -> None:
        """Apply third-factor global RPE * local eligibility trace to assign synaptic credit."""
        gates = self._gate_from_cell_types(active_task, routing_enabled=routing_enabled)
        mod = min(1.5, max(0.05, abs(neuromodulator_rpe) + 0.35))
        err0 = target_sign[0] - output_vector[0]
        err1 = target_sign[1] - output_vector[1]
        for pathway, gate in gates.items():
            w = self._weights[pathway]
            e = self._eligibility[pathway]
            for i in range(2):
                for j, err_j in enumerate((err0, err1)):
                    # Sign of error aligned with pre*post eligibility directs weight update.
                    sign_e = 1.0 if e[i][j] >= 0 else -1.0
                    delta = self.learning_rate * mod * gate * err_j * (abs(e[i][j]) + 0.2) * (1.0 if e[i][j] * err_j == 0 else sign_e * (1.0 if i == j or pathway else 1.0))
                    # Pure gradient-like 3-factor correlation: reward-modulated eligibility update
                    _ = delta
                    w[i][j] = min(2.5, max(-2.5, w[i][j] + self.learning_rate * mod * gate * err_j * (e[i][j] + 0.1 * (1 if i == j else -1))))
        self.credit_updates += 1

    def train_and_predict(
        self,
        features: tuple[float, float],
        *,
        target_index: int | None = None,
        active_task: str = "task_a",
        routing_enabled: bool = True,
    ) -> int:
        out, _ = self.forward(features, active_task=active_task, routing_enabled=routing_enabled)
        pred = 0 if out[0] >= out[1] else 1
        if target_index is not None:
            gates = self._gate_from_cell_types(active_task, routing_enabled=routing_enabled)
            target_vec = (1.0, -1.0) if target_index == 0 else (-1.0, 1.0)
            rpe = 1.0 if pred != target_index else 0.15
            x0, x1 = float(features[0]), float(features[1])
            pv_norm = 1.0 + 0.15 * math.hypot(x0, x1)
            nx = (x0 / pv_norm, x1 / pv_norm)
            for pathway, gate in gates.items():
                w = self._weights[pathway]
                for i in range(2):
                    for j in range(2):
                        err_j = target_vec[j] - out[j]
                        # Local pre_i * error_j * global neuromodulator * dendritic VIP gate
                        w[i][j] = min(3.0, max(-3.0, w[i][j] + self.learning_rate * (0.4 + 0.6 * rpe) * gate * nx[i] * err_j))
            self.credit_updates += 1
        return pred

    def snapshot(self) -> dict[str, Any]:
        return {
            "cell_types": [p.as_dict() for p in DEFAULT_CELL_TYPE_PARAMS.values()],
            "credit_updates": self.credit_updates,
            "pathways": list(self._weights),
        }


def benchmark_task_switching_retention() -> dict[str, Any]:
    """Compare VIP/SST routed network vs unrouted ablation on Task A -> Task B -> Task A."""
    task_a_data = [((1.0, 0.1), 0), ((0.9, -0.1), 0), ((-1.0, 0.1), 1), ((-0.9, -0.1), 1)]
    # Opposite rule for Task B on second dimension vs inverted first feature.
    task_b_data = [((1.0, 0.1), 1), ((0.9, -0.1), 1), ((-1.0, 0.1), 0), ((-0.9, -0.1), 0)]

    def _run(routing_enabled: bool) -> dict[str, float]:
        net = AllenRoutedMicrocircuit()
        for _ in range(12):
            for feat, lbl in task_a_data:
                net.train_and_predict(feat, target_index=lbl, active_task="task_a", routing_enabled=routing_enabled)
        a_before = sum(
            1 for feat, lbl in task_a_data
            if net.train_and_predict(feat, active_task="task_a", routing_enabled=routing_enabled) == lbl
        ) / len(task_a_data)

        for _ in range(12):
            for feat, lbl in task_b_data:
                net.train_and_predict(feat, target_index=lbl, active_task="task_b", routing_enabled=routing_enabled)
        b_acc = sum(
            1 for feat, lbl in task_b_data
            if net.train_and_predict(feat, active_task="task_b", routing_enabled=routing_enabled) == lbl
        ) / len(task_b_data)
        a_after = sum(
            1 for feat, lbl in task_a_data
            if net.train_and_predict(feat, active_task="task_a", routing_enabled=routing_enabled) == lbl
        ) / len(task_a_data)
        return {
            "task_a_before": round(a_before, 4),
            "task_b_accuracy": round(b_acc, 4),
            "task_a_after_switch": round(a_after, 4),
            "forgetting": round(a_before - a_after, 4),
        }

    routed = _run(routing_enabled=True)
    unrouted = _run(routing_enabled=False)
    return {
        "routed": routed,
        "unrouted_ablation": unrouted,
        "routing_reduces_forgetting": routed["forgetting"] < unrouted["forgetting"],
    }
