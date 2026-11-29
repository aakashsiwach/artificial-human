from __future__ import annotations

from artificial_human.neural.distributed_brain import DistributedBrain, SleepStage
from artificial_human.neural.organism_loop import Modality, OrganismLoop, SensoryEvent


def test_organism_loop_advances_all_distributed_brain_systems() -> None:
    organism = OrganismLoop(distributed_brain=DistributedBrain(sleep_replay_consent=True))
    result = organism.tick(SensoryEvent(Modality.VISION, (0.2, 0.4, 0.1), 0, 0.9))
    distributed = result["distributed_brain"]
    assert distributed["sequence"] == 1
    assert set(distributed["cortical_mean_activity"]) == {
        "visual", "auditory", "somatosensory", "association", "prefrontal"
    }
    assert "LGN" in distributed["thalamic_gates"]
    assert distributed["hippocampal"]["label"] == "event-0"
    assert "basal_ganglia_prediction_error" in distributed["cerebellar"]
    sleep_result = organism.advance_sleep_stage(SleepStage.NREM3)
    assert sleep_result["stage"] == "nrem3"
    assert sleep_result["replayed"] == 1
    snapshot = organism.snapshot()["distributed_brain"]
    assert snapshot["cortex"]["steps"] == 1
    assert snapshot["cerebellum"]["observations"] == 1
    organism.reset()
    assert organism.snapshot()["distributed_brain"]["sequence"] == 0
