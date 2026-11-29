"""Run recurrent cortical ablations and bounded scaling measurements."""
from __future__ import annotations

import json
from pathlib import Path

from artificial_human.neural.thalamocortical import (
    run_cortical_ablation_comparison,
    run_cortical_scaling_benchmark,
)


def main() -> int:
    report = {
        "benchmark": "artificial-human-thalamocortical-v1",
        "scientific_boundary": "computational LIF subnetwork; not a biological cortical model",
        "ablations": list(run_cortical_ablation_comparison(cycles=100)),
        "scaling": list(run_cortical_scaling_benchmark(cycle_counts=(10, 100, 500))),
    }
    output = Path("docs/benchmarks/thalamocortical-scaling.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
