"""Download a bounded, licensed MaleCNS sample through neuPrint.

Usage:
  pip install neuprint-python
  export NEUPRINT_TOKEN=...   # obtain from your neuPrint account
  python scripts/import_malecns_sample.py --root-id 123456 --max-synapses 256

The script writes a provenance-bearing manifest, not the full connectome.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from artificial_human.connectomics.neuprint_sample import (
    MALE_CNS_DATASET,
    build_malecns_sample_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-id", type=int, required=True, help="MaleCNS neuron body ID")
    parser.add_argument("--max-synapses", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    token = os.environ.get("NEUPRINT_TOKEN", "").strip()
    if not token:
        parser.error("NEUPRINT_TOKEN is required; never put the token in source control")
    try:
        from neuprint import Client
    except ImportError as exc:
        raise SystemExit("Install the optional dependency: pip install neuprint-python") from exc

    client = Client(
        "https://neuprint.janelia.org",
        dataset=MALE_CNS_DATASET,
        token=token,
    )
    manifest = build_malecns_sample_manifest(
        client=client,
        root_id=args.root_id,
        max_synapses=args.max_synapses,
    )
    output = args.output or Path(
        f"data/connectomes/male-cns-v1.0-neuron-{args.root_id}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "dataset": MALE_CNS_DATASET,
        "neurons": len(manifest["neurons"]),
        "synapses": len(manifest["synapses"]),
        "licence": manifest["dataset"]["licence"],
        "checksum": manifest["checksum"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
