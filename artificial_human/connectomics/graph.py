"""Directed graph analysis over one specimen's synapse records.

Edge weights are **contact counts**: the number of synapse records between an
ordered neuron pair that pass the confidence/evidence filter. They are an
anatomical quantity. Converting them into simulated synaptic efficacy needs a
separate, explicit parameterisation profile (Phase 5); this module never does
that implicitly.

Motif counts follow the directed three-node census framing used in cortical
and fly connectome analyses (Song et al., 2005, PLoS Biol 3:e68; Milo et al.,
2002, Science 298:824). Only two-node reciprocity and the two canonical
three-node motifs (feed-forward loop, 3-cycle) are counted here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from artificial_human.connectomics.models import NeuronRecord, SpecimenKey, SynapseRecord
from artificial_human.connectomics.provenance import EvidenceCategory
from artificial_human.connectomics.repository import InMemoryConnectomeStore

WEIGHT_SEMANTICS = "contact_count"


@dataclass(frozen=True, slots=True)
class GraphFilter:
    min_confidence: float = 0.0
    evidence: frozenset[EvidenceCategory] | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")

    def accepts(self, record: NeuronRecord | SynapseRecord) -> bool:
        if record.confidence < self.min_confidence:
            return False
        return self.evidence is None or record.evidence in self.evidence


@dataclass(frozen=True, slots=True)
class PartnerEdge:
    pre: str
    post: str
    contact_count: int
    mean_confidence: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "pre": self.pre,
            "post": self.post,
            "weight": self.contact_count,
            "weight_semantics": WEIGHT_SEMANTICS,
            "mean_confidence": round(self.mean_confidence, 6),
        }


class ConnectomeGraph:
    """Immutable, filtered graph view of one specimen."""

    def __init__(
        self,
        specimen: SpecimenKey,
        neurons: Iterable[NeuronRecord],
        synapses: Iterable[SynapseRecord],
        graph_filter: GraphFilter | None = None,
    ) -> None:
        self.specimen = specimen
        self.filter = graph_filter or GraphFilter()
        self.nodes: dict[str, NeuronRecord] = {
            n.key.neuron_id: n for n in neurons if self.filter.accepts(n)
        }
        contacts: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.excluded_synapses = 0
        for synapse in synapses:
            if synapse.specimen != specimen or synapse.pre.specimen != specimen:
                raise ValueError("synapse belongs to a different specimen")
            pre, post = synapse.pre.neuron_id, synapse.post.neuron_id
            if not self.filter.accepts(synapse) or pre not in self.nodes or post not in self.nodes:
                self.excluded_synapses += 1
                continue
            contacts[(pre, post)].append(synapse.confidence)
        self.edges: dict[tuple[str, str], PartnerEdge] = {
            pair: PartnerEdge(pair[0], pair[1], len(values), sum(values) / len(values))
            for pair, values in sorted(contacts.items())
        }
        self._out: dict[str, set[str]] = defaultdict(set)
        self._in: dict[str, set[str]] = defaultdict(set)
        for pre, post in self.edges:
            self._out[pre].add(post)
            self._in[post].add(pre)

    @classmethod
    def from_store(
        cls,
        store: InMemoryConnectomeStore,
        specimen: SpecimenKey,
        graph_filter: GraphFilter | None = None,
    ) -> ConnectomeGraph:
        return cls(specimen, store.neurons(specimen), store.synapses(specimen), graph_filter)

    # ----------------------------------------------------------- local queries
    def outgoing(self, neuron_id: str) -> list[PartnerEdge]:
        self._require(neuron_id)
        return sorted((self.edges[(neuron_id, p)] for p in self._out[neuron_id]),
                      key=lambda e: (-e.contact_count, e.post))

    def incoming(self, neuron_id: str) -> list[PartnerEdge]:
        self._require(neuron_id)
        return sorted((self.edges[(p, neuron_id)] for p in self._in[neuron_id]),
                      key=lambda e: (-e.contact_count, e.pre))

    def degree_distribution(self) -> dict[str, dict[int, int]]:
        return {
            "in": dict(sorted(Counter(len(self._in[n]) for n in self.nodes).items())),
            "out": dict(sorted(Counter(len(self._out[n]) for n in self.nodes).items())),
        }

    def region_flow(self) -> list[dict[str, Any]]:
        """Contact counts aggregated by (pre region, post region) of the cell bodies."""
        flow: Counter[tuple[str, str]] = Counter()
        for (pre, post), edge in self.edges.items():
            flow[(self.nodes[pre].region or "unassigned",
                  self.nodes[post].region or "unassigned")] += edge.contact_count
        return [
            {"pre_region": a, "post_region": b, "weight": w, "weight_semantics": WEIGHT_SEMANTICS}
            for (a, b), w in sorted(flow.items())
        ]

    def weakly_connected_components(self) -> list[list[str]]:
        seen: set[str] = set()
        components: list[list[str]] = []
        for start in sorted(self.nodes):
            if start in seen:
                continue
            stack, component = [start], []
            seen.add(start)
            while stack:
                node = stack.pop()
                component.append(node)
                for neighbour in self._out[node] | self._in[node]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)
            components.append(sorted(component))
        return sorted(components, key=lambda c: (-len(c), c[0]))

    def motif_counts(self) -> dict[str, int]:
        """Reciprocal pairs, feed-forward loops (a→b, b→c, a→c) and 3-cycles."""
        edges = set(self.edges)
        reciprocal = sum(1 for a, b in edges if a < b and (b, a) in edges)
        feed_forward = 0
        cycles = 0
        for a, b, c in combinations(sorted(self.nodes), 3):
            triple = (a, b, c)
            sub = {(x, y) for x in triple for y in triple if x != y and (x, y) in edges}
            if len(sub) != 3:
                continue  # both motifs have exactly three directed edges
            out_degree = sorted(sum(1 for x, _ in sub if x == n) for n in triple)
            in_degree = sorted(sum(1 for _, y in sub if y == n) for n in triple)
            if out_degree == in_degree == [1, 1, 1]:
                cycles += 1
            elif out_degree == in_degree == [0, 1, 2]:
                # source (out 2), relay (in 1/out 1), sink (in 2); no reciprocal edge
                if not any((y, x) in sub for x, y in sub):
                    feed_forward += 1
        return {"reciprocal_pairs": reciprocal, "feed_forward_loops": feed_forward,
                "three_cycles": cycles}

    def multi_contact_distribution(self) -> dict[str, int]:
        """Histogram of repeated synaptic contact counts across directed edges."""
        single = sum(1 for e in self.edges.values() if e.contact_count == 1)
        mid = sum(1 for e in self.edges.values() if 2 <= e.contact_count <= 3)
        high = sum(1 for e in self.edges.values() if e.contact_count >= 4)
        peak = max((e.contact_count for e in self.edges.values()), default=0)
        return {
            "single_contact": single,
            "two_to_three_contacts": mid,
            "four_or_more_contacts": high,
            "max_contacts": peak,
        }

    def subgraph(self, neuron_ids: Iterable[str]) -> ConnectomeGraph:
        keep = set(neuron_ids)
        missing = keep - set(self.nodes)
        if missing:
            raise KeyError(f"unknown neurons: {sorted(missing)}")
        view = ConnectomeGraph.__new__(ConnectomeGraph)
        view.specimen = self.specimen
        view.filter = self.filter
        view.nodes = {k: v for k, v in self.nodes.items() if k in keep}
        view.edges = {p: e for p, e in self.edges.items() if p[0] in keep and p[1] in keep}
        view.excluded_synapses = self.excluded_synapses
        view._out = defaultdict(set)
        view._in = defaultdict(set)
        for pre, post in view.edges:
            view._out[pre].add(post)
            view._in[post].add(pre)
        return view

    def summary(self) -> dict[str, Any]:
        contacts = sum(e.contact_count for e in self.edges.values())
        evidence = Counter(n.evidence.value for n in self.nodes.values())
        return {
            "specimen": str(self.specimen),
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "contacts": contacts,
            "excluded_synapses": self.excluded_synapses,
            "weight_semantics": WEIGHT_SEMANTICS,
            "filter": {
                "min_confidence": self.filter.min_confidence,
                "evidence": sorted(e.value for e in self.filter.evidence)
                if self.filter.evidence else None,
            },
            "node_evidence": dict(sorted(evidence.items())),
            "components": len(self.weakly_connected_components()),
            "motifs": self.motif_counts(),
            "degree_distribution": self.degree_distribution(),
        }

    def _require(self, neuron_id: str) -> None:
        if neuron_id not in self.nodes:
            raise KeyError(f"neuron {neuron_id!r} is not in this graph view")
