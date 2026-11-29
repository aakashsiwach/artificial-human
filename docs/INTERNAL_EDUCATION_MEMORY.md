# Experience-driven learning

Artificial Human must not equate learning with importing a prewritten curriculum or receiving an LLM-generated answer. The organism learns from encounters: sensory observations, interactions, reading sessions, attempts, actions and their outcomes.

## Learning cycle

1. **Encounter:** receive an event from an authorized sensor, reader, conversation or task.
2. **Encode:** retain a bounded episode with source, context, time and confidence.
3. **Predict:** compare expected and observed outcomes when a prediction exists.
4. **Measure surprise and novelty:** identify unexpected outcomes and unfamiliar features.
5. **Associate:** update bounded relations between co-observed features. These are hypotheses, not ground truth.
6. **Generate curiosity:** queue questions where novelty, prediction error or uncertainty is high.
7. **Explore:** select a safe next observation, reading action or experiment that can reduce uncertainty.
8. **Practise:** attempt tasks and use feedback to update procedural knowledge.
9. **Consolidate:** replay experiences, strengthen useful associations, weaken unsupported ones and preserve provenance.
10. **Recall and transfer:** use learned associations and procedures in later, different contexts; test transfer rather than memorization.

## Implementation in this change

`SelfDirectedLearner` is the first bounded, deterministic learning primitive. It receives experiences, computes lexical prediction error and novelty, updates co-observation associations with a confidence-weighted learning rule, and generates curiosity questions. It has no LLM, network, database, external vector store or curriculum seed dependency.

This is a foundation, not a claim of human-level comprehension. Co-occurrence is weak evidence; future mechanisms must add causal experiments, structured concept formation, language grounding, skill learning, replay and transfer evaluation. The learner must never promote an association to verified fact without independent evidence.

## Memory and continuity

The learner's live state is bounded process RAM, consistent with the current organism runtime contract. It resets on restart today. Long-term learned state needs a reviewed, versioned consolidation/export mechanism; it must not silently rewrite executable source. Runtime learning and durable learning are separate concerns.

## Required evaluation

- Learn an association from repeated experience without preloaded answers.
- Revise confidence after a surprising counterexample.
- Generate curiosity questions from novelty and uncertainty.
- Retain provenance and distinguish observed events from inferred relations.
- Demonstrate recall after unrelated intervening experiences.
- Demonstrate transfer to a novel task, not merely repeat the training example.
- Run all tests with external providers disabled and network access blocked.
