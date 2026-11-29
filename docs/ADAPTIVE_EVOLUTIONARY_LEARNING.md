# Adaptive evolutionary learning

Artificial Human now has an in-process adaptive skill-learning substrate.

## Learning loop

1. Record an evidence-bearing task outcome (reward, success, latency and evidence digest).
2. Update a bounded exponentially-smoothed routing weight for the task.
3. Track skill usage and reliability.
4. Create a versioned candidate artifact with a digest of its parent skill.
5. Evaluate the candidate against a measured baseline and complete benchmark cases.
6. Require an explicit approver and matching candidate/fitness digests before promotion.
7. Archive repeatedly used but unreliable skills instead of deleting them.
8. Surface repeated successful task/skill pairs as candidates for deterministic habit distillation.

## Safety boundary

This system does not evaluate Python, execute generated code, import generated modules, edit source files, invoke a shell, or hot-reload arbitrary code. Candidate artifacts are opaque bounded text. A fitness score alone does not grant execution permission. Promotion updates only the in-memory versioned skill registry and requires explicit approval. Production source changes continue to use SafeSelfDevelopment and the separately configured Bubblewrap sandbox, followed by normal code review and CI.

## Current scope and limitations

- State is in-memory and resets with the organism process.
- Routing weights use a simple bounded exponential moving average, not a trained RL policy.
- Fitness is supplied by a trusted caller; this module does not run candidate benchmarks.
- Distillation reports repeated successes; it does not autonomously compile arbitrary code.
- Pruning archives low-reliability skills and never destructively deletes them.
- This is a computational adaptive-learning substrate, not biological neurogenesis or a claim of human-like consciousness.

The composition root exposes this as ArtificialOrganism.adaptive_evolution. Use observe, register_skill, propose_variant, evaluate, approve, promote, prune, and distillable_patterns.
