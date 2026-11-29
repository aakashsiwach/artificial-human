# Research note: GRADMM synthetic text generation via gradient matching

## Citation

Dang Nguyen, Zeman Li, Mohammadhossein Bateni, Vahab Mirrokni, Meisam Razaviyayn, and Baharan Mirzasoleiman. "Synthetic Text Generation for Training Large Language Models (LLMs) via Gradient Matching." International Conference on Machine Learning (ICML), 2025. Proceedings of Machine Learning Research, volume 267, pages 46008–46025.

- OpenReview: https://openreview.net/forum?id=mHySkOp46b
- PMLR paper: https://proceedings.mlr.press/v267/nguyen25c.html
- PDF: https://openreview.net/pdf?id=mHySkOp46b
- Code: https://github.com/BigML-CS-UCLA/GRADMM

## Paper contribution

The paper proposes GRADMM, a method for constructing human-readable synthetic text for fine-tuning a language model on a target task. It uses an ADMM-based optimization procedure to adjust embeddings of synthetic examples so that their gradients match noisy gradients from target training or validation data. It then maps the optimized embeddings to token sequences with low perplexity.

The paper states theoretical convergence, performance and privacy guarantees under its stated assumptions, and reports experiments on classification tasks. These claims are scoped to the paper's formal setup and evaluated tasks; they should not be generalized to arbitrary dialogue, perception, embodied learning, or all forms of model training.

## Relevance to Artificial Human

Potentially relevant research areas:
- Efficient task-specific fine-tuning when compute or data access is constrained.
- Constructing compact synthetic training/evaluation sets for a separately trained language component.
- Studying whether gradient-based dataset condensation preserves downstream task behaviour.
- Privacy-aware alternatives to directly sharing some training examples, subject to the method's threat model and assumptions.

Not a replacement for:
- Online learning from the organism's own sensory observations and actions.
- Episodic memory, consolidation, curiosity-driven exploration or causal discovery.
- Grounded language acquisition or multimodal perception.
- The biological mechanisms represented by the neural and connectomics subsystems.

## Engineering decision

Do not insert generated synthetic text into the organism's semantic memory as if it were personally experienced or independently discovered knowledge. If GRADMM is explored, keep it in an isolated model-training experiment with explicit dataset provenance, task scope, privacy assumptions, held-out evaluation, baseline comparisons and an ablation. Preserve a clear distinction between:
1. experiences observed by the organism;
2. information learned from external sources;
3. synthetic examples generated for model training;
4. model parameters updated through offline fine-tuning.

No GRADMM implementation or model fine-tuning is claimed by this research note.

## Source links

- PMLR official proceedings page: https://proceedings.mlr.press/v267/nguyen25c.html
- Google Research publication page: https://research.google/pubs/synthetic-text-generation-for-training-large-language-models-llms-via-gradient-matching/
- Reference implementation: https://github.com/BigML-CS-UCLA/GRADMM
