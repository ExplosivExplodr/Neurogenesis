# Neurogenesis

### An Experimental Self-Improving Neural Architecture

Neurogenesis is an experimental project exploring a different approach to language models: **a neural network that can continuously learn, retain experiences in its own parameters, and gradually evolve its architecture.**

Rather than relying on an ever-growing context window or an external conversation-history database, Neurogenesis aims to develop persistent knowledge through neural plasticity.

Its long-term goal is to create a locally running model that can improve through experience, develop specialized neural structures, and reorganize how it processes information.

> A model should not merely remember its experiences. Its experiences should change what the model becomes.

---

## Core Concept

Neurogenesis is inspired by biological learning, particularly the interaction between the hippocampus and the cerebral cortex.

The architecture consists of two cooperating neural systems.

### 1. Cortex,  The Learning and Reasoning System

The cortex is the primary neural network responsible for processing information, reasoning, and generating outputs.

Its initial implementation will use transformer-based language modeling.

However, unlike conventional fixed architectures, the cortex is intended to support structural growth.

Potential capabilities:

- Continual learning through parameter updates.
- Persistent knowledge through learned weights.
- Specialized transformer layers.
- Dynamically expandable neural modules.
- Eventually, a dynamically evolving Mixture-of-Experts architecture.

The cortex should gradually become more specialized as it accumulates experience.

### 2. Hippocampus, The Associative System

The hippocampus is a separate neural network responsible for maintaining relationships between learned information and neural structures.

It does not need to duplicate the cortex's knowledge.

Instead, it learns how different representations, experiences, and specialized modules relate to one another.

Its intended responsibilities include:

- Associative memory.
- Experience retrieval.
- Relationship learning.
- Neural module coordination.
- Expert routing.
- Memory consolidation.
- Proposing structural changes to the cortex.

The hippocampus itself should also be capable of learning and improving.

---

## Architectural Vision

The hippocampus coordinates associations and proposes structural development. The cortex processes information and develops its internal representations.

Both systems are intended to evolve over time.

---

## Neural Plasticity

A central objective is implementing multiple timescales of learning.

| Mechanism | Purpose |
|---|---|
| Fast weights | Rapid association and experience retention |
| Slow weights | Persistent learned knowledge |
| Plastic layers | Gradual adaptation |
| Consolidation | Integrating useful experiences |
| Structural plasticity | Developing new neural modules |

The model should be able to retain useful learning after its execution process terminates.

Its persistent neural state should survive restarts without requiring previous conversations to be supplied as context.

---

## Dynamic Architecture and Neurogenesis

One of the project's most ambitious objectives is allowing the model to develop its own architecture.

Instead of permanently defining the number of transformer layers and experts, Neurogenesis will investigate controlled architectural expansion.

Potential developments:

1. Introducing additional transformer layers.
2. Developing specialized neural modules.
3. Creating new transformer experts.
4. Learning relationships between experts.
5. Developing dynamic routing mechanisms.
6. Eventually forming an expandable Mixture-of-Experts architecture.

New structures must demonstrate measurable improvements before becoming permanent.

Architectural growth should be controlled, reversible, and evaluated against previous capabilities.

---

## Local Self-Improvement

Neurogenesis is designed with local execution in mind.

The objective is to enable continuous learning without requiring external training infrastructure or repeatedly retraining the entire model.

The intended learning cycle:

1. Receive an experience.
2. Process the experience through the cortex.
3. Identify useful learning signals.
4. Update appropriate plastic parameters.
5. Associate the experience through the hippocampus.
6. Consolidate useful knowledge.
7. Evaluate whether learning improved performance.

Learning signals should be independently verified whenever possible to prevent reinforcing incorrect predictions.

---

## Development Roadmap

### Phase 1, Initial Architecture
- [ ] Establish the baseline transformer.
- [ ] Implement identity-preserving memory layers.
- [ ] Implement persistent weight storage.
- [ ] Establish reproducible benchmarks.

### Phase 2, Hippocampus
- [ ] Develop the separate hippocampal network.
- [ ] Implement associative representations.
- [ ] Implement experience retrieval.
- [ ] Establish communication between cortex and hippocampus.

### Phase 3, Continual Learning
- [ ] Implement fast-weight learning.
- [ ] Implement slow-weight consolidation.
- [ ] Investigate catastrophic forgetting prevention.
- [ ] Implement learning evaluation.

### Phase 4, Structural Plasticity
- [ ] Implement expandable transformer layers.
- [ ] Develop controlled module creation.
- [ ] Allow the hippocampus to propose structural changes.
- [ ] Implement architecture rollback and validation.

### Phase 5, Dynamic MoE
- [ ] Implement specialized experts.
- [ ] Develop hippocampal expert routing.
- [ ] Investigate dynamically created experts.
- [ ] Evaluate specialization and cooperation.

### Phase 6, Long-Term Self-Improvement
- [ ] Investigate autonomous learning cycles.
- [ ] Evaluate long-term knowledge retention.
- [ ] Investigate hippocampal self-improvement.
- [ ] Measure architectural evolution over extended training.

---

## Research Principles

Neurogenesis is an experimental research project.

Its central hypotheses must be tested rather than assumed.

Important evaluation criteria:

- Knowledge retention after restarting.
- Improvement on previously unseen problems.
- Resistance to catastrophic forgetting.
- Generalization across different tasks.
- Stability of continual learning.
- Efficiency of architectural expansion.
- Computational cost of persistent learning.

The project does not assume that biological mechanisms can be directly replicated in artificial neural networks. Biological systems serve as inspiration for computational experiments.

---

## Long-Term Vision

The ultimate objective is to investigate whether a language model can become a continuously developing neural system.

A system that begins with a relatively small architecture, accumulates experience, develops specialized capabilities, and gradually expands its own computational structure.

Not a model that repeatedly starts from the same pretrained state.

A model that becomes different because of what it has learned.

A model that can gradually learn and develop, to what you give to it no matter the input.

**Neurogenesis: Learning should change the architecture, not just the output.**

Disclaimer:
 *large language model assistance was used when evaluating phases*
