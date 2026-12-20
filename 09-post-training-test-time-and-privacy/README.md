# 09 - Post-Training, Test-Time Compute & Privacy

> Track 2 (Staff depth): distributed RLHF/GRPO/RLVR pipelines, test-time search serving, machine unlearning, DP/FL/GPU TEEs, and an RLVR platform blueprint. (**P1 — Staff Depth** | 6 topics | ~10.5 hrs)

![09 - Post-Training, Test-Time Compute & Privacy Cheatsheet](../cheatsheet-09-post-training-test-time-and-privacy.svg)

---

## Why This Section Matters

As open-weight customization, reasoning models, and strict data privacy move inside enterprises, Staff AI Architects increasingly design post-training loops, verifier farms, test-time search budgets, GDPR weight-unlearning workflows, and confidential-compute inference.

This section bridges application architecture and model-lab infrastructure — finishing with a full end-to-end RLVR post-training platform case study.

---

## All 6 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Distributed Alignment & Preference Pipelines](./01-distributed-alignment-and-preference-pipelines/README.md) | RLHF actor/critic/ref/reward placement, online DPO, IPO/KTO/ORPO/SimPO, reward-hack telemetry | 1.5 hrs | Advanced |
| 02 | [Reasoning Post-Training: GRPO & RLVR Systems](./02-reasoning-post-training-grpo-and-rlvr-systems/README.md) | GRPO/DAPO/Dr.GRPO/RLOO, verifier farms (tests/math/Lean/Z3), rollout/trainer split, MoE balance | 2 hrs | Advanced |
| 03 | [Test-Time Compute & Search Serving](./03-test-time-compute-and-search-serving/README.md) | Dynamic thinking budgets, Best-of-N, PRMs, beam/MCTS on KV-forked trees, Pareto serving | 1.5 hrs | Advanced |
| 04 | [Continual Online Learning & Machine Unlearning](./04-continual-online-learning-and-machine-unlearning/README.md) | Warm-start updates, delayed labels, drift retraining, exact/approx unlearning, champion-challenger | 1.75 hrs | Intermediate |
| 05 | [Privacy-Preserving ML, TEEs & Supply Chain](./05-privacy-preserving-ml-tees-and-supply-chain/README.md) | DP-SGD, federated learning, GPU TEEs/attestation, inversion/poisoning, signing, AI BOM | 1.75 hrs | Advanced |
| 06 | [Case Study: Distributed RLVR Post-Training Platform](./06-case-study-distributed-rlvr-post-training-platform/README.md) | vLLM rollout + FSDP/Megatron trainer, sandboxed verifier farm, async GRPO weight sync, gates | 2 hrs | Advanced |

---

## How to Use This Section

1. Read chapters 01–02 as a pair to see how preference tuning evolved into disaggregated GRPO/RLVR systems.
2. Treat chapter 03 (test-time compute serving) as an extension of Section 01 when your product trades latency for reasoning accuracy.
3. Use chapter 05 (DP, FL, GPU TEEs, AI BOM) directly in regulated healthcare, banking, and defense designs.

---

## Prerequisites

You should be comfortable with:

- [01 - Distributed Inference & Serving](../01-distributed-inference-and-serving/README.md)
- [08 - Silicon, Numerics & Data Foundations](../08-silicon-numerics-and-data-foundations/README.md)
- [How LLMs Are Trained](../../AIEngineering/01-ml-foundations/11-how-llms-are-trained/README.md) and [LoRA and QLoRA](../../AIEngineering/06-model-customisation/04-lora-and-qlora/README.md)

You do NOT need to know:

- 5D pre-training parallelism (covered in Section 10)

---

[Start with Topic 1 →](./01-distributed-alignment-and-preference-pipelines/README.md) | [Next Section: 10 - Frontier Kernels, Training & AI Control →](../10-frontier-kernels-training-and-ai-control/README.md) | [Back to Root Index](../README.md)
