# 10 - Frontier Kernels, Training & AI Control

> Track 3 (optional completeness): FlashAttention IO kernels, Mamba/TTT hybrids, Diffusion LLMs, 5D parallelism, SDC recovery, merging, and AI Control. (**P2 — Frontier / Lab Specialist** | 7 topics | ~11 hrs)

![10 - Frontier Kernels, Training & AI Control Cheatsheet](../cheatsheet-10-frontier-kernels-training-and-ai-control.svg)

---

## Why This Section Matters

Track 3 completes the full AI System Design map up to December 2026 so not a single topic is left out. You probably do not need these chapters to win an enterprise AI Architect role — read them when you are targeting frontier labs, ML-infra/kernel teams, AI safety research teams, or deep technical curiosity.

Even here, every chapter stays anchored in systems mechanics: memory traffic, communication overlap, fault recovery, and operational monitoring.

---

## All 7 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [FlashAttention & Kernel-Level Transformers](./01-flash-attention-and-kernel-level-transformers/README.md) | IO-aware kernels, SRAM tiling, online softmax, FA-1/2/3/4, RoPE/YaRN/ALiBi/NoPE, RMSNorm/SwiGLU | 1.5 hrs | Advanced |
| 02 | [SSM, Mamba, Hybrid & TTT Architectures](./02-ssm-mamba-hybrid-and-ttt-architectures/README.md) | S4/Mamba/Mamba-2, RWKV, xLSTM, hybrid SSM-Transformers, test-time training (TTT), serving mix | 1.25 hrs | Advanced |
| 03 | [Diffusion, Flow Matching & Diffusion LLMs](./03-diffusion-flow-matching-and-diffusion-llms/README.md) | Latent diffusion & DiT, flow matching/rectified flow, CFG cost, step distillation, dLLMs | 1.75 hrs | Advanced |
| 04 | [Distributed Training & 5D Parallelism](./04-distributed-training-and-5d-parallelism/README.md) | DDP, ZeRO-1/2/3, FSDP/FSDP2, TP/SP, PP (1F1B/Zero-Bubble), CP (Ring/Ulysses), EP All-to-All | 2 hrs | Advanced |
| 05 | [Pre-Training Cluster Ops & Fault Tolerance](./05-pretraining-cluster-ops-and-fault-tolerance/README.md) | Async checkpointing, elastic recovery, stragglers, SDC, loss spikes, Muon vs AdamW, FP8 stab | 1.5 hrs | Advanced |
| 06 | [Continued Pre-Training, Merging & Pruning](./06-continued-pretraining-model-merging-and-pruning/README.md) | CPT replay buffers, task arithmetic, SLERP, TIES-Merging, DARE, model soups, structured pruning | 1.75 hrs | Advanced |
| 07 | [Interpretability Probes & AI Control Systems](./07-interpretability-probes-and-ai-control-systems/README.md) | Runtime linear probes, activation steering guards, sycophancy/sandbagging, AI Control protocols | 1.25 hrs | Advanced |

---

## How to Use This Section

1. Skim chapter introductions and trade-off tables first; dive deep only into the subfields you target.
2. Compare FlashAttention, Mamba/SSM, and dLLM memory profiles against the standard Transformer baseline from Section 00.

---

## Prerequisites

You should be comfortable with:

- [00 - Systems Math, Roofline & AI Storage](../00-systems-math-and-storage/README.md)
- [09 - Post-Training, Test-Time Compute & Privacy](../09-post-training-test-time-and-privacy/README.md)
- [Interpretability Basics](../../AIEngineering/09-expert/03-interpretability-basics/README.md) (for chapter 07)

You do NOT need to know:

- Production backend roles do not require memorizing these before shipping systems

---

[Start with Topic 1 →](./01-flash-attention-and-kernel-level-transformers/README.md) | [Next Section: 11 - World Models, Robotics & Specialist Blueprints →](../11-world-models-robotics-and-specialist-blueprints/README.md) | [Back to Root Index](../README.md)
