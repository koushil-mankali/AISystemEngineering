# 01 - Distributed Inference & Serving

> For engineers scaling past a single vLLM container to multi-node, low-latency, high-goodput inference fleets. (**P0 — Core Architect** | 5 topics | ~8.75 hrs)

![01 - Distributed Inference & Serving Cheatsheet](../cheatsheet-01-distributed-inference-and-serving.svg)

---

## Why This Section Matters

Single-node serving with PagedAttention and continuous batching (covered in AIEngineering) gets you to your first few dozen concurrent users. At enterprise scale, prefill bursts starve active decodes, KV caches overflow HBM, routing ignores prefix locality, and raw BF16 weights burn GPU dollars.

Production inference stacks look more like distributed storage and scheduling systems than stateless web servers. You separate compute-bound prefill pools from bandwidth-bound decode pools, tier KV blocks across HBM/DRAM/NVMe, quantize selectively, speculate ahead to beat memory bandwidth, and constrain output grammars without stalling the GPU loop.

After this section, you will architect a multi-node serving cluster, justify every optimization by workload shape, and know when native edge runtimes remove the cluster call altogether.

---

## All 5 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Disaggregated Prefill-Decode Architecture](./01-disaggregated-prefill-decode-architecture/README.md) | P/D separation (DistServe, Mooncake, Dynamo), asymmetric pools, RDMA/NVLink KV handoff, goodput | 2 hrs | Advanced |
| 02 | [Hierarchical KV Caching & Cluster Routing](./02-hierarchical-kv-caching-and-cluster-routing/README.md) | HBM/DRAM/NVMe/LMCache tiers, prefix-aware consistent routing, eviction (H2O/SnapKV), delay hits | 1.75 hrs | Advanced |
| 03 | [Production Quantization & Multi-LoRA](./03-production-quantization-and-multi-lora/README.md) | SmoothQuant, W8A8/W4A4/FP8/NVFP4 serving, KV-cache quant, S-LoRA/Punica dynamic adapters | 1.75 hrs | Advanced |
| 04 | [Speculative Decoding & Parallel Drafting](./04-speculative-decoding-and-parallel-drafting/README.md) | Draft-target math, tree speculation, Medusa, EAGLE/EAGLE-3, native MTP, batch break-even | 1.5 hrs | Advanced |
| 05 | [Constrained Decoding & Native Edge Runtimes](./05-constrained-decoding-and-native-edge-runtimes/README.md) | XGrammar/Outlines FSM/PDA bitmasking, zero-overhead overlap, CoreML/ExecuTorch/MLX/split edge | 1.75 hrs | Intermediate |

---

## How to Use This Section

1. Work through P/D disaggregation first — it frames every caching and routing trade-off in the chapters after it.
2. Run the TypeScript simulations for KV-pool routing, recompute-vs-transfer break-even, and speculative acceptance rates.
3. Keep the roofline model from Section 00 beside you: ask whether each technique attacks FLOPs, bytes moved, or latency variance.
4. Map each concept to an equivalent backend pattern (read/write replicas, L1/L2/L3 caches, branch prediction, FSM validation).

---

## Prerequisites

You should be comfortable with:

- [00 - Systems Math, Roofline & AI Storage](../00-systems-math-and-storage/README.md)
- [Self-Hosted Serving](../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md) — PagedAttention, continuous batching, chunked prefill
- [Quantization and Model Formats](../../AIEngineering/06-model-customisation/07-quantization-and-model-formats/README.md) and [Edge and In-Browser AI](../../AIEngineering/07-production/12-edge-and-in-browser-ai/README.md)

You do NOT need to know:

- Prior experience writing vLLM C++/CUDA plugins
- Knowledge of pre-training distributed parallelism (covered in Section 10)

---

[Start with Topic 1 →](./01-disaggregated-prefill-decode-architecture/README.md) | [Next Section: 02 - Retrieval & Search at Scale →](../02-retrieval-and-search-at-scale/README.md) | [Back to Root Index](../README.md)
