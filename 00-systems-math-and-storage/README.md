# 00 - Systems Math, Roofline & AI Storage

> For Node.js backend engineers moving beyond API tokens into GPU memory, bandwidth bounds, multi-node estimation, and AI data stores. (**P0 — Core Architect** | 4 topics | ~6 hrs)

![00 - Systems Math, Roofline & AI Storage Cheatsheet](../cheatsheet-00-systems-math-and-storage.svg)

---

## Why This Section Matters

In web development, performance lives in CPU time, database indexes, and network round trips. AI systems add a second physics: GPU HBM bandwidth, interconnect latency, and gigabyte-per-session KV caches. Without a mental model of the memory hierarchy and the roofline, every capacity estimate becomes guesswork.

Just as important, AI workloads reshape familiar backend storage choices. Vectors, blobs, feature streams, agent checkpoints, and tenant permissions have wildly different read/write patterns and consistency needs. This section turns your existing Postgres, Redis, and distributed-systems instincts into AI architecture fluency.

By the end of these four chapters, you will size multi-node inference clusters on paper, defend P99 TTFT/TPOT SLAs, choose the right mix of databases and leases for agentic systems, and explain how MLA and MoE reshape serving cost.

---

## All 4 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Memory Hierarchy, Roofline & Interconnects](./01-memory-hierarchy-roofline-and-interconnects/README.md) | SRAM/HBM/DRAM/NVMe bounds, arithmetic intensity, NVLink vs InfiniBand/RoCEv2, NCCL collectives | 1.5 hrs | Intermediate |
| 02 | [AI Capacity Estimation & SLA Engineering](./02-ai-capacity-estimation-and-sla-engineering/README.md) | Multi-node VRAM, KV-pool sizing, GPU-hours, TTFT/TPOT/ITL/P99 tail math, goodput, headroom | 1.5 hrs | Intermediate |
| 03 | [AI Storage & State Architecture](./03-ai-storage-and-state-architecture/README.md) | pgvector vs vector DB vs S3/Iceberg vs Redis vs graph DB, outbox/CDC, leases & fencing tokens | 1.5 hrs | Intermediate |
| 04 | [Architecture Impact of Attention & MoE](./04-architecture-impact-of-attention-and-moe/README.md) | Serving economics of MHA/MQA/GQA vs MLA, sparse attention, MoE & aux-loss-free balancing | 1.5 hrs | Intermediate |

---

## How to Use This Section

1. Read all four chapters in order; every later section relies on the roofline and KV-pool math taught here.
2. Run the capacity and roofline calculators locally in Node.js or Python with numbers from your own target workload.
3. Redraw the memory hierarchy and storage-selection diagrams from memory.
4. Practice saying the GQA vs MLA and dense vs MoE serving trade-offs aloud in two minutes.

---

## Prerequisites

You should be comfortable with:

- [AI System Design Overview](../../AIEngineering/09-expert/01-ai-system-design/README.md) — API-level token cost and Little's law
- [Transformer Architecture](../../AIEngineering/01-ml-foundations/09-transformer-architecture/README.md) and [Self-Hosted Serving](../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md)
- Comfortable with Node.js backend fundamentals: connection pools, Postgres indexing, Redis, and P95/P99 latency

You do NOT need to know:

- Writing CUDA or Triton kernels (covered as optional depth in Section 10)
- Deep hardware design or RTL engineering

---

[Start with Topic 1 →](./01-memory-hierarchy-roofline-and-interconnects/README.md) | [Next Section: 01 - Distributed Inference & Serving →](../01-distributed-inference-and-serving/README.md) | [Back to Root Index](../README.md)
