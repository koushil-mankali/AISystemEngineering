# AI System Design Knowledge Base

> A zero-to-architect companion to [AIEngineering](../AIEngineering/README.md) for Node.js backend engineers: 58 net-new chapters covering hardware roofline, distributed serving, billion-scale retrieval, classic ML platforms, GPU fleet ops, sandboxes, governance, post-training, frontier kernels, physical AI, and 12 hyperscale case studies.

---

## Who This Is For & Zero-Overlap Scope

You are a **Node.js / TypeScript backend engineer** transitioning into **AI Engineer & AI System Architect**. You already have (or can read) [AIEngineering](../AIEngineering/README.md) (132 chapters covering LLM APIs, prompting, RAG basics, MCP `2026-07-28`, agent harnesses, evals, LoRA/QLoRA, single-node vLLM, OWASP LLM Top 10, prompt injection, and starter apps).

**Nothing taught there is repeated here.** This repository picks up where application engineering ends and **systems architecture** begins:

- **Dual stack:** **TypeScript / Node.js** for backend and control-plane layers (routers, Redis/Postgres state, CDC, ReBAC, A2A, sandbox control planes, FinOps metering, WebRTC signaling, observability). **Python 3.12** only where the ML ecosystem requires it (roofline math, PyTorch/FSDP/TRL/vLLM configs, quantization, DLRM/LTR, calibration).
- **Backend-first mental models:** Every chapter connects AI mechanics to systems you already operate (event loop, backpressure, connection pools, Postgres buffer pool, Redis Lua limits, BullMQ/Kafka, consistent hashing, fencing tokens, circuit breakers, Kubernetes HPA).
- **Core-first order:** Read **Track 1 (`P0`, Sections 00–07)** straight through to become job- and interview-ready (`37` topics, `~57.5` hrs). Expand into **Track 2 (`P1`, Sections 08–09)** for Staff depth (`10` topics, `~16.25` hrs), and **Track 3 (`P2`, Sections 10–11)** for frontier-lab and physical-AI completeness (`11` topics, `~17.25` hrs).

---

## How to Use This Guide

1. **Follow Track 1 (`00`–`07`) in order.** Every prerequisite sits either earlier in this repo or in a linked `../AIEngineering/...` chapter.
2. **Design before reading case studies.** In Section 07 (and 09-06, 11-03, 11-04), spend 15 minutes sketching requirements, numbers, and bottlenecks before reading the blueprint.
3. **Use every chapter fully.** Concept chapters include learning objectives, analogies, problem motivation, internals with Mermaid/SVG diagrams, hands-on code, real-world tables, trade-offs/when NOT to use, failure modes, misconceptions, interview tips, exercises with collapsed answers, takeaways, and resources. Case studies follow the 11-part architecture review format.
4. **Revise with section cheatsheets** (one SVG grid per section) and look up definitions in the [glossary](./glossary.md).
5. **Note on numbers & versions.** Hardware specs, prices, and cloud limits change quickly; chapters mark illustrative numbers explicitly and flag where to check current docs (state of the art as of **December 2026**).

---

## Table of Contents

### Track 1 — Core AI System Architect (`P0`, Read First: 37 topics | ~57.5 hrs)

### [00 - Systems Math, Roofline & AI Storage](./00-systems-math-and-storage/README.md) (~6 hrs)

For Node.js backend engineers moving beyond API tokens into GPU memory, bandwidth bounds, multi-node estimation, and AI data stores.

> **4 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-00-systems-math-and-storage.svg)

### [01 - Distributed Inference & Serving](./01-distributed-inference-and-serving/README.md) (~8.75 hrs)

For engineers scaling past a single vLLM container to multi-node, low-latency, high-goodput inference fleets.

> **5 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-01-distributed-inference-and-serving.svg)

### [02 - Retrieval & Search at Scale](./02-retrieval-and-search-at-scale/README.md) (~6 hrs)

For engineers moving from pgvector demos to billion-vector, permission-trimmed, sub-50 ms search platforms.

> **4 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-02-retrieval-and-search-at-scale.svg)

### [03 - Classic ML & Data Platforms](./03-classic-ml-and-data-platforms/README.md) (~5.75 hrs)

For engineers covering the high-ROI predictive ML architectures, feature stores, ranking funnels, and enterprise ETL behind real products.

> **4 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-03-classic-ml-and-data-platforms.svg)

### [04 - Fleet Ops, Reliability & FinOps](./04-fleet-ops-reliability-and-finops/README.md) (~7.5 hrs)

For backend engineers turning GPU clusters and stateful AI services into predictable, cost-controlled, resilient platforms.

> **5 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-04-fleet-ops-reliability-and-finops.svg)

### [05 - Agent Infra, Sandboxes & Realtime](./05-agent-infra-sandboxes-and-realtime/README.md) (~4.75 hrs)

For engineers building the distributed runtime layer underneath federated agents, untrusted code execution, and global voice systems.

> **3 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-05-agent-infra-sandboxes-and-realtime.svg)

### [06 - Statistical Evals, Security & Governance](./06-statistical-evals-security-and-governance/README.md) (~4.5 hrs)

For Staff architects who must prove quality statistically, model agentic threats rigorously, and engineer verifiable compliance.

> **3 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-06-statistical-evals-security-and-governance.svg)

### [07 - Core System Design Case Studies](./07-core-system-design-case-studies/README.md) (~14.25 hrs)

Nine hyperscale, end-to-end production blueprints combining Sections 00-06 — built for real architecture reviews and Staff interviews.

> **9 topics** | **P0 — Core Architect** | [cheatsheet](./cheatsheet-07-core-system-design-case-studies.svg)

### Track 2 — Senior / Staff Platform Depth (`P1`, Read Second: 10 topics | ~16.25 hrs)

### [08 - Silicon, Numerics & Data Foundations](./08-silicon-numerics-and-data-foundations/README.md) (~5.75 hrs)

Track 2 (Staff depth): understanding custom AI accelerators, FP4/MXFP4 floating-point mechanics, ML lakehouses, and PB-scale curation.

> **4 topics** | **P1 — Staff Depth** | [cheatsheet](./cheatsheet-08-silicon-numerics-and-data-foundations.svg)

### [09 - Post-Training, Test-Time Compute & Privacy](./09-post-training-test-time-and-privacy/README.md) (~10.5 hrs)

Track 2 (Staff depth): distributed RLHF/GRPO/RLVR pipelines, test-time search serving, machine unlearning, DP/FL/GPU TEEs, and an RLVR platform blueprint.

> **6 topics** | **P1 — Staff Depth** | [cheatsheet](./cheatsheet-09-post-training-test-time-and-privacy.svg)

### Track 3 — Frontier, Lab-Scale & Physical AI (`P2`, Optional Completeness: 11 topics | ~17.25 hrs)

### [10 - Frontier Kernels, Training & AI Control](./10-frontier-kernels-training-and-ai-control/README.md) (~11 hrs)

Track 3 (optional completeness): FlashAttention IO kernels, Mamba/TTT hybrids, Diffusion LLMs, 5D parallelism, SDC recovery, merging, and AI Control.

> **7 topics** | **P2 — Frontier / Lab Specialist** | [cheatsheet](./cheatsheet-10-frontier-kernels-training-and-ai-control.svg)

### [11 - World Models, Robotics & Specialist Blueprints](./11-world-models-robotics-and-specialist-blueprints/README.md) (~6.25 hrs)

Track 3 (optional completeness): video/3D/world-model serving, Vision-Language-Action robotics, and two end-to-end specialist system designs.

> **4 topics** | **P2 — Frontier / Lab Specialist** | [cheatsheet](./cheatsheet-11-world-models-robotics-and-specialist-blueprints.svg)

---

## Summary

| Section | Track | Topics | Est. Time |
|---|---|---:|---:|
| [00 - Systems Math, Roofline & AI Storage](./00-systems-math-and-storage/README.md) | P0 — Core Architect | 4 | ~6 hrs |
| [01 - Distributed Inference & Serving](./01-distributed-inference-and-serving/README.md) | P0 — Core Architect | 5 | ~8.75 hrs |
| [02 - Retrieval & Search at Scale](./02-retrieval-and-search-at-scale/README.md) | P0 — Core Architect | 4 | ~6 hrs |
| [03 - Classic ML & Data Platforms](./03-classic-ml-and-data-platforms/README.md) | P0 — Core Architect | 4 | ~5.75 hrs |
| [04 - Fleet Ops, Reliability & FinOps](./04-fleet-ops-reliability-and-finops/README.md) | P0 — Core Architect | 5 | ~7.5 hrs |
| [05 - Agent Infra, Sandboxes & Realtime](./05-agent-infra-sandboxes-and-realtime/README.md) | P0 — Core Architect | 3 | ~4.75 hrs |
| [06 - Statistical Evals, Security & Governance](./06-statistical-evals-security-and-governance/README.md) | P0 — Core Architect | 3 | ~4.5 hrs |
| [07 - Core System Design Case Studies](./07-core-system-design-case-studies/README.md) | P0 — Core Architect | 9 | ~14.25 hrs |
| [08 - Silicon, Numerics & Data Foundations](./08-silicon-numerics-and-data-foundations/README.md) | P1 — Staff Depth | 4 | ~5.75 hrs |
| [09 - Post-Training, Test-Time Compute & Privacy](./09-post-training-test-time-and-privacy/README.md) | P1 — Staff Depth | 6 | ~10.5 hrs |
| [10 - Frontier Kernels, Training & AI Control](./10-frontier-kernels-training-and-ai-control/README.md) | P2 — Frontier / Lab Specialist | 7 | ~11 hrs |
| [11 - World Models, Robotics & Specialist Blueprints](./11-world-models-robotics-and-specialist-blueprints/README.md) | P2 — Frontier / Lab Specialist | 4 | ~6.25 hrs |
| **Total** | **P0: 37 \| P1: 10 \| P2: 11** | **58** | **~91 hrs** |

---

## Complete Topic List

### 00 - Systems Math, Roofline & AI Storage

1. [Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md) - 1.5 hrs, Intermediate
2. [AI Capacity Estimation & SLA Engineering](./00-systems-math-and-storage/02-ai-capacity-estimation-and-sla-engineering/README.md) - 1.5 hrs, Intermediate
3. [AI Storage & State Architecture](./00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md) - 1.5 hrs, Intermediate
4. [Architecture Impact of Attention & MoE](./00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md) - 1.5 hrs, Intermediate
### 01 - Distributed Inference & Serving

1. [Disaggregated Prefill-Decode Architecture](./01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md) - 2 hrs, Advanced
2. [Hierarchical KV Caching & Cluster Routing](./01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md) - 1.75 hrs, Advanced
3. [Production Quantization & Multi-LoRA](./01-distributed-inference-and-serving/03-production-quantization-and-multi-lora/README.md) - 1.75 hrs, Advanced
4. [Speculative Decoding & Parallel Drafting](./01-distributed-inference-and-serving/04-speculative-decoding-and-parallel-drafting/README.md) - 1.5 hrs, Advanced
5. [Constrained Decoding & Native Edge Runtimes](./01-distributed-inference-and-serving/05-constrained-decoding-and-native-edge-runtimes/README.md) - 1.75 hrs, Intermediate
### 02 - Retrieval & Search at Scale

1. [Distributed ANN, DiskANN & Filtered Search](./02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md) - 1.75 hrs, Advanced
2. [Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md) - 1.5 hrs, Advanced
3. [Distributed Search Engines & LTR](./02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md) - 1.25 hrs, Intermediate
4. [Multi-Tenant RAG Isolation & CDC Freshness](./02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md) - 1.5 hrs, Advanced
### 03 - Classic ML & Data Platforms

1. [Production Classic ML Architectures](./03-classic-ml-and-data-platforms/01-production-classic-ml-architectures/README.md) - 1.5 hrs, Intermediate
2. [Feature Stores & Point-in-Time Correctness](./03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md) - 1.5 hrs, Intermediate
3. [Large-Scale Ranking Funnels & Bandits](./03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md) - 1.25 hrs, Intermediate
4. [Enterprise Multimodal ETL & ACL Sync](./03-classic-ml-and-data-platforms/04-enterprise-multimodal-etl-and-acl-sync/README.md) - 1.5 hrs, Intermediate
### 04 - Fleet Ops, Reliability & FinOps

1. [GPU Cluster Orchestration & Scheduling](./04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md) - 1.75 hrs, Advanced
2. [Autoscaling, Cold Starts & Multi-Region Fleets](./04-fleet-ops-reliability-and-finops/02-autoscaling-cold-starts-and-multi-region-fleets/README.md) - 1.5 hrs, Advanced
3. [Multi-Tenant Metering, Fairness & AI FinOps](./04-fleet-ops-reliability-and-finops/03-multi-tenant-metering-fairness-and-ai-finops/README.md) - 1.25 hrs, Intermediate
4. [Zero-Downtime Model & Stateful Agent Rollouts](./04-fleet-ops-reliability-and-finops/04-zero-downtime-model-and-stateful-agent-rollouts/README.md) - 1.5 hrs, Intermediate
5. [Cascading Failures & Resilience Architecture](./04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md) - 1.5 hrs, Intermediate
### 05 - Agent Infra, Sandboxes & Realtime

1. [A2A Federation, Delegated Identity & Commerce](./05-agent-infra-sandboxes-and-realtime/01-a2a-delegated-identity-and-agent-internet/README.md) - 1.5 hrs, Advanced
2. [Durable Execution & Sandbox Isolation Internals](./05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md) - 1.75 hrs, Advanced
3. [Full-Duplex Audio & Telephony Architecture](./05-agent-infra-sandboxes-and-realtime/03-full-duplex-audio-and-telephony-architecture/README.md) - 1.5 hrs, Advanced
### 06 - Statistical Evals, Security & Governance

1. [Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md) - 1.5 hrs, Intermediate
2. [OWASP Agentic Top 10 & MITRE ATLAS Architecture](./06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md) - 1.5 hrs, Advanced
3. [Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md) - 1.5 hrs, Intermediate
### 07 - Core System Design Case Studies

1. [Billion-Scale Enterprise RAG & Copilot](./07-core-system-design-case-studies/01-billion-scale-enterprise-rag-and-copilot/README.md) - 1.5 hrs, Advanced
2. [Hyperscale LLM Serving Platform](./07-core-system-design-case-studies/02-hyperscale-llm-serving-platform/README.md) - 2 hrs, Advanced
3. [Large-Scale Recommendation & Ranking Engine](./07-core-system-design-case-studies/03-large-scale-recommendation-and-ranking-engine/README.md) - 1.75 hrs, Advanced
4. [Realtime Fraud Detection & Risk Platform](./07-core-system-design-case-studies/04-realtime-fraud-detection-and-risk-platform/README.md) - 1.5 hrs, Advanced
5. [Semantic Search & E-Commerce Discovery](./07-core-system-design-case-studies/05-semantic-search-and-ecommerce-discovery/README.md) - 1.5 hrs, Advanced
6. [Enterprise Coding Agent Platform](./07-core-system-design-case-studies/06-enterprise-coding-agent-platform/README.md) - 1.5 hrs, Advanced
7. [Global Realtime Voice AI Infrastructure](./07-core-system-design-case-studies/07-global-realtime-voice-ai-infrastructure/README.md) - 1.5 hrs, Advanced
8. [Deep Research & Autonomous Fleet Platform](./07-core-system-design-case-studies/08-deep-research-and-autonomous-fleet-platform/README.md) - 1.5 hrs, Advanced
9. [Multi-Region AI Governance & Security Gateway](./07-core-system-design-case-studies/09-multi-region-ai-governance-and-security-gateway/README.md) - 1.5 hrs, Advanced
### 08 - Silicon, Numerics & Data Foundations

1. [Accelerators & AI Silicon Architecture](./08-silicon-numerics-and-data-foundations/01-accelerators-and-ai-silicon-architecture/README.md) - 1.5 hrs, Intermediate
2. [Low-Precision Numerics & Scaling Math](./08-silicon-numerics-and-data-foundations/02-low-precision-numerics-and-scaling-math/README.md) - 1.5 hrs, Intermediate
3. [Lakehouse, Lineage & Dataset Versioning](./08-silicon-numerics-and-data-foundations/03-lakehouse-lineage-and-dataset-versioning/README.md) - 1.25 hrs, Intermediate
4. [Web-Scale Pre-Training Data Curation](./08-silicon-numerics-and-data-foundations/04-web-scale-pretraining-data-curation/README.md) - 1.5 hrs, Advanced
### 09 - Post-Training, Test-Time Compute & Privacy

1. [Distributed Alignment & Preference Pipelines](./09-post-training-test-time-and-privacy/01-distributed-alignment-and-preference-pipelines/README.md) - 1.5 hrs, Advanced
2. [Reasoning Post-Training: GRPO & RLVR Systems](./09-post-training-test-time-and-privacy/02-reasoning-post-training-grpo-and-rlvr-systems/README.md) - 2 hrs, Advanced
3. [Test-Time Compute & Search Serving](./09-post-training-test-time-and-privacy/03-test-time-compute-and-search-serving/README.md) - 1.5 hrs, Advanced
4. [Continual Online Learning & Machine Unlearning](./09-post-training-test-time-and-privacy/04-continual-online-learning-and-machine-unlearning/README.md) - 1.75 hrs, Intermediate
5. [Privacy-Preserving ML, TEEs & Supply Chain](./09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md) - 1.75 hrs, Advanced
6. [Case Study: Distributed RLVR Post-Training Platform](./09-post-training-test-time-and-privacy/06-case-study-distributed-rlvr-post-training-platform/README.md) - 2 hrs, Advanced
### 10 - Frontier Kernels, Training & AI Control

1. [FlashAttention & Kernel-Level Transformers](./10-frontier-kernels-training-and-ai-control/01-flash-attention-and-kernel-level-transformers/README.md) - 1.5 hrs, Advanced
2. [SSM, Mamba, Hybrid & TTT Architectures](./10-frontier-kernels-training-and-ai-control/02-ssm-mamba-hybrid-and-ttt-architectures/README.md) - 1.25 hrs, Advanced
3. [Diffusion, Flow Matching & Diffusion LLMs](./10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md) - 1.75 hrs, Advanced
4. [Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md) - 2 hrs, Advanced
5. [Pre-Training Cluster Ops & Fault Tolerance](./10-frontier-kernels-training-and-ai-control/05-pretraining-cluster-ops-and-fault-tolerance/README.md) - 1.5 hrs, Advanced
6. [Continued Pre-Training, Merging & Pruning](./10-frontier-kernels-training-and-ai-control/06-continued-pretraining-model-merging-and-pruning/README.md) - 1.75 hrs, Advanced
7. [Interpretability Probes & AI Control Systems](./10-frontier-kernels-training-and-ai-control/07-interpretability-probes-and-ai-control-systems/README.md) - 1.25 hrs, Advanced
### 11 - World Models, Robotics & Specialist Blueprints

1. [Video, 3D & World Model Serving Systems](./11-world-models-robotics-and-specialist-blueprints/01-video-3d-and-world-model-serving-systems/README.md) - 1.5 hrs, Advanced
2. [VLA Models & Embodied Robotics Architecture](./11-world-models-robotics-and-specialist-blueprints/02-vla-models-and-embodied-robotics-architecture/README.md) - 1.5 hrs, Advanced
3. [Case Study: Image, Video & World Model Studio](./11-world-models-robotics-and-specialist-blueprints/03-case-study-image-video-and-world-model-studio/README.md) - 1.5 hrs, Advanced
4. [Case Study: Embodied Robotics VLA Platform](./11-world-models-robotics-and-specialist-blueprints/04-case-study-embodied-robotics-vla-platform/README.md) - 1.75 hrs, Advanced
