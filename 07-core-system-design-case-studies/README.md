# 07 - Core System Design Case Studies

> Nine hyperscale, end-to-end production blueprints combining Sections 00-06 — built for real architecture reviews and Staff interviews. (**P0 — Core Architect** | 9 topics | ~14.25 hrs)

![07 - Core System Design Case Studies Cheatsheet](../cheatsheet-07-core-system-design-case-studies.svg)

---

## Why This Section Matters

Knowing individual components is half the job; assembling them under conflicting latency, cost, tenancy, safety, and scale constraints is where architects earn their title. Every chapter in this section follows the full 11-part design-review structure: requirements, estimation, API, data model, architecture diagram, deep dives, scaling, failures, monitoring, stack choices, and interview tips.

Unlike the starter projects in AIEngineering, these nine systems operate at serious scale — billions of vectors, tens of thousands of QPS, sub-50 ms fraud decisions, warm Firecracker microVM fleets, multi-region WebRTC voice, and immutable regulatory gateways.

---

## All 9 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Billion-Scale Enterprise RAG & Copilot *(Case Study)*](./01-billion-scale-enterprise-rag-and-copilot/README.md) | ReBAC/Zanzibar ACLs, DiskANN + ColPali + GraphRAG, CDC freshness, 10k QPS, GDPR delete | 1.5 hrs | Advanced |
| 02 | [Hyperscale LLM Serving Platform *(Case Study)*](./02-hyperscale-llm-serving-platform/README.md) | Multi-model P/D disaggregation, LMCache/KV routing, FP8/FP4, EAGLE/MTP, multi-LoRA, metering | 2 hrs | Advanced |
| 03 | [Large-Scale Recommendation & Ranking Engine *(Case Study)*](./03-large-scale-recommendation-and-ranking-engine/README.md) | Two-tower + DLRM/GBDT + LLM features, feature store, multi-stage funnel, interleaving/bandits | 1.75 hrs | Advanced |
| 04 | [Realtime Fraud Detection & Risk Platform *(Case Study)*](./04-realtime-fraud-detection-and-risk-platform/README.md) | Sub-50 ms tabular/graph ML inline + async agent investigation, delayed labels, auditability | 1.5 hrs | Advanced |
| 05 | [Semantic Search & E-Commerce Discovery *(Case Study)*](./05-semantic-search-and-ecommerce-discovery/README.md) | Query understanding, dense + SPLADE + BM25 + LTR, scatter-gather tails, cold-start, blending | 1.5 hrs | Advanced |
| 06 | [Enterprise Coding Agent Platform *(Case Study)*](./06-enterprise-coding-agent-platform/README.md) | AST/LSP repo indexing, Firecracker warm snapshots, diff/test loops, MCP gateway, eval gate | 1.5 hrs | Advanced |
| 07 | [Global Realtime Voice AI Infrastructure *(Case Study)*](./07-global-realtime-voice-ai-infrastructure/README.md) | Multi-region SFU/WebRTC + SIP, full-duplex S2S + cascaded fallback, <350 ms, diarization | 1.5 hrs | Advanced |
| 08 | [Deep Research & Autonomous Fleet Platform *(Case Study)*](./08-deep-research-and-autonomous-fleet-platform/README.md) | Durable multi-agent orchestrator, browser/CU pool, citation graph, ASI01-10 defense, cost caps | 1.5 hrs | Advanced |
| 09 | [Multi-Region AI Governance & Security Gateway *(Case Study)*](./09-multi-region-ai-governance-and-security-gateway/README.md) | Inline/async inspection, PII vault, EU AI Act/ISO 42001 audit ledger, residency, kill switch | 1.5 hrs | Advanced |

---

## How to Use This Section

1. Before reading a chapter's architecture, spend 15 minutes sketching your own answer and back-of-the-envelope numbers.
2. Compare your bottlenecks and failure modes against the deep dives — those trade-offs are what interviewers probe.
3. Re-run the estimation formulas with 10x traffic and notice which component breaks first.

---

## Prerequisites

You should be comfortable with:

- [00](../00-systems-math-and-storage/README.md) through [06](../06-statistical-evals-security-and-governance/README.md) — all core Track 1 concepts

You do NOT need to know:

- Sections 08–11 (optional extensions like TEEs are cross-linked cleanly without blocking)

---

[Start with Topic 1 →](./01-billion-scale-enterprise-rag-and-copilot/README.md) | [Next Section: 08 - Silicon, Numerics & Data Foundations →](../08-silicon-numerics-and-data-foundations/README.md) | [Back to Root Index](../README.md)
