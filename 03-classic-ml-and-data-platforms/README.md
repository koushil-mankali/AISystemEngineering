# 03 - Classic ML & Data Platforms

> For engineers covering the high-ROI predictive ML architectures, feature stores, ranking funnels, and enterprise ETL behind real products. (**P0 — Core Architect** | 4 topics | ~5.75 hrs)

![03 - Classic ML & Data Platforms Cheatsheet](../cheatsheet-03-classic-ml-and-data-platforms.svg)

---

## Why This Section Matters

Not every AI problem is an LLM. Recommendations, feeds, ad/CTR prediction, fraud scoring, pricing, search ranking, and forecasting still run on two-tower nets, DLRM, GBDTs, and time-series pipelines — because they answer in under 20 ms at a tiny fraction of LLM cost.

They also dominate AI System Design interviews alongside GenAI. Even pure GenAI products depend on the data plumbing taught here: feature stores that prevent training-serving skew, point-in-time joins that prevent leakage, bandit-driven ranking funnels, and fault-tolerant multimodal ETL pipelines that propagate permissions and deletions accurately.

By the end, you will design both low-latency predictive ML platforms and durable enterprise data ingestion fleets.

---

## All 4 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Production Classic ML Architectures](./01-production-classic-ml-architectures/README.md) | Two-tower, DLRM, Wide & Deep, TB embedding tables, sequence recs, GBDTs, time-series/anomaly | 1.5 hrs | Intermediate |
| 02 | [Feature Stores & Point-in-Time Correctness](./02-feature-stores-and-point-in-time-correctness/README.md) | Offline/online stores (Feast/Tecton), training-serving skew, temporal joins, leakage, backfills | 1.5 hrs | Intermediate |
| 03 | [Large-Scale Ranking Funnels & Bandits](./03-large-scale-ranking-funnels-and-bandits/README.md) | Candidate gen, scoring, re-ranking & blending funnels, calibration, cold-start, contextual bandits | 1.25 hrs | Intermediate |
| 04 | [Enterprise Multimodal ETL & ACL Sync](./04-enterprise-multimodal-etl-and-acl-sync/README.md) | Distributed CDC sync, RBAC/ABAC/ReBAC extraction, OCR/layout/media worker fleets, idempotency | 1.5 hrs | Intermediate |

---

## How to Use This Section

1. Read chapters 01–03 as one connected pipeline: model architecture -> feature serving -> multi-stage ranking.
2. Run the point-in-time join and Thompson-sampling bandit examples to internalize leakage and exploration trade-offs.
3. Focus on where CDC, idempotency, and backpressure from your Node.js background solve real ML/RAG data bugs.

---

## Prerequisites

You should be comfortable with:

- [00-03 - AI Storage & State Architecture](../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md)
- [A Tour of Classical ML](../../AIEngineering/01-ml-foundations/01-classical-ml-tour/README.md) and [Document Ingestion and Parsing](../../AIEngineering/03-retrieval-and-rag/04-document-ingestion-and-parsing/README.md)

You do NOT need to know:

- Web-scale pre-training crawls and MinHash curation (covered in Section 08)
- Advanced measure-theoretic statistics

---

[Start with Topic 1 →](./01-production-classic-ml-architectures/README.md) | [Next Section: 04 - Fleet Ops, Reliability & FinOps →](../04-fleet-ops-reliability-and-finops/README.md) | [Back to Root Index](../README.md)
