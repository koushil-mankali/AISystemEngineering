# 02 - Retrieval & Search at Scale

> For engineers moving from pgvector demos to billion-vector, permission-trimmed, sub-50 ms search platforms. (**P0 — Core Architect** | 4 topics | ~6 hrs)

![02 - Retrieval & Search at Scale Cheatsheet](../cheatsheet-02-retrieval-and-search-at-scale.svg)

---

## Why This Section Matters

Building a RAG prototype with HNSW, BM25, and RRF takes an afternoon. Operating search at 100M to 1B+ records across thousands of tenants, live edits, strict access-control lists, and visual PDFs is a completely different systems problem.

RAM-only HNSW breaks budgets fast. Pre-filters destroy graph connectivity and recall. Naive multi-tenancy leaks data or creates noisy neighbors. Deletes leave tombstones that quietly tank latency, and swapping an embedding model requires zero-downtime blue/green re-indexing.

Here you will master SSD-resident ANN indexes, late-interaction and visual RAG indexes, distributed inverted search with Learning-to-Rank, and Zanzibar-style ReBAC filtering paired with CDC freshness pipelines.

---

## All 4 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Distributed ANN, DiskANN & Filtered Search](./01-distributed-ann-diskann-and-filtered-search/README.md) | DiskANN/Vamana SSD graphs, ScaNN, sharding, tombstones/compaction, filter selectivity cliffs | 1.75 hrs | Advanced |
| 02 | [Late Interaction, SPLADE & Visual RAG](./02-late-interaction-splade-and-visual-rag/README.md) | ColBERT/MaxSim & PLAID compression, Matryoshka (MRL) funnels, SPLADE, ColPali/ColQwen visual RAG | 1.5 hrs | Advanced |
| 03 | [Distributed Search Engines & LTR](./03-distributed-search-engines-and-ltr/README.md) | Sharded inverted indexes (ES/OpenSearch/Vespa), scatter-gather tails, LambdaMART/neural LTR | 1.25 hrs | Intermediate |
| 04 | [Multi-Tenant RAG Isolation & CDC Freshness](./04-multi-tenant-rag-isolation-and-cdc-freshness/README.md) | Silo/bridge/pool tenancy, ReBAC/Zanzibar pre-filtering, CDC SLAs, GDPR deletes, zero-downtime re-index | 1.5 hrs | Advanced |

---

## How to Use This Section

1. Compare RAM, SSD IOPS, and recall numbers as you read — treat DiskANN and HNSW like Postgres buffer-pool sizing.
2. Trace a filtered query end to end and spot where selectivity cliffs appear.
3. Implement the runnable TypeScript MaxSim, MRL funnel, and ReBAC permission-trimming examples.

---

## Prerequisites

You should be comfortable with:

- [00-03 - AI Storage & State Architecture](../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md)
- [Vector Similarity and ANN Indexes](../../AIEngineering/03-retrieval-and-rag/02-vector-similarity-and-ann-indexes/README.md), [Hybrid Search](../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md), [Reranking](../../AIEngineering/03-retrieval-and-rag/08-reranking/README.md)

You do NOT need to know:

- Re-learning basic cosine similarity, chunking, or prompt citations
- Training custom retrieval encoders from scratch

---

[Start with Topic 1 →](./01-distributed-ann-diskann-and-filtered-search/README.md) | [Next Section: 03 - Classic ML & Data Platforms →](../03-classic-ml-and-data-platforms/README.md) | [Back to Root Index](../README.md)
