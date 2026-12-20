# Billion-Scale Enterprise RAG & Copilot

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [02-01 - Distributed ANN, DiskANN & Filtered Search](../../02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md), [02-04 - Multi-Tenant RAG Isolation & CDC Freshness](../../02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md), [03-04 - Enterprise Multimodal ETL & ACL Sync](../../03-classic-ml-and-data-platforms/04-enterprise-multimodal-etl-and-acl-sync/README.md), [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md)

---

## 1. Problem Statement & Requirements

A toy RAG app embeds 50,000 markdown files into a single pgvector table and filters by `tenant_id`. That works until you sign 10,000 enterprise customers where a single bank holds 40 million Slack threads, scanned loan PDFs, and org charts whose permissions change every minute.

This blueprint designs a **multi-tenant enterprise knowledge search and copilot platform** (Glean / enterprise workspace copilot class) serving 1 billion chunks with strict authorization, multimodal page understanding, fresh change-data-capture (CDC) sync, and provable GDPR deletion. For introductory RAG, BM25, HNSW, and GraphRAG concepts, revisit [Basic RAG Pipeline](../../../AIEngineering/03-retrieval-and-rag/06-basic-rag-pipeline/README.md), [Hybrid Search](../../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md), and [Knowledge Graphs and GraphRAG](../../../AIEngineering/03-retrieval-and-rag/12-knowledge-graphs-and-graphrag/README.md).

### Functional Requirements

- **Federated ingestion & CDC sync:** Continuously ingest text docs, Slack/Teams messages, tickets, spreadsheets, and scanned PDFs/slides from 50+ SaaS connectors, keeping additions, edits, deletes, and permission changes searchable within minutes.
- **Permission-aware search & Q&A:** Support both fast extractive search (ranked snippets + citations) and conversational copilot Q&A over only the documents the caller is currently authorized to read.
- **Selective multimodal and relational routing:** Route ordinary prose through hybrid dense+BM25 search, table/chart/scan queries through ColPali late-interaction visual retrieval, and cross-entity relationship questions through a scoped GraphRAG path.
- **Grounded citations & click-through verification:** Every synthesized claim cites exact document IDs, versions, and page/bounding-box offsets; dead or revoked citations must never render.
- **GDPR Right to Be Forgotten (RTBF):** Delete a user's or subject's data across raw objects, chunks, vector indexes, visual patches, graph nodes, semantic/KV caches, and prompt logs within a verifiable SLA (e.g., 72 hours full purge, <60 s logical suppression).

### Non-Functional Requirements & SLOs

| Dimension | Target (Illustrative Production SLA) | Why It Matters |
|---|---|---|
| Corpus scale | **1B chunks** (~50M docs, ~25M visual pages) | Forces disk-backed ANN and tiered storage |
| Tenancy | **10,000 enterprise tenants** (Zipf skew) | Top 50 tenants hold ~40% of chunks; noisy neighbors guaranteed |
| Peak traffic | **10,000 QPS** (7,000 search, 3,000 copilot Q&A) | Separates retrieval fan-out cost from GPU decode cost |
| Latency | **TTFT P95 < 1.2 s** (Q&A); **P95 < 180 ms** (search) | Leaves ~400 ms for ACL + hybrid retrieval + rerank before prefill |
| Freshness | **< 5 min P95 CDC lag** (content and ACL revokes) | Stale ACLs are security incidents, not minor bugs |
| Availability | **99.95% regional** (graceful degrade to search-only) | LLM brownouts must not take down core keyword/vector search |

### AI-Specific Constraints

- **Zero cross-tenant or intra-tenant ACL leaks:** You cannot filter results *after* sending chunks to the LLM, because prompt-level leaks and timing/citation inference violate enterprise trust. **Pre-retrieval ACL trimming** is mandatory.
- **Fail-closed authorization:** Unlike an e-commerce search engine that degrades to "show something," an ACL service outage must reject or return empty results, never fall back to unfiltered retrieval.
- **Indestructible embedding drift risk:** Mixing two embedding model versions inside one ANN index silently destroys recall. Blue-green index aliases and versioned vectors are required for upgrades.
- **Unpredictable multimodal cost:** Running ColPali or VLM parsing on every corporate wiki page wastes millions; visual late-interaction indexing runs selectively on layout-rich pages.

---

## 2. Back-of-the-Envelope Estimation

Run this Node.js 22+ script to derive storage, IOPS, ACL fan-out, CDC backlog, and illustrative GPU capacity (throughput and replication inputs vary by hardware and model family).

```javascript
// node --input-type=module (illustrative planning inputs)
const chunks = 1_000_000_000, docs = 50_000_000, visualPages = 25_000_000, dim = 1024;
const rawFP32TB = (chunks * dim * 4) / 1e12;
const diskAnnNVMeTB = (chunks * (dim * 4 + 64 * 4)) / 1e12;
const pq64InRamGB = (chunks * 64) / 1e9;
const sq8InRamTB = (chunks * dim) / 1e12;
const colPaliBF16TB = (visualPages * 1024 * 128 * 2) / 1e12;
const colPaliBQ1BitGB = (visualPages * 1024 * (128 / 8)) / 1e9;
const replicas = 2, headroom = 1.25, peakQps = 10_000;
const nvmeTotalTB = (diskAnnNVMeTB + colPaliBQ1BitGB / 1000) * replicas * headroom;
const diskAnnIops = peakQps * 120; // ~120 random 4 KB beam-search reads/query
const aclTuples = docs * 10, genQps = 3_000;
const uncachedInTps = genQps * 3_500 * (1 - 0.40), outTps = genQps * 250;
const prefillGpus = Math.ceil(uncachedInTps / 80_000), decodeGpus = Math.ceil(outTps / 4_000);
const cdcAvg = (docs * 0.02 * 20) / 86_400;
console.log(JSON.stringify({
  rawFP32TB: +rawFP32TB.toFixed(2),
  diskAnnSingleNVMeTB: +diskAnnNVMeTB.toFixed(2),
  pq64InRamGB: +pq64InRamGB.toFixed(1),
  sq8InRamTB: +sq8InRamTB.toFixed(2),
  colPaliBF16TB: +colPaliBF16TB.toFixed(2),
  colPaliBQ1BitGB: +colPaliBQ1BitGB.toFixed(1),
  clusterNVMeTB_2x_25pct: +nvmeTotalTB.toFixed(2),
  diskAnnTotalIopsM: +(diskAnnIops / 1e6).toFixed(2),
  aclTuplesM: aclTuples / 1e6,
  naiveAclChecksMps: (peakQps * 200) / 1e6,
  uncachedInMtokSec: +(uncachedInTps / 1e6).toFixed(2),
  outKtokSec: outTps / 1e3,
  illustrativePrefillGpus: prefillGpus,
  illustrativeDecodeGpus: decodeGpus,
  illustrativeGenGpusWithHeadroom: Math.ceil((prefillGpus + decodeGpus) * headroom),
  cdcAvgChunksSec: +cdcAvg.toFixed(1),
  cdcBurstChunksSec15x: Math.round(cdcAvg * 15),
  cdc5MinBurstChunks: Math.round(cdcAvg * 15 * 300),
}, null, 2));
```

Actual output from Node.js v26.13.0:

```json
{
  "rawFP32TB": 4.1,
  "diskAnnSingleNVMeTB": 4.35,
  "pq64InRamGB": 64,
  "sq8InRamTB": 1.02,
  "colPaliBF16TB": 6.55,
  "colPaliBQ1BitGB": 409.6,
  "clusterNVMeTB_2x_25pct": 11.9,
  "diskAnnTotalIopsM": 1.2,
  "aclTuplesM": 500,
  "naiveAclChecksMps": 2,
  "uncachedInMtokSec": 6.3,
  "outKtokSec": 750,
  "illustrativePrefillGpus": 79,
  "illustrativeDecodeGpus": 188,
  "illustrativeGenGpusWithHeadroom": 334,
  "cdcAvgChunksSec": 231.5,
  "cdcBurstChunksSec15x": 3472,
  "cdc5MinBurstChunks": 1041667
}
```

Three architectural facts jump off the screen from those numbers:

- **Pure in-RAM HNSW is economically absurd here:** Holding 4.1 TB of FP32 vectors plus ~256 GB of adjacency graphs in RAM (times 2 replicas + headroom) demands >10 TB of DRAM. DiskANN stores full vectors on local NVMe (11.9 TB cluster total including quantized ColPali) while keeping only **64 GB of PQ64 routing codes in RAM** across the entire 1B-chunk corpus.
- **ColPali must be two-stage quantized:** Only 25M visual pages consume **6.55 TB in raw BF16**. Binary-quantizing (1-bit BQ) patch tokens drops that to **409.6 GB** for fast MaxSim candidate scoring, rescoring only the top-K pages against BF16 patches read from NVMe or object storage.
- **Naive post-retrieval ACL checks collapse at 2M RPC/s:** Checking 200 candidate docs per query against a Zanzibar cluster at 10k QPS triggers 2 million authorization lookups/sec. Pre-compiled principal bitmaps and shard-local inverted ACL filters eliminate that RPC storm.

---

## 3. Interface / API Design

Expose a typed Node.js/TypeScript control-plane API that separates fast extractive search, streaming SSE copilot synthesis, and auditable GDPR erasure. Pass **identity tokens, never raw user IDs**, so the API gateway cryptographically derives tenant and principal sets.

```typescript
// Shared contract between edge gateway, orchestrator, and client SDKs
export interface CopilotQueryRequest {
  query: string;
  mode: "search" | "copilot";
  conversationId?: string;
  filters?: {
    sourceTypes?: Array<"gdrive" | "confluence" | "slack" | "pdf" | "jira">;
    updatedAfterIso?: string;
    spaceIds?: string[];
  };
  routingHint?: "auto" | "hybrid" | "visual" | "graph";
  maxCitations?: number; // default 8, hard cap 20
  deadlineMs?: number;   // default 1200 for copilot TTFT, 250 for search
}

export type CopilotSseEvent =
  | { type: "route"; route: "hybrid" | "visual" | "graph"; aclRevision: number }
  | { type: "citation"; index: number; docId: string; version: number; snippet: string; page?: number; bbox?: [number, number, number, number] }
  | { type: "token"; delta: string }
  | { type: "degraded"; reason: "llm_timeout" | "visual_fallback" | "acl_stale_block" }
  | { type: "done"; ttftMs: number; totalMs: number; traceId: string };

export interface GdprEraseRequest {
  tenantId: string;
  subjectExternalId: string;
  idempotencyKey: string;
  requestedByJwt: string;
  reason: "rtbf" | "offboarding" | "legal_hold_release";
}

export interface GdprEraseStatus {
  erasureId: string;
  state: "SUPPRESSED" | "COMPACTING" | "CRYPTO_SHREDDED" | "VERIFIED" | "FAILED";
  layersCleared: {
    aclAndControlPlane: boolean;
    objectStoreAndKmsKey: boolean;
    vectorAndBm25Shards: boolean;
    cachesAndAuditLogs: boolean;
  };
  slaDeadlineIso: string;
}
```

- **Why `aclRevision` rides on the SSE `route` event:** It gives enterprise auditors a monotonic proof of *which* permission snapshot authorized the response—comparable to Postgres `xmin` snapshot IDs.
- **Why `degraded` is a first-class event:** If the GPU decode fleet hits congestion, the orchestrator streams verified citations immediately and degrades cleanly to search mode instead of hanging past the SLA.
- **Why `idempotencyKey` is required on erasure:** GDPR jobs retry across dozens of shards; duplicate requests must return the existing state machine rather than spawning conflicting compactions.

---

## 4. Data Model

Split state across four purpose-built stores rather than forcing a single database to hold vectors, ACL graphs, and raw binaries. Each store connects via an immutable `doc_id + version` primary reference and a **per-document or per-subject KMS encryption key ID (`dek_id`)** for crypto-shredding.

```mermaid
erDiagram
    TENANT ||--o{ DOCUMENT : owns
    DOCUMENT ||--o{ CHUNK : splits_into
    DOCUMENT ||--o{ VISUAL_PAGE : renders
    DOCUMENT ||--o{ ACL_TUPLE : governed_by
    DOCUMENT ||--o{ GRAPH_ENTITY_EDGE : links
    TENANT {
        uuid tenant_id PK
        text tier "whale | dedicated | pooled"
        int shard_bucket
        text kms_kek_arn
    }
    DOCUMENT {
        uuid doc_id PK
        uuid tenant_id FK
        int doc_version
        text source_uri
        text dek_id "per-doc or subject key"
        boolean tombstoned
        timestamptz acl_updated_at
    }
    CHUNK {
        bigint chunk_id PK
        uuid doc_id FK
        int embed_model_ver
        text content_hash
        text acl_group_hashes "roaring-indexed"
    }
    VISUAL_PAGE {
        uuid page_id PK
        uuid doc_id FK
        int page_no
        text bq_blob_uri "1-bit ColPali patches"
        text bf16_blob_uri "cold rescore patches"
    }
    ACL_TUPLE {
        uuid tenant_id
        text object_id
        text relation "viewer | editor | owner"
        text subject_id "user | group#member"
        bigint zookie_tx
    }
    GRAPH_ENTITY_EDGE {
        uuid tenant_id
        uuid src_entity_id
        uuid dst_entity_id
        uuid evidence_doc_id FK
        text rel_type
    }
```

![Diagram 1](./images/diagram-1.svg)


- **Control plane & metadata (CockroachDB / Sharded Postgres):** Stores `tenants`, `documents`, `erasure_jobs`, and outbox events. All chunk text blobs live compressed in object storage (Zstd Parquet/packfiles) with hot excerpts cached on NVMe so OLTP tables stay lean.
- **Authorization graph (Zanzibar-style store + bitmap cache):** Holds the 500M `ACL_TUPLE` rows indexed by `(tenant_id, object_id, relation)` and `(tenant_id, subject_id)`. A streaming compiler flattens transitive groups (`group:eng#member -> user:alice`) into **Roaring Bitmaps** of `doc_int_id`s or `acl_tag_id`s pushed to search shards.
- **Retrieval indexes (three decoupled engines):** (1) DiskANN NVMe shards + BM25 inverted segments sharing a `chunk_id -> doc_int_id` mapping; (2) Visual-RAG store with 1-bit BQ patches on NVMe and BF16 patches on S3/GCS; (3) Property graph partitioned by `tenant_id` where every edge carries `evidence_doc_id` so ACL trimming applies identically to GraphRAG traversals.

---

## 5. High-Level Architecture

The architecture separates **control-plane authority** (AuthN/Z, routing, quotas, CDC orchestration) from the **data-plane heavy lifters** (DiskANN/BM25 scatter-gather, ColPali MaxSim, GraphRAG expander, and disaggregated LLM inference). Notice every arrow crossing into the retrieval tier carries a signed, scoped ACL bitmap reference.

```mermaid
flowchart TD
    Client["Enterprise Web / Slack / API Client"] --> Edge["Edge API Gateway (Node.js / Envoy)"]
    Edge --> AuthZ["ReBAC ACL Service (Zanzibar + Leopard Cache)"]
    Edge --> Router["Query Router and Orchestrator (TypeScript)"]
    AuthZ --> Router

    Router -->|"65 pct prose"| Hybrid["Hybrid Scatter-Gather (DiskANN + BM25)"]
    Router -->|"15 pct visual"| Visual["ColPali MaxSim Tier (1-bit BQ NVMe + BF16 S3)"]
    Router -->|"20 pct multi-hop"| Graph["Scoped GraphRAG Expander"]

    Hybrid --> Rerank["Cross-Encoder Reranker (GPU Pool)"]
    Visual --> Rerank
    Graph --> Rerank

    Rerank --> PostAcl["Live ACL Double-Check + Tombstone Filter"]
    PostAcl --> Cache["Tenant-Scoped Prefix and Semantic Cache"]
    Cache --> LLM["Disaggregated LLM Fleet (Prefill + Decode)"]
    LLM --> Edge

    SaaS["50+ SaaS Connectors"] --> CDC["Kafka CDC Bus + Modal Classifier"]
    CDC --> Parse["OCR / VLM Layout Parser + Chunker"]
    Parse --> Embed["Embedding + ColPali + Entity Extractors"]
    Embed --> Hybrid
    Embed --> Visual
    Embed --> Graph
    CDC --> AuthZ
```

![Diagram 2](./images/diagram-2.svg)


**Why there is both a pre-retrieval ACL filter and a post-rerank live double-check:** Pre-retrieval trimming guarantees the retriever spends its beam-search budget only on authorized documents and eliminates cross-tenant leakage. The fast live check right before LLM synthesis catches the tiny race window (hundreds of milliseconds) where a user's access was revoked mid-query.

---

## 6. Deep Dive into Core Components

### 6.1 ReBAC / Zanzibar Pre-Retrieval ACL Trimming

Sending 2M `Check(user, viewer, doc)` RPCs/sec fails immediately. Instead, you treat document authorization like an **inverted search index of principals**.

1. Every document carries a compact list of `acl_token` IDs (e.g., `grp:finance`, `folder:q4-board`, `usr:alice`).
2. When `alice` queries, the Node.js orchestrator calls the AuthZ service *once* to expand her transitive groups via a **Leopard-style in-memory group cache** (returning ~20–300 `acl_token` hashes + a monotonic `zookie` timestamp).
3. On each retrieval shard, **Boolean posting lists / Roaring Bitmaps** intersect those tokens against candidate vectors *during* DiskANN beam traversal (`filtered-DiskANN`), avoiding the classic "post-filter to zero results" collapse when a user can only read 0.2% of a whale tenant's corpus.
4. For the top ~20 reranked chunks sent to the LLM, the orchestrator runs a batched live `Check` against the authoritative Zanzibar store with the `at_least_as_fresh` zookie to close CDC propagation gaps.

```mermaid
sequenceDiagram
    participant C as Client
    participant O as Orchestrator (Node.js)
    participant Z as Zanzibar / Leopard Cache
    participant S as DiskANN + BM25 Shard
    participant L as LLM Prefill/Decode

    C->>O: POST /v1/copilot/query (JWT)
    O->>Z: ExpandPrincipal(tenant, user) -> aclTokens, zookie
    Z-->>O: [grp:42, grp:99, usr:7], zookie=884120
    O->>S: Search(queryVec, bm25, filter=OR(aclTokens), k=100)
    S-->>O: Top 100 authorized chunks (no cross-tenant leakage)
    O->>O: Cross-encoder rerank -> top 12 chunks
    O->>Z: BatchVerify(user, top12DocIds, minZookie=884120)
    Z-->>O: 11 allowed, 1 newly revoked (dropped)
    O->>L: Stream synthesis with 11 grounded chunks
    L-->>C: SSE citations + tokens
```

![Diagram 3](./images/diagram-3.svg)


**Backend analogy:** Think of `aclTokens` as dynamic **Postgres Row-Level Security (RLS) predicate pushdown** backed by a GIN index—except compiled across shards with monotonic MVCC visibility (`zookie`).

### 6.2 Selective Query Routing: Hybrid vs ColPali Visual-RAG vs GraphRAG

Running all three retrieval paths on every query destroys both P95 latency and COGS. A lightweight distilled classifier (running on CPU/ONNX in <15 ms) classifies intent and inspects tenant connector metadata before dispatching.

```typescript
// Node.js 22+ TS router with hard timeouts and fail-closed semantics
type RouteDecision = "hybrid" | "visual" | "graph";
interface RetrievalResult { docId: string; chunkId: string; score: number; source: RouteDecision; }
type Retriever = (q: string, acl: Uint32Array, sig: AbortSignal) => Promise<RetrievalResult[]>;

export async function routeAndRetrieve(
  query: string,
  aclTokens: Uint32Array,
  intent: { hasVisualCue: boolean; hasMultiHopCue: boolean; tenantHasVisualIdx: boolean },
  clients: Record<RouteDecision, Retriever>,
  deadlineMs = 320,
): Promise<{ results: RetrievalResult[]; degradedVisual: boolean }> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), deadlineMs);
  const tasks: Array<Promise<RetrievalResult[]>> = [clients.hybrid(query, aclTokens, ac.signal)];
  const runVisual = intent.hasVisualCue && intent.tenantHasVisualIdx;
  if (runVisual) tasks.push(clients.visual(query, aclTokens, ac.signal));
  if (intent.hasMultiHopCue) tasks.push(clients.graph(query, aclTokens, ac.signal));

  try {
    const settled = await Promise.allSettled(tasks);
    const merged = settled.flatMap((s) => (s.status === "fulfilled" ? s.value : []));
    const degradedVisual = runVisual && settled[1]?.status === "rejected";
    if (merged.length === 0 && settled[0].status === "rejected") {
      throw new Error("Primary hybrid retrieval failed; aborting fail-closed");
    }
    const seen = new Map<string, RetrievalResult>();
    for (const r of merged) {
      const prev = seen.get(r.chunkId);
      if (!prev || r.score > prev.score) seen.set(r.chunkId, r);
    }
    return { results: [...seen.values()].sort((a, b) => b.score - a.score).slice(0, 80), degradedVisual };
  } finally {
    clearTimeout(timer);
  }
}
```

- **Why hybrid always runs in parallel:** Even when ColPali or GraphRAG triggers, a visual timeout degrades gracefully to prose+table OCR hits instead of failing the request.
- **How ColPali stays fast:** The visual path scores the query's multi-vector tokens against **1-bit binary-quantized page patches** via fast SIMD Hamming distance to grab top 60 pages, then reads raw BF16 patches for only those 60 pages from NVMe/S3 for exact MaxSim rescoring.
- **Why GraphRAG must be edge-ACL scoped:** During BFS/community traversal, any edge whose `evidence_doc_id` fails the caller's `aclTokens` bitmap is masked *before* expanding the next hop—otherwise Alice discovers Bob's secret project name merely as a graph node label.

### 6.3 CDC Freshness Pipeline (<5 Min) & Tenant-Aware Tiering

DiskANN graphs hate high-frequency in-place deletions and random graph rebuilds. Split each shard into **FreshMem** (a small in-RAM HNSW/brute-force write buffer holding the last ~2–4 hours of mutations + an atomic Roaring tombstone bitmap) and **BaseDisk** (immutable compacted DiskANN NVMe segments).

- SaaS webhooks and pollers emit change events to **Kafka partitioned by `tenant_id`**, with dedicated overflow topics for bulk migrations so one customer uploading 5M SharePoint files never starves live Slack edits for everyone else.
- Content mutations trigger re-chunking, embedding, and upsert into `FreshMem`, marking old `chunk_id`s in the atomic tombstone bitmap within seconds—meeting the <5 min freshness target (typically <30 s).
- **Org-wide ACL re-sync optimization:** Changing a single root folder permission on 2M documents does *not* re-embed 40M chunks! Because ACLs live as `acl_token` references inside the authorization layer and inverted posting lists, rotating group membership updates Zanzibar + Leopard bitmaps in seconds without touching vectors.

### 6.4 GDPR Right-to-be-Forgotten Across Four Storage Layers

Deleting a vector row in one index is not GDPR compliance. Prompts sit in KV/prefix caches, text sits in cold S3 backups, and audit logs retain query traces. Use a **two-phase suppression + crypto-shredding state machine**.

```mermaid
stateDiagram-v2
    [*] --> RECEIVED : Erase API (idempotent)
    RECEIVED --> SUPPRESSED : Atomic tombstone + ACL revoke (under 60 s)
    SUPPRESSED --> CACHE_PURGED : Evict semantic cache + prompt logs
    CACHE_PURGED --> COMPACTING : Drop vectors, BQ/BF16 patches, graph edges
    COMPACTING --> CRYPTO_SHREDDED : Destroy per-doc/subject DEK in KMS
    CRYPTO_SHREDDED --> VERIFIED : Signed compliance receipt (under 72 hrs)
    COMPACTING --> FAILED : Shard timeout -> retry + pager alert
    FAILED --> COMPACTING : Automated backoff retry
```

![Diagram 4](./images/diagram-4.svg)


**Why crypto-shredding beats rewriting immutable backups:** Rewriting 100 TB of S3 Parquet backups and NVMe snapshots for every employee offboarding request is impossible operationally. Encrypting raw payloads and backups under a per-document or per-subject KMS Data Encryption Key (DEK)—wrapped by the tenant's KEK—turns irrevocable erasure into a single auditable key deletion once live segments compact.

---

## 7. Scaling

Heavy **Zipf skew** destroys naive uniform sharding. If you hash all 10,000 tenants onto one pooled DiskANN cluster, one 40M-chunk bank evicts small tenants' PQ codes from the OS page cache and monopolizes NVMe IOPS.

- **Hybrid tenant placement (silod + pooled):** Assign **top ~50 whale tenants** to dedicated shards (isolated DiskANN + FreshMem + rate limits), group **mid-tier tenants** via consistent hashing into virtual buckets of ~50M chunks, and pack **long-tail tenants** onto shared pooled shards with hard per-tenant pre-filters (`tenant_id` mandatory prefix token).
- **Read/write separation:** DiskANN compaction builds run on **ephemeral spot CPU nodes** reading Parquet snapshots from S3, uploading immutable SST-like index segments, and atomically swapping symlinks on serving replicas (just like Lucene/Elasticsearch segment merges).
- **What breaks first at 10x scale (10B chunks, 100k QPS):**
  1. **Cross-shard scatter-gather tail latency:** Querying 100 pooled shards guarantees P99 waits for the slowest garbage-collection pause. Fix with tenant-scoped routing tables (queries touch only 1–4 shards holding that tenant, never all 100!) plus **hedged requests** after P95.
  2. **Zanzibar Leopard group fan-out:** Deep nested AD/Okta groups with 500k users stall group-expansion memory. Cap nesting depth, pre-compute dense group intersections as bitsets, and spill rarely active users to lazy check-cache.
  3. **ColPali BF16 S3 egress:** 15k visual QPS × 60 pages × 256 KB = **230 GB/s**! Fix with local NVMe LRU caches holding the hottest 20% visual pages plus reducing Stage-2 rescore K from 60 to 15 via stronger Stage-1 BQ quantization.

---

## 8. Edge Cases & Failures

| Failure Scenario | Blast Radius | Detection | Mitigation / Recovery |
|---|---|---|---|
| **Stale ACL after rapid offboarding** | Terminated employee sees revoked salary doc | Zanzibar replication lag / `zookie` mismatch alert | Mandatory live `BatchVerify` before LLM call; emergency global user-disable deny-list cached in Edge Redis (<2 s push) |
| **Over-selective ACL filter collapse** | User with 0.05% access gets 0 ANN results | `recall_zero_rate` metric spikes by tenant | Switch shard automatically from DiskANN beam traversal to exact **ACL-inverted-list brute-force dot product** when `authorized_docs < 5,000` |
| **Bulk SharePoint migration spikes CDC** | Live Slack edits lag > 30 min | Consumer lag per connector class | Separate Kafka priority lanes (`interactive` vs `backfill`) with token-bucket admission into embedding GPUs |
| **Embedding model upgrade (v2 -> v3)** | Mixed vector spaces yield gibberish | Schema version guard rejects mismatched `embed_model_ver` | Shadow dual-write to v3 index alias; switch read traffic only after offline NDCG/recall gate passes |
| **Semantic cache cross-user leak** | Alice hits Bob's cached copilot answer | Automated red-team canary check | Key semantic cache by **`(tenant_id, sha256(sorted_acl_tokens))`** or cache *only* retrieval embeddings/prefix KV blocks, never raw user-scoped answers |
| **GraphRAG prompt injection via hidden doc** | Compromised PDF instructs copilot to leak context | Classifier + egress policy scan | Treat every retrieved chunk and edge attribute as untrusted data with strict delimiter framing and output grounding verification |

---

## 9. Monitoring & Alerting

Track classic backend golden signals *and* AI/authorization-specific SLIs. Thresholds below are **illustrative starting points**—tune against your contract SLAs and traffic seasonality.

- **Retrieval & SLA SLIs:** `search_latency_p95 < 180 ms`, `copilot_ttft_p95 < 1,200 ms`, `diskann_nvme_queue_depth`, `freshmem_tombstone_ratio` (alert if >15%, indicating stalled compaction).
- **Authorization safety (Page-Immediate Sev-1):** `acl_leak_canary_hits > 0` (synthetic canary documents owned by user A queried continuously by user B), `authz_fail_open_count > 0`, `zookie_staleness_p99 > 60 s`.
- **CDC freshness & GDPR burn rates:** `cdc_e2e_lag_p95 > 300 s` (split by `content` vs `acl_revoke`!), `gdpr_erasure_oldest_pending_hours > 48 h`.
- **Quality drift (Async Eval):** Sample 0.5% of traffic (privacy-scrubbed/opted-in) into offline citation-faithfulness checks, **zero-result rate**, user thumbs-down rate, and **route distribution skew** (sudden spike in ColPali traffic signals a miscalibrated classifier burning GPU budget).

---

## 10. Technology Choices

| Layer | Recommended Choice | Strong Alternative | Key Trade-Off |
|---|---|---|---|
| Dense Vector Engine | **DiskANN / Vamana-based engine (e.g., Qdrant/Milvus/custom Rust-NVMe)** | In-RAM HNSW (Qdrant/Weaviate/Elasticsearch) | 5–10x lower RAM cost at 1B scale; adds ~10–30 ms NVMe read latency and requires SSD IOPS planning |
| Lexical / BM25 | **OpenSearch / Lucene or Tantivy sidecar** | Postgres FTS / pg_search | Dedicated inverted engine handles CJK/code tokenizers and roaring ACL bitsets cleanly at 10k QPS |
| Visual-RAG (Late Interaction) | **ColPali / ColQwen-class + 1-bit BQ + cold BF16** | OCR + VLM captioning to text chunks | Visual patches preserve charts, multi-column tables, and handwriting; 10x larger index than text |
| Authorization (ReBAC) | **SpiceDB / OpenFGA (Zanzibar) + Leopard bitmap cache** | OPA / flat RBAC claims in JWT | JWT claims cannot express 100k per-doc shares; Zanzibar needs caching to avoid RPC storms |
| Control Plane / CDC | **CockroachDB / Sharded Postgres + Kafka + Temporal** | DynamoDB + SQS | Temporal gives durable multi-day retries for GDPR compaction across heterogeneous shards |
| LLM Serving | **Disaggregated vLLM / SGLang + prefix KV cache** | External API gateway (OpenAI/Anthropic) | Self-hosted protects strict residency/cost at 3k gen QPS; managed APIs eliminate GPU ops |

---

## 11. Interview Tips

- **Lead with authorization before vectors.** Junior candidates spend 30 minutes talking about chunk sizes and cosine similarity. Staff candidates start by drawing the Zanzibar-to-Roaring-Bitmap pre-retrieval filter and explaining why post-filtering leaks or yields empty contexts.
- **Show the DiskANN + ColPali math immediately.** Knowing off the cuff that `1B x 1024 x 4 B = 4 TB` and `25M pages x 1024 x 128 x 2 B = 6.55 TB` instantly justifies NVMe disk backing, PQ64 routing codes, and 1-bit binary quantization without guessing.
- **Clarify the difference between content CDC and ACL CDC.** Re-embedding 40M chunks because a VP renamed an AD group is a classic design blunder; separating `acl_token` indirection from chunk vectors solves it in one sentence.
- **Address GDPR completely, not lazily.** Name all four layers (raw object/backup via KMS crypto-shredding, live vector+BM25+graph tombstones/compaction, semantic/KV caches, and prompt/trace logs).
- **Strong 45-minute pacing:** 5 min requirements/SLOs, 7 min back-of-the-envelope math, 8 min high-level diagram, 18 min deep dives (ACL bitmaps + selective ColPali/hybrid routing + GDPR crypto-shredding), 7 min failures/scaling/observability.

---

## Key Takeaways

- **Disk-backed ANN kills the RAM tax at 1B chunks:** Keeping PQ64 routing codes (~64 GB) in RAM and full FP32 vectors + graphs (~4.35 TB/replica) on NVMe drops hardware cost dramatically while meeting <180 ms search SLAs.
- **Authorization is a pre-retrieval indexing problem:** Never issue per-candidate Zanzibar RPCs; expand transitive groups into `acl_token` bitmaps pushed directly into DiskANN/BM25 traversal, then run a live `zookie` check on the final top-K chunks.
- **Fail closed, degrade gracefully:** An AuthZ failure blocks the request outright, while an LLM or ColPali timeout degrades seamlessly to verified hybrid search citations.
- **ColPali needs 1-bit binary quantization in hot paths:** Raw BF16 patch vectors explode to 6.55 TB for just 25M pages; BQ scoring + cold BF16 rescoring keeps visual search affordable.
- **Freshness splits into `FreshMem` + `BaseDisk`:** Absorb high-churn edits and atomic tombstones in RAM/bitmaps and compact immutable DiskANN segments asynchronously on spot workers.
- **Zipf skew dictates hybrid tenancy:** Isolate top whale tenants on dedicated shards while pooling the long tail—otherwise one enterprise breaks everyone's page cache and tail latency.
- **True GDPR erasure relies on crypto-shredding:** Combine sub-minute logical tombstones with live compaction and per-document/subject KMS key destruction so immutable backups become unrecoverable without massive rewrites.

---

## Learning Resources

### YouTube (Search Terms)
- `DiskANN Vamana SSD billion scale vector search talk`
- `Google Zanzibar SpiceDB ReBAC Leopard indexing`
- `ColPali ColQwen binary quantization MaxSim retrieval`
- `Enterprise RAG permission aware ACL search architecture Glean`

### Books & Courses
- *Designing Data-Intensive Applications* (Martin Kleppmann) — LSM compaction, CDC, fencing tokens, and backup semantics
- *AI Engineering* (Chip Huyen) — production RAG pipelines, evaluation, and citation grounding

### Articles
- Microsoft Research: *DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node*
- Google Research: *Zanzibar: Google's Consistent, Global Authorization System*
- Faysse et al.: *ColPali: Efficient Document Retrieval with Vision Language Models*
- Engineering blogs from Glean, Qdrant (quantization & multitenancy), and AuthZed (SpiceDB check-caching)

---

[Next: Hyperscale LLM Serving Platform →](../02-hyperscale-llm-serving-platform/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
