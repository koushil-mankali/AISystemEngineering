# AI Storage & State Architecture

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [02 - AI Capacity Estimation & SLA Engineering](../02-ai-capacity-estimation-and-sla-engineering/README.md), [Vector Databases](../../../AIEngineering/03-retrieval-and-rag/03-vector-databases/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Map every AI artifact (source docs, embeddings, agent checkpoints, traces, permissions, KV metadata) to the right storage engine among six backend stores.
- Eliminate dual-write bugs between Postgres, vector indexes, and object storage using the **transactional outbox + CDC** pattern.
- Protect long-running agent tool calls from split-brain retries and zombie workers using **distributed leases and monotonic fencing tokens**.
- Design append-only event/trace logs with explicit consistency, retention, and deletion (tombstone / crypto-shredding) semantics.

---

## Introduction

A well-run hospital never keeps X-ray films taped to the ER whiteboard, and never treats the ER whiteboard as the patient's legal chart. The chart lives in a locked system of record, the images sit in a cheap archive, the ER whiteboard handles fast ephemeral handoffs, and hospital security maintains a relationship graph of who is allowed to visit which room.

AI platforms fail when engineers jam *every* new workload into whichever database they installed first. Vectors, multi-GB PDFs, rate-limit counters, tenant ACLs, agent checkpoints, and LLM trace streams have wildly different access patterns and durability rules. Choosing the right combination — and keeping them consistent without distributed 2-phase commits — is **AI storage and state architecture**. (For ANN indexing internals like HNSW/IVF/BM25, see [Vector Databases](../../../AIEngineering/03-retrieval-and-rag/03-vector-databases/README.md).)

---

## The Problem It Solves

As a Node.js backend engineer, you already know dual writes break in production. AI multiplies the failure surface because one "document upload" or "agent turn" touches four or five storage systems asynchronously:

- **Ghost documents in RAG:** Deleting a file in Postgres while forgetting its chunks in a vector DB leaks deleted (or unauthorized) data straight into LLM prompts.
- **Zombie agent tool calls:** Worker A freezes during a Node.js GC pause or network hiccup; Worker B takes over the job and executes a refund; Worker A wakes up and issues a *second* refund because nobody checked a fencing token.
- **Bloated OLTP databases:** Storing raw PDF blobs, 50-turn trace JSON payloads, and 1536-dim vectors for 100M chunks inside one primary Postgres instance destroys buffer-pool hit rates and stalls transactional queries.
- **Unrecoverable drift:** Without an immutable event/trace log and versioned source blobs, you cannot re-embed after a model upgrade or replay why an agent chose a bad action.

---

## Core Concepts

### The Six-Store AI Data Plane

```mermaid
flowchart TD
    API["Node.js API & Agent Runtime"]
    API --> PG["Relational SoR (Postgres): metadata, docs, billing, outbox, leases"]
    API --> RED["Redis / Valkey: rate limits, short-term session, semantic cache, KV index"]
    API --> GDB["Graph / ReBAC Store: entities, org hierarchies, permission tuples"]
    API --> OBJ["Object Store + Iceberg/Delta: raw blobs, Parquet chunks, eval datasets, traces"]
    PG -. "Outbox / CDC (Kafka or poller)" .-> VEC["Vector Index (pgvector or Dedicated Vector DB)"]
    PG -. "Async compaction" .-> OBJ
    API --> LOG["Append-Only Event / Trace Log (OTel -> ClickHouse / Iceberg)"]
```

![Diagram 1](./images/diagram-1.svg)


| Store | Primary AI Role | Consistency & Durability | Latency Class | Avoid Putting Here |
|---|---|---|---|---|
| **Relational SoR (Postgres)** | Metadata, tenant ownership, ACL version, agent state, outbox, billing | Strong (ACID) | Few ms | Multi-MB blobs, huge traces |
| **Postgres + `pgvector`** | Unified relational + vector search up to ~10–20M rows per cluster | Strong (same TX) | Low tens of ms | Heavy 100M+ write fleets |
| **Dedicated Vector DB** | High-QPS / 50M+ multi-tenant filtered ANN, independent shard scaling | Eventual (CDC) | Few to tens of ms | SoR source text, billing |
| **Object Store + Iceberg/Delta** | Raw PDFs/audio, Parquet eval sets, corpora, cold trace archives | Strong write; snapshots | Tens–hundreds ms | Hot point lookups |
| **Redis / Valkey** | Lua rate/token limits, session state, KV-prefix maps, short locks | Ephemeral / AP-leaning | Sub-ms to few ms | Sole copy of checkpoints |
| **Graph DB / ReBAC** | Multi-hop knowledge graphs, Zanzibar-style authz tuples | Bounded-stale (zookie) | Few to tens of ms | Flat vector or log streams |

### Transactional Outbox + CDC (Zero Dual Writes)

Never execute `await db.insert(doc); await vectorDb.upsert(chunks);` inside a single HTTP handler. If the process crashes, the network blips, or the vector DB returns `503` after Postgres commits, your two stores silently diverge.

Instead, write the **business mutation** and an **outbox event row** inside **one local Postgres transaction**. A separate relay (either a Debezium/CDC stream into Kafka or a `FOR UPDATE SKIP LOCKED` Node.js worker) publishes those rows asynchronously to embedding workers, vector DBs, and object-store indexers. Downstream consumers **must be idempotent** (deduplicating on `event_id` and rejecting older `doc_version` numbers).

```mermaid
sequenceDiagram
    participant API as Node.js API
    participant PG as Postgres (SoR + Outbox)
    participant CDC as CDC / Outbox Relay
    participant EMB as Embedding Worker
    participant VEC as Vector Index
    API->>PG: BEGIN, UPSERT docs + INSERT outbox(event_id, doc_version), COMMIT
    PG-->>API: 200 OK (durable, zero dual write)
    CDC->>PG: Read committed WAL / SKIP LOCKED rows
    CDC->>EMB: Publish event (at-least-once)
    EMB->>VEC: Upsert chunks IF incoming doc_version >= stored version
    VEC-->>EMB: Ack (idempotent on duplicate replay)
    EMB->>PG: Record sync checkpoint / mark processed
```

![Diagram 2](./images/diagram-2.svg)


### Distributed Leases and Monotonic Fencing Tokens

When an agent job takes 30–300 seconds (research, code edits, multi-step API calls), you cannot hold a Postgres row lock across an LLM request. You hand out a **time-bounded lease** with a **monotonic fencing token** (an integer strictly incremented on every lease acquisition, backed by Postgres `BIGSERIAL`/sequence or Raft-backed etcd/ZooKeeper — *never* a bare Redis `SET NX` lock without a fenced target).

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> LEASED : acquire (fence=k, TTL)
    LEASED --> HEARTBEATING : renew before TTL/2
    HEARTBEATING --> LEASED : lease extended
    LEASED --> COMPLETED : commit with fence=k
    HEARTBEATING --> LEASE_EXPIRED : crash or GC pause > TTL
    LEASE_EXPIRED --> LEASED : takeover (fence=k+1)
    COMPLETED --> [*]
```

![Diagram 3](./images/diagram-3.svg)


The crucial trick is **enforcement at the destination**: Worker A might wake up from a 15-second pause still believing it owns the lease. When it tries to write the checkpoint or mutate the external tool ledger with `fence=1`, the destination rejects it because `fence=2` has already been observed.

### Append-Only Event & Trace Logs

Agents and RAG pipelines need **immutable audit trails**: prompt version, retrieved chunk IDs + scores, tool call inputs/outputs, token usage, latency splits, and model ID. Treat traces as **append-only events** (partitioned by day/tenant in ClickHouse or Apache Iceberg/Parquet on S3), never as mutable `UPDATE`-in-place Postgres rows. For GDPR/CCPA deletion, either **crypto-shred** per-user payload fields (delete the user's KMS key) or run scheduled Iceberg/Delta compaction deletes while honoring tombstones immediately in hot indexes.

---

## How It Works (Step by Step)

Trace a minimal Postgres schema tying transactional outbox, leases, and vector chunks together:

```mermaid
erDiagram
    DOCUMENTS ||--o{ OUTBOX_EVENTS : emits
    DOCUMENTS ||--o{ CHUNKS : embeds_into
    AGENT_JOBS ||--o{ AGENT_EVENTS : appends
    DOCUMENTS {
        uuid id PK
        uuid tenant_id
        bigint doc_version
        text status
        text object_uri
    }
    OUTBOX_EVENTS {
        bigserial seq PK
        uuid event_id UK
        uuid doc_id FK
        bigint doc_version
        text event_type
        jsonb payload
        timestamptz published_at
    }
    CHUNKS {
        uuid chunk_id PK
        uuid doc_id FK
        bigint doc_version
        text text_excerpt
        text embedding_model
    }
    AGENT_JOBS {
        uuid job_id PK
        bigint last_fence
        text lease_owner
        timestamptz lease_expires_at
        text status
    }
    AGENT_EVENTS {
        bigserial seq PK
        uuid job_id FK
        bigint fence_token
        text kind
        jsonb payload
    }
```

![Diagram 4](./images/diagram-4.svg)


1. **Tenant writes/deletes a document:** Node.js updates `DOCUMENTS` (`doc_version = doc_version + 1`, or sets `status = 'DELETED'`) and inserts an `OUTBOX_EVENTS` row in the **same transaction**.
2. **Relay publishes at-least-once:** Debezium tails Postgres WAL (or a worker polls `OUTBOX_EVENTS` with `SKIP LOCKED`), pushing events to Kafka/BullMQ.
3. **Consumer guards versions:** For `UPSERT`, embed and write chunks tagged with `doc_version`, ignoring stale events where `incoming_version < current_version`. For `DELETE`, insert a **tombstone** immediately so RAG retrieval filters out the doc even before vector compaction finishes.
4. **Agent claims a job:** Worker acquires a lease incrementing `AGENT_JOBS.last_fence` atomically inside Postgres.
5. **Every side effect passes the fence:** External writes, idempotent tool ledgers, and checkpoint commits verify `incoming_fence >= last_fence` and deduplicate via `(job_id, step_id)` idempotency key.

---

## Hands-On Example

Run this self-contained TypeScript simulation directly with **Node.js 22+** (`node ch03_fencing_outbox.ts`). It proves that a stale zombie worker cannot corrupt state after lease expiration, and that duplicate outbox delivery is harmless.

```ts
// Transactional Outbox + Monotonic Fencing Token simulation (Node.js 22+ native TypeScript)
// Simulates worker crash/GC pause where a stale zombie worker tries to commit a tool call.

interface OutboxRow { eventId: string; jobId: string; payload: Record<string, unknown>; published: boolean; }
interface Lease { jobId: string; holderId: string; fenceToken: number; expiresAtMs: number; }

class ControlPlaneStore {
  private nextFence = 1;
  private leases = new Map<string, Lease>();
  private jobs = new Map<string, { status: string; lastFence: number; result?: string }>();
  public outbox: OutboxRow[] = [];
  public appliedEventIds = new Set<string>(); // idempotent consumer dedupe set
  public vectorIndex = new Map<string, { docId: string; fence: number; text: string }>();

  acquireLease(jobId: string, workerId: string, nowMs: number, ttlMs: number): Lease | null {
    const existing = this.leases.get(jobId);
    if (existing && existing.expiresAtMs > nowMs) return null; // still validly held
    const lease: Lease = { jobId, holderId: workerId, fenceToken: this.nextFence++, expiresAtMs: nowMs + ttlMs };
    this.leases.set(jobId, lease);
    if (!this.jobs.has(jobId)) this.jobs.set(jobId, { status: "RUNNING", lastFence: 0 });
    return lease;
  }

  commitFencedResult(jobId: string, fenceToken: number, eventId: string, text: string): { ok: boolean; reason?: string } {
    const job = this.jobs.get(jobId);
    if (!job) return { ok: false, reason: "JOB_NOT_FOUND" };
    if (fenceToken < job.lastFence) return { ok: false, reason: `STALE_FENCE (got ${fenceToken}, current >= ${job.lastFence})` };
    job.lastFence = fenceToken; job.status = "COMPLETED"; job.result = text;
    this.outbox.push({ eventId, jobId, payload: { docId: jobId, fence: fenceToken, text }, published: false });
    return { ok: true };
  }

  flushOutboxToVectorIndex(): string[] {
    const logs: string[] = [];
    for (const row of this.outbox) {
      if (row.published) continue;
      for (const attempt of [1, 2]) { // deliberate duplicate delivery
        if (this.appliedEventIds.has(row.eventId)) { logs.push(`dedupe skip event=${row.eventId} attempt=${attempt}`); continue; }
        const docId = String(row.payload.docId), fence = Number(row.payload.fence);
        const existing = this.vectorIndex.get(docId);
        if (existing && existing.fence > fence) logs.push(`ignore stale vector event=${row.eventId} fence=${fence}`);
        else { this.vectorIndex.set(docId, { docId, fence, text: String(row.payload.text) }); logs.push(`upsert vector doc=${docId} fence=${fence} attempt=${attempt}`); }
        this.appliedEventIds.add(row.eventId);
      }
      row.published = true;
    }
    return logs;
  }
}

const store = new ControlPlaneStore();
const leaseA = store.acquireLease("job-42", "worker-A", 0, 10_000)!;
console.log(`1. worker-A leased fence=${leaseA.fenceToken}`);
const leaseB = store.acquireLease("job-42", "worker-B", 12_000, 10_000)!;
console.log(`2. worker-B leased fence=${leaseB.fenceToken}`);
console.log("3. worker-B commit:", store.commitFencedResult("job-42", leaseB.fenceToken, "evt-b1", "final-answer-v2"));
console.log("4. worker-A commit:", store.commitFencedResult("job-42", leaseA.fenceToken, "evt-a1", "stale-answer-v1"));
console.log("5. outbox flush:", store.flushOutboxToVectorIndex());
console.log("6. final vector state:", store.vectorIndex.get("job-42"));
```

Executed output (`node ch03_fencing_outbox.ts`):

```text
1. worker-A leased fence=1
2. worker-B leased fence=2
3. worker-B commit: { ok: true }
4. worker-A commit: { ok: false, reason: 'STALE_FENCE (got 1, current >= 2)' }
5. outbox flush: [
  'upsert vector doc=job-42 fence=2 attempt=1',
  'dedupe skip event=evt-b1 attempt=2'
]
6. final vector state: { docId: 'job-42', fence: 2, text: 'final-answer-v2' }
```

- **Why `worker-A` fails safely:** The destination compares `fenceToken` against `job.lastFence`, rejecting stale commits regardless of client clocks or pause duration.
- **Subtle real-world gap to close too:** Notice `commitFencedResult` checks `fenceToken < job.lastFence`, so if Worker B had *not* committed yet when Worker A woke up, Worker A would pass! In production, advance `job.lastFence = lease.fenceToken` **immediately inside `acquireLease`** (same row update) so `worker-A`'s `fence=1` is rejected the instant `worker-B` acquires `fence=2`.
- **Why outbox + dedupe beats 2PC:** Duplicate delivery (`attempt=2`) triggers a clean no-op instead of double writes or blocked locks.

---

## Real-World Examples / In Practice

| Tool / Product | Category | Why Architects Pick It |
|---|---|---|
| **PostgreSQL + `pgvector` / `pgvectorscale`** | Unified SoR + vector | ACID joins with tenant ACLs; zero CDC sync bugs while dataset fits comfortable RAM/NVMe |
| **Qdrant / Turbopuffer / Pinecone / Milvus** | Dedicated vector DBs | Object-storage-backed or sharded HNSW/DiskANN, strong multi-tenant isolation at large scale |
| **S3 + Apache Iceberg / Delta Lake** | Lakehouse storage | Time travel, schema evolution, cheap cold storage for raw corpora, evals, and trace archives |
| **Debezium + Kafka / NATS JetStream** | Outbox & CDC fabric | Turns Postgres WAL into replayable at-least-once streams for embedding & graph indexing |
| **Redis / Valkey (with Lua scripts)** | Fast ephemeral state | Atomic token-bucket / sliding-window rate limits, session caches, KV prefix routing tables |
| **SpiceDB / OpenFGA / Neo4j** | ReBAC / Graph DB | Fast permission checks (`check(user, view, doc)`) and multi-hop entity relationships |

**Important nuance:** Never rely on **purely client-side clocks or bare Redis `SET NX` TTL locks** for financial or destructive agent side effects. Redis replication is asynchronous — failover can grant the same lock to two workers simultaneously. Store fencing tokens in a linearizable store (Postgres primary, etcd, or consensus DB) and enforce them at the target table/API.

### Practical Meaning for Node.js Backend Engineers

Here are the two Postgres SQL patterns you will copy into almost every production AI backend (illustrative SQL — run against a real Postgres 16+ database with parameterized queries in `pg` / Drizzle / Prisma):

```sql
-- 1. Atomic lease acquisition: bumps last_fence IMMEDIATELY so stale workers cannot commit even before new worker writes
UPDATE agent_jobs
SET lease_owner = $1,
    last_fence = last_fence + 1,
    lease_expires_at = now() + ($2 || ' seconds')::interval
WHERE job_id = $3
  AND (lease_expires_at IS NULL OR lease_expires_at < now())
RETURNING last_fence, lease_expires_at;

-- 2. Outbox relay worker query (safe across N concurrent Node.js workers without duplicate locks)
WITH batch AS (
  SELECT seq FROM outbox_events
  WHERE published_at IS NULL
  ORDER BY seq
  LIMIT 100
  FOR UPDATE SKIP LOCKED
)
UPDATE outbox_events o
SET published_at = now()
FROM batch b
WHERE o.seq = b.seq
RETURNING o.event_id, o.doc_id, o.doc_version, o.event_type, o.payload;
```

- **Why bump `last_fence` on acquire:** Even if Worker B is still halfway through its LLM call, Worker A's stale `fence` is already lower than `last_fence` and fails immediately.
- **Why `SKIP LOCKED` works for Node.js fleets:** Ten horizontally scaled relay pods pull non-overlapping batches concurrently with zero lock contention.
- **One catch with `UPDATE ... published_at = now()`:** Only mark `published_at` *after* Kafka/BullMQ acks the message (select first in a transaction, publish, then mark, OR use Debezium tailing WAL directly so crashes never skip a row).
- **Idempotent external tools:** External APIs like Stripe or Slack do not understand your Postgres `fence_token`; pass a deterministic **`Idempotency-Key` (`${jobId}:${stepName}`)** and record intent in a local ledger *before* calling the network.

---

## Trade-offs and When NOT to Use It

| Pattern | Benefit | Cost / Trade-off | Skip When |
|---|---|---|---|
| **Single Postgres + `pgvector`** | Zero sync lag, trivial ops, ACID ACL joins | Vector scans share CPU/IO with OLTP writes | Multi-hundred-million vectors or isolated high-QPS ANN SLA |
| **Dedicated Vector DB + CDC** | Independent scaling, object-backed cost tiers | Eventual consistency lag, extra infra & tombstone logic | Small/medium internal RAG (<5M chunks) with low write QPS |
| **Transactional Outbox + Kafka** | Zero dual-write bugs, replayable pipelines | Seconds of indexing lag, dead-letter queue operations | Ephemeral scratch embeddings discarded on disconnect |
| **Fencing tokens + idempotent ledger** | Prevents zombie agent double actions | Extra DB round-trip per tool mutation | Read-only stateless Q&A agents with zero side effects |

---

## Failure Modes and Debugging

- **Symptom: Deleted document still shows up in RAG answers minutes or hours later.**
  - *Cause:* Missing tombstone filter at retrieval time, or outbox consumer crashed on a poison message ahead of the delete event.
  - *Fix:* Always verify candidate chunk IDs against hot Postgres status / ReBAC ACLs (or a fast Redis tombstone set) *before* sending chunks to the LLM prompt, and alert on outbox consumer lag.
- **Symptom: Duplicate chunks appear in vector DB after a rolling deploy.**
  - *Cause:* Non-deterministic chunk IDs (random `uuidv4()`) on at-least-once replay.
  - *Fix:* Derive chunk IDs deterministically: `sha256(doc_id + ":" + chunk_index + ":" + embedding_model_version)`.
- **Symptom: Postgres `outbox_events` table balloons to 50 GB and slows vacuums.**
  - *Cause:* Retaining published rows forever inside the hot table.
  - *Fix:* Partition `outbox_events` by day/hour and `DROP TABLE` old partitions (or delete in small batches after archival to Iceberg/S3).
- **Symptom: Agent repeats a paid tool call after Node.js pod OOMKill.**
  - *Cause:* Worker died *after* calling external API but *before* committing checkpoint; retry ran without an idempotency key or intent log.
  - *Fix:* Write an outbox/intent row (`PENDING`), call the external API with a deterministic `Idempotency-Key`, then reconcile status cleanly.

---

## Common Misconceptions

- **"A Redis `SET key token NX PX 30000` lock makes my agent worker safe."**
  Correction: A lock only prevents overlap while the client believes it holds it and Redis never fails over. Without a **monotonic fencing token checked by the destination**, GC pauses and partitions still create zombie double writes.
- **"Two-phase commit across Postgres and Pinecone is necessary for consistency."**
  Correction: Cross-vendor 2PC hurts availability and is unsupported by most vector SaaS APIs. Use **transactional outbox + versioned idempotent consumers + read-time ACL/tombstone checks**.
- **"We should store full multi-turn LLM traces in Postgres JSONB for querying."**
  Correction: High-volume traces trigger table bloat, WAL amplification, and cache eviction. Write traces asynchronously via OpenTelemetry into ClickHouse, Iceberg, or an observability store.
- **"Switching embedding models is just an `UPDATE` on the vector column."**
  Correction: Embeddings from different models occupy incompatible spaces. Write a **versioned side-by-side collection** (blue/green index via replay from object storage/Iceberg), validate recall, then flip the read alias.

---

## Choosing `pgvector` vs Dedicated Vector DB

1. **How many vectors and what QPS do you realistically expect in 18 months?**
   - *Under ~10–20M vectors, moderate QPS, heavy relational/ACL filtering:* Start with **Postgres + `pgvector`** (or disk-backed Postgres extensions); simplest ops and zero sync drift.
   - *50M+ vectors, high concurrent QPS, or extreme tenant isolation:* Use a **dedicated vector DB** (prefer object-storage-backed tiers for cold tenants) fed by outbox/CDC.
2. **Can your product tolerate 1–5 seconds of stale search after a user uploads/deletes a doc?**
   - *No (strict read-your-writes):* Keep hot embeddings in Postgres inside the same transaction (or layer a synchronous per-doc ACL/tombstone gate over the dedicated DB).
   - *Yes (eventual search consistency OK):* Dedicated vector DB + transactional outbox gives clean horizontal scaling without hammering OLTP.

---

## Interview Tips

When asked "How do you architect storage for a multi-tenant enterprise RAG + agent platform?":

1. **Draw the six-store split immediately:** Postgres (SoR + outbox + leases), Object Store + Iceberg (blobs + evals + cold traces), Vector DB (or `pgvector`), Redis (rate limits/ephemeral), Graph/ReBAC (permissions), Append-only trace log.
2. **Call out dual writes explicitly:** Explain how transactional outbox + CDC keeps Postgres, vectors, and Iceberg consistent — and why **delete tombstones + read-time ACL checks** close the staleness gap.
3. **Name fencing tokens for agents:** Contrast bare Redis locks with monotonic fencing tokens incremented on lease acquisition and enforced at the checkpoint/tool ledger.
4. **Mention embedding migrations:** Show you know blue/green index rebuilds from immutable object-storage chunks without hammering the live OLTP DB.

---

## Exercises

1. **(Easy)** Match each artifact to its best primary store: (a) raw 40 MB PDF contract, (b) per-org RPM token bucket, (c) folder-inheritance permission graph, (d) billing invoice + document version counter.
   <details><summary>Answer</summary>(a) Object storage (S3/GCS), (b) Redis/Valkey with Lua scripts, (c) Graph/ReBAC store (e.g., SpiceDB/OpenFGA), (d) Relational SoR (Postgres).</details>

2. **(Easy)** Why must outbox consumers generate **deterministic chunk IDs** instead of random UUIDs?
   <details><summary>Answer</summary>Outbox/CDC guarantees **at-least-once** delivery, so crashes or retries replay the same event. Deterministic IDs (`hash(doc_id:chunk_idx:model_ver)`) turn retries into safe idempotent upserts instead of duplicate vector entries.</details>

3. **(Medium)** In `ch03_fencing_outbox.ts`, suppose Worker A acquires `fence=1`, stalls, Worker B acquires `fence=2` *but has not committed yet*, and Worker A wakes up and calls `commitFencedResult`. Why would the minimal demo allow Worker A through, and what one-line change fixes it?
   <details><summary>Answer</summary>In the minimal demo, `acquireLease` did not update `job.lastFence` (only `commitFencedResult` did). Fix: inside `acquireLease`, update `job.lastFence = lease.fenceToken` atomically when granting the new lease so Worker A's `fence=1` is rejected immediately once Worker B takes over.</details>

4. **(Medium)** An enterprise customer deletes a confidential document. CDC lag to your dedicated vector DB is normally 2 seconds, occasionally 60 seconds during bulk re-indexing. How do you guarantee the document can **never** appear in an LLM response during those 60 seconds?
   <details><summary>Answer</summary>Do a fast read-time authorization/existence check on the top-K retrieved `doc_id`s against Postgres SoR (or a synchronously updated Redis tombstone cache / ReBAC check) *before* inserting chunk text into the prompt. Also emit a `DELETE` metric that alerts if tombstone cleanup lag exceeds SLO.</details>

5. **(Hard)** You need to upgrade from embedding model `v1` (1024-dim) to `v2` (1536-dim) across 80M chunks with zero downtime and instant rollback. Design the storage, CDC, and cutover plan.
   <details><summary>Answer</summary>Read immutable parsed chunks from object storage/Iceberg into a batch backfill job writing into a new `chunks_v2` collection/alias. Simultaneously dual-fan-out live CDC outbox events (with `doc_version` guards) to both `v1` and `v2` so `v2` stays fresh as backfill finishes. Catch up any version lag, run shadow recall/evals against real queries, flip the Node.js read router alias from `v1` to `v2`, keep `v1` warm briefly for instant rollback, then drop `v1` and stop dual-fan-out.</details>

---

## Key Takeaways

- **No single database fits AI:** split workloads across Relational SoR, Vector DB/`pgvector`, Object Storage + Iceberg/Delta, Redis/Valkey, Graph/ReBAC, and Append-only trace logs.
- **Kill dual writes with transactional outbox + CDC:** write state + outbox row inside one Postgres transaction, publish at-least-once, and make consumers idempotent via deterministic IDs and `doc_version`.
- **Enforce deletion at read time:** async vector deletion leaves a window; check ACLs/tombstones before chunks reach the prompt.
- **Guard long-running agents with fencing tokens:** bare TTL locks fail during GC pauses and failovers; increment a monotonic fence on lease acquisition and enforce it at writes.
- **Treat traces and eval sets as immutable append-only logs:** partition into ClickHouse/Iceberg and use crypto-shredding or compaction for privacy deletes.
- **Design for model upgrades from day one:** keep clean parsed text in object storage so blue/green re-embedding never scrambles your OLTP database.

---

## Learning Resources

### YouTube (Search Terms)
- `transactional outbox pattern CDC Debezium explained`
- `Martin Kleppmann fencing tokens distributed locks`
- `pgvector vs dedicated vector database production scale`
- `Apache Iceberg architecture AI data lake`

### Books & Courses
- *Designing Data-Intensive Applications* by Martin Kleppmann (leases, fencing tokens, CDC, log-based systems)
- *Fundamentals of Data Engineering* by Joe Reis & Matt Housley (lakehouse, retention, orchestration)
- *Postgres Internals* (MVCC, `SKIP LOCKED`, vacuum/bloat behavior)

### Articles
- Martin Kleppmann — "How to do distributed locking" (fencing token deep dive)
- Debezium Documentation — Outbox Event Router pattern
- Google Zanzibar paper (foundation for ReBAC systems like SpiceDB and OpenFGA)

---

[← Previous: AI Capacity Estimation & SLA Engineering](../02-ai-capacity-estimation-and-sla-engineering/README.md) | [Next: Architecture Impact of Attention & MoE →](../04-architecture-impact-of-attention-and-moe/README.md) | [Back to 00 - Systems Math, Roofline & AI Storage Index](../README.md)
