# Multi-Tenant RAG Isolation & CDC Freshness

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Distributed ANN, DiskANN & Filtered Search](../01-distributed-ann-diskann-and-filtered-search/README.md), [00-03 - AI Storage & State Architecture](../../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md), [Document Ingestion and Parsing](../../../AIEngineering/03-retrieval-and-rag/04-document-ingestion-and-parsing/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Choose cleanly among **silo, bridge, and pool** multi-tenancy models and build **adaptive tenant tiering** to isolate whale tenants without burning idle clusters.
- Design **ReBAC / Zanzibar-style pre-retrieval permission trimming** using relationship tuples, bounded group expansion, and **zookie consistency tokens** that prevent stale-ACL data leaks after revocation.
- Architect **CDC freshness pipelines** (transactional outbox, Debezium/webhooks, tombstones) with measurable end-to-end SLA lag.
- Execute **GDPR right-to-be-forgotten** purges across chunks, vectors, lexical indexes, semantic/KV caches, backups, and eval logs.
- Run **zero-downtime blue/green re-embedding migrations** with dual writes, versioned aliases, throttled backfills, tombstone safety, and instant rollback.

---

## Introduction

Think of a multi-tenant office building. A bank renting an entire standalone tower has maximum isolation (no shared elevators, separate security badges). Startups sharing desks in a co-working floor save money, yet need locked filing cabinets and badges that *stop working the second someone is fired* — not ten minutes later when a receptionist refreshes a spreadsheet.

Enterprise RAG inherits every single one of those headaches at data-platform scale. If you already know document chunking and ingestion from [Document Ingestion and Parsing](../../../AIEngineering/03-retrieval-and-rag/04-document-ingestion-and-parsing/README.md), this chapter turns that single-tenant pipeline into a secure, compliant, live-updated platform with **multi-tenant isolation, ReBAC/Zanzibar pre-filtering, CDC freshness SLAs, GDPR deletions, and zero-downtime re-embedding migrations**.

---

## The Problem It Solves

Building RAG with `WHERE tenant_id = $1` works right up until your first SOC 2 audit, enterprise whale customer, or embedding-model upgrade. Five real-world failures wreck naive SaaS RAG stacks:

- **Cross-tenant data leaks & stale ACLs:** Filtering permissions *after* retrieval wastes top-`k` slots and risks leaking existence/counts, while caching old ACL allow-lists lets a fired employee ask an LLM about payroll docs revoked 30 seconds ago.
- **Noisy neighbors:** One enterprise tenant uploading 2M PDFs during business hours saturates embedding workers and NVMe compaction IOPS, dragging p99 up for 5,000 small tenants.
- **Silent staleness:** Users edit a Confluence policy and ask the assistant why it still quotes last quarter's rule — nobody tracks end-to-end source-commit-to-searchable lag.
- **Zombie GDPR data:** Deleting a row from Postgres while forgetting the vector chunk, semantic prompt cache, nightly snapshot restore, or eval trace violates right-to-be-forgotten rules.
- **Re-embedding downtime:** Swapping from `model-v1` (768d) to `model-v2` (1536d) breaks existing vectors because dimensions and spaces are incompatible — you cannot overwrite in place!

---

## Core Concepts

### Multi-Tenancy Models: Silo vs Bridge vs Pool

| Model | Physical Layout | Isolation & Noisy-Neighbor Safety | Cost & Operational Reality |
|---|---|---|---|
| **Silo** | Separate cluster / database / KMS key per tenant | Highest (hard blast-radius, easy per-tenant GDPR crypto-shred) | Highest idle overhead; painful at >500 tenants |
| **Bridge** | Shared cluster, **dedicated index / namespace / shard** per tenant | Good (separate HNSW/DiskANN graphs, zero selectivity cliff!) | Moderate; watches segment/shard metadata limits on thousands of namespaces |
| **Pool** | Single shared index + `tenant_id` metadata filter | Lowest (shared PQ/RAM cache, filter selectivity cliffs for tiny tenants) | Cheapest unit cost; ideal for free/long-tail tier |

Best-in-class platforms use **adaptive tenant tiering**: place free and SMB tenants in a shared **pool** (backed by exact-scan fallback below ~25k vectors), graduate mid-tier tenants to **bridge** namespaces with per-tenant rate limits (Redis Lua token buckets), and promote **whale tenants** or regulated healthcare/banking customers into dedicated **silo** clusters with tenant-scoped KMS encryption keys (making GDPR/offboarding instant via **crypto-shredding**!).

### ReBAC / Zanzibar-Style Pre-Retrieval Permission Trimming

Enterprise documents rarely belong to one static role. Permissions form a graph: `user:alice` is a `member` of `group:platform-eng`, which is a `viewer` of `folder:runbooks`, which is the `parent` of `doc:42`. **Relationship-Based Access Control (ReBAC)** — popularized by Google **Zanzibar** (and open-source engines like SpiceDB, OpenFGA) — stores normalized `(object, relation, subject)` **tuples** and answers two queries:

- `Check(user, view, doc)` — fast boolean verification (useful for single-doc confirmation or post-check of top 20 candidates).
- `LookupResources(user, view, doc)` — enumerates permitted resource IDs/prefixes so retrieval can **pre-filter** *before* ranking or LLM context assembly.

```mermaid
sequenceDiagram
    participant U as "User / App"
    participant API as "RAG Gateway (Node.js)"
    participant Z as "ReBAC / Zanzibar (SpiceDB/OpenFGA)"
    participant IDX as "Vector + Lexical Index"

    U->>API: Write / Revoke ACL (doc:42 removed from group:eng)
    API->>Z: DeleteTuple + return write zookie (z=104)
    U->>API: RAG Query (carries session zookie z=104)
    API->>Z: LookupResources(alice, viewer, at_least_as_fresh=z=104)
    Note over Z: Reject cache entry @z=102 (stale!), recompute graph
    Z-->>API: Permitted IDs (bounded) or group/folder tokens
    API->>IDX: Pre-filtered hybrid query (doc:42 excluded)
```

![Diagram 1](./images/diagram-1.svg)


**Three critical guardrails prevent production outages and leaks:**

1. **Zookies (consistency tokens):** Every ACL mutation returns an opaque monotonic snapshot token (**zookie**, like `z=104`). Passing `at_least_as_fresh=z=104` on subsequent reads forces permission caches to **bypass stale entries (`cached.zookie < 104`)** — closing the revocation-leak window while allowing fast cached reads when no recent mutation occurred (the **"new enemy" problem**!).
2. **Dynamic group-expansion caps & cycle detection:** Naive recursive expansion over nested org groups explodes or hangs on cyclic groups (`group:a -> group:b -> group:a`). Always track a `visited` set and cap traversal depth + fan-out.
3. **Avoid 50,000-ID `WHERE id IN (...)` filters:** If a user can read 80,000 docs, passing 80k UUIDs in a query payload crushes vector engines. Flip the representation: index **ACL allow-list tokens** (e.g., `["user:alice", "group:eng", "folder:finance"]`) on each chunk (push-time sync — fast queries, slower group moves!) and use **check-at-read / zookie re-verification** on the top `k` candidates as defense in depth before sending text to the LLM.

### CDC Freshness SLAs

Polling REST APIs (`SELECT * WHERE updated_at > last_run`) misses hard deletes and lags under load. Reliable platforms use **Change Data Capture (CDC)** — Postgres **transactional outbox** table or logical-replication **Debezium** streaming WAL events into Kafka/BullMQ — so every insert, edit, and **tombstone delete** emits an ordered event carrying a monotonic `version` (or LSN) and `source_commit_ts`.

Define freshness explicitly as an **end-to-end SLI** rather than "worker queue length":

```text
freshness_lag_ms = indexed_visible_ts - source_commit_ts
```

Track p50/p95/p99 `freshness_lag_ms` per tier (e.g., Slack/Jira edits < 30 s p95; bulk PDF imports < 5 min p95) using periodic synthetic **canary probe writes** so you catch stuck Debezium slots, dead consumer groups, or stalled Lucene refreshes *before* users report stale answers.

```mermaid
flowchart LR
    PG["Postgres (Source + Outbox)"] -->|"WAL / Debezium"| K["Kafka / BullMQ (keyed tenant:doc)"]
    K --> V["Vector Indexes (blue + green)"]
    K --> L["Lexical Index (BM25 tombstones)"]
    K --> SC["Semantic Cache (doc_id invalidation)"]
    K --> DL["Deletion Ledger (backup replay)"]
    K --> EV["Eval / Trace Purge Queue"]
```

![Diagram 2](./images/diagram-2.svg)


### GDPR Right-to-Be-Forgotten Across Every Copy

Deleting a chunk from the vector database alone **fails compliance**. A single source document fans out across half a dozen derived stores:

| Store / Layer | Erasure Strategy | Subtle Trap |
|---|---|---|
| **Primary DB & Object Storage** | Hard delete row + PDF/image blobs | S3 object versioning retains old versions unless lifecycle rules purge them |
| **Vector & Lexical Indexes** | Tombstone delete by `doc_id` (prefix/metadata filter) + scheduled compaction | Tombstoned bytes linger on disk until merge/compaction rewrites segments |
| **Semantic & Response Caches** | Tag cached entries with source `doc_id`s (secondary index) and invalidate; keep short TTLs | Un-tagged prompt/KV caches keep returning deleted paragraphs after index purge |
| **Eval Logs / LLM Traces** | Store doc references/IDs, redact PII before logging, or apply retention TTLs + purge worker | Debug traces dumped to S3/ClickHouse quietly hoard deleted customer text |
| **Backups & Snapshots** | Record deletion ledger (**tombstone replay log**); re-apply on any restore, or **per-tenant KMS crypto-shred** | Restoring a 20-day-old backup resurrects deleted users unless ledger replays |

### Zero-Downtime Blue/Green Re-Embedding Migrations

Because embeddings from `model-v1` and `model-v2` live in incompatible vector spaces (and often different dimensions), you **never** mutate vectors in place. Run a blue/green cutover behind a **versioned index alias** (`chunks_live -> chunks_v1`):

```mermaid
stateDiagram-v2
    [*] --> BlueOnly: "chunks_live -> v1"
    BlueOnly --> DualWrite: "Create v2 index + enable dual-write (CDC -> v1 & v2)"
    DualWrite --> Backfill: "Throttled cursor backfill + version guard (no tombstone resurrection)"
    Backfill --> ShadowEval: "Shadow traffic + Recall@10 parity / eval gate"
    ShadowEval --> Flipped: "Atomic alias swap: chunks_live -> v2 (keep v1 warm)"
    Flipped --> Cleanup: "Soak window (7-14d), then decommission v1"
    Flipped --> BlueOnly: "Instant rollback alias swap if regression"
```

![Diagram 3](./images/diagram-3.svg)


Crucial ordering invariant: **enable dual-write BEFORE starting the backfill.** Any live edit or GDPR delete arriving *during* backfill carries a strictly newer `version` number (`v=2 > v=1`), so the backfill worker checks `if (existing.version > incoming.version) skip` and never overwrites a live edit or resurrects a GDPR-deleted document!

---

## How It Works (Step by Step)

Here is the lifecycle of a live document revocation and a blue/green re-embedding run sharing one CDC backbone:

1. **Source mutation + outbox commit:** Application updates Postgres row (or deletes ACL tuple) and appends an outbox/WAL record atomically in the **same database transaction**.
2. **CDC relay & version stamping:** Debezium/outbox publisher pushes `{ tenantId, docId, version, op, sourceCommitTs }` into Kafka/BullMQ partitioned by `tenantId:docId` (preserving per-document order without letting one tenant block unrelated partitions).
3. **Consumer fan-out:** Idempotent workers upsert or tombstone-delete across `chunks_v1`, `chunks_v2` (if migration active), semantic cache invalidation set, and eval-log purge queue using monotonic version guards.
4. **Zookie issuance & query enforcement:** ACL changes return the new ReBAC zookie to the caller/session; every RAG query carries `at_least_as_fresh`, fetches fresh ACL bounds if cache lags, runs pre-filtered retrieval against `chunks_live`, and double-checks top-`k` hits via `Check()` before assembling the LLM prompt.

---

## Hands-On Example

This self-contained **TypeScript / Node.js 22+** script (`rebac-bluegreen.ts` — runnable directly via `node rebac-bluegreen.ts` with native type stripping, no compiler or npm packages!) demonstrates (1) **Zanzibar-style zookie enforcement** preventing a stale-ACL leak after group revocation (plus cycle-safe bounded group expansion), and (2) a **blue/green re-embedding coordinator** protecting against GDPR tombstone resurrection during backfill.

```typescript
// rebac-bluegreen.ts — Zookie-checked ReBAC pre-filter + blue/green re-index coordinator
// Run directly on Node.js 22+ (type stripping): node rebac-bluegreen.ts
type Tuple = { object: string; relation: string; subject: string };
type Zookie = number;

class MiniZanzibar {
  private tuples: Tuple[] = [];
  private zookie: Zookie = 100;
  private cache = new Map<string, { zookie: Zookie; docs: string[] }>();

  write(t: Tuple): Zookie {
    this.tuples.push(t);
    return ++this.zookie;
  }
  revoke(t: Tuple): Zookie {
    this.tuples = this.tuples.filter(
      (x) => !(x.object === t.object && x.relation === t.relation && x.subject === t.subject)
    );
    return ++this.zookie;
  }
  lookupReadableDocs(user: string, requiredZookie: Zookie, maxDepth = 4): { docs: string[]; cacheHit: boolean } {
    const cached = this.cache.get(user);
    if (cached && cached.zookie >= requiredZookie) {
      return { docs: cached.docs, cacheHit: true };
    }
    // Bounded BFS group expansion with visited set (prevents cycles and graph blowup)
    const principals = new Set<string>([user]);
    let frontier = [user];
    for (let depth = 0; depth < maxDepth && frontier.length > 0; depth++) {
      const next: string[] = [];
      for (const p of frontier) {
        for (const t of this.tuples) {
          if (t.relation === 'member' && t.subject === p && !principals.has(t.object)) {
            principals.add(t.object);
            next.push(t.object);
          }
        }
      }
      frontier = next;
    }
    const docs = [...new Set(
      this.tuples.filter((t) => t.relation === 'viewer' && principals.has(t.subject)).map((t) => t.object)
    )].sort();
    this.cache.set(user, { zookie: this.zookie, docs });
    return { docs, cacheHit: false };
  }
}

const rebac = new MiniZanzibar();
rebac.write({ object: 'group:eng', relation: 'member', subject: 'user:alice' });
const z1 = rebac.write({ object: 'doc:42', relation: 'viewer', subject: 'group:eng' });
rebac.write({ object: 'doc:99', relation: 'viewer', subject: 'user:alice' });

console.log('=== ReBAC Zookie Consistency Check ===');
console.log('Initial lookup @z1:', rebac.lookupReadableDocs('user:alice', z1));
const zRevoke = rebac.revoke({ object: 'doc:42', relation: 'viewer', subject: 'group:eng' });
console.log(`Stale query (@z=${z1}) may hit cache:`, rebac.lookupReadableDocs('user:alice', z1));
console.log(`Fresh query (@z=${zRevoke}) MUST bypass cache:`, rebac.lookupReadableDocs('user:alice', zRevoke));

// Blue/Green Re-embedding Migration with GDPR tombstone guard
type DocRecord = { id: string; text: string; version: number; deleted?: boolean };
const source: DocRecord[] = [
  { id: 'd1', text: 'SSO setup', version: 1 },
  { id: 'd2', text: 'Billing FAQ', version: 1 },
  { id: 'd3', text: 'Private HR note', version: 1 },
];
const blue = new Map<string, number>([['d1', 1], ['d2', 1], ['d3', 1]]);
const green = new Map<string, { version: number; deleted: boolean }>();

const applyDualWrite = (rec: DocRecord) => {
  if (rec.deleted) blue.delete(rec.id);
  else blue.set(rec.id, rec.version);
  const prev = green.get(rec.id);
  if (!prev || rec.version >= prev.version) green.set(rec.id, { version: rec.version, deleted: Boolean(rec.deleted) });
};
const backfillChunk = (rec: DocRecord) => {
  const existing = green.get(rec.id);
  if (existing && existing.version > rec.version) return 'skipped_stale_or_tombstone';
  green.set(rec.id, { version: rec.version, deleted: Boolean(rec.deleted) });
  return 'backfilled';
};

console.log('\n=== Blue/Green Re-Embedding + GDPR Tombstone Safety ===');
console.log('backfill d1:', backfillChunk(source[0]));
applyDualWrite({ id: 'd3', text: '', version: 2, deleted: true }); // GDPR delete mid-migration
console.log('backfill d2:', backfillChunk(source[1]));
console.log('backfill d3 (stale v1):', backfillChunk(source[2]));
const liveGreen = [...green.entries()].filter(([, v]) => !v.deleted).map(([k]) => k);
console.log('Live docs in blue:', [...blue.keys()], '| green (pre-flip):', liveGreen);
```

Verified output (`node rebac-bluegreen.ts`):

```text
=== ReBAC Zookie Consistency Check ===
Initial lookup @z1: { docs: [ 'doc:42', 'doc:99' ], cacheHit: false }
Stale query (@z=102) may hit cache: { docs: [ 'doc:42', 'doc:99' ], cacheHit: true }
Fresh query (@z=104) MUST bypass cache: { docs: [ 'doc:99' ], cacheHit: false }

=== Blue/Green Re-Embedding + GDPR Tombstone Safety ===
backfill d1: backfilled
backfill d2: backfilled
backfill d3 (stale v1): skipped_stale_or_tombstone
Live docs in blue: [ 'd1', 'd2' ] | green (pre-flip): [ 'd1', 'd2' ]
```

- **Bounded staleness without global cache nukes:** A query allowed to read at snapshot `z=102` still gets a fast cache hit, while any query carrying the revocation zookie `z=104` **automatically bypasses the stale entry** and drops `doc:42`.
- **Cycle-safe traversal:** `principals` doubles as the BFS `visited` set, and `maxDepth` prevents adversarial or misconfigured nested-group chains from stalling permission lookups.
- **Tombstones always beat older backfill rows:** Because `d3`'s GDPR delete arrived at `version=2` via dual-write, the slower backfill cursor seeing `version=1` returns `skipped_stale_or_tombstone` instead of resurrecting deleted data in the green index.

---

## Real-World Examples / In Practice

| Tool / Component | Role in Architecture | Key Operational Detail |
|---|---|---|
| **SpiceDB / OpenFGA** | Zanzibar-style ReBAC tuple engine | Native zookies (`zedtoken` / `consistency`), graph caching, bounded expansion |
| **Debezium + Kafka / Redpanda** | WAL-based CDC streaming | Captures hard deletes + commits atomically; monitor Postgres replication-slot lag! |
| **Postgres Transactional Outbox** | Simpler CDC without Debezium WAL slots | Easy to operate for Node.js teams; requires pruning processed outbox rows |
| **Qdrant / Turbopuffer / Vespa** | Tiered pool/bridge/silo vector storage | Per-tenant namespaces, KMS keys (cloud tiers), payload indexing on `acl_tokens` |
| **AWS KMS (per-tenant CMK)** | Crypto-shredding for enterprise GDPR | Revoking/deleting tenant key renders backups and blobs unreadable immediately |

**Important nuance:** For **very large organizations** (say, 100k docs readable by one user across 500 nested groups), **never run full `LookupResources` synchronously on every keystroke**. Instead, adopt a **hybrid push + check** pattern: stamp flattened `acl_tokens` (`group:*`, `user:*`) directly on index chunks for cheap pre-filtering, store a short-lived zookie-verified group-membership list per user (`user -> [groups]`), and run authoritative ReBAC `Check()` on the top 20 candidate docs *before* passing any chunk to the LLM.

### Practical Meaning for Node.js Backend Engineers

In a Node.js backend using Postgres + Redis/BullMQ/Kafka, wire **idempotent deletion fan-out** so one GDPR erasure request reliably purges every downstream store even if one service crashes halfway through:

```typescript
// gdpr-fanout.ts — Illustrative Node.js 22+ idempotent GDPR erasure fan-out with fencing version
interface DeleteEvent { tenantId: string; docId: string; version: number; idempotencyKey: string; }
interface PurgeTarget { name: string; deleteDoc: (e: DeleteEvent) => Promise<void>; }

export async function runGdprPurgeFanOut(
  event: DeleteEvent,
  targets: PurgeTarget[],
  markAudit: (e: DeleteEvent, target: string, status: 'ok' | 'retry') => Promise<void>
): Promise<{ complete: boolean; failedTargets: string[] }> {
  const results = await Promise.allSettled(
    targets.map(async (t) => {
      await t.deleteDoc(event); // Must check version guard so stale retries cannot undo newer writes
      await markAudit(event, t.name, 'ok');
    })
  );
  const failedTargets: string[] = [];
  results.forEach((res, i) => {
    if (res.status === 'rejected') failedTargets.push(targets[i].name);
  });
  // Push failed targets back to DLQ/BullMQ retry with exponential backoff; keep deletion ledger for restores
  for (const name of failedTargets) await markAudit(event, name, 'retry');
  return { complete: failedTargets.length === 0, failedTargets };
}
```

- Every target (`vector_blue`, `vector_green`, `lexical_idx`, `semantic_cache`, `eval_log`) must accept `version` so out-of-order replays stay idempotent.
- Recording per-target completion in an immutable **deletion ledger** gives SOC 2 / GDPR auditors proof of erasure *and* supplies the replay list after any database restore.
- Notice `Promise.allSettled`: if the semantic cache cluster blips, the vector and lexical indexes still purge immediately instead of rolling back.
- Keep **per-tenant concurrency caps** (Redis Lua semaphore) on backfill and ingestion queues so one enterprise tenant doing a bulk upload never starves live deletes or small-tenant updates.

---

## Trade-offs and When NOT to Use It

- **Skip full Zanzibar/SpiceDB** if your app only has flat single-org RBAC (`admin` / `member` / `owner` on rows). A simple `tenant_id` + `role` metadata filter + Postgres RLS is dramatically cheaper to run until nested folders, cross-team shares, or external guests appear.
- **Avoid silo-per-tenant at >1,000 small tenants:** Dedicated HNSW/DiskANN clusters sit mostly idle burning RAM and DevOps upgrade time. Start with **pool**, add **bridge**, and reserve **silo** strictly for paying whales and compliance mandates.
- **Don't run Debezium unmonitored:** An orphaned Postgres logical replication slot halts WAL truncation and can **fill your primary disk to 100%**, crashing the entire SaaS app! Set hard `max_slot_wal_keep_size` and alert aggressively on slot lag bytes.

---

## Failure Modes and Debugging

- **Symptom: Postgres disk usage climbs relentlessly right after turning on CDC.** Check `pg_replication_slots` for an `active = false` or lagging Debezium slot pinning old WAL files. Restart/fix the consumer or drop the stale slot (triggering a controlled re-snapshot if needed).
- **Symptom: Revoked document briefly reappears in RAG answers.** Trace whether the request hit (a) a **semantic/prompt cache** missing `doc_id` invalidation tags, (b) a stale **permission cache** missing zookie validation, or (c) an old RAG worker reading a replica without `at_least_as_fresh`.
- **Symptom: Blue/green backfill throttles production search p99.** Backfill embedding/upsert workers are sharing GPU pools or NVMe compaction bandwidth with live traffic. Rate-limit backfill via token buckets, route reads exclusively to `blue` until parity completes, and pause compaction storms via separate shard/node pools if needed.
- **Symptom: Re-indexed green alias drops quality on exact queries despite better cosine recall.** Embedding model upgrades change score distributions, chunk-boundary behavior, and threshold cutoffs (e.g., `min_score = 0.72` in `v1` may correspond to `0.58` in `v2`!). Always **re-calibrate retrieval thresholds** during shadow eval before flipping the alias.

---

## Common Misconceptions

**"Filtering LLM output after generation is good enough for ACLs."**
Wrong. Once unauthorized text enters the LLM prompt, it can leak indirectly through summaries, comparative statements, citation counts, or prompt-injection extraction! Always enforce **pre-retrieval / pre-context ACL trimming** so unauthorized chunks never touch the model context window.

**"A metadata filter `tenant_id = X` gives full multi-tenant isolation."**
Wrong. It gives *logical* separation (assuming zero bugs in every query builder), **not** performance or fault-domain isolation. One whale tenant can still thrash shared caches, bloat HNSW graphs, trigger filter selectivity cliffs, or expose everyone during a single-cluster bug.

**"If I delete the vector row, I am GDPR-compliant."**
Wrong. Derived copies live in semantic/response caches, BM25 segments, object-storage versions, eval logs, LLM traces, and point-in-time backups. True compliance requires tracking every copy, maintaining a deletion ledger, and running scheduled compactions (or crypto-shredding per tenant).

---

## Choosing Pool vs Bridge vs Silo (and Push vs Pull ACLs)

1. **Tenant size and compliance profile?**
   - Free/SMB (<50k docs, standard SLA): **Pool** with adaptive exact-scan fallback below ~25k vectors.
   - Mid-market (50k–2M docs): **Bridge** (dedicated namespace/partition + per-tenant rate limits).
   - Regulated enterprise / whales (>2M docs, CMEK/HIPAA/data residency): **Silo** (dedicated cluster + tenant KMS key).
2. **How often do group memberships change relative to queries?**
   - Documents stable, rare group moves, huge read QPS: **Push `acl_tokens` onto chunks** + zookie-checked top-`k` `Check()` defense in depth.
   - Massive group churn (constant org restructures, millions of docs under one folder): **Pull/graph ReBAC (`LookupResources` with ancestor folder IDs)** + short-TTL zookie-pinned cache so you don't re-index 100k chunks on one badge change.

---

## Interview Tips

When asked "Design a multi-tenant enterprise RAG platform for 10,000 companies with Google-Drive-style permissions and live edits":

- Open with **adaptive tiering (pool → bridge → silo)** and tie it directly to **whale-tenant skew and selectivity cliffs**.
- Name the **"new enemy" / stale-ACL leak** explicitly and solve it with **Zanzibar zookies** (`at_least_as_fresh`) + defense-in-depth top-`k` re-check *before* LLM prompt construction.
- Show **end-to-end CDC freshness SLI** (`indexed_visible_ts - source_commit_ts`), mention **Postgres WAL slot exhaustion** risk, and trace **GDPR erasure across all 5 stores** (including semantic caches and backup replay ledgers).
- Walk through **dual-write BEFORE backfill** with monotonic `version` guards during blue/green re-embedding so deletions never resurrect.

---

## Exercises

1. **Easy — Freshness Measurement:** Your ingestion queue depth is near zero, yet users say edits take 4 minutes to appear in RAG answers. What single end-to-end metric exposes where the 4 minutes disappeared?
<details><summary>Answer</summary>
Timestamp-propagate `source_commit_ts` from Postgres/outbox through every hop and log stage latencies: `cdc_emit_ts - source_commit_ts` (Debezium/relay lag), `embed_done_ts - cdc_emit_ts` (queue + embedding GPU latency), `upsert_ts - embed_done_ts` (index write), and `indexed_visible_ts - upsert_ts` (Lucene refresh / FreshDiskANN merge lag). Queue depth ignores upstream CDC stalls and downstream index refresh lag.
</details>

2. **Easy — Dual-Write Ordering:** Why does starting the backfill *before* turning on dual-write break a zero-downtime blue/green re-embedding migration?
<details><summary>Answer</summary>
Any document edited or deleted in the region the backfill cursor *already passed* misses the update in `green`, silently leaving stale text and resurrected deleted documents after the alias flip. Enabling dual-write first (with monotonic `version` guards) ensures every concurrent edit/delete is captured in `green` ahead of or alongside the cursor.
</details>

3. **Medium — Semantic Cache Leak:** User A (HR admin) asks *"What is our severance policy?"* and the RAG gateway caches `(embedding(query) -> answer)` in Redis semantic cache. User B (contractor, no HR access) asks the exact same question 2 minutes later. How do you prevent a cross-permission leak without disabling caching completely?
<details><summary>Answer</summary>
Never share an un-scoped semantic cache across users with different permissions! Scope cache keys by **permission context** (e.g., `tenant_id + sorted_acl_scope_hash`, or only allow semantic cache hits for *public/all-company* corpus docs), **or** store the source `doc_id`s alongside each cached entry and run a fast zookie-checked `Check()` confirming User B can read *all* cited source docs before returning the cached answer.
</details>

4. **Medium — Group Move Write Amplification:** A company stores `acl_tokens: ["group:eng"]` on every chunk. The company adds a contractor to `group:eng` (100k docs inside). How many vector chunks need re-indexing? Contrast with renaming/splitting `group:eng` across 100k docs.
<details><summary>Answer</summary>
Adding a user to `group:eng` requires **0** vector re-indexes — only updating the user's `user -> [groups]` membership tuple in ReBAC/Redis! Splitting `group:eng` into two new groups attached to different doc subsets, however, *does* require updating `acl_tokens` on affected chunks (a reason engines like Vespa shine with in-place partial attribute updates, whereas Lucene/copy-on-write vector indexes throttle batch metadata re-indexing).
</details>

5. **Hard — Backup Restore Compliance:** Your SaaS company runs nightly Postgres + vector index snapshots retained for 30 days. On Day 10, Alice invokes GDPR right-to-be-forgotten (`doc:alice-1` purged everywhere). On Day 18, a catastrophic bug forces restoring Day 8's backup. How do you guarantee `doc:alice-1` never re-enters live search or LLM prompts?
<details><summary>Answer</summary>
Maintain an append-only, separately retained **GDPR deletion ledger** (storing only opaque `tenant_id`, `doc_id`, `version`, `deleted_at` — zero personal text!) in an isolated immutable bucket/table. Runbooks mandate **quarantining traffic** after any snapshot restore until a **tombstone replay job** applies every ledger deletion newer than the snapshot timestamp across Postgres, vector/lexical indexes, and caches — *or* use per-tenant KMS crypto-shredding so deleted tenant keys permanently prevent decrypting old backups.
</details>

---

## Key Takeaways

- **Combine pool, bridge, and silo tenancy adaptively** so long-tail tenants stay cheap, whale tenants never crush shared caches, and regulated customers get isolated blast radii + crypto-shredding.
- **Enforce ReBAC permissions pre-retrieval with zookies** (`at_least_as_fresh`) — never rely on post-LLM filtering, and bound nested-group traversal against cycles and fan-out bombs.
- **Measure end-to-end CDC lag** (`indexed_visible_ts - source_commit_ts`) with synthetic canary probes, and guard Postgres WAL replication slots against unbounded disk growth.
- **GDPR erasure spans every derived copy** — primary DB, object versions, vectors, lexical segments, tagged semantic caches, eval logs, and backup replay ledgers.
- **Run zero-downtime re-embedding via blue/green aliases:** dual-write *before* backfill, protect every upsert with monotonic `version` guards, re-calibrate similarity thresholds in shadow mode, and keep `blue` warm for instant rollback.

---

## Learning Resources
- **YouTube:** "Google Zanzibar paper ReBAC zookies SpiceDB explained", "Debezium transactional outbox pattern Kafka CDC", "Zero downtime re-indexing vector database blue green alias", "Multi-tenant RAG isolation silo bridge pool".
- **Books & Docs:** *Designing Data-Intensive Applications* (Kleppmann) — CDC, outbox, consistency tokens; AuthZed / SpiceDB & OpenFGA docs on zedtokens and caching.
- **Papers & Guides:** Pang et al., *Zanzibar* (USENIX ATC 2019); AWS SaaS Lens — *Silo, Bridge, and Pool Multi-Tenant Partitioning Models*; Postgres/Debezium docs on `max_slot_wal_keep_size`.

---

[← Previous: Distributed Search Engines & LTR](../03-distributed-search-engines-and-ltr/README.md) | [Next: 03 - Classic ML & Data Platforms →](../../03-classic-ml-and-data-platforms/README.md) | [Back to 02 - Retrieval & Search at Scale Index](../README.md)
