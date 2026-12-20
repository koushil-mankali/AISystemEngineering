# Enterprise Multimodal ETL & ACL Sync

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [02-04 - Multi-Tenant RAG Isolation & CDC Freshness](../../02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md), [Document Ingestion and Parsing](../../../AIEngineering/03-retrieval-and-rag/04-document-ingestion-and-parsing/README.md)

---

## What You'll Learn

- By the end you can **architect distributed connector fleets** across SaaS and DB sources using polling, webhooks, **CDC**, and reconciliation sweeps.
- By the end you can **enforce per-tenant OAuth token hygiene and rate-limit budgets** so one mega-tenant backfill never starves interactive uploads.
- By the end you can **extract and synchronize RBAC/ABAC/ReBAC permissions** (nested groups, inherited folders, external share links) without leaking revoked docs.
- By the end you can **design heterogeneous CPU fast-path vs GPU OCR/VLM/ASR worker fleets** with priority queues, poison-pill DLQs, and backpressure.
- By the end you can **build content-addressed idempotent pipelines** (`SHA-256 + parser + embedder versions`) with monotonic fencing tokens and checkpointed resumability.

---

## Introduction

Parsing one clean PDF on your laptop takes ten lines of Python — you already saw single-file parsing and chunking in [Document Ingestion and Parsing](../../../AIEngineering/03-retrieval-and-rag/04-document-ingestion-and-parsing/README.md). Enterprise ingestion is like running an **international freight port**, not carrying one suitcase.

Shipments arrive from seven incompatible carriers (Slack, Notion, Google Drive, Confluence, SharePoint, Postgres, S3) under strict customs permits (ACLs), half the crates are harmless envelopes (Markdown/HTML) while others are 300-page scanned blueprints or 2-hour Zoom recordings, and one leaking container or dropped manifest cannot stall the entire dock or hand a confidential file to the wrong tenant.

---

## The Problem It Solves

Building enterprise RAG or ML knowledge indexes with cron scripts breaks the moment customers connect real Google Drives, SharePoints, and Slack workspaces:

- **Silent staleness & missed deletes:** Webhooks drop during outages or never fire for indirect folder-ACL edits, leaving revoked or deleted files searchable for weeks.
- **Noisy-neighbor starvation & 429 bans:** A single 500k-file SharePoint backfill drains global worker pools and burns through tenant API rate limits, delaying every other customer's 1-page upload.
- **Permission leaks:** Ignoring nested IdP groups, inherited Drive permissions, or revoked share links exposes HR/board documents inside AI answers — a breach that immediately kills enterprise deals.
- **Wasted GPU spend:** Re-running OCR, layout VLMs, or embeddings every time a file's *title or ACL* changes (without its bytes changing) multiplies inference bills by 5x–20x.
- **Poison-pill crashes:** One corrupted 400 MB PDF with infinite decompression bombs OOM-kills a GPU worker in a retry loop, blocking an entire Kafka partition.

---

## Core Concepts

### Multi-Source Sync Fleet: Polling vs Webhooks vs CDC + Reconciliation

No single sync mechanism handles every enterprise source. Combine fast push lanes with a **periodic reconciliation sweep** that heals dropped events (mirroring the isolation and freshness invariants from [02-04 - Multi-Tenant RAG Isolation & CDC Freshness](../../02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md)):

| Source Pattern | Mechanism | Typical Freshness | Blind Spot to Patch |
|---|---|---|---|
| **Databases (Postgres, MySQL)** | **CDC** (Debezium / logical replication WAL) | Sub-second to seconds | Schema changes, toast/large blobs, replication slot bloat |
| **SaaS push (Slack, Drive, Notion)** | Webhooks + change-feed cursor API | Seconds to minutes | Dropped deliveries, missed inherited ACL edits |
| **Legacy / S3 / SharePoint delta** | Cursor polling (`deltaLink` / `ETag` list) | Minutes to hourly | API throttling (`429`), pagination drift on live edits |
| **All sources (safety net)** | **Reconciliation sweep** (nightly/weekly ID + rev diff) | Hours to days | High API list cost — run off-peak with diff hashes |

```mermaid
flowchart LR
    SaaS["Slack / Notion / Drive / SharePoint / Confluence"] --> Conn["Connector Fleet (Per-Tenant OAuth + Rate Limiter)"]
    DB["Postgres / S3"] --> CDC["CDC (Debezium / WAL) & Event Notifications"]
    Conn --> Bus["Change Log (Kafka / Durable Queue)"]
    CDC --> Bus
    Sweep["Periodic Reconciliation Sweep"] --> Bus
    Bus --> Orch["Content-Addressed Orchestrator (State + Fencing)"]
```

![Diagram 1](./images/diagram-1.svg)


Every connector persists a **resumable pagination cursor** per `(tenant_id, source_id)` and handles **OAuth refresh races** with a distributed lock/single-flight refresh token exchange (otherwise 10 concurrent workers rotate the same refresh token and invalidate each other).

### RBAC / ABAC / ReBAC Permission Extraction

Extracting document bytes is half the job; extracting **who may read them** is the harder half. Enterprises mix **RBAC** (roles like `finance-reader`), **ABAC** (attributes like `region=EU AND clearance>=L3`), and **ReBAC** (relationship graphs like `user -> memberOf -> nestedGroup -> viewerOf -> parentFolder -> doc`).

```mermaid
flowchart TD
    IdP["IdP / Directory (Okta / Entra ID nested groups)"] --> Extract["ACL Extractor & Normalizer"]
    Src["Drive / SharePoint / Confluence Folder Inheritance"] --> Extract
    Ext["External / Public Share Links"] --> Extract
    Extract --> Choice{"Enforcement Model"}
    Choice -->|"Flattened Metadata"| Flat["Expand groups -> doc.allowed_principals[] in Search/Vector Index"]
    Choice -->|"ReBAC Graph Tuples"| Graph["Write (folder, parent, doc) & (group, member, user) to SpiceDB / OpenFGA"]
```

![Diagram 2](./images/diagram-2.svg)


**The critical trade-off:** Flattening nested groups directly into vector-store metadata (`allowed_principals`) makes query-time filtering super fast, *but* adding one user to a 50,000-doc department folder triggers 50,000 metadata updates! **ReBAC graph tuples** (Zanzibar-style, e.g., SpiceDB / OpenFGA) update **one edge** instantaneously and evaluate access at query time via graph lookup + caching.

Crucially, treat **ACL changes as metadata-only updates**: when permissions change and raw file bytes (`SHA-256`) stay identical, **never re-parse or re-embed** — patch the ACL index or graph tuple in milliseconds.

### Heterogeneous Worker Fleets & Backpressure

Treating a 4 KB `.md` file and a 2-hour `.mp4` lecture identically starves everything. Split processing into **dedicated heterogeneous pools** behind priority queues (`interactive` user uploads vs `bulk` initial tenant backfills):

- **CPU fast-path workers:** Plain text, Markdown, HTML, JSON, native-text PDFs (`pdfium`/text layer check). High concurrency, cheap instances, sub-second throughput.
- **GPU heavy-media workers:** Scanned PDFs (OCR + layout VLM), slide decks/charts, audio (ASR/diarization), and video (scene/keyframe sampling + VLM captions). Strict memory/VRAM caps, OOM isolation per subprocess, KEDA/HPA scaling on queue depth.
- **Poison-pill quarantine (DLQ):** Cap retries (`maxAttempts=3` with exponential backoff), tag failing documents by `mime_type`/`error_class`, move them to a Dead-Letter Queue with alerting, and **never block the tenant's cursor** on one broken file.

```mermaid
flowchart LR
    Orch["Orchestrator + Router"] -->|"text / md / html"| CPUQ["CPU Fast-Path Queue (Interactive > Backfill)"]
    Orch -->|"scanned PDF / img / audio / video"| GPUQ["GPU Heavy-Media Queue (Fair Per-Tenant)"]
    CPUQ --> CPUW["CPU Workers (High Concurrency)"]
    GPUQ --> GPUW["GPU Workers (OCR / VLM / ASR / Frame Extract)"]
    GPUW -->|"OOM / Corrupt / >3 retries"| DLQ["Poison-Pill DLQ + Alert"]
    CPUW --> Commit["Atomic Commit + Outbox Index/Tombstone"]
    GPUW --> Commit
```

![Diagram 3](./images/diagram-3.svg)


### Content-Addressed Idempotency & Monotonic Fencing

Workers crash mid-page. Webhooks arrive twice and out of order (`rev=12 DELETE` before delayed `rev=11 UPSERT`). Solve both with two invariants:

1. **Composite content-addressed key:** `SHA-256(raw_bytes) + parser_version + chunker_version + embedder_version`. Identical content under the same pipeline version skips compute immediately; bumping `parser_version` from `v3.1` to `v3.2` selectively reprocesses affected files without touching unchanged metadata.
2. **Monotonic `source_revision` fencing token:** Reject any event whose `source_revision < current_revision` (and never let an equal-revision `UPSERT` resurrect a `TOMBSTONED` delete).

For **multi-hour videos or 500-page PDFs**, checkpoint intermediate artifacts (e.g., extracted page JSONs or 5-minute audio segments in S3) so a worker preemption on page 420 resumes at page 421 instead of restarting from page 1.

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED
    DISCOVERED --> FETCHING
    FETCHING --> HASH_CHECKED
    HASH_CHECKED --> SKIPPED_UNCHANGED : Same hash + pipeline + ACL
    HASH_CHECKED --> ACL_UPDATED : Same hash, ACL changed
    HASH_CHECKED --> DISPATCHED_CPU : Text / MD / HTML
    HASH_CHECKED --> DISPATCHED_GPU : Scanned PDF / Audio / Video
    DISPATCHED_CPU --> EMBEDDING
    DISPATCHED_GPU --> EMBEDDING : Checkpointed chunks
    DISPATCHED_GPU --> DLQ_POISON : Corrupt / OOM > max retries
    EMBEDDING --> COMMITTED : Fencing rev >= current
    COMMITTED --> TOMBSTONED : Monotonic DELETE rev
    SKIPPED_UNCHANGED --> [*]
    ACL_UPDATED --> [*]
    TOMBSTONED --> [*]
```

![Diagram 4](./images/diagram-4.svg)


---

## How It Works (Step by Step)

1. **Event capture:** Webhook, CDC WAL reader, or reconciliation diff writes a lightweight envelope `(tenant_id, doc_id, source_revision, kind)` onto Kafka/queue — never raw 200 MB payloads inside the queue message.
2. **Fenced state check:** Orchestrator checks Postgres state table (`tenant_id, doc_id`) to drop stale out-of-order revisions and prevent delete resurrection.
3. **Rate-limited fetch & hash:** Connector acquires a per-tenant token-bucket slot, fetches bytes with the tenant's refreshed OAuth token, writes raw artifact to content-addressed object storage (`s3://raw/<sha256>`), and computes `SHA-256` + `acl_hash`.
4. **Short-circuit or route:** Identical bytes + pipeline + ACL -> `SKIP`. Identical bytes + changed ACL -> `ACL_ONLY_UPDATE`. New bytes -> route by MIME/complexity sniff (e.g., check if PDF contains embedded text before invoking GPU OCR!) to CPU or GPU queue.
5. **Checkpointed parse & embed:** Worker writes chunk checkpoints to object storage, embeds chunks, and stages outputs.
6. **Atomic swap + tombstone cleanup:** Under a transactional fencing check (`WHERE source_revision <= incoming_rev`), mark new chunk IDs live, delete old orphan chunk IDs via outbox, and advance state to `COMMITTED`.

---

## Hands-On Example

This self-contained **TypeScript** script runs directly under **Node.js 22+** (`node ch04_etl_idempotency.ts`). It implements the **content-addressed idempotent state machine** (skipping duplicates, running ACL-only fast-path updates, fencing stale out-of-order events, and preventing delete resurrection) plus a **per-tenant weighted fair-share sync planner**.

```typescript
// Content-addressed idempotent ingestion state machine + per-tenant sync planner (Node.js 22+ TS)
import { createHash } from "node:crypto";

type DocStatus = "ACTIVE" | "TOMBSTONED";
interface SourceEvent {
  tenantId: string; docId: string; sourceRevision: number; kind: "UPSERT" | "DELETE";
  rawBytes?: Buffer; mimeType: "text/markdown" | "application/pdf" | "video/mp4"; aclPrincipalIds: string[];
}
interface StoredRecord {
  docKey: string; sourceRevision: number; status: DocStatus;
  contentHash: string; pipelineKey: string; aclHash: string; aclPrincipalIds: string[];
}

const PIPELINE = "v3.2:v1.4:emb-v4"; // parser:chunker:embedder
const sha256 = (x: string | Buffer) => createHash("sha256").update(x).digest("hex").slice(0, 12);

class IdempotentIngestor {
  private readonly store = new Map<string, StoredRecord>();
  readonly counters = { fullReprocess: 0, aclOnlyUpdate: 0, skippedDuplicate: 0, rejectedStale: 0, tombstoned: 0 };
  process(ev: SourceEvent): string {
    const key = `${ev.tenantId}:${ev.docId}`, existing = this.store.get(key);
    if (existing && ev.sourceRevision < existing.sourceRevision) { this.counters.rejectedStale++; return `REJECT_STALE (${key} rev=${ev.sourceRevision} < current=${existing.sourceRevision})`; }
    if (existing && ev.sourceRevision === existing.sourceRevision && ev.kind === "UPSERT" && existing.status === "TOMBSTONED") { this.counters.rejectedStale++; return `REJECT_RESURRECT (${key} rev=${ev.sourceRevision} already tombstoned)`; }
    if (ev.kind === "DELETE") {
      this.store.set(key, { docKey: key, sourceRevision: ev.sourceRevision, status: "TOMBSTONED", contentHash: "", pipelineKey: "", aclHash: "", aclPrincipalIds: [] });
      this.counters.tombstoned++; return `TOMBSTONED (${key} rev=${ev.sourceRevision})`;
    }
    const contentHash = sha256(ev.rawBytes ?? Buffer.alloc(0)), aclHash = sha256([...ev.aclPrincipalIds].sort().join(","));
    if (existing && existing.status === "ACTIVE" && existing.contentHash === contentHash && existing.pipelineKey === PIPELINE) {
      existing.sourceRevision = ev.sourceRevision;
      if (existing.aclHash === aclHash) { this.counters.skippedDuplicate++; return `SKIP_UNCHANGED (${key} hash=${contentHash})`; }
      existing.aclHash = aclHash; existing.aclPrincipalIds = [...ev.aclPrincipalIds];
      this.counters.aclOnlyUpdate++; return `ACL_ONLY_UPDATE (${key} hash=${contentHash} newAcl=${aclHash})`;
    }
    const queue = ev.mimeType === "text/markdown" ? "CPU_FAST_PATH" : "GPU_HEAVY_MEDIA";
    this.store.set(key, { docKey: key, sourceRevision: ev.sourceRevision, status: "ACTIVE", contentHash, pipelineKey: PIPELINE, aclHash, aclPrincipalIds: [...ev.aclPrincipalIds] });
    this.counters.fullReprocess++; return `ENQUEUE_${queue} (${key} rev=${ev.sourceRevision} hash=${contentHash})`;
  }
}

interface TenantPlan { tenantId: string; pendingDocs: number; rpmQuota: number; priority: "interactive" | "backfill"; }
function allocateSyncBudget(tenants: TenantPlan[], globalSlots: number) {
  const interactive = tenants.filter((t) => t.priority === "interactive");
  const backfill = tenants.filter((t) => t.priority === "backfill");
  let remaining = globalSlots;
  return [...interactive, ...backfill].map((t) => {
    const capByRpm = Math.max(1, Math.floor(t.rpmQuota / 12)); // ~12 req/min per slot
    const share = t.priority === "interactive"
      ? Math.min(capByRpm, Math.max(1, Math.floor(remaining * 0.5)))
      : Math.min(capByRpm, Math.max(1, Math.floor(remaining / Math.max(backfill.length, 1))));
    const slots = Math.min(share, remaining);
    remaining -= slots;
    return { tenantId: t.tenantId, slots, etaMin: Math.ceil(t.pendingDocs / Math.max(1, Math.min(slots * 12, t.rpmQuota))) };
  });
}

const ing = new IdempotentIngestor();
const events: SourceEvent[] = [
  { tenantId: "acme", docId: "doc-1", sourceRevision: 10, kind: "UPSERT", mimeType: "application/pdf", rawBytes: Buffer.from("Q4 spec v1"), aclPrincipalIds: ["grp:eng"] },
  { tenantId: "acme", docId: "doc-1", sourceRevision: 10, kind: "UPSERT", mimeType: "application/pdf", rawBytes: Buffer.from("Q4 spec v1"), aclPrincipalIds: ["grp:eng"] },
  { tenantId: "acme", docId: "doc-1", sourceRevision: 11, kind: "UPSERT", mimeType: "application/pdf", rawBytes: Buffer.from("Q4 spec v1"), aclPrincipalIds: ["grp:eng", "grp:finance"] },
  { tenantId: "acme", docId: "doc-2", sourceRevision: 5, kind: "UPSERT", mimeType: "text/markdown", rawBytes: Buffer.from("# Runbook"), aclPrincipalIds: ["grp:sre"] },
  { tenantId: "acme", docId: "doc-1", sourceRevision: 12, kind: "DELETE", mimeType: "application/pdf", aclPrincipalIds: [] },
  { tenantId: "acme", docId: "doc-1", sourceRevision: 11, kind: "UPSERT", mimeType: "application/pdf", rawBytes: Buffer.from("Q4 spec v1"), aclPrincipalIds: ["grp:eng"] },
];

console.log("=== Content-Addressed Idempotent Ingestion Trace ===");
for (const ev of events) console.log(`  ${ing.process(ev)}`);
console.log("  counters:", JSON.stringify(ing.counters));

console.log("\n=== Per-Tenant Fair Sync Planner (30 worker slots) ===");
for (const r of allocateSyncBudget([
  { tenantId: "acme-upload", pendingDocs: 120, rpmQuota: 240, priority: "interactive" },
  { tenantId: "mega-corp", pendingDocs: 50000, rpmQuota: 600, priority: "backfill" },
  { tenantId: "startup-x", pendingDocs: 800, rpmQuota: 120, priority: "backfill" },
], 30)) {
  console.log(`  ${r.tenantId.padEnd(14)} | slots=${String(r.slots).padStart(2)} | est_eta=${r.etaMin} min`);
}
```

Verified output (`node`):

```text
=== Content-Addressed Idempotent Ingestion Trace ===
  ENQUEUE_GPU_HEAVY_MEDIA (acme:doc-1 rev=10 hash=5ab283a879b9)
  SKIP_UNCHANGED (acme:doc-1 hash=5ab283a879b9)
  ACL_ONLY_UPDATE (acme:doc-1 hash=5ab283a879b9 newAcl=c39f2fc34890)
  ENQUEUE_CPU_FAST_PATH (acme:doc-2 rev=5 hash=f3ccc2c0fc57)
  TOMBSTONED (acme:doc-1 rev=12)
  REJECT_STALE (acme:doc-1 rev=11 < current=12)
  counters: {"fullReprocess":2,"aclOnlyUpdate":1,"skippedDuplicate":1,"rejectedStale":1,"tombstoned":1}

=== Per-Tenant Fair Sync Planner (30 worker slots) ===
  acme-upload    | slots=15 | est_eta=1 min
  mega-corp      | slots= 7 | est_eta=596 min
  startup-x      | slots= 4 | est_eta=17 min
```

- **Zero wasted GPU work:** Out of 6 incoming events (duplicate delivery, ACL grant, delayed stale upsert, delete, and 2 fresh docs), only **2** trigger parsing/embedding — saving 100% of OCR/embedding compute on the duplicate and ACL-only grant.
- **No delete resurrection:** Delayed `rev=11 UPSERT` arrives *after* `rev=12 DELETE` and is rejected cleanly instead of putting deleted content back into the vector index.
- **Notice the water-filling detail:** `15 + 7 + 4 = 26` slots, leaving 4 spare slots because the simple loop divides `remaining` by fixed `backfill.length` (`2`) instead of *unallocated* backfill tenants. In production, use **weighted max-min water-filling** so idle capacity immediately spills into `mega-corp` up to its RPM cap.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **Debezium** | Database CDC | Streams Postgres WAL / MySQL binlog mutations into Kafka with minimal OLTP query overhead |
| **Temporal** | Durable sync orchestrator | Manages multi-hour resumable backfills, OAuth refresh retries, and per-step heartbeats cleanly across crashes |
| **Airbyte / Unstructured / Docling** | Connectors & multimodal parsing | Commodity SaaS source extractors paired with layout-aware PDF/table/OCR extraction pipelines |
| **SpiceDB / OpenFGA** | ReBAC permission engines | Zanzibar-style graph tuple stores handling nested groups and inherited folder ACLs with sub-10 ms checks |
| **BullMQ / Kafka + KEDA** | Priority queues & autoscaling | Separates interactive vs backfill pools, enforces poison-pill DLQs, and scales GPU pods on queue lag |

**Important nuance:** Most production ingestion pipelines avoid using a single generic "PDF -> GPU OCR" path. Checking embedded text coverage and table density on a cheap CPU worker first routinely deflects **70–90% of corporate PDFs** onto the CPU fast-path, reserving expensive VLM/OCR GPUs strictly for scanned images and complex multi-column layouts.

### Practical Meaning for Node.js Backend Engineers

Control-plane ingestion belongs in Node.js/TypeScript: OAuth token refresh locks, Redis rate-limit token buckets, queue fairness, and backpressure pausing when downstream GPU pools back up.

```typescript
// Illustrative Node.js 22+ backpressure + retry/DLQ guard around a BullMQ-style job consumer
interface JobEnvelope { id: string; tenantId: string; attemptsMade: number; maxAttempts: number; }
interface QueueClient {
  getGpuDepth(): Promise<number>;
  pausePull(): void;
  moveToDlq(job: JobEnvelope, reason: string): Promise<void>;
  retryAfter(job: JobEnvelope, delayMs: number): Promise<void>;
}

async function handleJob(q: QueueClient, job: JobEnvelope, runWorker: () => Promise<void>, highWatermark = 500) {
  if ((await q.getGpuDepth()) > highWatermark) {
    q.pausePull(); // Backpressure: stop fetching SaaS bytes before object/queue buffers swell
    return q.retryAfter(job, 15_000);
  }
  try {
    await runWorker();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const isPoison = /OutOfMemory|CorruptPDF|InvalidMedia/i.test(msg);
    if (isPoison || job.attemptsMade >= job.maxAttempts) {
      await q.moveToDlq(job, msg); // Quarantine poison pill; never stall tenant cursor
      return;
    }
    const backoffMs = Math.min(60_000, 1_000 * 2 ** job.attemptsMade);
    await q.retryAfter(job, backoffMs);
  }
}
```

- **Pause upstream fetch on GPU depth:** Pulling 50 GB of PDFs into RAM/staging while GPU workers are saturated causes cascading OOMs and wasted SaaS egress.
- **Classify errors as retryable vs poison:** `429 Too Many Requests` (respect `Retry-After` header!) and `503` deserve backoff; `CorruptPDF` goes straight to quarantine.
- **Never trust bare `tenantId` filters alone:** Validate both `tenantId` isolation and document-level ACLs on every retrieval request.

---

## Trade-offs and When NOT to Use It

- **Skip full Debezium CDC** for a tiny internal wiki (< 5k docs) where a 15-minute `updated_at` cursor poll finishes in 2 seconds with zero Kafka ops.
- **Skip SpiceDB/OpenFGA** when your entire permission model is flat single-tenant roles (`admin` / `member`) — flattened search-index metadata filters are faster and simpler.
- **Skip GPU layout VLMs for everything** — always sniff text density on CPU first; reserve VLM/OCR for scans, handwritten notes, dense tables, and charts.
- **Do not run a single global FIFO queue** across tenants — one initial customer import will freeze every live upload across the company.

---

## Failure Modes and Debugging

- **Replication slot disk exhaustion (Postgres CDC):** A paused Debezium consumer prevents Postgres from reclaiming WAL segments, filling disk to 100%. *Diagnose:* monitor `pg_replication_slots` lag bytes (`active_pid` + retained WAL). *Fix:* set `max_slot_wal_keep_size` and alert early, falling back to full resync if evicted.
- **OAuth refresh-token thrashing:** 20 parallel connector pods refresh the same Google/SharePoint token simultaneously; provider rotates the token and kills 19 pods with `401`. *Diagnose:* clustered `invalid_grant` spikes. *Fix:* coordinate refresh via single-flight distributed lock (Redis `SET NX PX`) storing the rotated token version.
- **Stale ACL window after group removal:** User is removed from `grp:exec`, yet answers still surface confidential snippets until the nightly sweep. *Diagnose:* measure `acl_revocation_lag_seconds` from IdP webhook to index/graph update. *Fix:* subscribe directly to IdP group-membership webhooks and trigger immediate ReBAC edge deletion.
- **Silent zombie chunks after partial re-index:** Document shrinks from 40 chunks to 12 chunks; old chunks 13–40 remain in the vector DB forever. *Diagnose:* compare active chunk count in vector index against `doc_manifest.chunk_count`. *Fix:* write under a new `doc_version_id` and sweep prior-version chunks via transactional outbox.
- **Re-embedding storms:** Upgrading an embedder or bumping a trivial parser patch accidentally re-queues 100M docs at once. *Diagnose:* track daily reprocessing volume by `pipeline_version` diff. *Fix:* decouple `parser_ver`, `chunker_ver`, and `embedder_ver` and roll out version bumps gradually per tenant cohort.

---

## Common Misconceptions

**"Webhooks guarantee we never miss a document change or deletion."**
Wrong. Network blips, SaaS rate caps, expired subscriptions, and indirect permission-inheritance changes silently drop events. Always pair push/webhooks with a **periodic reconciliation sweep**.

**"If permissions change, we have to re-parse and re-embed the file."**
Wrong. When `SHA-256(raw_bytes)` and `pipeline_version` match, emit an **ACL-only metadata/graph update** — zero OCR, zero chunking, zero embedding spend.

**"Flattening group memberships into vector metadata is always best."**
Only for small, flat ACLs. With deeply nested corporate groups, adding one person to a 100k-file folder triggers a massive write storm. ReBAC graph stores (SpiceDB/OpenFGA) turn that into a single O(1) tuple write.

**"At-least-once queues guarantee our vector index stays consistent."**
Only if your writer is **idempotent and monotonically fenced**. Otherwise duplicate retries create phantom chunks and out-of-order upserts resurrect deleted documents.

---

## Choosing Flattened ACL Metadata vs Live ReBAC Graph Check

1. **How frequently do group memberships and folder hierarchies change across thousands of docs?**
   - Rarely / flat workspace roles (`tenant_id` + small `team_id` list) -> **Flattened ACL metadata** filtered directly inside the vector/search query.
   - Frequently / deeply nested IdP groups and inherited Drive/SharePoint folders -> **ReBAC graph (SpiceDB / OpenFGA)** updating one tuple edge on change.
2. **What is your worst-case permission revocation SLA?**
   - Seconds (strict enterprise/regulated compliance) -> **Live ReBAC graph check** at query time (or post-retrieval verification before LLM generation).
   - Minutes -> **Event-driven flattened metadata** with IdP webhook triggers + periodic reconciliation.

---

## Interview Tips

Interviewers ask: *"Design an enterprise AI search ingestion pipeline connecting Slack, Google Drive, and Postgres for 5,000 tenants — how do you handle deletions, permissions, and scanned PDFs safely?"*

- **Separate control-plane state from data-plane compute:** Explain Kafka/Temporal envelope queues (never stuffing 200 MB blobs into brokers), content-addressed storage, and per-tenant fair scheduling with OAuth single-flight refresh locks.
- **Nail revocation & deletion consistency:** Combine push/CDC with reconciliation sweeps, enforce **monotonic `source_revision` fencing** to block delete resurrection, and contrast **flattened ACLs vs ReBAC graph tuples** (explicitly mentioning ACL-only updates avoiding re-embedding).
- **Show cost & resilience discipline:** Split **CPU fast-path vs GPU OCR/VLM/ASR queues** with embedded-text sniffing, checkpoint long videos/PDFs, isolate poison pills in DLQs, and pause upstream pulls on GPU backpressure.

---

## Exercises

1. **Easy:** A 50-page Word doc has its SharePoint sharing setting tightened from `company:all` to `grp:legal`, with zero edits to the text. What steps should your ingestion pipeline run — and which expensive steps must it skip?
   <details><summary>Answer</summary>
   Compute `SHA-256(raw_bytes)` (unchanged) and confirm `pipeline_version` matches. Execute an **ACL-only update** (update `allowed_principals` in the search index or mutate the ReBAC graph tuple in SpiceDB/OpenFGA) and advance `source_revision`. **Skip** parsing, OCR, chunking, and re-embedding completely.
   </details>

2. **Medium:** Event A (`rev=41, UPSERT, "secret draft"`) is delayed in a retry queue for 10 minutes. Meanwhile Event B (`rev=42, DELETE`) executes. When Event A finally arrives, what happens with naive upsert vs monotonic fencing?
   <details><summary>Answer</summary>
   A naive upsert blindly overwrites the index and **resurrects the deleted document** (`"secret draft"` becomes searchable again). Monotonic fencing compares `41 < 42` against the stored `TOMBSTONED` state row, immediately rejects Event A, and logs a `REJECT_STALE` metric.
   </details>

3. **Medium:** Fix the idle-slot quirk observed in the hands-on `allocateSyncBudget` planner so the 4 spare slots flow to `mega-corp` without exceeding its RPM cap or starving `acme-upload` and `startup-x`.
   <details><summary>Answer</summary>
   Use iterative **weighted max-min fair filling (water-filling)**: satisfy `interactive` tenants first (up to priority cap / RPM cap), then loop over remaining active `backfill` tenants assigning `min(capByRpm - assigned, floor(remaining / activeCount))` until `remaining === 0` or every tenant hits its RPM cap. That leaves `startup-x` capped at `10` (120 RPM / 12) and gives `mega-corp` up to `15` slots (or remaining `5` depending on interactive reservation), utilizing all 30 slots without exceeding quotas.
   </details>

4. **Hard:** Design a safe migration to upgrade your PDF parser (`v3.2 -> v4.0`) and embedding model (`emb-v4 -> emb-v5`) across 80 million enterprise documents (15% scanned) without blowing GPU budgets, breaking live search, or dropping ACL updates during the 3-day backfill.
   <details><summary>Answer</summary>
   Keep live search reading the `v3.2/emb-v4` index while running a **dual-track shadow backfill**: (1) tag existing docs by `mime_type`/scan flag and route 85% native-text docs to cheap CPU workers, pacing the 15% scanned docs across dedicated low-priority backfill GPU pods so interactive uploads stay fast. (2) Write new chunks/vectors into a shadow index (`index_emb_v5`) keyed by `content_hash + v4.0 + emb-v5`, mirroring every live CDC/ACL/tombstone mutation to **both** active and shadow indices (using monotonic `source_revision` fencing so live deletes win). (3) Checkpoint per-page OCR outputs in S3 so preempted GPU jobs resume safely. (4) Run offline eval + shadow relevance comparisons on `index_emb_v5`, perform a zero-downtime alias swap, and retain `v4` briefly for rollback before reclaiming storage.
   </details>

---

## Key Takeaways

- **Push + CDC + reconciliation sweeps:** Neither webhooks nor polling alone guarantee completeness; periodic reconciliation diffs heal silently dropped events and deletes.
- **Protect multi-tenant quotas:** Use per-tenant token buckets, single-flight OAuth refresh locks, and weighted fair queues separating interactive uploads from massive backfills.
- **Decouple ACL updates from content processing:** Support nested groups/folder inheritance via **ReBAC graphs (SpiceDB/OpenFGA)** when churn is high, and never re-embed when only ACLs change.
- **Split CPU fast-path from GPU heavy media:** Sniff text layers on CPU first, checkpoint long media jobs, quarantine poison-pill files in DLQs, and pause upstream fetches under GPU backpressure.
- **Enforce content-addressed idempotency and fencing:** Composite keys (`SHA-256 + parser_ver + chunker_ver + embedder_ver`) eliminate redundant compute, while monotonic `source_revision` fencing stops stale overwrites and delete resurrection.

---

## Learning Resources

### YouTube (Search Terms)
- `Google Zanzibar SpiceDB OpenFGA ReBAC RAG permissions`
- `Debezium Postgres logical replication CDC architecture`
- `Temporal durable workflows ETL backfill pipeline`
- `Enterprise RAG ingestion pipeline OCR VLM scaling`

### Books & Courses
- *Designing Data-Intensive Applications* — Martin Kleppmann (CDC, replication logs, idempotency, fencing tokens)
- *Fundamentals of Data Engineering* — Joe Reis & Matt Housley
- *Enterprise Search / Building Scalable Data Ingestion* — conference talks from Data Council & QCon

### Articles
- Pang et al. (2019), *"Zanzibar: Google's Consistent, Global Authorization System"* (USENIX ATC)
- Debezium Documentation — *"PostgreSQL Connector & WAL Slot Safety"*
- Unstructured / Docling Engineering Blogs — *"Layout-aware PDF routing: CPU fast-path vs VLM OCR"*

---

[← Previous: Large-Scale Ranking Funnels & Bandits](../03-large-scale-ranking-funnels-and-bandits/README.md) | [Next: 04 - Fleet Ops, Reliability & FinOps →](../../04-fleet-ops-reliability-and-finops/README.md) | [Back to 03 - Classic ML & Data Platforms Index](../README.md)
