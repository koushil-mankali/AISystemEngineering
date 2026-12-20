# Lakehouse, Lineage & Dataset Versioning

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.25 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [00-03 - AI Storage & State Architecture](../../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md), [03-02 - Feature Stores & Point-in-Time Correctness](../../03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Design a **medallion lakehouse (bronze / silver / gold)** tailored for LLM pre-training, fine-tuning, evals, and RAG corpora on top of object storage.
- Compare **Apache Iceberg** and **Delta Lake** metadata trees, ACID commit semantics over S3, time travel, partition evolution, compaction, and **GDPR row deletion (copy-on-write vs merge-on-read)**.
- Choose between **DVC** and **lakeFS** for Git-like zero-copy versioning of unstructured multimodal files (audio, video, PDFs, checkpoints).
- Construct immutable **dataset cards and cryptographic lineage DAGs** linking every production model checkpoint back to exact dataset snapshots, tokenizers, eval reports, and legal consent flags.

---

## Introduction

Think of raw S3 folders like a shared Google Drive named `training_data_FINAL_v3_REAL`. Someone overwrites a Parquet shard mid-training, deletes twenty PDFs after a GDPR ticket, and changes the date partitioning — and suddenly last quarter's flagship model can never be reproduced, audited, or legally cleared.

In Postgres, you never mutate raw heap pages without a **WAL, MVCC snapshots, and transactional DDL**. An **AI lakehouse** brings those exact database guarantees to petabytes of cheap object storage using open table formats (**Iceberg / Delta**), zero-copy branch managers (**lakeFS / DVC**), and immutable **lineage DAGs**. (If you need a refresher on Parquet, OLAP vs OLTP, and basic pipeline fundamentals, start with [AIEngineering: Data Fundamentals](../../../AIEngineering/00-foundations/09-data-fundamentals/README.md).)

---

## The Problem It Solves

Object storage (S3, GCS, R2, MinIO) gives you eleven nines of durability and rock-bottom $/TB — but **no multi-file atomic transactions, no snapshot isolation, no efficient `DELETE WHERE user_id = ?`, and terrible directory-listing latency**.

When AI teams build ML corpora directly on raw S3 prefixes (`s3://bucket/train/2026-12/`), four failures hit predictably:

- **Silent training-eval contamination**: An async ingestion job appends fresh documents under the same prefix while a training run and eval benchmark read it — destroying reproducibility and leaking test rows.
- **Unprovable GDPR / copyright erasure**: When a regulator asks "which live checkpoints trained on user `u_42`?", nobody can map raw S3 object paths to historical training runs.
- **The small-files meltdown**: Streaming pipelines write millions of 200 KB Parquet files; Spark/Ray/PyTorch DataLoaders spend 80% of wall-clock time on S3 `LIST` and `GET` TTFB instead of saturating GPUs.
- **Copy-heavy branching bills**: Cloning a 50 TB image/PDF corpus just to test a new chunking or OCR pipeline doubles your storage bill overnight.

---

## Core Concepts

### Medallion Lakehouse for AI/ML

The **bronze / silver / gold** pattern isolates raw truth from experimental filtering logic so you never have to re-crawl or re-ingest from upstream sources when heuristics change:

```mermaid
flowchart LR
  SRC["Raw Sources\n(Web Crawls, SaaS, Logs, PDFs)"] --> B["Bronze Tier\n(Immutable raw WARC/JSON/media\n+ ingest timestamp & license)"]
  B --> S["Silver Tier\n(Parsed text, deduped, PII-scrubbed,\nIceberg/Delta ACID tables)"]
  S --> G1["Gold: Pre-train / SFT Shards\n(Token-packed WebDataset/MDS)"]
  S --> G2["Gold: Eval & Golden Sets\n(Pinned read-only snapshots)"]
  S --> G3["Gold: RAG Index Inputs\n(Chunked + ACL metadata)"]
```

![Diagram 1](./images/diagram-1.svg)


- **Bronze**: Append-only raw payloads (WARCs, raw JSONL, original PDFs/audio) tagged with source URL, crawl timestamp, and raw license headers. Never mutate or delete except for legal hard-purges.
- **Silver**: Cleaned, parsed, normalized, PII-redacted, deduplicated records stored in **Apache Iceberg or Delta Lake** with typed schema (`doc_id`, `tenant_id`, `license_tier`, `lang`, `quality_score`, `text`).
- **Gold**: Purpose-built derived snapshots — tokenized binary shards for training, frozen eval sets, or chunked documents feeding your vector index.

### Open Table Formats: Apache Iceberg vs Delta Lake

Both **Apache Iceberg** and **Delta Lake** insert an **immutable metadata layer** between compute engines (Spark, Trino, Ray, DuckDB, Polars) and Parquet files on S3. Writers create *new* Parquet files first, then atomically swap a single catalog pointer (compare-and-swap via REST catalog, Glue, Unity Catalog, or DynamoDB lock — identical to Postgres MVCC snapshot commits!).

```mermaid
flowchart TD
  CAT["Catalog Pointer\n(CAS atomic swap)"] --> META["metadata-v3.json\n(Schema, Partition Specs, Current Snapshot)"]
  META --> ML["manifest-list-s1002.avro\n(Snapshot 1002 summary)"]
  ML --> M1["manifest-1.avro\n(Data files + min/max stats)"]
  ML --> M2["manifest-2.avro\n(Delete files + row positions)"]
  M1 --> P1["part-0001.parquet"]
  M1 --> P2["part-0002.parquet"]
  M2 --> D1["pos-delete-0001.parquet\n(Marks row doc-2 dead)"]
```

![Diagram 2](./images/diagram-2.svg)


- **Time travel**: Every commit produces an immutable `snapshot_id`. Training run `r_42` pins `snapshot_id = 1002`; six months later, you replay the exact rows even after 50 new appends.
- **Partition evolution & hidden partitioning**: Iceberg stores partition transforms (e.g., `bucket(16, doc_id)`, `day(ingested_at)`) in metadata rather than rigid Hive folder names, so changing partitioning never forces rewriting petabytes of historical Parquet files.
- **Compaction (small-files cure)**: Background maintenance merges thousands of 2 MB Parquet files into optimal **128 MB–512 MB** files aligned with S3 throughput and DataLoader prefetch buffers — without blocking concurrent readers.
- **Orphan file cleanup & snapshot expiration**: Time-travel snapshots keep old Parquet files alive! You must periodically expire old snapshots (`expire_snapshots`) **before** deleting unreferenced orphan files — otherwise readers pinned to an active training snapshot get `404 NoSuchKey`.
- **GDPR row deletion — Copy-on-Write (CoW) vs Merge-on-Read (MoR)**:
  - **CoW**: Rewrites the entire 256 MB Parquet file omitting 1 deleted row. **Fast reads, slow write amplification** — painful for frequent GDPR deletions.
  - **MoR (Position Deletes / Deletion Vectors)**: Writes a tiny delete file marking `(data_file_path, row_position)` dead. **Fast GDPR deletes (seconds!)**, slight read-time anti-join penalty until scheduled compaction merges them physically. *Important compliance nuance:* logical deletion removes the row from active snapshots, **but physical erasure under GDPR requires running compaction + expiring old snapshots + purging orphan files from S3 (plus checking model weights/retraining policy)!*

### Unstructured Asset Versioning: DVC vs lakeFS

Iceberg and Delta shine on **structured tabular rows inside Parquet** — they are awkward for 10 million standalone `.mp4`, `.wav`, `.pdf`, or safetensors checkpoint blobs.

- **DVC (Data Version Control)**: Stores lightweight `.dvc` pointer files (MD5/hash + size) inside your **Git repo** while pushing blobs to content-addressed S3/GCS cache. Great for ML teams up to **hundreds of GBs** tying code commit + dataset version in one `git checkout`. Bottlenecks when tracking millions of files inside a single Git working tree.
- **lakeFS**: Acts as **Git directly on top of S3/GCS object storage** using a PostgreSQL-backed metadata KV store (graveler). Creating a branch (`experiment/ocr-v4`) over a **50 TB bucket is O(1) metadata — zero bytes copied**! Teams ingest, run automated PII/quality hooks (**pre-commit / pre-merge CI actions**), and atomically merge to `main` — or expose `s3a://repo/branch-id/` directly to PyTorch/Ray.

### Dataset Cards & Reproducible Lineage DAGs

A snapshot ID alone is not governance. Regulated industries (EU AI Act-class documentation, healthcare, finance) and internal post-mortems require a **cryptographic lineage DAG** plus a **dataset card** capturing provenance, collection method, known biases, filtering ratios, PII status, and license/consent flags.

```mermaid
flowchart LR
  SRC["Source Licenses\n(CC-BY / Enterprise TOS)"] --> SNAP["Silver Iceberg\nSnapshot #1002"]
  CUR["Curation Pipeline\nGit SHA + Filter Config"] --> SNAP
  SNAP --> SHARD["Gold Token Shards\n(SHA-256 Digest)"]
  TOK["Tokenizer Artifact\n(tok-bpe-128k-v3)"] --> CKPT["Model Checkpoint\n(ckpt-llama-ft-v42)"]
  SHARD --> CKPT
  CKPT --> EVAL["Eval Report\n(mmlu/tool-call JSON)"]
  EVAL --> PROD["Serving Registry\n(Signed Release Gate)"]
```

![Diagram 3](./images/diagram-3.svg)


If any upstream node changes (say someone swaps the tokenizer or trains on a snapshot lacking `piiScrubbed: true`), the **content-addressed lineage digest breaks**, blocking promotion at the CI/CD serving gate automatically.

---

## How It Works (Step by Step)

Here is the end-to-end lifecycle of a **reproducible, GDPR-safe AI training & audit pipeline**:

1. **Ingest into isolated branch**: Raw crawled or SaaS data lands in Bronze on a `lakeFS` feature branch (`ingest/2026-12-01`) with source license metadata attached.
2. **Transform & scrub to Silver**: Spark/Ray jobs parse, redact PII, deduplicate, and write new Parquet files targeting the Silver Iceberg table.
3. **Pre-merge quality gates**: Automated checks verify zero null licenses, schema conformance, language distribution drift, and benchmark decontamination before issuing an atomic catalog CAS commit (`snapshot_id = 1002`).
4. **Pin snapshot for Gold tokenization & training**: Training config records `snapshot_id = 1002` + `tokenizerHash` + `codeSha` in the lineage store (never `HEAD` or `latest`!).
5. **Handle GDPR erasure safely**: Ticket arrives for `doc-2` -> writer commits an MoR **position-delete file** (`snapshot_id = 1003`) immediately blocking future training/RAG reads -> scheduled compaction rewrites the Parquet shard -> snapshot expiration + orphan purge removes physical bytes within the SLA window -> lineage DAG flags checkpoints trained on `<= 1002` as requiring retraining/suppression review.

```mermaid
sequenceDiagram
  participant W1 as Ingest Job (Writer A)
  participant W2 as GDPR Erasure (Writer B)
  participant CAT as Iceberg Catalog (CAS)
  participant S3 as Object Store (S3)
  participant TR as Training Job

  W1->>S3: Write new Parquet shards (uncommitted)
  W2->>S3: Write position-delete file for doc-2
  W1->>CAT: CAS commit (expect v1 -> v2)
  CAT-->>W1: OK (snapshot s1002)
  W2->>CAT: CAS commit (expect v1 -> v2)
  CAT-->>W2: CONFLICT (head is v2)
  W2->>CAT: Retry: refresh metadata, CAS (expect v2 -> v3)
  CAT-->>W2: OK (snapshot s1003)
  TR->>CAT: Read pinned snapshot s1002 (reproducible!)
  TR->>S3: Fetch immutable s1002 files
```

![Diagram 4](./images/diagram-4.svg)


---

## Hands-On Example

This self-contained **TypeScript / Node.js 22+** script simulates an immutable Iceberg-style table with SHA-256 content addressing, **time travel**, **Merge-on-Read GDPR deletion**, **optimistic concurrency (CAS) conflict detection**, **compaction**, and a **lineage DAG hash verifier** that blocks tampered/non-compliant model promotions. Run it directly with `node`!

```typescript
// Immutable Iceberg-style snapshot manifest + GDPR delete + Lineage DAG verifier
// Runnable directly with Node.js 22.6+ (native TypeScript type stripping)

import { createHash } from 'node:crypto';

interface DataFile {
  path: string;
  rowCount: number;
  bytes: number;
  partition: string;
  contentHash: string;
  rowIds: string[];
}

interface DeleteFile {
  targetDataPath: string;
  deletedRowIds: string[];
  reason: string;
}

interface Manifest {
  manifestId: string;
  addedFiles: DataFile[];
  deleteFiles: DeleteFile[];
}

interface Snapshot {
  snapshotId: number;
  parentSnapshotId: number | null;
  operation: 'append' | 'delete' | 'compact';
  manifestListHash: string;
  manifests: Manifest[];
  committedAt: string;
}

interface LineageRecord {
  checkpointId: string;
  datasetSnapshotId: number;
  datasetManifestHash: string;
  tokenizerHash: string;
  evalReportHash: string;
  licenseFlags: { commercialUseAllowed: boolean; piiScrubbed: boolean };
  lineageDigest: string;
}

const sha256 = (data: unknown): string =>
  createHash('sha256').update(JSON.stringify(data)).digest('hex').slice(0, 16);

class MiniIcebergTable {
  private currentMetadataVersion = 0;
  private readonly snapshots = new Map<number, Snapshot>();
  private headSnapshotId: number | null = null;

  commit(expectedVersion: number, operation: Snapshot['operation'], manifests: Manifest[]): Snapshot {
    // Mirrors atomic catalog CAS pointer swap over immutable S3 files
    if (expectedVersion !== this.currentMetadataVersion) {
      throw new Error(`Commit conflict: expected v${expectedVersion}, head is v${this.currentMetadataVersion}`);
    }
    const snapshotId = this.currentMetadataVersion + 1001;
    const snapshot: Snapshot = {
      snapshotId,
      parentSnapshotId: this.headSnapshotId,
      operation,
      manifestListHash: sha256({ parent: this.headSnapshotId, operation, manifests }),
      manifests,
      committedAt: new Date(Date.UTC(2026, 11, 1, 10, this.currentMetadataVersion)).toISOString(),
    };
    this.snapshots.set(snapshotId, snapshot);
    this.headSnapshotId = snapshotId;
    this.currentMetadataVersion += 1;
    return snapshot;
  }

  readActiveRows(snapshotId: number): string[] {
    const snap = this.snapshots.get(snapshotId);
    if (!snap) throw new Error(`Unknown snapshot ${snapshotId}`);
    const deleted = new Set<string>();
    for (const m of snap.manifests) {
      for (const d of m.deleteFiles) {
        for (const id of d.deletedRowIds) deleted.add(`${d.targetDataPath}:${id}`);
      }
    }
    const rows: string[] = [];
    for (const m of snap.manifests) {
      for (const f of m.addedFiles) {
        for (const id of f.rowIds) {
          if (!deleted.has(`${f.path}:${id}`)) rows.push(id);
        }
      }
    }
    return rows;
  }

  buildLineage(
    checkpointId: string,
    snapshotId: number,
    tokenizerHash: string,
    evalReportHash: string,
    licenseFlags: LineageRecord['licenseFlags'],
  ): LineageRecord {
    const snap = this.snapshots.get(snapshotId);
    if (!snap) throw new Error(`Unknown snapshot ${snapshotId}`);
    const payload = {
      checkpointId,
      datasetSnapshotId: snapshotId,
      datasetManifestHash: snap.manifestListHash,
      tokenizerHash,
      evalReportHash,
      licenseFlags,
    };
    return { ...payload, lineageDigest: sha256(payload) };
  }

  verifyLineage(record: LineageRecord): { valid: boolean; reason?: string } {
    const snap = this.snapshots.get(record.datasetSnapshotId);
    if (!snap) return { valid: false, reason: 'missing snapshot' };
    if (snap.manifestListHash !== record.datasetManifestHash) {
      return { valid: false, reason: 'dataset manifest hash mismatch (tampered or drifted)' };
    }
    const { lineageDigest, ...payload } = record;
    if (sha256(payload) !== lineageDigest) return { valid: false, reason: 'lineage digest mismatch' };
    if (!record.licenseFlags.commercialUseAllowed || !record.licenseFlags.piiScrubbed) {
      return { valid: false, reason: 'compliance flag gate failed' };
    }
    return { valid: true };
  }
}

const table = new MiniIcebergTable();
const f1: DataFile = {
  path: 's3://ml-lake/gold/part-0001.parquet', rowCount: 3, bytes: 12_400,
  partition: 'lang=en/dt=2026-12-01', contentHash: sha256(['doc-1', 'doc-2', 'doc-3']),
  rowIds: ['doc-1', 'doc-2', 'doc-3'],
};
const f2: DataFile = {
  path: 's3://ml-lake/gold/part-0002.parquet', rowCount: 2, bytes: 8_100,
  partition: 'lang=en/dt=2026-12-01', contentHash: sha256(['doc-4', 'doc-5']),
  rowIds: ['doc-4', 'doc-5'],
};
const s1 = table.commit(0, 'append', [{ manifestId: 'm1', addedFiles: [f1, f2], deleteFiles: [] }]);
// GDPR erasure via MoR position delete (zero Parquet file rewrite)
const s2 = table.commit(1, 'delete', [{
  manifestId: 'm2', addedFiles: [f1, f2],
  deleteFiles: [{ targetDataPath: f1.path, deletedRowIds: ['doc-2'], reason: 'gdpr-ticket-8841' }],
}]);
let conflictMsg = '';
try { table.commit(1, 'append', []); } catch (err) { conflictMsg = (err as Error).message; }
// Compaction rewrites live rows cleanly into one file
const fCompacted: DataFile = {
  path: 's3://ml-lake/gold/compact-0001.parquet', rowCount: 4, bytes: 19_200,
  partition: 'lang=en/dt=2026-12-01', contentHash: sha256(['doc-1', 'doc-3', 'doc-4', 'doc-5']),
  rowIds: ['doc-1', 'doc-3', 'doc-4', 'doc-5'],
};
const s3 = table.commit(2, 'compact', [{ manifestId: 'm3', addedFiles: [fCompacted], deleteFiles: [] }]);
const lineage = table.buildLineage(
  'ckpt-llama-ft-v42', s2.snapshotId, 'tok-bpe-128k-v3', 'eval-mmlu-2026-12-01',
  { commercialUseAllowed: true, piiScrubbed: true },
);
const tampered: LineageRecord = { ...lineage, tokenizerHash: 'tok-bpe-128k-WRONG' };

console.log(`s${s1.snapshotId} (append)  hash=${s1.manifestListHash} rows=${JSON.stringify(table.readActiveRows(s1.snapshotId))}`);
console.log(`s${s2.snapshotId} (delete)  hash=${s2.manifestListHash} rows=${JSON.stringify(table.readActiveRows(s2.snapshotId))}`);
console.log(`s${s3.snapshotId} (compact) hash=${s3.manifestListHash} rows=${JSON.stringify(table.readActiveRows(s3.snapshotId))}`);
console.log(`CAS conflict caught: ${conflictMsg}`);
console.log(`Lineage valid?    ${JSON.stringify(table.verifyLineage(lineage))}`);
console.log(`Tampered valid?   ${JSON.stringify(table.verifyLineage(tampered))}`);
```

**Verified output (`node`):**

```text
s1001 (append)  hash=1090cb805248a66c rows=["doc-1","doc-2","doc-3","doc-4","doc-5"]
s1002 (delete)  hash=a3d37dfa25d70035 rows=["doc-1","doc-3","doc-4","doc-5"]
s1003 (compact) hash=5d9db833c95ed449 rows=["doc-1","doc-3","doc-4","doc-5"]
CAS conflict caught: Commit conflict: expected v1, head is v2
Lineage valid?    {"valid":true}
Tampered valid?   {"valid":false,"reason":"lineage digest mismatch"}
```

Notice what those 6 lines confirm:
- **Zero-rewrite logical deletion**: `s1002` drops `doc-2` instantly via a delete file while `s1001` time travel remains intact until snapshot expiration.
- **Compaction changes physical layout, not logical state**: `s1003` produces a new manifest hash (`5d9db833c95ed449`) with identical active rows in a single Parquet file.
- **Production note**: This simulation stores hashes over JSON in memory; real Iceberg stores Avro manifests + Parquet stats (`min/max` column bounds) in object storage and uses **canonical deterministic serialization** (sorted keys) so hash checks never break across runtimes!

---

## Real-World Examples / In Practice

| Tool / Format | Category | Why Teams Pick It | Key Watch-out |
|---|---|---|---|
| **Apache Iceberg** | Open table format | Broadest multi-engine neutrality (Spark, Trino, Flink, DuckDB, Snowflake, AWS S3 Tables) + hidden partitioning | Catalog fragmentation (Polaris/REST vs Glue vs Nessie); requires scheduled compaction |
| **Delta Lake (3.x+ / UniForm)** | Open table format | Deep Databricks / Unity Catalog ergonomics, liquid clustering, UniForm Iceberg read compatibility | Best features land inside managed Databricks first |
| **lakeFS** | Object-store Git layer | Zero-copy branching over 10s–100s TB of raw PDFs/video/audio + CI pre-merge hooks | Extra metadata service (Postgres) in the critical path if using gateway mode |
| **DVC** | Git-linked ML versioning | Simple CLI, pairs directly with Git commits for small/mid multimodal repos | Degrades on millions of tiny files in a single tracked directory |
| **OpenLineage / MLflow / W&B Artifacts** | Lineage & registry | Tracks job DAGs, dataset snapshots, metrics, and model promotions | Governance fails if training scripts accept raw `s3://` paths instead of enforced snapshot IDs |

**Important nuance:** Apache Iceberg vs Delta Lake has largely converged on technical features (deletion vectors, liquid/hidden clustering, UniForm interoperability). In 2026, choose based on **engine ecosystem gravity**: if you run Databricks end-to-end, Delta wins on friction; if you run multi-cloud open engines (AWS S3 Tables, Snowflake, Trino, Ray, DuckDB), **Iceberg REST Catalog** is the safer default.

### Practical Meaning for Node.js Backend Engineers

Your Node.js backend team owns the **GDPR erasure orchestrator, dataset ingestion control plane, and model promotion webhook**. Treat dataset snapshots with the same discipline you use for Prisma/Drizzle DB migrations:

```typescript
// GDPR erasure & snapshot-pinned job dispatcher (Node.js 22+ TypeScript, illustrative)
interface TrainingJobRequest {
  modelName: string;
  tableRef: string;
  snapshotId: number; // Required — reject mutable "latest" tags
  tokenizerHash: string;
}

export function validateTrainingDispatch(req: TrainingJobRequest): void {
  if (!Number.isInteger(req.snapshotId) || req.snapshotId <= 0) {
    throw new Error('Training jobs must pin an immutable positive Iceberg snapshotId');
  }
  if (req.tableRef.startsWith('s3://') && !req.tableRef.includes('@')) {
    throw new Error('Unpinned raw S3 prefixes are forbidden; pass catalog table + snapshotId');
  }
}

// Track erasure tickets through logical delete -> compaction -> physical purge
export type ErasureState = 'requested' | 'mor_deleted' | 'compacted' | 'orphans_purged' | 'retrain_flagged';
```

- **Reject `"latest"` in job APIs**: Forcing callers to resolve `snapshotId` at dispatch time guarantees instant replayability during incidents.
- **Model GDPR as a durable state machine** (e.g., BullMQ / Temporal / Postgres outbox): Writing the Iceberg delete file takes seconds; verifying S3 physical purge after snapshot expiration takes days — track every state transition!
- **Emit OpenLineage events from Node workers**: Whenever your ingestion service commits a new Silver batch or RAG snapshot, push a structured event so downstream eval/index pipelines react deterministically.
- **Separate catalog metadata from blob bytes**: Never stream 500 MB Parquet files through Node.js — validate manifests/snapshots in Node, hand signed URIs or Iceberg REST tokens to Rust/Python/Spark workers.

---

## Trade-offs and When NOT to Use It

| Approach | Best Fit | Skip / Simplify When |
|---|---|---|
| Full Iceberg/Delta + lakeFS stack | Multi-TB+ evolving corpora, multiple ML/analytics teams, strict audit/GDPR SLAs | Tiny prototype (<10 GB static CSV/JSONL fine-tune) — a versioned S3 bucket + SHA-256 manifest suffices |
| Merge-on-Read deletes (MoR) | High-frequency GDPR / tenant offboarding updates | Write-once historical crawl shards read 1,000x/day (use CoW or compact immediately) |
| DVC | <500 GB datasets tightly coupled to a single Git monorepo | 10M+ individual media blobs or concurrent automated streaming writers |

---

## Failure Modes and Debugging

| Symptom | Root Cause | Diagnosis | Fix |
|---|---|---|---|
| DataLoader suddenly crawls at 5% GPU utilization | Small-files problem (100k tiny 1 MB Parquet shards) | Inspect Iceberg `files` metadata table for `file_size_in_bytes` percentiles | Schedule bin-pack compaction (`target-file-size-bytes = 256–512 MB`) |
| Training job dies mid-epoch with `404 NoSuchKey` | Aggressive `expire_snapshots` + `remove_orphan_files` deleted files pinned by a running job | Compare snapshot expiry TTL (`e.g. 24h`) against max training duration (`e.g. 7d`) | Set snapshot retention >= `2x` longest job + register active snapshot leases |
| Read latency climbs steadily despite flat data size | Thousands of unmerged MoR position-delete files piling up | Check count/ratio of `delete_files` vs `data_files` in manifest metadata | Trigger targeted compaction on hot partitions when delete ratio > 5–10% |
| High S3 storage bill after "deleting" 40 TB | Old snapshots/lakeFS branches still pin references to deleted objects | Audit snapshot ages and stale `dev/` lakeFS branches | Enforce branch TTLs, expire snapshots, then run orphan cleanup |
| Audit fails: two checkpoints share identical `dataset_name` | Training config referenced mutable branch `main` instead of immutable `snapshotId` | Diff lineage records against catalog history timestamps | Enforce admission webhook rejecting unpinned dataset references |

---

## Common Misconceptions

- **"Parquet files on S3 are already a lakehouse."** Parquet is a **file format**, not a table format. Without Iceberg or Delta's ACID metadata log, you still lack atomic commits, snapshot isolation, schema evolution, and row-level deletes.
- **"Running `DELETE FROM iceberg_table` immediately wipes personal data from S3."** Under MoR, it only writes a **tombstone delete file** while the old Parquet bytes stay readable via time travel until compaction, snapshot expiration, and orphan-file deletion finish.
- **"lakeFS replaces Iceberg."** They are **complementary**: lakeFS versions *arbitrary buckets and unstructured files* (PDFs, images, checkpoints, even raw Iceberg directories atomically across multiple tables!), whereas Iceberg manages *row/column schema, stats pruning, and SQL/DataFrame transactions*.
- **"Keeping every snapshot forever is free because snapshots are just metadata."** Metadata is tiny, but **every snapshot pins every old Parquet file it references**, blocking garbage collection indefinitely.

---

## Choosing Apache Iceberg vs Delta Lake (and DVC vs lakeFS)

1. **Which compute ecosystem owns your warehouse and ML stack?**
   - **Databricks / Spark-centric:** **Delta Lake** (optionally exporting Iceberg metadata via UniForm for external readers).
   - **Multi-engine open stack (Trino, Ray, DuckDB, AWS S3 Tables, Snowflake, BigQuery):** **Apache Iceberg** via a REST catalog.
2. **Are you versioning structured rows or unstructured files?**
   - **Structured text/feature tables queried by SQL/filters:** **Iceberg / Delta**.
   - **Raw PDFs, audio, video, images, safetensors checkpoints:** **DVC** (<500 GB, small team) or **lakeFS** (TB–PB scale, zero-copy multi-table branching).

---

## Interview Tips

- **Frame it like a database architect**: Compare Iceberg/Delta directly to **Postgres MVCC + WAL** over S3 — interviewers love clear distributed-systems analogies (CAS pointer swap = commit, Manifest = heap/index map, MoR delete file = tombstone, compaction = `VACUUM`).
- **Never skip the GDPR deletion trap**: Point out that logical delete != physical S3 purge != unlearning from trained model weights. Mention all three layers cleanly.
- **Describe multi-table atomic consistency**: Mention that if a training run reads *both* a prompt table and a label/eval table, **lakeFS or Nessie-style branching** gives cross-table atomic commits that single-table snapshots cannot guarantee alone.

---

## Exercises

1. *(Easy)* A streaming pipeline appends 100 files per minute, each 1 MB in size, to a Silver Iceberg table. How many tiny files accumulate after 30 days, and what breaks first when PyTorch reads them?
   <details><summary>Answer</summary>
   `100 * 60 * 24 * 30 = 4,320,000` files (~4.3 TB). S3 metadata listing/planning and per-object `GET` TTFB overhead choke the CPU/network DataLoader long before bandwidth saturates, leaving GPUs starved waiting for batches.
   </details>

2. *(Easy)* Why must `expire_snapshots` run strictly *before* `remove_orphan_files`?
   <details><summary>Answer</summary>
   Orphan cleanup deletes any S3 object not referenced by any *live* snapshot metadata. Running it too aggressively (or without respecting active long-running jobs' grace windows) permanently destroys files still needed by time-travel readers, corrupting pinned snapshots.
   </details>

3. *(Medium)* Your team gets 500 GDPR erasure tickets per day across a 20 TB Silver table partitioned into 256 MB Parquet files. Compare total bytes rewritten per day under **Copy-on-Write** (worst case: 1 row in a distinct file per ticket) vs **Merge-on-Read** (deferring compaction to once weekly).
   <details><summary>Answer</summary>
   Under **CoW**, worst-case daily rewrite = `500 * 256 MB = 128 GB/day` (nearly **900 GB/week**) just to erase 500 rows. Under **MoR**, daily writes are 500 tiny KB-scale position-delete files (~few MB/day), and weekly compaction rewrites only the affected 256 MB files once — cutting write amplification dramatically while keeping logical erasures instant.
   </details>

4. *(Hard)* You are designing a regulated healthcare LLM training platform. Sketch the minimal fields of a **lineage record + automated release gate** that prevents an unconsented patient PDF from ever reaching production serving weights, *even if* an engineer runs a rogue local script.
   <details><summary>Answer</summary>
   Combine: (1) Silver Iceberg schema enforces non-null `consent_scope` and `pii_scrubbed` flags validated by pre-merge CI hooks; (2) training cluster IAM only grants read access via a catalog proxy scoped to **approved, signed snapshot IDs** (blocking raw `s3://` reads); (3) artifact registry requires a cryptographically signed lineage bundle (`checkpointHash`, `snapshotId`, `manifestListHash`, `tokenizerHash`, `evalReportHash`, `consentAuditId`) before serving Kubernetes admission controllers will mount the weights.
   </details>

---

## Key Takeaways

- **Raw S3 is not a database**: Iceberg and Delta bolt MVCC snapshots, CAS atomic commits, schema evolution, and partition pruning onto object storage.
- **Medallion isolation saves re-crawls**: Keep immutable raw payloads in Bronze, scrubbed ACID tables in Silver, and derived token shards/evals in Gold.
- **MoR makes GDPR fast, not finished**: Position-delete files hide erased rows in seconds, but physical erasure demands compaction, snapshot expiration, and orphan purging.
- **Compaction and retention must stay balanced**: Small files starve GPUs; overly aggressive snapshot expiry throws `404` inside long-running training jobs.
- **Pair table formats with branch managers**: Use Iceberg/Delta for tabular rows and **lakeFS/DVC** for unstructured multimodal blobs and cross-table zero-copy branches.
- **Pin every training run cryptographically**: Lineage DAGs bind checkpoints to exact `snapshotId`, tokenizer, eval report, and license flags — never mutable `"latest"` pointers.

---

## Learning Resources

### YouTube (Search Terms)
- `Apache Iceberg architecture metadata manifest delete files explained`
- `Iceberg vs Delta Lake copy on write vs merge on read compaction`
- `lakeFS Git for data lake zero copy branching ML`
- `Data lineage reproducible LLM training pipeline`

### Books & Courses
- *Apache Iceberg: The Definitive Guide* — Tomer Shiran, Jason Hughes & Alex Merced
- *Fundamentals of Data Engineering* — Joe Reis & Matt Housley

### Articles
- Apache Iceberg Specification (table format v2/v3 deletion vectors & REST catalog)
- Delta Lake Transaction Log Protocol & UniForm documentation
- lakeFS architecture documentation (graveler metadata model & pre-merge hooks)
- Gebru et al. (2021) "Datasheets for Datasets" (foundation for modern dataset cards)

---

[← Previous: Low-Precision Numerics & Scaling Math](../02-low-precision-numerics-and-scaling-math/README.md) | [Next: Web-Scale Pre-Training Data Curation →](../04-web-scale-pretraining-data-curation/README.md) | [Back to 08 - Silicon, Numerics & Data Foundations Index](../README.md)
