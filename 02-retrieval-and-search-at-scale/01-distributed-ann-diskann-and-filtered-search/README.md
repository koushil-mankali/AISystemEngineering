# Distributed ANN, DiskANN & Filtered Search

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [00-03 - AI Storage & State Architecture](../../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md), [Vector Similarity and ANN Indexes](../../../AIEngineering/03-retrieval-and-rag/02-vector-similarity-and-ann-indexes/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Size RAM, NVMe SSD capacity, and sustained 4 KB random-read IOPS for 100M to 1B+ vector deployments and identify the sector-boundary cost cliff.
- Explain how **DiskANN / Vamana** pairs compressed in-RAM vectors with full vectors and adjacency lists packed into SSD pages, and how **FreshDiskANN** absorbs streaming writes.
- Describe why **ScaNN** anisotropic quantization beats naive L2-minimizing quantization for inner-product search.
- Design shard routing and replication layouts that control scatter-gather p99 tail latency, tombstone compaction, and recall decay.
- Eliminate **filtered ANN selectivity cliffs** by choosing among post-filtering, naive pre-filtering, inline graph traversal, ACORN / filtered-Vamana, and exact-scan fallback.

---

## Introduction

Think about how Postgres executes a hot-table lookup versus a cold-table lookup. When your working set fits inside `shared_buffers`, B-tree probes take nanoseconds. Once the index exceeds RAM, every random page miss turns into an SSD read, and performance collapses unless the data layout matches the 4 KB page size of the disk.

Single-node, RAM-only HNSW behaves exactly the same way. If you already know cosine similarity, IVF, and basic HNSW from [Vector Similarity and ANN Indexes](../../../AIEngineering/03-retrieval-and-rag/02-vector-similarity-and-ann-indexes/README.md), you have the algorithm for the in-memory case. This chapter is about what happens when your index crosses 100M to 1B+ vectors, lives on NVMe SSDs, takes live deletes, and faces selective metadata filters — the domain of **distributed ANN, DiskANN, and filtered search**.

---

## The Problem It Solves

RAM-only HNSW works brilliantly at 5M vectors and becomes an economic and operational failure at 500M vectors. Moving a single vector query across a fleet of machines also introduces classic distributed-systems bugs that single-node benchmarks hide.

Teams routinely hit five failures when scaling prototypes into production:

- **RAM budget blowout:** Storing 100M 1536-dim FP32 vectors plus HNSW graph links takes ~600 GB of DRAM before replication or OS headroom. Doubling replicas for HA turns one index into a terabyte-plus RAM bill.
- **Swap-death latency spikes:** When an HNSW graph spills onto disk through OS virtual memory (`mmap`), random 8-byte pointer chases trigger massive page faults and push p99 from 5 ms to multiple seconds.
- **Tail-latency amplification:** Fanning a query out across 32 shards turns a 1% per-shard slowdown into a ~28% chance that every user query waits on the slowest shard.
- **Tombstone rot:** Soft-deleting 30% of documents leaves dead nodes occupying adjacency slots and disk pages, inflating hop counts and silently dragging recall down.
- **Selectivity cliffs:** Adding `WHERE tenant_id = 'acme' AND region = 'eu'` breaks both post-filtering (empty results) and naive pre-filtering (disconnected graph islands).

---

## Core Concepts

### Why RAM-Only HNSW Breaks at 100M–1B+ Vectors

An HNSW node stores two things: the raw vector (`dim * 4` bytes for FP32) and bidirectional adjacency lists across layers (~`2 * M * 4` bytes plus layer pointers and allocator alignment, typically 250–320 bytes per node when `M = 32`). Because graph traversal hops unpredictably across memory addresses, it defeats CPU prefetchers and relies on DRAM latency (~80–100 ns) to finish 500–2,000 distance evaluations within a few milliseconds.

At 100M x 1536d FP32, raw vectors alone consume 572 GB, and graph metadata adds another ~26 GB before replicas, compaction slack, or inverted-index filters. At 1B x 768d FP32, raw DRAM jumps past 3.1 TB per replica. Quantization helps, yet random pointer graphs on raw `mmap` still fail because each hop fetches a full 4 KB SSD page just to read a 64-byte adjacency list and discard 98% of the page.

### DiskANN and the Vamana Graph

**DiskANN** solves the SSD mismatch by redesigning the graph specifically to minimize sequential SSD hops rather than RAM pointer chases. Instead of HNSW's multi-layer hierarchy, DiskANN builds a single-layer **Vamana** graph with bounded high out-degree (typically `R = 32` to `64`) and a tunable pruning parameter (`alpha >= 1.2`) that forces long-range shortcut edges across clusters.

That flat graph lowers search depth dramatically — typically 10 to 25 hops even on hundreds of millions of vectors. Even more critically, DiskANN co-locates each node's **full-precision vector and its adjacency list inside the same contiguous 4 KB NVMe sector(s)**. One disk read simultaneously brings back the exact vector for final re-ranking and all neighbor IDs needed for the next hop.

```mermaid
flowchart LR
    Q["Query Vector (RAM)"] --> PQ["PQ Distance Table (RAM)"]
    PQ --> B["Beam Search State (L, beam width W)"]
    B -->|"Async io_uring 4KB Read"| SSD["NVMe SSD Page (Node u)"]
    SSD --> P1["Full Vector u (exact rescore)"]
    SSD --> P2["Adjacency List u (R neighbor IDs)"]
    P2 -->|"Lookup PQ codes in RAM"| PQ
    P1 --> TOP["Exact Top-K Heap"]
```

![Diagram 1](./images/diagram-1.svg)


During traversal, DiskANN never reads neighbors from disk just to decide where to go next. It keeps compact **Product Quantization (PQ)** codes for every vector permanently in RAM (for example, 32 or 64 bytes per vector — roughly a 50x–100x reduction versus FP32). Beam search scores candidate neighbors using cheap approximate PQ distances in RAM, issues batched async `io_uring` / direct-I/O reads for the best `W` unvisited nodes per step (`W` = beam width, often 2–4), reads their exact vectors plus neighbor lists from SSD, and finally re-ranks visited nodes by exact distance.

Notice the **4 KB sector boundary cliff**. A 768-dim FP32 vector plus 64 neighbor IDs occupies `3,072 + 256 + 4 = 3,332 bytes`, which fits inside **one** 4 KB sector. A 1536-dim FP32 vector needs `6,144 + 256 + 4 = 6,404 bytes`, spilling across **two** 4 KB sectors and cutting maximum NVMe throughput roughly in half unless you compress the on-disk vectors to FP16 or int8.

**FreshDiskANN** extends this static layout for streaming workloads using an LSM-tree-inspired architecture — think RocksDB memtable + SSTables. Live inserts land in a small in-RAM dynamic Vamana graph (`mem_index`) while deletes go to a tombstone bitmap. Queries merge results from the RAM delta and the immutable SSD index; in the background, a streaming merge compacts the delta and tombstones into a new immutable Vamana snapshot and atomically swaps it in.

### ScaNN Anisotropic Quantization

Standard Product Quantization (PQ) minimizes symmetric reconstruction error `||x - q(x)||^2` equally in every direction. That intuition fails for **Maximum Inner Product Search (MIPS)** and normalized cosine search because the query only cares about the top few largest inner products, not average vectors across the corpus.

**ScaNN** (Scalable Nearest Neighbors) introduces **anisotropic quantization**: it penalizes quantization error *parallel* to the data vector `x` much more heavily than error *orthogonal* to `x`. For a vector with large norm or high true inner product with a query, shrinking its magnitude along its own direction drops its score fatally, whereas a tiny sideways wobble barely alters its rank among true neighbors. ScaNN combines anisotropic codebooks with SIMD-friendly 4-bit lookup tables (int4 in-register `pshufb` / NEON shuffles), keeping high recall at extreme compression ratios in RAM.

### Sharding, Replication, and Scatter-Gather Tails

When an index exceeds one machine's SSD/IOPS or fault-domain budget, you shard horizontally across `S` partitions and replicate each shard `R` times for high availability and read throughput:

| Sharding Strategy | How Docs Are Placed | Query Fan-Out | Tail Latency & Risk |
|---|---|---|---|
| **Random / Hash** | `hash(doc_id) % S` | All `S` shards (full scatter-gather) | Even load; worst p99 tail amplification (`1 - (1 - p)^S`) |
| **Tenant-Routed** | `hash(tenant_id) % S` | 1 shard (small tenants) or `k` shards (whales) | Best p99 and filter selectivity; hot-shard skew from giant tenants |
| **Centroid / IVF-Routed** | Route to closest `n_probe` shard centroids | Only `n_probe << S` shards | Cuts IOPS massively; complex rebalancing as data drifts |

With full scatter-gather across 32 shards, even a healthy shard whose p99 is 20 ms forces the coordinator's p99 to approach the **maximum of 32 draws**, often 2x–4x higher than single-shard p99. Treat it just like a microservice fan-out: bound it with **hedged requests** (fire a backup read to a replica after the p95 threshold), adaptive shard pruning, and explicit partial-result budgets.

### Tombstones, Soft Deletes, and Compaction

Mutating a Vamana or HNSW graph in place on every `DELETE` is dangerous because removing a hub node can sever shortest paths to unrelated surviving nodes. Instead, search engines mark deleted IDs in a **roaring bitmap tombstone set** and skip returning them during search.

Tombstones buy write speed at the cost of three compounding debts:

1. **Wasted IOPS and traversal steps:** Queries still read tombstoned SSD sectors just to follow their adjacency lists.
2. **Recall decay:** Dead nodes occupy limited top-`k` candidate slots or fragment local neighborhoods when delete ratios pass 15%–30%.
3. **Storage bloat:** Neither DiskANN SSD files nor Lucene segments reclaim deleted bytes until background compaction rewrites the graph and relinks live neighbors (patching edges of deleted nodes before dropping them).

### Filtered ANN Selectivity Cliffs

Real enterprise search almost never runs unfiltered top-k; it runs top-k *subject to a predicate* (tenant, ACL group, date range, category). Filter **selectivity** is the fraction of vectors matching the predicate. Different execution strategies collapse in different selectivity regimes:

```mermaid
flowchart TD
    Q["Filtered Query (filter selectivity s)"] --> D{"Estimated selectivity s"}
    D -->|"High (s >= 20%)"| POST["Post-Filter or Inline Graph (fetch over-provisioned K)"]
    D -->|"Medium (1% to 20%)"| INLINE["Inline Graph / Filtered-Vamana / ACORN (traverse predicate-aware edges)"]
    D -->|"Low (s < 1% or tiny cardinality)"| EXACT["Exact Pre-Filtered Brute Force (SIMD scan on matching IDs)"]
```

![Diagram 2](./images/diagram-2.svg)


- **Post-filtering** runs unfiltered ANN to grab `K` (or `5K`) candidates and drops non-matching IDs afterward. When selectivity is 2%, fetching `K = 10` leaves an average of 0.2 valid hits — recall collapses toward zero.
- **Naive pre-filtering traversal** blocks graph hops onto non-matching nodes. Once `s * R` drops near the percolation threshold, the graph fractures into disconnected islands and the beam stalls before reaching the true nearest matching vectors.
- **Inline / iterative graph traversal** explores *all* neighbors (preserving graph bridges) while pushing only matching nodes into the result heap, expanding the search budget dynamically until `k` valid results accumulate. It works well down to ~1%–5% selectivity before blowing past IOPS budgets.
- **Filtered-Vamana & ACORN:** Filtered-Vamana adds label-aware pruning and per-filter entry points (`medoids`) during Vamana graph construction so rare labels have navigable highways. **ACORN** builds a slightly denser predicate-agnostic HNSW graph with two-hop neighbor expansion on the fly when matching neighbors run thin, avoiding dedicated per-label subgraphs.
- **Exact pre-filtered scan:** When a bitmap filter narrows candidates to, say, fewer than 10,000–50,000 vectors, skipping the graph entirely and running a SIMD flat scan over matching IDs is both **100% recall** and often faster than traversing fragmented edges.

---

## How It Works (Step by Step)

Here is the end-to-end lifecycle of a distributed, filtered DiskANN query:

1. **Cardinality estimation:** The coordinator parses the metadata filter and probes inverted/roaring-bitmap indexes (or cached HyperLogLog/tenant stats) to estimate matching cardinality `m` and selectivity `s = m / N`.
2. **Route & shard selection:** If the filter pins a tenant ID or partition key, route only to the matching shard(s); otherwise fan out to all shards (or centroid-routed shards).
3. **Plan selection per shard:** Each shard chooses a strategy dynamically — exact SIMD scan if `m <= exact_scan_threshold`, inline/ACORN/filtered-Vamana traversal for mid selectivity, or fast beam search + post-filter when `s` is high.
4. **Hedged async SSD beam search:** Starting from the global medoid (or label-specific medoid in Filtered-Vamana), maintain a bounded priority queue of size `L`. Each iteration pops up to `W` unvisited candidates, submits batched `io_uring` 4 KB direct reads, scores newly discovered neighbors with in-RAM PQ tables, and filters tombstones via the roaring bitmap.
5. **Exact re-rank & merge:** Each shard re-scores visited matching nodes using the full vectors fetched from SSD (eliminating PQ approximation error), returns its top-`k` `(doc_id, exact_score)` pairs, and the coordinator k-way merges shard lists within a strict timeout budget.

```mermaid
sequenceDiagram
    participant C as "Query Coordinator (Node.js)"
    participant S1 as "Shard A (Primary)"
    participant S1R as "Shard A (Replica)"
    participant S2 as "Shard B (Primary)"
    participant NVMe as "NVMe SSD (Direct IO)"

    C->>S1: Filtered ANN (k=10, tenant=acme)
    C->>S2: Filtered ANN (k=10, tenant=acme)
    S1->>NVMe: Batched 4KB io_uring reads (W=4)
    Note over C,S1R: Hedge timer fires at p95 budget (e.g. 18ms)
    C->>S1R: Hedged backup request
    S2-->>C: Top-10 (exact scores, 9ms)
    S1R-->>C: Top-10 (exact scores, 12ms)
    Note over C: Cancel S1 slow read, merge top-10
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This self-contained Node.js script (`ann-calc.mjs`) computes RAM, NVMe SSD capacity, 4 KB sector-boundary QPS limits, and illustrative infra cost for RAM-HNSW versus DiskANN, then simulates the **filter selectivity cliff** on a 4,000-node proximity graph. Dollar figures are illustrative placeholders (`$6/GB/mo` DRAM, `$0.10/GB/mo` NVMe — actual cloud prices vary by region, commitment, and instance family).

```javascript
// ann-calc.mjs — DiskANN vs RAM-HNSW sizing + filter selectivity cliff (run: node ann-calc.mjs)
const GB = 1024 ** 3, TB = 1024 ** 4;
function sizeReport(vectors, dim, label) {
  const hnswRamGB = (vectors * (dim * 4 + 280)) / GB; // FP32 + ~280B M=32 graph overhead
  const diskNodeBytes = dim * 4 + 64 * 4 + 4; // FP32 + R=64 IDs + degree
  const nodesPer4KB = Math.floor(4096 / diskNodeBytes);
  const sectorsPerNode = nodesPer4KB >= 1 ? 1 / nodesPer4KB : Math.ceil(diskNodeBytes / 4096);
  const diskSSD_TB = (vectors * (nodesPer4KB >= 1 ? 4096 / nodesPer4KB : sectorsPerNode * 4096)) / TB;
  const pqRamGB = (vectors * (dim === 1536 ? 64 : 32) * 1.1) / GB; // +10% ID map & codebooks
  const qpsPerNvme = Math.floor((100_000 * 0.7) / (40 * Math.max(1, sectorsPerNode))); // 70% IOPS headroom
  const hnswMo = Math.round(hnswRamGB * 6), diskMo = Math.round(pqRamGB * 6 + diskSSD_TB * 1024 * 0.1);
  console.log(`\n=== ${label} (${(vectors / 1e6).toFixed(0)}M x ${dim}d FP32) ===`);
  console.log(`HNSW RAM: ${hnswRamGB.toFixed(1)} GB (~$${hnswMo.toLocaleString()}/mo illustrative RAM)`);
  console.log(`DiskANN PQ RAM: ${pqRamGB.toFixed(1)} GB | SSD: ${diskSSD_TB.toFixed(2)} TB | 4KB sectors/node: ${sectorsPerNode.toFixed(2)}`);
  console.log(`DiskANN est. max QPS/NVMe (@70k IOPS, 40 node reads/q): ${qpsPerNvme.toLocaleString()} QPS`);
  console.log(`DiskANN illustrative infra: ~$${diskMo.toLocaleString()}/mo (${(hnswMo / diskMo).toFixed(1)}x cheaper storage)`);
}
sizeReport(100_000_000, 1536, 'Enterprise RAG');
sizeReport(100_000_000, 768, 'Compact Dense');
sizeReport(1_000_000_000, 768, 'Billion-Scale');

// Deterministic 4,000-node proximity graph simulation for filter selectivity cliffs
let seed = 42;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
const N = 4000, pts = Array.from({ length: N }, (_, i) => ({ id: i, x: rand(), y: rand(), r: rand() }));
const dist2 = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
const adj = Array.from({ length: N }, (_, i) => {
  const c = [];
  for (let s = 0; s < 300; s++) { const j = Math.floor(rand() * N); if (j !== i) c.push([dist2(pts[i], pts[j]), j]); }
  return c.sort((a, b) => a[0] - b[0]).slice(0, 12).map((x) => x[1]);
});
function search(q, allow, mode, k = 10, ef = 40) {
  const vis = new Set([0]), fr = [[dist2(q, pts[0]), 0]], out = [];
  let exp = 0;
  if (mode === 'post') {
    while (fr.length && exp++ < ef) {
      fr.sort((a, b) => a[0] - b[0]); const [d, u] = fr.shift(); out.push([d, u]);
      for (const v of adj[u]) if (!vis.has(v)) { vis.add(v); fr.push([dist2(q, pts[v]), v]); }
    }
    return out.sort((a, b) => a[0] - b[0]).slice(0, ef).filter(([, id]) => allow(pts[id])).slice(0, k).map((x) => x[1]);
  }
  if (allow(pts[0])) out.push([dist2(q, pts[0]), 0]);
  while (fr.length && exp++ < (mode === 'inline' ? ef * 4 : ef)) {
    fr.sort((a, b) => a[0] - b[0]); const [, u] = fr.shift();
    for (const v of adj[u]) {
      if (vis.has(v) || (mode === 'pre_naive' && !allow(pts[v]))) continue;
      vis.add(v); const d = dist2(q, pts[v]); fr.push([d, v]); if (allow(pts[v])) out.push([d, v]);
    }
    if (mode === 'inline' && out.length >= k * 3 && exp >= ef) break;
  }
  return out.sort((a, b) => a[0] - b[0]).slice(0, k).map((x) => x[1]);
}
console.log('\n=== Filter Selectivity Cliff (N=4000, k=10, ef=40, 20 queries avg) ===');
console.log('Selectivity | Post-Filter Recall | Naive Pre-Filter Recall | Inline-Graph Recall');
for (const sel of [0.5, 0.1, 0.02, 0.005]) {
  const allow = (p) => p.r < sel;
  let po = 0, pr = 0, il = 0;
  for (let i = 0; i < 20; i++) {
    const q = { x: rand(), y: rand() };
    const truth = new Set(pts.filter(allow).map((p) => [dist2(q, p), p.id]).sort((a, b) => a[0] - b[0]).slice(0, 10).map((x) => x[1]));
    const hit = (ids) => ids.filter((id) => truth.has(id)).length / Math.max(1, truth.size);
    po += hit(search(q, allow, 'post')); pr += hit(search(q, allow, 'pre_naive')); il += hit(search(q, allow, 'inline'));
  }
  console.log(`${(sel * 100).toFixed(1).padStart(9)}%  | ${(po / 20).toFixed(2).padStart(18)} | ${(pr / 20).toFixed(2).padStart(23)} | ${(il / 20).toFixed(2).padStart(19)}`);
}
```

Verified output (`node ann-calc.mjs`):

```text
=== Enterprise RAG (100M x 1536d FP32) ===
HNSW RAM: 598.3 GB (~$3,590/mo illustrative RAM)
DiskANN PQ RAM: 6.6 GB | SSD: 0.75 TB | 4KB sectors/node: 2.00
DiskANN est. max QPS/NVMe (@70k IOPS, 40 node reads/q): 875 QPS
DiskANN illustrative infra: ~$116/mo (30.9x cheaper storage)

=== Compact Dense (100M x 768d FP32) ===
HNSW RAM: 312.2 GB (~$1,873/mo illustrative RAM)
DiskANN PQ RAM: 3.3 GB | SSD: 0.37 TB | 4KB sectors/node: 1.00
DiskANN est. max QPS/NVMe (@70k IOPS, 40 node reads/q): 1,750 QPS
DiskANN illustrative infra: ~$58/mo (32.3x cheaper storage)

=== Billion-Scale (1000M x 768d FP32) ===
HNSW RAM: 3121.8 GB (~$18,731/mo illustrative RAM)
DiskANN PQ RAM: 32.8 GB | SSD: 3.73 TB | 4KB sectors/node: 1.00
DiskANN illustrative infra: ~$578/mo (32.4x cheaper storage)

=== Filter Selectivity Cliff (N=4000, k=10, ef=40, 20 queries avg) ===
Selectivity | Post-Filter Recall | Naive Pre-Filter Recall | Inline-Graph Recall
     50.0%  |               0.93 |                    0.91 |                0.93
     10.0%  |               0.44 |                    0.00 |                0.98
      2.0%  |               0.09 |                    0.00 |                0.83
      0.5%  |               0.03 |                    0.00 |                0.23
```

- **The 4 KB sector cliff is real:** Dropping from 1536d FP32 to 768d FP32 (or storing 1536d as FP16/int8 on disk) packs each node into 1 NVMe sector instead of 2, doubling sustained QPS per drive from 875 to 1,750.
- **Storage savings are massive, not free:** DiskANN slashes raw infra storage cost by ~31x–32x in this placeholder model, but your throughput becomes **NVMe IOPS-bound** rather than DRAM-bandwidth-bound.
- **Every naive filter collapses below 10%:** Post-filtering drops to 0.44 recall at 10% selectivity and 0.03 at 0.5%. Naive pre-filtering hits 0.00 at 10% selectivity because the traversal graph fractures immediately. Even inline traversal with a 4x expansion cap drops to 0.23 recall at 0.5% because `160 * 0.005 = 0.8` expected matching nodes — proving why you need an exact-scan fallback below ~1% selectivity.

---

## Real-World Examples / In Practice

| System | Engine / Algorithm | Notable Production Behavior |
|---|---|---|
| **Microsoft DiskANN (OSS / Azure AI Search)** | Vamana + PQ + FreshDiskANN | Native NVMe SSD graph; Filtered-Vamana & stitched-Vamana support |
| **Qdrant** | HNSW + inline payload filter + quant | Adaptive query planner flips between graph traversal and exact filtered scan |
| **Milvus / Zilliz** | DiskANN, HNSW, IVF_PQ, ScaNN | Separates query nodes from streaming/growing segments and object storage |
| **Pinecone / Turbopuffer** | Object-storage + SSD/NVMe hybrid | Decouples cold vector durability (S3-class) from warm SSD caches for spiky tenants |
| **pgvector / pgvectorscale** | StreamingDiskANN (Rust extension) | Brings DiskANN + Statistical Binary Quantization into Postgres WAL/MVCC |
| **Google Vertex Vector Search** | ScaNN | Anisotropic quantization + partitioned tree routing at billion scale |

**Important nuance:** DiskANN's 30x storage advantage assumes your bottleneck is **capacity**, not extreme QPS or sub-5 ms p99. If you serve 50,000 QPS against a single 10M-vector corpus, putting quantized HNSW or ScaNN in RAM is often cheaper than provisioning dozens of high-IOPS NVMe drives purely to satisfy random 4 KB read budgets. Always size **both** bytes and IOPS — the tighter constraint dictates your architecture.

### Practical Meaning for Node.js Backend Engineers

Your Node.js API gateway should never implement Vamana in JavaScript, of course — its job is **query planning, hedging, shard fan-out, and graceful degradation** without blocking the event loop. This illustrative TypeScript control-plane snippet chooses a filter strategy from estimated cardinality and issues a hedged shard call with `AbortController`:

```typescript
// control-plane-router.ts — Illustrative Node.js 22+ adaptive filter planner + hedged call
type Plan = 'post_filter' | 'inline_graph' | 'exact_scan';
export const chooseFilterPlan = (total: number, estMatches: number): Plan =>
  estMatches <= 25_000 ? 'exact_scan' : estMatches / Math.max(1, total) >= 0.2 ? 'post_filter' : 'inline_graph';

export async function hedgedShardQuery<T>(
  callPrimary: (sig: AbortSignal) => Promise<T>,
  callReplica: (sig: AbortSignal) => Promise<T>,
  hedgeAfterMs = 18, timeoutMs = 80
): Promise<{ result: T; hedged: boolean }> {
  const c1 = new AbortController(), c2 = new AbortController();
  const hard = setTimeout(() => { c1.abort(); c2.abort(); }, timeoutMs);
  let t: ReturnType<typeof setTimeout> | undefined;
  try {
    const p1 = callPrimary(c1.signal).then((result) => ({ result, hedged: false }));
    const p2 = new Promise<{ result: T; hedged: boolean }>((res, rej) => {
      t = setTimeout(() => callReplica(c2.signal).then((result) => res({ result, hedged: true }), rej), hedgeAfterMs);
    });
    return await Promise.any([p1, p2]);
  } finally {
    clearTimeout(hard); if (t) clearTimeout(t);
    c1.abort(); c2.abort(); // cancel loser so slow shards do not burn NVMe IOPS
  }
}
```

- `chooseFilterPlan` mirrors Postgres's query planner flipping between an index scan and a sequential scan based on row-count estimates.
- `AbortController` cancels the losing shard read immediately, preventing hedged traffic from causing a retry storm on saturated NVMe drives.
- Note the `Promise.any` caveat: wrap or track per-attempt metrics so an immediate 500 on the primary triggers the backup cleanly rather than waiting `hedgeAfterMs` if you want instant failover.
- Always cap hedge traffic globally (e.g., max 5%–10% extra requests via a token bucket) so a brownout across all shards does not double cluster load.

---

## Trade-offs and When NOT to Use It

| Architecture | Best Fit | Avoid When | Key Bottleneck |
|---|---|---|---|
| **RAM-only HNSW** | <20M vectors, ultra-low p99 (<5 ms), high QPS | Index >256 GB/node before replicas | DRAM cost |
| **ScaNN / PQ in RAM** | 20M–500M vectors, high QPS, MIPS/cosine | Need zero loss on rare long-tail vectors without rerank | Quantization recall loss |
| **DiskANN (NVMe SSD)** | 50M–5B+ vectors, moderate QPS, cost-sensitive | 10k+ QPS on tiny hot corpus, high-latency network EBS | Random 4 KB SSD IOPS |
| **Object-Storage + Cache** | Cold multi-tenant corpora, sporadic queries | Strict <30 ms cold-start p99 on uncached tenants | S3/GCS TTFB + cold cache |

Do **not** deploy DiskANN on network-attached burst-credit block storage (like small gp3 EBS volumes with 3,000 IOPS): 40 random reads per query caps you at **75 QPS** before throttling stalls every request. DiskANN requires local instance-store NVMe (or dedicated provisioned-IOPS SSDs with predictable sub-millisecond tail latency).

---

## Failure Modes and Debugging

- **Symptom: p99 spikes from 15 ms to 400 ms under modest load.** Check `iostat -x` for NVMe queue depth and `%util` saturation, plus `page cache` thrashing. Diagnose whether `beam_width` is too high, node size crossed 4 KB (doubling IOPS), or OS swapped out the in-RAM PQ codebook. Fix by compressing on-disk vectors to FP16/int8 to fit 1 sector, pinning PQ tables with `mlock`, and lowering `L` / `W`.
- **Symptom: Recall drops steadily over weeks with zero model changes.** Inspect tombstone ratio (`deleted_count / total_count`) and segment counts. If tombstones exceed 15%–25%, trigger background Vamana/segment compaction and verify deleted hub edges are repaired during merge.
- **Symptom: Filtered queries return fewer than `k` hits (or empty lists) for small tenants.** Log actual filter cardinality alongside returned hit count (`returned < k` is a red flag!). Check whether the planner stayed on post-filtering or stale cardinality stats prevented switching to exact scan.
- **Symptom: One shard pegs CPU/NVMe while peers sit idle.** Confirm tenant/hash routing skew (a whale tenant landed on one shard). Split the whale tenant onto dedicated shards or hash-salt large tenants across `m` sub-shards.

---

## Common Misconceptions

**"Just put HNSW on `mmap` SSD and you get DiskANN for free."**
Wrong. HNSW was designed for uniform 100 ns RAM access and scatters neighbor pointers randomly across files. On `mmap`, every layer hop triggers synchronous 4 KB page faults without batching or co-located full vectors, tanking throughput by orders of magnitude compared to Vamana's `io_uring` beam search.

**"Post-filtering with `top_k * 10` solves metadata filtering."**
Wrong. That multiplier only works above ~10% selectivity. If a tenant owns 0.1% of a shared pool, you would need `top_k * 1000` (scanning 10,000 candidates to find 10 hits), destroying latency while still offering zero recall guarantee when the tenant's vectors sit outside the global top cluster.

**"Adding more shards always makes vector search faster."**
Wrong. For random sharding, more shards reduces per-shard work but *increases* coordinator scatter-gather p99 tail latency and multiplies network serialization overhead. Scale replicas for QPS and shards only when capacity or single-shard p50 demands it.

---

## Choosing RAM-HNSW vs DiskANN vs Exact Filtered Scan

1. **Does your single-replica quantized index fit comfortably in <=128 GB RAM with 2x headroom?**
   - Yes: Prefer RAM HNSW or ScaNN — simpler ops, lower p99, fewer moving parts.
   - No: Evaluate DiskANN on local NVMe SSDs or object-storage-backed hybrid engines.
2. **How selective is the query's filter?**
   - Returns <~25,000 candidate vectors: Run an **exact SIMD scan** over the bitmap-selected IDs (faster and 100% recall).
   - Returns 1%–20% of the corpus: Use inline/ACORN/Filtered-Vamana graph traversal (or tenant-routed shards).
   - Returns >20% of the corpus: High-recall graph search with light over-fetch + post-filter works cleanly.
3. **Is your workload dominated by reads or continuous deletes/updates?**
   - Heavy reads, hourly/daily batch builds: Static Vamana DiskANN gives peak density.
   - Heavy streaming writes & deletes: FreshDiskANN (RAM delta + LSM compaction) with strict tombstone budgets.

---

## Interview Tips

Senior AI architect interviews test whether you reason from **hardware physics** rather than product buzzwords. When asked "How would you design vector search for 1 billion 768-dim vectors at <50 ms p99?":

1. **Start with back-of-the-envelope RAM & SSD bytes** (`1B * 768 * 4B ≈ 3.1 TB` raw before graph/replicas) and explicitly show why RAM-only HNSW breaks cost budgets.
2. **Call out the 4 KB NVMe sector alignment** (`3,332 B` fits 1 sector; adding payload or using 1536d FP32 breaks into 2 sectors and halves IOPS).
3. **Propose sharding + replication + hedged reads** (e.g., 16 shards x 3 replicas, tenant/centroid routing if skew permits, explain `1 - (1 - p)^S` tail risk).
4. **Address Day-2 operations unsolicited:** FreshDiskANN RAM delta for writes, roaring-bitmap tombstones + compaction for deletes, and selectivity-aware filtering (ACORN / exact-scan fallback).

---

## Exercises

1. **Easy — Sector Math:** Calculate the exact byte size of a DiskANN node with a 1024-dim **FP16** vector, `R = 48` 4-byte neighbor IDs, and a 4-byte degree header. How many nodes fit in a single 4 KB NVMe sector?
<details><summary>Answer</summary>
Vector: `1024 * 2 = 2,048` bytes. Adjacency list: `48 * 4 = 192` bytes. Header: `4` bytes. Total = `2,244` bytes per node. Only **1** complete node fits per 4,096-byte sector (`Math.floor(4096 / 2244) = 1`), leaving 1,852 bytes of padding per node — unless you pack multiple variable-length/compact nodes across page boundaries or store extra metadata/inline quantized vectors in the slack.
</details>

2. **Easy — Tail Amplification:** A hash-sharded vector index has 24 shards. Each shard has a 2% chance of taking >50 ms on a given query (independent). What is the probability that a full scatter-gather query takes >50 ms?
<details><summary>Answer</summary>
`P(at least one slow) = 1 - (1 - 0.02)^24 = 1 - 0.98^24 ≈ 1 - 0.6158 = 38.4%`. Nearly two in five user queries breach 50 ms even though every individual shard looks 98% healthy.
</details>

3. **Medium — IOPS Provisioning:** Your 500M-vector DiskANN index stores 1 node per 4 KB sector and averages 36 sector reads per query (including beam width and exact re-read). You need 3,500 sustained QPS at 70% drive utilization headroom. How many 100k-IOPS NVMe drives are required across the serving layer (ignoring replication redundancy beyond load-sharing)?
<details><summary>Answer</summary>
Total IOPS required = `3,500 * 36 = 126,000` IOPS. Usable IOPS per drive at 70% headroom = `70,000` IOPS. `ceil(126,000 / 70,000) = 2` NVMe drives minimum for throughput (add extra drives/replicas for N+1 failover so losing one drive does not push the survivor above 100% saturation).
</details>

4. **Hard — Selectivity Cliff Fix:** You run a multi-tenant pool with 50M vectors where 95% of tenants own <5,000 vectors, 4.9% own 50k–500k vectors, and 0.1% own 5M+ vectors. Design the filter execution plan across all three tiers so p99 stays under 40 ms with >95% recall.
<details><summary>Answer</summary>
Three-tier adaptive planner: (a) **Small tenants (<25k vectors):** Skip ANN completely; fetch the tenant's roaring-bitmap/inverted postings IDs and execute an exact SIMD flat scan over compact vectors (100% recall, typically <5 ms). (b) **Mid tenants (25k–1M vectors):** Route to tenant-hashed shards (or dedicated namespace) and use Filtered-Vamana / ACORN inline traversal with label medoids so beam search never hits disconnected graphs. (c) **Whale tenants (5M+ vectors):** Promote to dedicated silo/bridge shards with their own DiskANN/HNSW index, isolating IOPS and preventing noisy-neighbor eviction of smaller tenants' PQ/OS caches.
</details>

5. **Hard — FreshDiskANN Delete Correctness:** Suppose a document is deleted at `t = 1` while sitting inside the immutable SSD Vamana snapshot, and a query runs at `t = 2` before compaction finishes. Walk through how FreshDiskANN prevents returning the deleted doc and why compaction still matters even though correctness holds.
<details><summary>Answer</summary>
The delete immediately records the doc ID in the in-RAM tombstone roaring bitmap (persisted via WAL for crash recovery). Queries check the tombstone bitmap before emitting final top-k candidates, so correctness is immediate. Compaction is still mandatory because dead vectors continue consuming SSD sectors, PQ RAM slots, and beam-search hops — without periodic merge-and-relink compaction, recall decays and IOPS per valid hit climbs steadily.
</details>

---

## Key Takeaways

- **RAM-only HNSW hits an economic wall past ~20M–100M vectors**, whereas DiskANN cuts storage cost ~30x by keeping PQ codes in RAM and full vectors plus adjacency lists on NVMe SSDs.
- **Mind the 4 KB NVMe sector cliff:** Fitting one node inside a single 4 KB sector doubles sustained QPS per drive compared to spilling by even a few hundred bytes into two sectors.
- **FreshDiskANN treats vectors like an LSM tree:** Absorb live writes in a small RAM graph, mask deletes via a tombstone bitmap, and compact asynchronously so dead hubs do not rot recall.
- **ScaNN outperforms standard PQ on inner product** by penalizing quantization error parallel to a vector more strictly than orthogonal error.
- **Filtered search requires an adaptive planner:** Post-filtering and naive pre-filtering both collapse below ~10% selectivity; combine inline/ACORN/Filtered-Vamana traversal with exact SIMD scans for small cardinalities.
- **Control scatter-gather tails proactively** with hedged replica reads, `AbortController` cancellations, and global hedge-rate caps.

---

## Learning Resources
- **YouTube:** "DiskANN Vamana fast accurate billion point nearest neighbor search", "Filtered-DiskANN ACORN predicate vector search", "Google ScaNN anisotropic vector quantization", "Tail at Scale Jeff Dean hedged requests scatter gather".
- **Books:** *Designing Data-Intensive Applications* (Kleppmann) — LSM-trees, compaction, tail-latency amplification; *Database Internals* (Petrov) — NVMe page layouts, direct I/O.
- **Papers:** Subramanya et al., *DiskANN* (NeurIPS 2019); Singh et al., *FreshDiskANN*; Gollapudi et al., *Filtered-DiskANN* (WWW 2023); Guo et al., *ScaNN* (ICML 2020); Patel et al., *ACORN* (SIGMOD 2024).

---

[Next: Late Interaction, SPLADE & Visual RAG →](../02-late-interaction-splade-and-visual-rag/README.md) | [Back to 02 - Retrieval & Search at Scale Index](../README.md)
