# Distributed Search Engines & LTR

> **Track:** P0 — Core Architect | **Estimated Time:** 1.25 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [01 - Distributed ANN, DiskANN & Filtered Search](../01-distributed-ann-diskann-and-filtered-search/README.md), [Hybrid Search](../../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Explain how **Lucene immutable segments**, refresh visibility lag, postings skip lists, **Block-Max WAND**, and columnar doc values power low-latency sharded search.
- Compare **Elasticsearch / OpenSearch vs Vespa** across native phased ranking, multi-vector/tensor support, and operational trade-offs.
- Diagnose and fix **scatter-gather tail latency**, partial-shard degradation, and **shard-local vs global BM25 IDF skew**.
- Architect a production **Learning-to-Rank (LTR)** pipeline spanning pointwise/pairwise/listwise losses, **LambdaMART**, position-bias logging, phased L1/L2/L3 execution, and business-rule blending.

---

## Introduction

Think of a distributed search index like a network of university libraries that refuse to erase ink inside bound books. Whenever a new article arrives, the librarian prints a thin pamphlet instead of rebinding the encyclopedia. Every few hours, assistants merge small pamphlets into a thicker volume, and deleted articles are simply crossed out on a separate slip of paper until the next rebind.

That exact **immutable-segment architecture** powers Lucene (Elasticsearch, OpenSearch, Solr) and shapes how modern hybrid search platforms rank results. If you already know single-node BM25, RRF, and basic reranking from [Hybrid Search](../../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md), this chapter teaches you what happens under the hood across dozens of shards — and how **Learning-to-Rank (LTR)** blends text, vector, behavioral, and business signals into one cohesive ranking pipeline.

---

## The Problem It Solves

Teams frequently bolt vector search onto a search engine and hit four surprising production failures:

- **Ghost writes and merge storms:** Expecting read-after-write visibility like Postgres fails when Lucene only refreshes segments every second (or stalls I/O during heavy background merges).
- **Inverted rankings across shards:** A document mentioning a rare term *three times* on a skewed shard loses to a document mentioning it *once* on another shard because local BM25 `df` statistics diverge.
- **Unmaintainable ranking hacks:** Hand-tuning nested JSON `function_score` weights (`if boost_freshness * 1.4 + bm25 * 0.7...`) turns brittle the moment you add recency, click history, compliance tags, and dense cosine scores.
- **Position bias feedback loops:** Blindly training a ranker on raw clicks rewards whatever was already at position #1 rather than what was genuinely relevant.

---

## Core Concepts

### Lucene Immutable Segments & Inverted-Index Internals

Inside every Elasticsearch or OpenSearch shard sits an Apache **Lucene** index made of **immutable segments**. Writes first append to an in-memory buffer + transaction log (`translog`, analogous to Postgres WAL). On a periodic `refresh` (default `1s`), the buffer flushes to a brand-new, OS-page-cache-resident segment — which is why search engines offer **near-real-time (NRT)** visibility, not immediate read-after-write semantics.

Each segment stores:

- **Term dictionary & postings lists:** Maps each normalized token to sorted doc IDs, term frequencies, and optional positions. **Skip lists** jump directly to target doc ID blocks during `AND` intersections.
- **Block-Max WAND:** Stores the *maximum possible BM25 score* inside fixed blocks of each postings list (typically 128 doc IDs). Once the top-`k` heap threshold rises above a block's upper bound, the engine **skips scoring the entire block** without sacrificing exact top-`k` correctness.
- **Doc values:** On-disk columnar arrays (doc ID → numeric/keyword/date value) used for sorting, aggregations, and LTR feature extraction — analogous to columnar analytics storage avoiding full row deserialization.

```mermaid
flowchart LR
    W["Writes"] --> MEM["In-Memory Buffer + Translog"]
    MEM -->|"refresh (default 1s)"| SEG1["Immutable Segment N (Postings + Doc Values)"]
    SEG1 --> BG["Background Tiered Merge Policy"]
    SEG2["Older Segments + Tombstone Bitset"] --> BG
    BG --> NEW["Merged Segment (dead docs dropped)"]
```

![Diagram 1](./images/diagram-1.svg)


Background **merge policies** consolidate small segments into larger ones and finally purge soft-deleted documents marked in each segment's tombstone bitset. Note that aggressive merges compete directly for NVMe bandwidth and CPU with live query traffic — the same compaction tax as RocksDB or FreshDiskANN.

### Elasticsearch / OpenSearch vs Vespa

Both ecosystems run sharded hybrid retrieval (BM25 + dense vectors + filters). They differ sharply in **how ranking and compute are wired**:

| Dimension | Elasticsearch / OpenSearch | Vespa |
|---|---|---|
| **Core unit** | Lucene shard (Java, segment-based) | Content node (C++ Proton engine + Java stateless containers) |
| **Native ranking** | Query DSL + `function_score` / plugins (LTR plugin, RRF) | First-class **phased ranking** (`first-phase`, `second-phase`, `global-phase`) |
| **Multi-vector / tensors** | Dense vectors + sparse/rank features; newer multi-vector support evolving | Native typed **tensors** (ColBERT MaxSim, ColPali, SPLADE, custom dot products) |
| **Live updates** | Re-index entire doc (copy-on-write segment + tombstone) | Partial **in-place attribute updates** (prices, ACLs, popularity counters) without re-indexing text/vectors |
| **Ecosystem & ops** | Huge log/search ecosystem, managed SaaS everywhere | Steeper config/learning curve; unmatched custom ML ranking & tensor flexibility |

Think of Elasticsearch/OpenSearch as the Postgres-plus-ecosystem default for general search and observability, while **Vespa** behaves like a purpose-built distributed ML ranking runtime when you outgrow DSL scripts, run ColBERT/ColPali natively, or update mutable fields (stock, bids, permissions) thousands of times per second.

### Scatter-Gather Coordination & BM25 IDF Skew

When a query arrives without a single-shard routing key, a **coordinator node** fans it out to one replica of every shard (`query_then_fetch`):

1. **Query phase:** Each shard executes BM25/Block-Max WAND + ANN independently and returns only its top `k` `(doc_id, score)` pairs.
2. **Merge phase:** The coordinator performs a k-way merge to pick the global top `k`.
3. **Fetch phase:** The coordinator fetches full `_source` documents *only* for those winning `k` IDs (avoiding transferring huge JSON blobs for discarded candidates).

**The subtle bug is shard-local `df` (document frequency) skew.** Under default `query_then_fetch`, each shard computes BM25 IDF using *its own* local shard document count `N_s` and local `df_s`. If a tenant or topic clusters unevenly — say, 45 documents containing `"pgbouncer"` land on Shard 0 and only 1 lands on Shard 1 — Shard 0 treats `"pgbouncer"` as boring boilerplate (crushing its score) while Shard 1 treats it as ultra-rare! Fixing this requires **`dfs_query_then_fetch`** (an extra lightweight scatter-gather round collecting global `df`/`N` before scoring) or routing by tenant/topic so every shard holds comparable statistics.

```mermaid
sequenceDiagram
    participant C as "Coordinator"
    participant S0 as "Shard 0 (hot df=45)"
    participant S1 as "Shard 1 (rare df=1)"
    C->>S0: Phase 1 DFS (term stats only)
    C->>S1: Phase 1 DFS (term stats only)
    S0-->>C: df=45, N=100
    S1-->>C: df=1, N=100
    C->>S0: Phase 2 Query (global df=50, N=500)
    C->>S1: Phase 2 Query (global df=50, N=500)
    S0-->>C: Top-K doc IDs + global BM25
    S1-->>C: Top-K doc IDs + global BM25
    C->>S0: Phase 3 Fetch (_source for winning K only)
```

![Diagram 2](./images/diagram-2.svg)


### Learning-to-Rank (LTR) Pipelines

Once you have BM25, dense cosine, SPLADE, freshness, authority, and user clicks, hand-crafted weights stop scaling. **Learning-to-Rank (LTR)** trains a supervised model to score `(query, document)` feature vectors inside a **phased L1 → L2 → L3 funnel**:

```mermaid
flowchart LR
    Q["Query"] --> L1["L1 Recall (BM25 + Block-Max WAND + ANN, top 1000)"]
    L1 --> L2["L2 Ranker (LambdaMART GBDT / Fast Neural, top 100)"]
    L2 --> L3["L3 Heavy Rerank (Cross-Encoder / ColBERT, top 20)"]
    L3 --> BR["Business Blend (Diversity, Compliance, Freshness Cap)"]
    BR --> LOG["Impression Logger (pos, scores, feature snapshot)"]
```

![Diagram 3](./images/diagram-3.svg)


LTR training objectives fall into three families:

| Loss Family | Training Unit | What It Optimizes | Representative Algorithms |
|---|---|---|---|
| **Pointwise** | Single `(q, d)` pair | Predict absolute relevance grade (e.g. 0–4) or click probability | Logistic regression, MSE regression |
| **Pairwise** | Pair `(d+, d-)` for same `q` | Probability that relevant `d+` outranks `d-` | RankNet, **LambdaRank** |
| **Listwise** | Full candidate list for `q` | Directly optimizes top-heavy list metrics (**NDCG@10**, MRR) | **LambdaMART** (GBDT), ListNet, Softmax cross-entropy |

**LambdaMART** (gradient-boosted decision trees paired with LambdaRank gradients weighted by `|delta NDCG|` when swapping two documents) remains the workhorse L2 ranker across e-commerce, enterprise search, and recommendation stacks. Why? Tabular ranking features (`bm25_title`, `bm25_body`, `cosine_sim`, `doc_age_days`, `click_rate_30d`, `exact_match_flag`) are heterogeneous, sparse, and non-linear; GBDTs train fast, resist outliers, output interpretable SHAP importances, and score 1,000 candidates in **1–3 milliseconds on CPU**. Neural LTR shines mainly when you combine raw text/image embeddings or rich user-session sequences directly with tabular features.

Two production requirements separate serious LTR from toy notebooks:

- **Point-in-time feature logging:** Log the exact feature vector *at query serving time* (never backfill tomorrow's click counts or updated doc text, which causes **label leakage** and train/serve skew).
- **Position-bias correction:** Users click rank #1 far more often than rank #8 even for mediocre results. Mitigate with **examination-hypothesis / inverse propensity weighting (IPW)**, periodic tiny randomized swaps (Explore buckets), or modeling `position` as an explicit bias feature during training and setting it to a constant at inference.

Finally, **business-rule blending** sits *after* ML ranking (never blindly buried inside training labels): enforce legal/compliance hard filters, deduplicate near-identical URLs or authors (**diversity / MMR**), cap stale promos, and normalize scores before mixing.

---

## How It Works (Step by Step)

1. **Client request enters coordinator:** Parses query, applies hard ACL/tenant filters, optionally checks hedged-replica routing.
2. **Optional DFS stats round (`dfs_query_then_fetch`):** If corpus shards are small or skewed on rare terms, gather global term `df` and total doc count `N` first.
3. **Shard L1 execution:** Run Block-Max WAND over postings lists in parallel with ANN vector search; fuse top 500–1,000 candidates per query.
4. **L2 LambdaMART scoring:** Extract doc-values features + L1 retrieval scores for the candidate shortlist inside the search node (or Vespa `second-phase`) to avoid shipping 1,000 feature vectors over the network.
5. **L3 cross-encoder / global phase + business blending:** Coordinator runs heavy reranking on top 20–50 hits, applies diversity/compliance caps, fetches full snippets, and asynchronously emits an impression log to Kafka/BullMQ for offline LTR retraining.

---

## Hands-On Example

This self-contained Node.js script (`search-ltr.mjs`) demonstrates three core internals side by side: **shard-local vs global BM25 IDF skew**, **Block-Max WAND block skipping**, and a **pairwise RankNet-style logistic gradient step** shifting L2 weights toward a fresh clicked document over a stale BM25-heavy document.

```javascript
// search-ltr.mjs — Shard-local BM25 IDF skew, Block-Max WAND pruning, & Pairwise LTR step
// Run: node search-ltr.mjs
const idf = (N, df) => Math.log((N - df + 0.5) / (df + 0.5) + 1);
const bm25 = (tf, dl, avgdl, N, df, k1 = 1.2, b = 0.75) =>
  idf(N, df) * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl))));

// 1) Term "pgbouncer" clusters heavily on Shard 0 (45/100 docs), rare on Shards 1-4
const shards = [
  { id: 0, docs: 100, df: 45, topDocTf: 3, dl: 120 },
  { id: 1, docs: 100, df: 1, topDocTf: 1, dl: 120 },
  { id: 2, docs: 100, df: 2, topDocTf: 1, dl: 120 },
  { id: 3, docs: 100, df: 1, topDocTf: 1, dl: 120 },
  { id: 4, docs: 100, df: 1, topDocTf: 1, dl: 120 },
];
const globalN = shards.reduce((a, s) => a + s.docs, 0);
const globalDf = shards.reduce((a, s) => a + s.df, 0);

console.log('=== Global vs Shard-Local BM25 IDF Skew (term: "pgbouncer") ===');
console.log('Shard | Local df | Local BM25 (tf=3 vs tf=1) | Global BM25 (dfs_query_then_fetch)');
for (const s of shards) {
  const localScore = bm25(s.topDocTf, s.dl, 120, s.docs, s.df);
  const globalScore = bm25(s.topDocTf, s.dl, 120, globalN, globalDf);
  console.log(`  ${s.id}   | ${String(s.df).padStart(8)} | ${localScore.toFixed(3).padStart(15)} (tf=${s.topDocTf})    | ${globalScore.toFixed(3).padStart(12)} (tf=${s.topDocTf})`);
}

// 2) Block-Max WAND pruning: skip whole blocks whose upper bound <= current k-th best score
const blocks = [
  { id: 0, maxScore: 4.8, docs: [1.2, 4.8, 2.0, 3.1] },
  { id: 1, maxScore: 1.9, docs: [0.5, 1.9, 1.1, 0.8] },
  { id: 2, maxScore: 2.4, docs: [0.9, 2.4, 1.5, 1.2] },
  { id: 3, maxScore: 5.2, docs: [2.2, 5.2, 3.9, 1.8] },
  { id: 4, maxScore: 1.4, docs: [0.3, 1.4, 0.7, 0.6] },
];
const K = 3, topK = [];
let docsScored = 0, blocksSkipped = 0;
for (const b of blocks) {
  const threshold = topK.length < K ? 0 : topK[topK.length - 1];
  if (b.maxScore <= threshold) { blocksSkipped++; continue; }
  for (const s of b.docs) {
    docsScored++;
    if (topK.length < K || s > topK[topK.length - 1]) {
      topK.push(s);
      topK.sort((a, b) => b - a);
      if (topK.length > K) topK.pop();
    }
  }
}
console.log('\n=== Block-Max WAND Pruning (K=3) ===');
console.log(`Total docs: ${blocks.length * 4} | Scored: ${docsScored} | Blocks skipped: ${blocksSkipped}/${blocks.length} | Top-3: [${topK.join(', ')}]`);

// 3) Pairwise RankNet-style logistic gradient step on [bm25_norm, freshness]
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const pair = { pos: [0.65, 0.90], neg: [0.85, 0.15] };
let w = [1.0, 0.1];
const lr = 0.5;
const score = (x) => w[0] * x[0] + w[1] * x[1];

console.log('\n=== Pairwise RankNet-style Update (L2 Rerank Weights) ===');
for (let step = 0; step <= 8; step += 2) {
  const prob = sigmoid(score(pair.pos) - score(pair.neg));
  if (step === 0 || step === 4 || step === 8) {
    console.log(`step=${step} w=[${w[0].toFixed(3)}, ${w[1].toFixed(3)}] P(pos>neg)=${prob.toFixed(3)} loss=${(-Math.log(prob)).toFixed(3)}`);
  }
  for (let s = 0; s < 2; s++) {
    const gradScale = sigmoid(score(pair.pos) - score(pair.neg)) - 1;
    w[0] -= lr * gradScale * (pair.pos[0] - pair.neg[0]);
    w[1] -= lr * gradScale * (pair.pos[1] - pair.neg[1]);
  }
}
```

Verified output (`node search-ltr.mjs`):

```text
=== Global vs Shard-Local BM25 IDF Skew (term: "pgbouncer") ===
Shard | Local df | Local BM25 (tf=3 vs tf=1) | Global BM25 (dfs_query_then_fetch)
  0   |       45 |           1.253 (tf=3)    |        3.606 (tf=3)
  1   |        1 |           4.210 (tf=1)    |        2.295 (tf=1)
  2   |        2 |           3.699 (tf=1)    |        2.295 (tf=1)
  3   |        1 |           4.210 (tf=1)    |        2.295 (tf=1)
  4   |        1 |           4.210 (tf=1)    |        2.295 (tf=1)

=== Block-Max WAND Pruning (K=3) ===
Total docs: 20 | Scored: 12 | Blocks skipped: 2/5 | Top-3: [5.2, 4.8, 3.9]

=== Pairwise RankNet-style Update (L2 Rerank Weights) ===
step=0 w=[1.000, 0.100] P(pos>neg)=0.469 loss=0.758
step=4 w=[0.810, 0.812] P(pos>neg)=0.610 loss=0.495
step=8 w=[0.670, 1.339] P(pos>neg)=0.705 loss=0.350
```

- **Local BM25 skew flips rankings completely:** Shard 0's document has `tf=3` yet scores **1.253** locally — losing by >3x to `tf=1` documents scoring **4.210** on Shards 1, 3, and 4. Switching to global `df` (`dfs_query_then_fetch`) immediately restores the right winner (`3.606` vs `2.295`).
- **Block-Max WAND is exact, not approximate:** Skipping blocks 1 (`maxScore=1.9`) and 4 (`maxScore=1.4`) avoided 40% of document evaluations while returning the exact top-3 `[5.2, 4.8, 3.9]`. (Real Lucene also reorders blocks/iterators dynamically and skips even more postings on multi-term queries!)
- **Pairwise LTR rebalances competing signals automatically:** Starting from hand-picked weights `[1.0, 0.1]` that gave the clicked fresh doc only a 46.9% chance of winning, gradient updates shift weight onto `freshness` (`0.100 → 1.339`) and trim over-reliance on raw BM25 (`1.000 → 0.670`).

---

## Real-World Examples / In Practice

| Platform / Stack | Notable Search + LTR Mechanism | Typical Scale Fit |
|---|---|---|
| **Elasticsearch + Learning-to-Rank** | Lucene Block-Max WAND, `dfs_query_then_fetch`, ELSER/sparse, XGBoost/Ranklib plugin | General SaaS search, RAG hybrid + observability |
| **OpenSearch + LTR Plugin** | Apache 2.0 Lucene fork, native search pipelines (RRF/norm), OpenSearch LTR | AWS/self-hosted teams wanting open licensing |
| **Vespa** | Native `first-phase`/`second-phase`/`global-phase`, LightGBM/ONNX, partial updates | Large-scale recommendation, ColBERT/ColPali, ad/feed ranking |
| **Typesense / Meilisearch** | Prefix/typo-tolerant in-RAM inverted + lightweight vector | Fast SMB/dev-docs search (<tens of millions of records) |

**Important nuance:** Avoid turning on `dfs_query_then_fetch` globally across a 50-shard, 5,000-QPS cluster without measuring latency. On **large, evenly hash-sharded** corpora (say >1M docs per shard), the Law of Large Numbers naturally equalizes `df / N` across shards, so the extra DFS round-trip wastes tail latency for negligible quality gain. Reserve global `df` for **small indices, heavily skewed tenant/topic routing, or rare-term diagnostics**.

### Practical Meaning for Node.js Backend Engineers

Your Node.js search API serves as the **scatter-gather resilience layer and impression-logging producer**. Notice how partial shard failures must be surfaced explicitly (`degraded: true`) rather than silently pretending missing shards held zero results, and impression logs go off the hot path:

```typescript
// scatter-gather-coordinator.ts — Illustrative Node.js 22+ partial-result guard + LTR logging
interface ShardHit { id: string; score: number; features: Record<string, number>; }
interface ImpressionEvent { queryId: string; position: number; docId: string; features: Record<string, number>; degraded: boolean; }

export async function fanOutSearch(
  queryId: string,
  shardCalls: Array<(signal: AbortSignal) => Promise<ShardHit[]>>,
  timeoutMs: number,
  k: number,
  emitImpression: (evt: ImpressionEvent) => void // non-blocking Kafka / BullMQ producer
): Promise<{ hits: ShardHit[]; degraded: boolean; respondedShards: number }> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const settled = await Promise.allSettled(shardCalls.map((fn) => fn(controller.signal)));
    const allHits: ShardHit[] = [];
    let ok = 0;
    for (const res of settled) {
      if (res.status === 'fulfilled') { ok++; allHits.push(...res.value); }
    }
    const degraded = ok < shardCalls.length;
    if (ok === 0) throw new Error('All search shards failed or timed out');

    allHits.sort((a, b) => b.score - a.score);
    const hits = allHits.slice(0, k);

    // Log point-in-time serving features asynchronously (mark degraded so LTR skips noisy rows)
    hits.forEach((h, idx) =>
      emitImpression({ queryId, position: idx + 1, docId: h.id, features: h.features, degraded })
    );
    return { hits, degraded, respondedShards: ok };
  } finally {
    clearTimeout(timer);
  }
}
```

- `Promise.allSettled` + `AbortController` guarantees one stalled shard degrades gracefully instead of returning HTTP 504 to the entire user search.
- Marking `degraded: true` on impression events lets offline LTR training drop partial-shard queries so missing documents are never misinterpreted as "relevant doc ignored."
- Emit impressions asynchronously via a bounded in-memory ring buffer flushed to Kafka or BullMQ — never `await` analytics writes inside the search response path.
- Keep `features` frozen as logged at serve time so offline LambdaMART training sees exact production distributions.

---

## Trade-offs and When NOT to Use It

- **Skip LTR entirely** until you have clean query-impression-click logs (typically tens of thousands of labeled queries or explicit human relevance judgments). With tiny data, tuned BM25 + dense RRF + a pretrained cross-encoder generalizes far better than an overfitted GBDT.
- **Avoid shard-level `dfs_query_then_fetch`** on evenly distributed mega-shards where local `df` matches global `df` within noise.
- **Choose Elasticsearch/OpenSearch over Vespa** if your team already operates them smoothly and relies on simple RRF + small rerankers; **choose Vespa** when custom phased LightGBM/ONNX/tensor ranking or high-churn partial field updates justify the steeper operational ramp.

---

## Failure Modes and Debugging

- **Symptom: Newly indexed documents are invisible for 5–30 seconds.** Check Lucene `refresh_interval` (some bulk-ingest configs raise it to `30s` or `-1`!), plus GC pauses or blocked merge queues. Verify whether callers actually need read-after-write (if so, serve from Postgres for single-doc fetches, not the search index).
- **Symptom: Offline LTR NDCG jumps +8%, online CTR drops.** Classic **train/serve skew** or **label leakage** — check if training used future popularity counters, missing normalization differences between training/serving feature extractors, or unfiltered position bias. Validate by running shadow scoring and diffing logged serving features against recomputed offline features.
- **Symptom: Periodic CPU/disk spikes flatten query p99 every ~20 minutes.** Inspect segment count and merge throttling logs (`max_bytes_per_sec` or Lucene tiered merge bursts). Tune merge concurrency and avoid forcing `forcemerge` during peak traffic hours.
- **Symptom: Partial results silently tank recall during node restarts.** Check `allow_partial_search_results` and alert on `shards.failed > 0` / `degraded_ratio > 0.1%` — otherwise a sick rack looks like "weird empty searches" for days.

---

## Common Misconceptions

**"More shards means faster search."**
Wrong. Over-sharding (e.g., 100 tiny 200 MB shards per index) wastes heap on Lucene segment metadata, fragments term stats (worsening IDF skew!), and amplifies scatter-gather p99 tail latency. Right-size Lucene shards commonly around **10–50 GB** per shard (varies by query shape and vector size) before adding more.

**"You can drop position bias by simply shuffling the top 10 forever."**
Wrong. Permanent random shuffling ruins user UX and trust. Use controlled tiny exploration buckets (e.g., 1%–2% of traffic with slight pair swaps), IPW weighting from logged propensity, or position-aware modeling (`position` feature dropped/neutralized at inference).

**"RRF replaces Learning-to-Rank."**
Wrong. Reciprocal Rank Fusion is an awesome **zero-training baseline** for fusing BM25 and dense lists, but it throws away raw score magnitudes, ignores freshness/authority/user context, and treats a marginal #1 match identically to a runaway #1 exact match.

---

## Choosing Elasticsearch/OpenSearch vs Vespa

1. **Do you need continuous partial updates to mutable metadata (inventory, price, dynamic popularity) on millions of docs/sec without re-indexing text/vectors?**
   - Yes: **Vespa** supports in-place attribute updates cleanly without Lucene copy-on-write segment churn.
   - No: **Elasticsearch / OpenSearch** handles standard document updates well with proper merge sizing.
2. **Are you running heavy custom multi-vector (ColBERT/ColPali) or multi-phase ONNX/GBDT ranking inside the search cluster?**
   - Yes: **Vespa** was architected specifically for phased tensor + ML ranking at scale.
   - No: **Elasticsearch / OpenSearch** minimizes staffing risk and integrates quickly with existing dashboards, managed cloud services, and standard Node.js clients.

---

## Interview Tips

When asked "How do you design ranking for an enterprise or e-commerce search engine?":

1. Sketch the **phased L1 → L2 → L3 funnel** with explicit latency budgets (e.g., L1: 15 ms Block-Max WAND + ANN → top 1,000; L2: 5 ms LambdaMART → top 100; L3: 20 ms cross-encoder/diversity → top 10).
2. Mention **shard-local BM25 IDF skew** and when `dfs_query_then_fetch` matters (shows real distributed-search scars).
3. Explain **point-in-time feature logging + position bias** before jumping to neural models — interviewers immediately flag candidates who forget feedback loops.
4. Separate **ML relevance** from **business-rule/compliance blending** (hard legal filters before/after, MMR diversity capping).

---

## Exercises

1. **Easy — Refresh Lag:** A user updates a ticket title in Postgres, immediately refreshes the search results page 100 ms later, and complains the old title appears. Why, and what are two valid architectural fixes?
<details><summary>Answer</summary>
Lucene refreshes in-memory buffers to searchable immutable segments on a periodic interval (commonly `1s`), creating near-real-time visibility lag (plus CDC pipeline lag). Fixes: (a) Serve the ticket's own detail/edit redirect directly from Postgres (primary source of truth) and optimistically patch the UI list; (b) Use explicit `refresh=wait_for` only for rare low-QPS user-initiated admin actions (never bulk writes, which explode tiny segments).
</details>

2. **Easy — BM25 Skew Detection:** You run a 10-shard index where `doc_count` is identical across shards, yet queries for a specific client acronym rank strangely. What single metric confirms whether shard-local IDF skew is the culprit?
<details><summary>Answer</summary>
Compare per-shard `df` (document frequency) variance for that term across the 10 shards. If one shard holds vastly higher `df` (e.g., from tenant-routed or time-routed ingestion), local IDF diverges sharply — confirm by re-running the query with `dfs_query_then_fetch` and diffing the top-10 ranking.
</details>

3. **Medium — Block-Max WAND Trade-Off:** Why does Block-Max WAND yield huge speedups for `"kubernetes pod crash"` top-10 queries, yet barely help when someone sorts strictly by `created_at DESC`?
<details><summary>Answer</summary>
Block-Max WAND relies on upper-bound **relevance score pruning** against the running k-th best score threshold. When sorting purely by `created_at`, you skip via index/BKD-tree date-range ordering instead of TF-IDF score bounds; relevance-based block maxima cannot prune matching recent documents with low text scores.
</details>

4. **Medium — LTR Label Leakage:** Your LambdaMART training script joins historical search queries from last month against today's `documents` table to grab `click_count_total` and `doc_updated_at`. Offline NDCG@10 looks amazing (0.91), yet A/B testing hurts search quality. Diagnose the bug.
<details><summary>Answer</summary>
Classic **label/feature leakage**: `click_count_total` already includes clicks generated *by* those very queries (and `doc_updated_at` reflects post-query edits!). The model learns to rank docs that *were* clicked later rather than predicting relevance from pre-query signals. Fix by logging immutable point-in-time feature snapshots inside the search response path and joining clicks strictly forward in time.
</details>

5. **Hard — Graceful Degradation Design:** A 16-shard search cluster suffers 1 dead AZ containing 2 shards during a traffic spike. Compare `fail-closed` vs `fail-open` (`partial results`) for (a) e-commerce product search vs (b) legal e-discovery search.
<details><summary>Answer</summary>
(a) **E-commerce product search:** Fail-open with partial results (`14/16` shards = 87.5% catalog) + `degraded: true` metric, circuit-breaker alert, and skipping those rows in LTR click logs — returning 10 real buyable items beats an error page. (b) **Legal e-discovery / compliance audit:** Fail-closed (return explicit error / retry queue)! Returning silently incomplete discovery results risks violating court orders or missing subpoenaed records, where correctness strictly overrides availability.
</details>

---

## Key Takeaways

- **Lucene segments are immutable:** Writes buffer in memory/translog, appear on `refresh` (NRT lag), and reclaim deleted space only during background tiered merges.
- **Block-Max WAND gives exact top-`k` pruning** by skipping whole postings blocks whose max possible score cannot beat the current k-th best hit.
- **Shard-local BM25 `df` skew breaks cross-shard ranking** when data clusters unevenly; use `dfs_query_then_fetch` on small/skewed indices, not blindly everywhere.
- **Choose Vespa over ES/OpenSearch** when native phased ML/tensor ranking (ColBERT/ColPali) or high-churn partial field updates matter more than the Lucene ecosystem.
- **LambdaMART GBDTs dominate L2 tabular reranking** inside an L1 → L2 → L3 funnel, provided you log **point-in-time features** and correct for **position bias**.
- **Surface partial shard results explicitly** (`degraded: true`) so both UI fallbacks and offline LTR training pipelines know when a query ran incomplete.

---

## Learning Resources
- **YouTube:** "Lucene Block-Max WAND dynamic pruning Apache Lucene", "Elasticsearch query_then_fetch vs dfs_query_then_fetch IDF skew", "LambdaMART Learning to Rank explained NDCG", "Vespa phased ranking multi-vector tensors architecture".
- **Books:** *Relevant Search* (Turnbull & Berryman); *AI-Powered Search* (Grainger, Turnbull, Irwin).
- **Papers & Docs:** Burges, *From RankNet to LambdaRank to LambdaMART*; Joachims et al., *Unbiased Learning-to-Rank with Biased Feedback* (WSDM 2017); Mallia et al., *Faster BlockMax WAND* (SIGIR 2017); Lucene & Vespa engineering blogs.

---

[← Previous: Late Interaction, SPLADE & Visual RAG](../02-late-interaction-splade-and-visual-rag/README.md) | [Next: Multi-Tenant RAG Isolation & CDC Freshness →](../04-multi-tenant-rag-isolation-and-cdc-freshness/README.md) | [Back to 02 - Retrieval & Search at Scale Index](../README.md)
