# Semantic Search & E-Commerce Discovery

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [02-01 - Distributed ANN, DiskANN & Filtered Search](../../02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md), [02-02 - Late Interaction, SPLADE & Visual RAG](../../02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md), [02-03 - Distributed Search Engines & LTR](../../02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md), [03-03 - Large-Scale Ranking Funnels & Bandits](../../03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md)

---

Think of a great retail search engine like a hardware store with 100 million bins and a sharp clerk at the door. When a shopper walks in asking for *"quiet cordless leaf blower under 150 near Austin"*, the clerk immediately translates slang into shelf constraints (brand, power source, price ceiling, Austin stock), checks three separate catalogs in parallel (part numbers, synonyms, and visual/semantic vibe), drops anything out of stock before you waste a trip down the aisle, and balances bestsellers with sponsored endcaps and a couple of promising new arrivals.

This chapter designs that system for **100M SKUs, 15,000 QPS peak, and <120 ms P95** end-to-end — covering dual-speed indexing, parallel dense MRL + SPLADE + BM25 retrieval with real-time geo/inventory filtering, scatter-gather tail hedging, multi-stage Learning-to-Rank (LTR), cold-start exploration, sponsored blending, and Team-Draft interleaving.

---

## 1. Problem Statement & Requirements

You are building the product search and discovery backend for a large multi-region marketplace with 100M active SKUs across 50 fulfillment regions. Queries range from exact part numbers (`"DX-4410-BLK"`), brand + attribute strings (`"size 10 red running shoes <100"`), to natural-language intent queries (`"gift for someone who loves camping in rain"`).

### Functional Requirements

- **Query understanding (QU):** Typo/spell correction, intent classification (navigational/exact SKU vs brand vs category vs NL discovery), structured attribute extraction (`color`, `size`, `price_max`, `brand`), and **zero-result fallback** via staged filter relaxation.
- **Hybrid multi-branch retrieval:** Run **dense Matryoshka (MRL)**, **SPLADE learned sparse**, and **BM25 lexical** search in parallel with **real-time inventory, price, and geo-delivery filtering**.
- **Phased ranking:** Funnel thousands of candidates through lightweight L2 ranking (LambdaMART/GBDT), L3 neural LTR (query-item cross features, CVR/AOV prediction, position-bias correction), and final diversity/business blending.
- **Cold-start & marketplace fairness:** Surface new SKUs with zero click history without hurting session conversion; blend sponsored ads transparently via reserve-priced quality scoring.
- **Experimentation:** Screen candidate rankers rapidly with **Team-Draft interleaving**, then validate revenue impact via session-level A/B holdouts.

### Non-Functional Requirements

| Dimension | Target | Notes |
|---|---|---|
| Catalog size | **100M SKUs** | ~50 fulfillment regions; multi-seller offers |
| Peak query throughput | **15,000 QPS** (5,000 QPS avg) | Every query fans out to all index shards |
| End-to-end latency | **<120 ms P95** (<65 ms P50) | Strict browser typeahead/SERP SLA |
| Price/inventory freshness | **<2 seconds** | Never show out-of-stock top hits during flash drops |
| Semantic re-index lag | **<15 min** new SKU, **<24 hr** batch backfill | Decoupled from rapid price/stock updates |
| Availability | **99.95%** (degrades gracefully to BM25+cached popular) | Partial shard results beat HTTP 500s |

---

## 2. Back-of-the-Envelope Estimation

Compute storage, cluster nodes, QPS-driven replicas, and scatter-gather tail amplification directly using `node`. Notice how **CPU/QPS, not RAM**, drives cluster size at 15,000 QPS.

```javascript
// Run directly with: node estimate-search.mjs
const skus = 100_000_000, peakQps = 15_000, avgQps = 5_000;
const shards = 16; // 6.25M SKUs/shard cuts fan-out overhead vs 32+ shards
const denseHotRamGB = (skus * (256 + 160)) / 1e9;       // 256-d int8 MRL + HNSW links
const denseRescoreGB = (skus * (1024 * 2)) / 1e9;       // 1024-d fp16 rescore vectors
const sparseDiskGB = (skus * (120 * 6 + 600)) / 1e9;    // SPLADE (~120 dims) + BM25
const bitset50RegionsMB = (50 * (skus / 8)) / 1e6;      // 1 in-stock bit per SKU per region
const shardRamWithOverheadGB = ((denseHotRamGB + sparseDiskGB * 0.7) / shards) * 1.4;

const coreMsPerShardQuery = 18; // hybrid HNSW + SPLADE + BM25 + bitset filter
const coresWithHeadroom = Math.ceil(((peakQps * shards * coreMsPerShardQuery) / 1000) / 0.65);
const replicasPerShard = Math.ceil((coresWithHeadroom / shards) / 32); // 32-vCPU nodes
const pP95 = 0.05, pP99 = 0.01;

console.log({
  shards, skusPerShard: skus / shards,
  denseHotRamGB: +denseHotRamGB.toFixed(1), denseRescoreGB: +denseRescoreGB.toFixed(1),
  sparseDiskGB: +sparseDiskGB.toFixed(1), bitset50RegionsMB: +bitset50RegionsMB.toFixed(1),
  perShardBitsetMB: +(bitset50RegionsMB / shards).toFixed(1),
  shardRamWithOverheadGB: +shardRamWithOverheadGB.toFixed(1),
  coresWithHeadroom, replicasPerShard, totalSearchNodes: shards * replicasPerShard,
  pReqSlowP95NoHedgePct: +((1 - (1 - pP95) ** shards) * 100).toFixed(1),
  pReqSlowP99NoHedgePct: +((1 - (1 - pP99) ** shards) * 100).toFixed(1),
  pReqSlowWithP95HedgePct: +((1 - (1 - pP95 ** 2) ** shards) * 100).toFixed(1),
  dailyImpLogParquetGB: +(((avgQps * 86_400 * 4_500) / 3.5) / 1e9).toFixed(1),
  updatesPerShardPerSec: 20_000 / shards,
});
```

Observed output from `node`:

| Metric | Computed Value | Architectural Implication |
|---|---|---|
| Per-shard SKU count (16 shards) | **6.25M SKUs/shard** | Balances HNSW build cost vs scatter-gather fan-out |
| Dense hot RAM (`256-d int8` + HNSW) | **41.6 GB** total (2.6 GB/shard) | Tiny! Full `1024-d fp16` rescore (**204.8 GB**, 12.8 GB/shard) lives in page cache/NVMe |
| Sparse index (`SPLADE` + `BM25`) | **132 GB** total | ~**11.7 GB** working RAM per shard with 1.4x overhead |
| 50-region in-stock bitsets | **625 MB** total (**39.1 MB/shard**) | Fits completely in L3/hot RAM for instant bitwise AND |
| QPS-driven compute (`18 ms` core/shard) | **6,647 vCPUs** | **13 replicas/shard = 208 × 32-vCPU nodes** (deploy **240** = 15/shard, 5/AZ) |
| Tail amplification (16 shards, no hedge) | **56.0%** slow at shard P95, **14.9%** at P99 | Unhedged scatter-gather guarantees ugly tail latency |
| Tail amplification with P95 hedged retry | **3.9%** (assuming independent shard pauses) | Cuts P95 tail >14x for ~5% extra shard QPS! |
| Daily impression logs (Parquet) | **555.4 GB/day** (432M searches) | Feeds position-bias-debiased LTR training |
| Inventory/price mutation rate | **1,250 updates/s/shard** (20k/s peak) | Easily absorbed in mutable bitset/doc-value overlay without touching HNSW |

*(Note: Hedged probability `1 - (1 - 0.05^2)^16 = 3.9%` assumes independent stragglers; correlated failures like a noisy neighbor rack or query-specific "killer term" hit both replicas simultaneously — handle those with query timeouts and circuit breakers.)*

### End-to-End 120 ms P95 Latency Budget

```mermaid
xychart-beta
    title "E-Commerce Search P95 Latency Budget (ms)"
    x-axis ["Edge/Auth", "QU+Embed", "Scatter-Gather", "RRF+Rescore", "L2 GBDT", "L3 Neural LTR", "Blend/Ads", "Buffer"]
    y-axis "Milliseconds (P95)" 0 --> 45
    bar [6, 18, 38, 12, 10, 16, 8, 12]
```

![Diagram 1](./images/diagram-1.svg)


The sum is exactly **120 ms** (108 ms active stages + 12 ms network/headroom buffer). Query understanding and dense query encoding run **in parallel** so a ~14 ms quantized bi-encoder shares budget with spell/NER parsing.

---

## 3. Interface / API Design

```json
// POST /v2/search (Illustrative REST request & response)
{
  "query": "red running shoes under 100",
  "user_context": {
    "session_id": "sess_91a2",
    "geo_region_id": 14,
    "locale": "en-US",
    "experiment_bucket": "interleave_ltr_v18"
  },
  "filters": { "size": ["10"], "in_stock_only": true },
  "sort": "RELEVANCE",
  "page_size": 48,
  "cursor": null
}
```

Response returns ranked organic + sponsored slots with explicit provenance, applied query rewrites, facets, and debug/attribution tokens:

```json
{
  "search_id": "srch_7c88f1",
  "applied_qu": {
    "corrected_query": "red running shoes",
    "intent": "CATEGORY_FILTERED",
    "extracted_filters": { "color": ["red"], "price_max_cents": 10000 }
  },
  "relaxed_fallback": false,
  "partial_shards": 0,
  "items": [
    {
      "sku_id": "SKU-88412",
      "slot_type": "ORGANIC",
      "price_cents": 8499,
      "delivery_bucket": "NEXT_DAY",
      "attribution_token": "eyJ2IjoiMTgiLCJwb3MiOjEsImJyIjoiaHlicmlkIn0="
    },
    {
      "sku_id": "SKU-19034",
      "slot_type": "SPONSORED",
      "price_cents": 9200,
      "delivery_bucket": "TWO_DAY",
      "attribution_token": "eyJ2IjoiMTgiLCJwb3MiOjIsImFkIjoiY21wXzQifQ=="
    }
  ],
  "facets": { "brand": [{ "v": "Stride", "count": 412 }], "price_bucket": [] }
}
```

The `attribution_token` carries the exact **ranker branch, interleaving team assignment, position, and propensity score** to the click/cart telemetry pipeline so offline LTR learns from unbiased logs rather than guessing where an item appeared.

---

## 4. Data Model

Split immutable/slow-changing semantic fields from fast-changing commercial fields (**dual-speed indexing**). Re-embedding 100M product titles whenever a warehouse ships 5 units of stock would bankrupt your GPU fleet.

```mermaid
erDiagram
    SKU_MASTER ||--|| SEMANTIC_DOC : "slow CDC (~15m)"
    SKU_MASTER ||--o{ REGION_INVENTORY : "fast CDC (<2s)"
    SKU_MASTER ||--o{ PRICE_OFFER : "fast CDC (<2s)"
    SEARCH_IMPRESSION ||--o{ INTERACTION_EVENT : "clicks / ATC / orders"

    SKU_MASTER {
        string sku_id PK
        int shard_id "hash(sku_id) % 16"
        string brand
        string category_path
        json attributes
        string title
        string description
        timestamp catalog_updated_ts
    }
    SEMANTIC_DOC {
        string sku_id PK
        bytes vec_mrl_256_int8
        bytes vec_1024_fp16
        bytes splade_sparse_terms
        string bm25_tokens
        string embed_model_ver
    }
    REGION_INVENTORY {
        int region_id PK
        int doc_ordinal PK "dense shard-local 0..6.25M"
        boolean in_stock
        int delivery_sla_hours
        bigint version
    }
    PRICE_OFFER {
        string sku_id PK
        string seller_id PK
        bigint price_cents
        double margin_pct
        double ad_bid_cpm
        bigint version
    }
    SEARCH_IMPRESSION {
        string search_id PK
        string session_id
        string query_raw
        string sku_id
        int position
        string slot_type "ORGANIC | SPONSORED | EXPLORE"
        string team_interleave "A | B | NONE"
        double propensity_score
        timestamp ts
    }
```

![Diagram 2](./images/diagram-2.svg)


Using a **dense shard-local integer `doc_ordinal` (`0..6,249,999`)** makes region inventory filtering a blazing-fast **Roaring Bitmap** operation (~39 MB/shard across all 50 regions) — zero hash-table indirection during HNSW graph traversal.

---

## 5. High-Level Architecture

```mermaid
flowchart LR
    C["Shopper / App"] -->|"HTTPS"| GW["Discovery Gateway (Node/Go)"]
    GW -->|"Parallel"| QU["Query Understanding (Spell, Intent, NER)"]
    GW -->|"Parallel"| QE["Query Encoder (INT8 MRL + SPLADE)"]
    QU --> CO["Scatter-Gather Coordinator"]
    QE --> CO

    CO -->|"Fan-out x16 + P95 Hedge"| SH["Search Shard Fleet (240x Nodes)"]
    SH -->|"HNSW + SPLADE + BM25 + Bitsets"| CO
    CO --> L2["L2 Ranker (LambdaMART GBDT)"]
    L2 --> L3["L3 Neural LTR (CVR/AOV/Margin)"]
    L3 --> BL["Blender (MMR Diversity + Ads + Cold-Start)"]
    BL --> C

    CAT["Catalog CDC"] -->|"Batch/Async GPU"| EMB["Embed + SPLADE Builders"]
    EMB -->|"Segment Swap"| SH
    INV["Stock/Price Kafka (20k/s)"] -->|"In-Place Overlay"| SH
    BL -->|"Impression Logs"| LK["Iceberg + Interleaving & LTR Trainer"]
    LK -->|"Weekly/Daily Weights"| L2
    LK --> L3
```

![Diagram 3](./images/diagram-3.svg)


---

## 6. Deep Dive into Core Components

### 6.1 Query Understanding & Zero-Result Relaxation Cascade

For short head queries (`"iphone 16 case"`), cache normalized QU + embedding vectors in Redis (head 5% of distinct queries often absorb 35–45% of total QPS!). For tail queries, run:

1. **Spell correction:** SymSpell / weighted edit-distance trie conditioned on catalog unigrams/bigrams plus high-confidence query-log reformulations (never "correct" exact SKU model codes like `DX-4410`).
2. **Intent classifier:** Distilled fast classifier (DeBERTa-small/Bi-GRU INT8 in <6 ms) routing `NAVIGATIONAL`, `EXACT_SKU`, `ATTRIBUTE_FILTERED`, or `NL_DISCOVERY` — dynamically tuning BM25 vs Dense vs SPLADE fusion weights (exact SKU boosts BM25 to 0.7; NL discovery boosts Dense+SPLADE to 0.8).
3. **Attribute extraction:** Extract hard constraints (`price <= 100`, `color = red`, `size = 10`) via lightweight NER/regex hybrids so they convert into **structured filters** instead of fuzzy embedding tokens (`"under 100"` means almost nothing in cosine similarity space!).

```mermaid
flowchart TD
    Q["Raw Query + User Filters"] --> P0["Pass 0: Strict Hard Filters + Hybrid (BM25 + SPLADE + MRL)"]
    P0 -->|"Hits >= 12"| OK["Proceed to L2 / L3 Ranking"]
    P0 -->|"Hits < 12"| P1["Pass 1: Relax Soft NER Attributes (color/material), Keep Category + Stock"]
    P1 -->|"Hits >= 12"| OK
    P1 -->|"Hits < 12"| P2["Pass 2: Expand Dense MRL Recall (lower threshold) + Spell Rewrites"]
    P2 -->|"Hits >= 12"| OK
    P2 -->|"Hits < 12"| P3["Pass 3: Drop Keyword Constraint -> Category Bestsellers + Banner"]
```

![Diagram 4](./images/diagram-4.svg)


Always show a subtle banner (`"Showing close matches — exact red size 10 unavailable"`) on relaxed passes so users trust the catalog rather than assuming search is broken.

### 6.2 Scatter-Gather Hybrid Retrieval with Tail Hedging

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant S1A as Shard k Replica A
    participant S1B as Shard k Replica B (Hedge)
    participant S2 as Other 15 Shards

    par Fan-out to all 16 shards
        C->>S1A: Search(MRL-256 + SPLADE + BM25, regionBitset, deadline=38ms)
        C->>S2: Search(...)
    end
    Note over C,S1A: At t=22ms (shard P95), S1A has not responded
    C->>S1B: Hedged duplicate request (budget token check)
    S2-->>C: Top-125 local candidates each
    S1B-->>C: Top-125 local candidates (t=31ms)
    C--xS1A: Cancel in-flight request (stop wasted work)
    Note over C: If a shard still misses t=38ms, mark partial_shards=1 and continue
    C->>C: RRF/Weighted Union -> top 1,000 -> 1024-d fp16 Rescore
```

![Diagram 5](./images/diagram-5.svg)


**Filtered ANN selectivity rule** (details in [02-01](../../02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md)): evaluate the Roaring Bitmap cardinality **before** searching HNSW:

- **High selectivity (>5% SKUs pass):** Inline filtered HNSW (skip non-matching ordinals during graph hops, or ACORN-style 2-hop expansion).
- **Low selectivity (<1% SKUs pass, e.g., rare brand + XL + local pickup):** Bypass ANN completely! Brute-force dot-product scoring over the exact passing doc list (e.g., 5,000 matching SKUs × 256 int8 bytes = ~1.2 MB — takes **<0.5 ms** with SIMD and guarantees 100% recall!).

### 6.3 Multi-Stage Ranking, Cold-Start & Sponsored Blending

- **L1 (Retrieval -> 1,000 candidates):** Parallel MRL-256 (`top 500`), SPLADE (`top 500`), BM25 (`top 500`), fused via weighted Reciprocal Rank Fusion (RRF), then rescored with full `1024-d fp16` vectors.
- **L2 (LambdaMART GBDT -> 150 candidates):** Fast tree scorer using ~60 features (BM25/SPLADE/dense scores, exact title overlap, price ratio vs category median, 30-day smoothed CTR/CVR, seller rating).
- **L3 (Neural LTR -> 48 candidates):** Two-branch / cross-attention model optimizing multi-task heads `P(click) * w1 + P(add_to_cart) * w2 + P(purchase) * price * margin_w`, trained with **Inverse Propensity Scoring (IPS)** to strip position bias (items at slot 1 get clicked just for being slot 1).
- **Cold-start boost:** New SKUs lack click history and get crushed in L3. Allocate 2–4 protected **exploration slots** in positions 6–20 (or apply contextual **Thompson sampling** / LinUCB uncertainty bonus — see [03-03](../../03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md)) gated by high semantic relevance so junk never slips in.
- **Sponsored blending & diversity:** Score ads by `effective_rank = quality_pCVR * relevance_floor + alpha * bid_cpm` (enforce a strict relevance floor so high bidders cannot hijack unrelated queries), then apply **MMR / seller-cap diversity** (max 2 items from the same seller/style in the top 10).

### 6.4 Team-Draft Interleaving for Fast Ranker Screening

Classic A/B tests take weeks to detect a 0.5% NDCG lift on tail queries. **Team-Draft interleaving** merges ranker A and ranker B into one list per query, flipping a fair coin each round to decide who picks first, then credits clicks to whichever team contributed the clicked SKU — reaching statistical significance with **10x–100x fewer sessions**.

```javascript
// Runnable Team-Draft interleaving: node interleave.mjs
function teamDraft(rankA, rankB, k = 6, seed = 7) {
  let s = seed;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  const seen = new Set(), out = [];
  let i = 0, j = 0;
  while (out.length < k && (i < rankA.length || j < rankB.length)) {
    const order = rand() < 0.5 ? [["A", rankA], ["B", rankB]] : [["B", rankB], ["A", rankA]];
    for (const [team, list] of order) {
      let ptr = team === "A" ? i : j;
      while (ptr < list.length && seen.has(list[ptr])) ptr++;
      if (ptr < list.length && out.length < k) {
        seen.add(list[ptr]);
        out.push({ sku: list[ptr], team });
        ptr++;
      }
      if (team === "A") i = ptr; else j = ptr;
    }
  }
  return out;
}

const merged = teamDraft(
  ["sku-A", "sku-B", "sku-C", "sku-D", "sku-E", "sku-F"],
  ["sku-B", "sku-X", "sku-A", "sku-Y", "sku-C", "sku-Z"], 6, 7
);
const clicks = new Set(["sku-X", "sku-Y", "sku-B"]);
const wins = { A: 0, B: 0 };
for (const item of merged) if (clicks.has(item.sku)) wins[item.team]++;
console.log("Merged:", JSON.stringify(merged));
console.log("Click credits:", wins, "Winner:", wins.A === wins.B ? "TIE" : wins.A > wins.B ? "A" : "B");
```

Real output from `node`:

```text
Merged: [{"sku":"sku-A","team":"A"},{"sku":"sku-B","team":"B"},{"sku":"sku-X","team":"B"},{"sku":"sku-C","team":"A"},{"sku":"sku-Y","team":"B"},{"sku":"sku-D","team":"A"}]
Click credits: { A: 0, B: 3 } Winner: B
```

- Coin-flip alternation removes position bias between A and B without wasting 50% of users on a bad candidate.
- Interleaving measures **relative preference/clicks**, not revenue or ad cannibalization — always promote interleaving winners into a **session-level A/B holdout** to verify GMV/session and conversion before full rollout.

---

## 7. Scaling

- **Document-ID sharding vs tier sharding:** Pure hash sharding splits load evenly but queries all 16 shards every time. At 3x scale, add **hot/cold tiering**: keep the top 15% selling SKUs (often 70%+ of clicks) in a tiny ultra-fast RAM tier and only spill to the full 100M-SKU tier when results fall below quality threshold.
- **Query-embedding cache + result cache:** Cache normalized head queries (TTL 60–300 s, invalidated loosely by region stock change for flash-sale SKUs). This single Redis layer often shaves **35–40% off peak shard CPU**.
- **Hedge budget cap (retry storm guard):** Allow hedged requests only up to **5% of cluster-wide QPS** via a token bucket inside the coordinator. If an entire AZ brownout occurs, unbounded hedging doubles cluster load and induces cascading collapse!
- **Index segment compaction without stalls:** Build immutable HNSW + SPLADE segments offline on dedicated builder workers, download to search nodes, warm `mmap` pages silently, and perform an **atomic pointer swap** under zero query drop.

---

## 8. Edge Cases & Failures

- **Flash-sale out-of-stock ghosting:** A viral sneaker drops to 0 inventory in 3 seconds. Because inventory lives in the **fast Roaring Bitmap overlay (<2 s CDC lag)**, the next query excludes it instantly; even if a 1-second stale SERP displays it, checkout verifies authoritative Postgres inventory synchronously.
- **Killer queries / stopword explosions:** Long pasted paragraphs or unindexed emoji strings trigger giant SPLADE/BM25 posting lists. Cap query token length (max 16–20 tokens), prune low-weight SPLADE query expansions (top-32 active dims), and enforce per-shard **WAND/Block-Max WAND early termination**.
- **Semantic drift on exact codes:** Embedding models map `"iPhone 14 Pro"` and `"iPhone 15 Pro"` nearly on top of each other. Always preserve BM25 + exact SKU/numeric-attribute boosting so version numbers never get muddied.
- **Partial shard outage:** If 2 of 16 shards fail completely past the 38 ms deadline, serve the remaining 87.5% of candidates with `partial_shards: 2` logged (for degraded-SERP metrics) rather than throwing a 503.
- **Sponsored auction cold manipulation:** Sellers bid absurd CPMs on unrelated high-volume keywords (`"socks"` bidding on `"laptop"`). Hard semantic-relevance reserve floors prevent off-topic ads from entering the auction.

---

## 9. Monitoring & Alerting

| Metric | Target / Healthy | Alert Condition | Diagnostic Hint |
|---|---|---|---|
| `search_e2e_p95_ms` | <120 ms | >110 ms for 3 min | Check QU embedding tail vs scatter shard stragglers |
| `search_hedge_fire_rate` | 3–6% | >10% or bucket exhausted | Suspect noisy shard node, GC pause, or AZ packet loss |
| `search_zero_result_rate` | <1.5% post-fallback | +0.5% absolute shift | Often broken CDC/inventory bitset wiping out a category |
| `search_partial_shard_rate` | <0.1% | >1% | Shard pod crash-loop or deadline misconfiguration |
| `search_ctr_slot1_to_5` | Stable vs 7d baseline | Drop >5% | Check embed/LTR model mismatch or bad query rewrite deploy |
| `search_inventory_cdc_lag_s` | <2 s | >10 s | Kafka consumer lag — out-of-stock frustration spikes |

---

## 10. Technology Choices

| Component | Recommended Choice | Alternatives | Why This Choice |
|---|---|---|---|
| Search shard engine | **Vespa** or **custom Rust/Lucene+USearch** | Managed Elastic/OpenSearch defaults | Native hybrid dense+SPLADE+BM25+phased ranking+mutable overlays at 15k QPS without JVM heap blowups |
| Dense vectors | **256-d int8 MRL (HNSW) + 1024-d fp16 rescore** | Full 1536-d fp32 in RAM | Cuts RAM **~15x** while retaining ~98%+ recall after rescore |
| Inventory overlay | **Roaring Bitmaps per `region_id`** | Re-indexing JSON docs | 1,250 mutations/s/shard in RAM with <2 s lag, zero HNSW rebuild |
| L2 / L3 rankers | **LightGBM (LambdaMART) -> ONNX/Triton Neural LTR** | Single LLM reranker | Sub-16 ms batch scoring for 150 candidates; LLMs blow latency & cost budgets |
| Coordinator / QU glue | **Node.js 22+ (TypeScript) or Go** | Python | Fast async scatter-gather fan-out, cancellation via `AbortSignal`, streaming telemetry |
| Experimentation | **Team-Draft Interleaving + GrowthBook/internal A/B** | Pure A/B only | 10x–100x faster ranking iteration before running revenue holdouts |

**Important nuance for Node.js/TypeScript backend engineers:** Node.js excels at the **orchestration/gateway layer** (parallel `Promise.allSettled` scatter-gather, `AbortController` hedged cancellation, Redis QU cache, and impression-log batching to Kafka). Push SIMD vector dot-products, Roaring Bitmap intersections, and HNSW traversal into **Vespa / Rust / C++ shard engines** — never run 100k floating-point loops on the V8 main thread.

---

## 11. Interview Tips

- **Lead with dual-speed indexing.** Separating <2 s price/stock mutations (Roaring Bitmaps) from slow semantic re-embedding (15 m–24 h) instantly signals production experience.
- **Show scatter-gather tail math.** Quoting `1 - 0.95^16 = 56%` unhedged tail amplification — and coupling hedged retries with a **5% global retry budget** — stands out immediately.
- **Distinguish pre-filter, inline-filter, and rare-subset brute force.** Explaining why `<1%` selectivity skips HNSW completely shows real systems intuition.
- **Cover position bias and evaluation speed.** Name **IPS debiasing** for offline LTR training and **Team-Draft interleaving** paired with A/B holdouts for GMV/ad-cannibalization checks.
- **Respect exact SKU precision.** Always explain why BM25 stays alongside dense MRL + SPLADE for model codes, sizes, and version numbers.

---

## Key Takeaways

- **CPU/QPS dominates RAM at 15,000 QPS:** 100M MRL-256 int8 vectors fit in just **41.6 GB RAM**, yet hybrid scoring requires **~208–240 × 32-vCPU nodes** across 16 shards.
- **Decouple commercial freshness from semantic indexing:** Serve 20k/s price and stock updates via shard-local Roaring Bitmaps (~39 MB/shard across 50 regions) without rebuilding HNSW graphs.
- **Always hedge scatter-gather with a cap:** P95 hedging slashes 16-shard slow requests from **56.0% down to 3.9%** under independent pauses, capped at ~5% extra load to stop retry storms.
- **Switch to brute force on narrow predicates:** When region+attribute filters match <1% of SKUs, exact SIMD scan over the bitmap beats graph traversal on both latency and recall.
- **Balance short-term relevance, cold start, and ads:** Protect new SKUs with relevance-gated exploration slots, enforce relevance reserve floors on ads, and apply IPS + MMR diversity.
- **Pair interleaving with A/B holdouts:** Screen ranking models fast via Team-Draft interleaving, then verify GMV, zero-result rate, and ad cannibalization on full session splits.

---

## Learning Resources

### YouTube (Search Terms)
- `Vespa hybrid search SPLADE dense BM25 phased ranking`
- `Jeff Dean The Tail at Scale hedged requests`
- `E-commerce Learning to Rank position bias IPS interleaving`

### Books & Courses
- *Relevant Search* — Doug Turnbull & John Berryman
- *AI-Powered Search* — Trey Grainger, Doug Turnbull, Max Irwin

### Articles
- Search: `Netflix Team-Draft Interleaving ranking experimentation`
- Search: `Matryoshka Representation Learning two-stage retrieval rescoring`
- Search: `Roaring Bitmaps filtered HNSW selectivity planner`

---

[← Previous: Realtime Fraud Detection & Risk Platform](../04-realtime-fraud-detection-and-risk-platform/README.md) | [Next: Enterprise Coding Agent Platform →](../06-enterprise-coding-agent-platform/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
