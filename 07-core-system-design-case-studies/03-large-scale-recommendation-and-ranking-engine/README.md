# Large-Scale Recommendation & Ranking Engine

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [03-01 - Production Classic ML Architectures](../../03-classic-ml-and-data-platforms/01-production-classic-ml-architectures/README.md), [03-02 - Feature Stores & Point-in-Time Correctness](../../03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md), [03-03 - Large-Scale Ranking Funnels & Bandits](../../03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md), [06-01 - Online Experimentation, Calibration & Fairness](../../06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md)

---

## 1. Problem Statement & Requirements

Think of a home feed like airport security plus passport control plus customs: you cannot send every passenger through a 30-minute deep audit, so you run ultra-cheap filters first and spend expensive scrutiny only on the few hundred candidates left.

This blueprint designs a **hyperscale personalized feed and recommendation engine** (short-video / social / content-discovery class) serving **500M users**, **100M items**, and **50,000 feed QPS peak** within a strict **<150 ms P99 end-to-end budget**—combining multi-source retrieval, Two-Tower ANN, DLRM/DCNv2 + GBDT ranking enriched with offline LLM semantic embeddings, point-in-time feature stores, contextual bandits for cold-start items, and interleaving/A/B experimentation. For introductory classical ML and embedding concepts, see [Classical ML Tour](../../../AIEngineering/01-ml-foundations/01-classical-ml-tour/README.md) and [Embeddings and Representation Learning](../../../AIEngineering/01-ml-foundations/07-embeddings-and-representation-learning/README.md).

### Functional Requirements

- **Personalized multi-objective feed:** Return 20 ranked items per page balancing predicted click, meaningful dwell/watch completion, share/save, and negative signals (hide, report, quick skip).
- **Rapid cold-start onboarding:** Surface brand-new items (500k/day) to relevant early audiences within 60 seconds of upload via content/LLM semantic embeddings and contextual bandit exploration.
- **Diversity, fatigue & monetization blending:** Enforce creator/topic caps, freshness boosts, integrity/policy hard filters, and sponsored/ad slot auction blending before returning the page.
- **Online experimentation & interleaving:** Run concurrent orthogonal A/B tests and sensitive **Team-Draft Interleaving** experiments to validate candidate rankers rapidly without hurting global traffic.
- **Closed feedback loop:** Log impressions, actions, and *exact serving-time feature snapshots* (or versioned references) to train continuously without offline-online training-serving skew.

### Non-Functional Requirements & SLOs

| Stage / Dimension | Target (Illustrative Production SLA) | Budget Allocation |
|---|---|---|
| Scale | **500M total users** (100M DAU), **100M items** | 500k new items/day (~29/s peak) |
| Peak QPS | **50,000 feed QPS** | 1M returned impressions/s peak |
| End-to-end latency | **< 150 ms P99** | Gateway/ser 15 ms, Retrieval 25 ms, Hydration+Pre-rank 25 ms, Heavy Rank 55 ms, Re-rank+Ads 20 ms (10 ms slack) |
| Feature freshness | **< 5 s** (clicks/skips/trending counters); **daily** (LLM item semantic vectors) | Captures in-session intent without live LLM calls |
| Availability | **99.99%** (graceful fallback to cached trending/followed feed) | Blank home feed is catastrophic revenue loss |

### AI-Specific Constraints

- **No online LLM scoring:** Calling a 7B LLM per candidate inside 150 ms × 50k QPS is economically and physically impossible. LLMs run **asynchronously offline at ingestion** to produce semantic embeddings, tags, and compressed RQ-VAE/PCA IDs.
- **Delayed & noisy labels:** Likes happen in seconds; meaningful retention, purchases, or reports arrive hours/days later. Naively training on immediate impressions introduces severe **false-negative bias**.
- **Popularity feedback loops:** Pure exploitation converges on clickbait and starves new creators. Controlled bandit exploration reserves traffic deliberately to keep the catalog healthy.
- **Point-in-time correctness:** Joining today's viral click-count onto yesterday's impression log causes massive offline AUC inflation that collapses in production (**label leakage**).

---

## 2. Back-of-the-Envelope Estimation

Run this self-contained Node.js 22+ script to quantify embedding storage, feature-store read amplification, heavy-ranker compute, and daily training log volume. All FLOPs, cache-hit rates, and GPU figures are **illustrative planning estimates** that vary by hardware and model width.

```javascript
// Run with: node --input-type=module -e "..."
const totalUsers = 500_000_000;
const dau = 100_000_000;
const totalItems = 100_000_000;
const peakQps = 50_000;
const avgQps = 20_000;

const ttDim = 256;
const llmDim = 1536;
const ttFP32GB = (totalItems * ttDim * 4) / 1e9;
const ttSQ8GB = (totalItems * ttDim * 1) / 1e9;
const llmFP32GB = (totalItems * llmDim * 4) / 1e9;

const heavyCandidates = 400;
const returnedItems = 20;
const heavyPairsPerSec = peakQps * heavyCandidates; // 20M pairs/sec

const userFeatBytes = 4096;
const itemFeatBytes = 512;
const userReadGBs = (peakQps * userFeatBytes) / 1e9;
const itemReadGBsRaw = (heavyPairsPerSec * itemFeatBytes) / 1e9;
const l1CacheHit = 0.85; // hot 1-2% of catalog drives ~85% reads
const itemReadGBsMiss = itemReadGBsRaw * (1 - l1CacheHit);

const flopsPerPair = 50_000_000; // illustrative 50M FLOPs/pair (DCNv2 + MMoE)
const totalPFlops = (heavyPairsPerSec * flopsPerPair) / 1e15;
const effTFlopsPerGpu = 100; // illustrative low-batch/memory-bound effective TFLOP/s
const rankerGpus = Math.ceil((totalPFlops * 1000) / effTFlopsPerGpu * 1.30);

const userIdTableGB = (totalUsers * 64 * 2) / 1e9; // 64-dim FP16 sparse ID table
const itemIdTableGB = (totalItems * 64 * 2) / 1e9;

const impressionsPerDay = avgQps * returnedItems * 86_400;
const rawLogTBPerDay = (impressionsPerDay * 300) / 1e12;

console.log(JSON.stringify({
  ttFP32GB: +ttFP32GB.toFixed(1),
  ttSQ8GB: +ttSQ8GB.toFixed(1),
  llmFP32GB: +llmFP32GB.toFixed(1),
  heavyPairsPerSecM: +(heavyPairsPerSec / 1e6).toFixed(1),
  userFeatReadMBs: Math.round(userReadGBs * 1000),
  itemFeatReadRawGBs: +itemReadGBsRaw.toFixed(2),
  itemFeatReadRawGbps: +(itemReadGBsRaw * 8).toFixed(1),
  itemFeatReadAfterL1HitGBs: +itemReadGBsMiss.toFixed(2),
  itemFeatReadAfterL1HitGbps: +(itemReadGBsMiss * 8).toFixed(1),
  heavyRankerPFlops: +totalPFlops.toFixed(2),
  illustrativeRankerGpusComputeFloor: rankerGpus,
  userIdEmbedTableFP16GB: +userIdTableGB.toFixed(1),
  itemIdEmbedTableFP16GB: +itemIdTableGB.toFixed(1),
  impressionsPerDayB: +(impressionsPerDay / 1e9).toFixed(2),
  rawLogTBPerDay: +rawLogTBPerDay.toFixed(2),
}, null, 2));
console.log("New items/sec avg (500k/day):", (500_000 / 86_400).toFixed(1), "| Peak 5x:", (500_000 / 86_400 * 5).toFixed(1));
```

Actual output from Node.js v26.13.0:

```json
{
  "ttFP32GB": 102.4,
  "ttSQ8GB": 25.6,
  "llmFP32GB": 614.4,
  "heavyPairsPerSecM": 20,
  "userFeatReadMBs": 205,
  "itemFeatReadRawGBs": 10.24,
  "itemFeatReadRawGbps": 81.9,
  "itemFeatReadAfterL1HitGBs": 1.54,
  "itemFeatReadAfterL1HitGbps": 12.3,
  "heavyRankerPFlops": 1,
  "illustrativeRankerGpusComputeFloor": 13,
  "userIdEmbedTableFP16GB": 64,
  "itemIdEmbedTableFP16GB": 12.8,
  "impressionsPerDayB": 34.56,
  "rawLogTBPerDay": 10.37
}
New items/sec avg (500k/day): 5.8 | Peak 5x: 28.9
```

Look closely at the three real bottlenecks revealed by those numbers:

- **Item fan-out dominates feature-store bandwidth (50× user reads!):** User reads are only 205 MB/s, whereas 20M `(user, item)` pairs trigger **10.24 GB/s (81.9 Gbps)** of item reads! Putting a tiny in-process L1 LRU cache (hot 1–2% of items) inside ranker workers slashes cross-network reads to **1.54 GB/s**.
- **Raw LLM vectors are 6× too fat for RAM ANN:** 100M × 1,536 FP32 vectors need **614.4 GB** per replica; projecting offline to 256-dim SQ8 shrinks them to **25.6 GB**—small enough to replicate across dozens of cheap retrieval boxes.
- **Memory & tail latency, NOT FLOPs, set ranker fleet size:** The pure compute floor is only 13 GPUs, but hosting **76.8 GB** of sparse FP16 user+item ID tables (before adding author/cross tables!), surviving <55 ms P99 under micro-batching, and keeping 2× multi-AZ redundancy pushes real production deployments closer to **40–80 GPUs** (or hybrid CPU parameter shards).

---

## 3. Interface / API Design

Use low-overhead gRPC/Protobuf internally between retrieval, hydration, and rankers; expose a paginated HTTP/JSON or gRPC contract at the edge gateway alongside an asynchronous behavioral telemetry collector.

```typescript
// Edge feed contract + closed-loop feedback event (TypeScript)
export interface FeedRequest {
  userId: string;
  sessionId: string;
  cursor?: string;             // Opaque cursor carrying bloom/seen filter hash
  pageSize: number;            // Default 20, max 50
  surface: "for_you" | "following" | "explore";
  context: {
    locale: string;
    deviceClass: "ios" | "android" | "web";
    networkType: "wifi" | "cellular";
    clientTsMs: number;
  };
  debugExplain?: boolean;      // Gated to internal QA roles
}

export interface FeedItem {
  itemId: string;
  authorId: string;
  score: number;
  source: "two_tower" | "graph" | "trending" | "bandit_explore" | "followed" | "ad";
  serveToken: string;          // Signed correlation ID carrying modelVer + experimentBucket + featureTs
  adPayload?: { auctionId: string; bidMicrousd: number };
}

export interface FeedbackEvent {
  serveToken: string;          // Joins action back to exact serving context!
  userId: string;
  itemId: string;
  eventType: "impression" | "click" | "dwell_ms" | "like" | "share" | "hide" | "report";
  value?: number;              // e.g., dwell milliseconds
  eventTsMs: number;
}
```

- **Why `serveToken` is non-negotiable:** Every click, skip, or purchase joins back to the *exact* `modelVer`, `experimentBucket`, propensity score (critical for unbiased bandit/IPS training!), and serving-time feature timestamp.
- **Why the pagination `cursor` carries a small Bloom filter or recent-ID window:** Stateless feed servers must avoid repeating items across scroll page 1 → page 2 without storing huge per-session arrays in Redis.

---

## 4. Data Model

Separate **hot serving state** (low-latency KV + HNSW/IVF indexes) from **immutable point-in-time historical training logs** (Apache Iceberg / Parquet on S3).

```mermaid
erDiagram
    USER_PROFILE ||--o{ INTERACTION_EVENT : generates
    ITEM_META ||--o{ INTERACTION_EVENT : receives
    ITEM_META ||--|| ITEM_LLM_EMBED : enriched_by
    INTERACTION_EVENT ||--|| SERVE_SNAPSHOT : joined_via_token
    USER_PROFILE {
        bigint user_id PK
        bytea dense_vec_256 "updated daily + online delta"
        int[] recent_item_ids "ring buffer len 100 in Redis"
        text experiment_buckets
    }
    ITEM_META {
        bigint item_id PK
        bigint author_id
        text category_id
        timestamptz published_at
        text policy_state "ok | limited | blocked"
        int rolling_1h_ctr_bins
    }
    ITEM_LLM_EMBED {
        bigint item_id PK
        bytea pca_vec_128 "compressed from 1536d LLM"
        int[] rq_vae_semantic_ids "hierarchical discrete codes"
        int embed_model_ver
    }
    INTERACTION_EVENT {
        text serve_token PK
        bigint user_id
        bigint item_id
        text source_channel
        float propensity_score "for IPS bandit debiasing"
        timestamptz served_at
    }
    SERVE_SNAPSHOT {
        text serve_token PK
        bytea raw_feature_proto "exact online vector at serve time"
        float[] head_preds "pClick, pDwell, pHide"
    }
```

![Diagram 1](./images/diagram-1.svg)


- **Log-and-Wait (serving-time feature logging):** Instead of recreating historical features with brittle offline SQL joins, write the *actual* hydrated feature vector (`raw_feature_proto`) to Kafka on a 10% sampled or full stream, join asynchronously against delayed labels (e.g., 2h/24h window in Flink), and commit to Iceberg. That eliminates training-serving skew by construction!
- **Two-speed online Feature Store (Redis / ScyllaDB):** Split **slow dense features** (LLM embeddings, author history, daily user clusters—cached aggressively in worker RAM for minutes!) from **volatile counters** (5-min viral clicks, 1-hour user skips, item blocklist—fetched live with <5 ms multi-get).

---

## 5. High-Level Architecture

The platform runs **two coupled loops**: an asynchronous offline/streaming factory building embeddings, features, and calibrated models, and a tight **<150 ms four-stage online funnel**.

```mermaid
flowchart LR
    Ingest["New Item Stream (500k/day)"] --> LLMJob["Offline LLM Encoder + PCA / RQ-VAE"]
    LLMJob --> FeatOffline["Iceberg Offline Store + Training Pipeline"]
    LLMJob --> AnnIdx["Two-Tower + Item ANN Shards (SQ8)"]

    Events["User Feedback (400k imp/s avg)"] --> Kafka["Kafka Event Bus"]
    Kafka --> Flink["Flink Stateful Counters (under 5s lag)"]
    Flink --> OnlineFS["Online Feature Store (Redis / ScyllaDB)"]
    Kafka --> Joiner["Delayed-Label Joiner (2h/24h)"]
    Joiner --> FeatOffline
    FeatOffline -->|"Continuous / Daily Train"| Heavy["Heavy Ranker (DLRM/DCNv2 + MMoE)"]

    User["Client Feed Req (50k QPS)"] --> GW["Feed Orchestrator (Node.js / Go)"]
    GW --> S1["Stage 1: Multi-Source Retrieval (100M to 2500, 25ms)"]
    S1 --> S2["Stage 2: Pre-Ranker (2500 to 400, 15ms)"]
    S2 --> S3["Stage 3: Heavy Ranker + L1 Cache (400 to 80, 55ms)"]
    S3 --> S4["Stage 4: MMR + Fatigue + Ads Auction (80 to 20, 15ms)"]
    OnlineFS --> S1
    OnlineFS --> S3
    AnnIdx --> S1
    Heavy --> S3
    S4 --> User
```

![Diagram 2](./images/diagram-2.svg)


**Why Stage 2 (Pre-Ranker) exists:** Scoring 2,500 candidates directly in a 50M-FLOP DLRM heavy ranker blows the GPU fleet up **6.25×** (125M pairs/sec!) and violates the 55 ms budget. A tiny distilled MLP or GBDT running on CPU cuts 2,500 → 400 cheaply while preserving >98% recall of the heavy ranker's top 20.

---

## 6. Deep Dive into Core Components

### 6.1 Parallel Multi-Source Retrieval & Latency Budgeting (<25 ms P99)

Never rely on one retriever. Two-Tower ANN excels at long-tail semantic affinity, but misses hyper-fresh breaking news, social-graph friends, and zero-interaction cold-start items.

```mermaid
sequenceDiagram
    participant O as Feed Orchestrator
    participant F as User Feature Store
    participant TT as Two-Tower ANN Shards
    participant G as Social/Item Graph
    participant B as Cold-Start Bandit Pool
    participant T as Trending/Geo Cache

    O->>F: GetUserContext(userId, recent100) [5 ms]
    F-->>O: userVec, seenBloom, followedAuthors, geo
    par Parallel fan-out (hard 20 ms deadline)
        O->>TT: ANN(userVec, k=1000, exclude=seen)
        O->>G: Item2Item(recent10) + Followed(k=500)
        O->>B: ThompsonSample(topicCluster, k=200)
        O->>T: GeoTrending(locale, k=300)
    end
    TT-->>O: ~1000 semantic hits
    G-->>O: ~500 social/co-vis hits
    B-->>O: ~200 cold-start items + propensities
    T-->>O: ~300 fresh popular hits (always cached fallback)
```

![Diagram 3](./images/diagram-3.svg)


**Timeout rule:** Use **partial-result fan-in** with a 20 ms `AbortController` deadline—if the Graph service hiccups, merge the 1,500 items returned by Two-Tower + Trending + Bandit and keep moving. Notice `Trending` stays warmed inside local memory as the zero-dependency circuit-breaker floor.

### 6.2 Offline LLM Semantic Embeddings & Cold-Start Contextual Bandits

New items arrive with **zero collaborative-filtering interactions**, so standard item-ID embeddings output pure noise. Two mechanisms solve cold start cleanly:

- **Offline LLM enrichment:** Within ~30 seconds of publish, an async worker runs a compact multimodal/text LLM encoder to extract structured tags, safety scores, a 1,536-dim semantic vector (compressed via trained PCA/adapter to 128-dim), and **RQ-VAE hierarchical semantic IDs** (discrete cluster tokens like `[tech, systems, gpu, kernel]`). Heavy rankers look up those semantic IDs immediately—giving day-zero items rich cross-feature generalization!
- **Contextual bandits (Thompson Sampling):** Reserve ~5–10% of candidate slots (200 of 2,500 candidates, yielding ~1–2 final feed slots when promising) for eligible new items (<24h old). Each `(cluster, item)` tracks smoothed Beta posterior parameters `(alpha = positive_engagements + prior, beta = negative_skips + prior)` updated in Redis/Flink every few seconds. Store the **exact selection propensity `p`** on `serveToken` so offline evaluators can apply Inverse Propensity Scoring (IPS) without inflating bandit bias.

### 6.3 Heavy Ranker: DLRM / DCNv2 + Multi-Task MMoE (400 → 80)

A single "predict CTR" model degenerates into clickbait immediately. Production heavy rankers predict **multiple calibrated heads simultaneously** via an **MMoE (Multi-gate Mixture-of-Experts)** torso atop **DCNv2 feature crosses** (sparse ID tables + dense user/item history + compressed LLM embeddings):

- Heads: `pClick`, `pLongDwell`, `pShare`, `pSave`, `pHide`, `pReport`.
- Value formula (tuned via online A/B tests, not intuition): `score = w1 * pClick + w2 * pLongDwell + w3 * pShare - w4 * pHide - w5 * pReport`.
- **GBDT ensemble / fallback:** For tabular context features (exact price/recency/device ratios) or tiny regional markets, blending a fast LightGBM/XGBoost model alongside the neural net often lifts calibration—and provides a CPU-only degradation path during GPU outages.
- **Calibration check:** Always verify predicted probabilities via Expected Calibration Error (ECE) / calibration plots before feeding `score` into an **ads auction** (`eCPM = pClick * pConv * bid`), because an overconfident ranker silently bankrupts auction efficiency!

### 6.4 Re-Ranker: MMR Diversity, Fatigue Caps & Ads Blending (80 → 20)

Ranking purely by pointwise `score` packs 14 videos from the same creator into a 20-item page. Stage 4 runs sequentially over just 80 items in TypeScript/Go/Rust using **Maximal Marginal Relevance (MMR)** plus hard policy/fatigue constraints and slot-level ad insertion.

```typescript
// MMR diversity + creator fatigue cap re-ranker (Stage 4: 80 -> 20 items)
export interface Candidate {
  itemId: string;
  authorId: string;
  category: string;
  score: number;         // Normalized calibrated multi-task value
  vec: Float32Array;     // Normalized 128-dim PCA/LLM semantic vector
  isFreshBoost?: boolean;
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function rerankMMR(
  candidates: Candidate[],
  k = 20,
  lambda = 0.72,        // 1.0 = pure relevance, 0.0 = pure diversity
  maxPerAuthor = 2,
): Candidate[] {
  const pool = [...candidates];
  const selected: Candidate[] = [];
  const authorCounts = new Map<string, number>();

  while (selected.length < k && pool.length > 0) {
    let bestIdx = -1;
    let bestMmr = -Infinity;

    for (let i = 0; i < pool.length; i++) {
      const c = pool[i];
      if ((authorCounts.get(c.authorId) ?? 0) >= maxPerAuthor) continue;
      let maxSim = 0;
      for (const s of selected) {
        const sim = dot(c.vec, s.vec);
        if (sim > maxSim) maxSim = sim;
      }
      const freshness = c.isFreshBoost ? 0.05 : 0;
      const mmr = lambda * c.score - (1 - lambda) * maxSim + freshness;
      if (mmr > bestMmr) {
        bestMmr = mmr;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;
    const chosen = pool.splice(bestIdx, 1)[0];
    selected.push(chosen);
    authorCounts.set(chosen.authorId, (authorCounts.get(chosen.authorId) ?? 0) + 1);
  }
  return selected;
}
```

- **Why this runs cleanly in <3 ms:** `80 x 20` iterations × 128-float dot product = ~200k multiply-adds—trivial even on a single Node.js event-loop tick (or zero-GC Rust worker), leaving ~10 ms for dynamic ads auction bidding (e.g., variable slot spacing enforcing minimum 4 organic items between ads).

### 6.5 Team-Draft Interleaving & Orthogonal Experimentation

Standard A/B tests on a 1% traffic slice can take 2 weeks to prove a 0.3% watch-time lift. **Team-Draft Interleaving** blends Ranker A and Ranker B *inside the same user's feed*, attributing clicks to whichever ranker inserted that item—detecting true preference winners with **10–100× fewer impressions**! Promote winners from interleaving (fast ranking signal) to full multi-week A/B tests (macro retention, ad revenue, creator ecosystem health, and **Sample Ratio Mismatch (SRM)** checks).

```mermaid
stateDiagram-v2
    [*] --> OFFLINE_GATE : AUC + ECE calibration + replay check
    OFFLINE_GATE --> INTERLEAVING : Team-Draft blend (1-2 days, 10-100x faster)
    INTERLEAVING --> QUARANTINED : SRM or negative preference signal
    INTERLEAVING --> AB_HOLDOUT : Win confirmed -> 2-week orthogonal A/B
    AB_HOLDOUT --> PRODUCTION : Retention + ads + safety guardrails pass
    AB_HOLDOUT --> QUARANTINED : Guardrail or SRM p-val under 0.001
```

![Diagram 4](./images/diagram-4.svg)


---

## 7. Scaling

- **Feature-store hotkey protection:** A celebrity posting a breaking video causes **1M concurrent reads/sec** to one Redis key. Replicate hot item keys across **salted L1 in-process LRU caches** (10–30 s TTL with jittered refresh) so Redis/ScyllaDB sees almost zero spike during viral events—reducing 81.9 Gbps raw reads to ~12.3 Gbps.
- **Embedding table distribution:** User/item ID tables grow toward hundreds of GBs as history expands. Shard giant sparse tables across **GPU/CPU parameter servers** (or apply Hash Tricks / Quotient-Remainder compositional embeddings to shrink tables 4–8× with minimal AUC loss).
- **What breaks first at 10x scale (500k QPS, 1B items):**
  1. **Cross-network shuffle inside item hydration:** At 200M `(user, item)` pairs/s, even 15% L1 misses saturate 120 Gbps of NIC bandwidth! Move feature reads **colocated with pre-ranker/ranker pods** via local RocksDB/shared-memory snapshots refreshed by Kafka broadcast for the slow 90% of item attributes.
  2. **Heavy-ranker GPU micro-batching tail:** Dynamic batching (`max_wait = 4 ms`) spikes P99 when traffic waves hit. Deploy **shedding ladders**: under overload, dynamically trim Stage 2 → Stage 3 fan-in from **400 → 250 candidates** to preserve <150 ms P99 cleanly!
  3. **Daily full model retraining lag:** Switching to **continuous online incremental updates** (streaming mini-batches updating dense + sparse weights every 15–60 min, checkpoint-verified against a shadow eval set) adapts to breaking trends hours faster.

---

## 8. Edge Cases & Failures

| Failure Scenario | Impact | Mitigation |
|---|---|---|
| **Viral post hot-key melts Redis shard** | Cascading timeouts across hydration | L1 in-worker LRU cache + read-through singleflight coalescing (Node.js `Promise` dedup map) + jittered TTLs |
| **Offline-online skew on new feature** | Offline AUC jumps +0.02, online engagement crashes | Serve-time `raw_feature_proto` logging; automated **feature-parity diff job** comparing live vs backfill distributions daily |
| **Delayed labels bias training negatives** | Long-conversion items get suppressed prematurely | Apply **delayed-feedback importance weighting** (FATE/ES-DFM style) and keep separate fast (click/dwell) vs slow (purchase/retention) label windows |
| **Experiment collision / SRM imbalance** | Misleading A/B lifts pollute launch decisions | Layered orthogonal hashing (`sha256(layerId + userId)`) + automated hourly **chi-square SRM alert** halting bad splits |
| **Integrity/trust-safety takedown lag** | Deleted/harmful item lingers in ANN shards | Hard **global blocklist Bloom/Set pushed in <5 s** and checked in Stage 4 right before returning—zero reliance on slow ANN index compaction! |
| **Heavy ranker GPU outage** | Latency blows past 150 ms SLA | Circuit breaker bypasses Stage 3 and serves Stage 2 pre-ranker + MMR directly (slight relevance dip, zero downtime) |

---

## 9. Monitoring & Alerting

Monitor **systems SLOs**, **funnel health**, and **ML calibration drift** continuously (illustrative thresholds):

- **Latency & graceful degradation:** `feed_e2e_p99 > 150 ms`, `stage1_partial_timeout_rate > 2%`, `stage3_candidate_shed_rate > 5%` (indicates fleet near saturation before P99 breaches!).
- **Feature store integrity:** `feature_null_rate` by feature group (alert if >+2% jump—catches silent Kafka schema breaks immediately!), `flink_counter_lag_sec > 15 s`, `l1_cache_hit_rate < 80%`.
- **Ranking quality & fairness:** `calibration_ece_by_head` (`sum(predicted)/sum(actual)` outside `[0.95, 1.05]` breaks ads auctions!), `creator_gini_index` (detects runaway winner-take-all collapse), `cold_start_impression_share` (ensure new items stay inside target 5–10% exploration band).
- **Experimentation hygiene:** `srm_p_value < 0.001` (auto-quarantine experiment!), guardrail metrics (`app_crash`, `hide_rate`, `report_rate`).

---

## 10. Technology Choices

| Layer | Recommended Choice | Alternative | Trade-Off |
|---|---|---|---|
| Vector ANN (Stage 1) | **ScaNN / Faiss IVF-PQ / Qdrant (SQ8 in RAM)** | DiskANN on NVMe | 100M × 256 SQ8 is only 25.6 GB—RAM wins easily on <20 ms P99 latency; DiskANN only wins past ~1B items |
| Online Feature Store | **ScyllaDB / Redis Cluster + worker L1 LRU** | Feast + DynamoDB | Sub-5 ms multi-get under 2M/s post-cache item lookups requires careful hot-key caching and binary protobuf encoding |
| Offline Store & Stream | **Kafka + Flink + Apache Iceberg (Parquet)** | Spark batch only | Flink gives <5 s session counters and delayed-label joins; Spark-only batch misses in-session user fatigue |
| Heavy Ranker | **PyTorch TorchRec (DLRM/DCNv2 + MMoE) + Triton/ONNX** | Pure GBDT (LightGBM/XGBoost) | Neural nets exploit sparse IDs, LLM embeddings, and multi-task sharing natively; GBDTs serve faster on CPU for small tabular subsets |
| Cold-Start Enrichment | **Async compact LLM + PCA / RQ-VAE pipeline** | TF-IDF / manual taxonomy tags | Semantic embeddings map unseen items directly into neighbor clusters immediately upon upload |
| Experimentation | **Custom orthogonal hashing + Team-Draft Interleaving** | Third-party client flag SDK | Server-side feed interleaving needs zero client RTT and accesses raw ranker lists directly |

---

## 11. Interview Tips

- **Draw the funnel math early.** Saying `100M -> 2,500 -> 400 -> 80 -> 20` paired with `25 / 15 / 55 / 15 ms` and `20M pairs/sec` proves you optimize *around* a hard <150 ms budget instead of hand-waving a giant neural net.
- **Call out the 50× item-read amplification immediately.** Nearly everyone sizes user reads and forgets `50k QPS x 400 candidates = 20M item lookups/s`—bringing up **L1 hot-item LRU caches** and splitting static vs volatile features earns instant Staff-level credibility.
- **Keep LLMs strictly offline (with exact justification).** Explain why 150 ms × 50k QPS forbids online LLM ranking, and show how PCA-compressed LLM vectors + RQ-VAE semantic IDs inject world knowledge into classic DLRM/DCNv2 models for free at serve time.
- **Close the loop explicitly:** Mention `serveToken`, serving-time `raw_feature_proto` logging (defeating training-serving skew), delayed-label windows, IPS propensity debiasing for bandits, and **Team-Draft Interleaving** + SRM checks for experiments.
- **Prepare a graceful degradation ladder:** Always show how Stage 3 trims 400 → 250 under load, falls back to Stage 2 during GPU loss, and falls back to cached geo-trending during total upstream failure.

---

## Key Takeaways

- **Multi-stage funnels defeat combinatorial scale:** Narrow 100M → 2,500 → 400 → 80 → 20 so the heaviest neural models only touch 0.0004% of the catalog within a 55 ms slice.
- **Item fan-out dominates feature traffic:** 50k QPS × 400 items creates 20M lookups/s (10.24 GB/s raw); hot-item L1 caches inside workers cut cross-network reads by ~85%.
- **Use LLMs asynchronously to beat cold start:** Compress offline 1,536-dim LLM embeddings to 128–256 dims (SQ8 = 25.6 GB for 100M items) and emit RQ-VAE semantic IDs so brand-new items rank intelligently from second zero.
- **Multi-task calibration protects both users and revenue:** Predict clicks, dwell, shares, and negative hides jointly via MMoE, and keep heads calibrated so downstream ads auctions price slots accurately.
- **Separate Stage 4 business rules from Stage 3 ML:** Run MMR diversity, creator fatigue caps, ad auctions, and <5 s safety blocklists as clean, fast deterministic code over the final 80 items.
- **Log features at serve time via `serveToken`:** Replaying serving snapshots with delayed-label joins eliminates offline-online training skew, while logged bandit propensities keep exploration unbiased.
- **Interleaving accelerates iteration safely:** Team-Draft Interleaving catches ranker wins with 10–100× fewer samples before committing traffic to multi-week A/B holdouts guarded by SRM alerts.

---

## Learning Resources

### YouTube (Search Terms)
- `ByteDance Monolith real time recommendation system`
- `Meta DLRM DCNv2 TorchRec production ranking`
- `Netflix interleaving experimentation recommendation`
- `RQ-VAE semantic IDs generative retrieval recommender`

### Books & Courses
- *Designing Machine Learning Systems* (Chip Huyen) — training-serving skew, feature stores, and continual learning
- *System Design Interview — Volume 2* (Alex Xu) — multi-stage funnel pacing (adapt with modern LLM/bandit depth)

### Articles
- Covington et al.: *Deep Neural Networks for YouTube Recommendations*
- Liu et al.: *Monolith: Real Time Recommendation System With Collisionless Embedding Table*
- Wang et al.: *DCN V2: Improved Deep & Cross Network*
- Rajput et al.: *Recommender Systems with Generative Retrieval* (RQ-VAE semantic IDs)

---

[← Previous: Hyperscale LLM Serving Platform](../02-hyperscale-llm-serving-platform/README.md) | [Next: Realtime Fraud Detection & Risk Platform →](../04-realtime-fraud-detection-and-risk-platform/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
