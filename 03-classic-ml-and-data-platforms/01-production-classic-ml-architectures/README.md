# Production Classic ML Architectures

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [00-03 - AI Storage & State Architecture](../../00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md), [A Tour of Classical ML](../../../AIEngineering/01-ml-foundations/01-classical-ml-tour/README.md)

---

## What You'll Learn

- By the end you can **architect a Two-Tower retrieval pipeline** with in-batch negatives, logQ bias correction, and offline ANN indexing.
- By the end you can **size and shard TB-scale sparse embedding tables** in Wide & Deep, DeepFM, and DLRM with hybrid parallelism.
- By the end you can **pair sequence recommenders with offline-distilled LLM features** under a sub-20 ms SLA.
- By the end you can **deploy GBDTs (XGBoost/LightGBM/CatBoost) at sub-5 ms** via Treelite, ONNX Runtime, or generated C++.
- By the end you can **design time-series forecasting and streaming anomaly pipelines** with quantiles, cold-start priors, and drift guards.

---

## Introduction

Think of a large e-commerce warehouse with two jobs. Workers do not inspect every crate on foot when an order arrives; they first consult a printed aisle index to narrow 10 million SKUs to 500 bins, then run a fast barcode check at the packing bench, and only send damaged crates to a specialist appraiser.

Production predictive ML works the same way. If you already know textbook logistic regression, decision trees, and vanilla neural nets from [A Tour of Classical ML](../../../AIEngineering/01-ml-foundations/01-classical-ml-tour/README.md), this chapter is about the **serving and training topologies** that make classic ML survive 100k+ requests per second and terabyte-scale ID spaces under 20 ms — long before an LLM could ever finish prefill.

---

## The Problem It Solves

Calling a general-purpose LLM for every feed impression, ad click prediction, or card-swipe fraud check fails on both **unit economics** and **tail latency**. Running an unfactored deep neural network over millions of items fails for the exact same reason: compute grows linearly with catalog size.

Without production-grade classic ML architectures, teams hit predictable walls:

- **O(N) cross-encoder scoring:** Evaluating `(user, item)` jointly against 10 million catalog items per request turns a 15 ms SLA into seconds of GPU burn.
- **Embedding table OOMs:** Treating `user_id` or `ad_creative_id` with billions of rows like a dense MLP layer blows past single-GPU HBM once optimizer states double or triple memory.
- **Popularity-distorted retrieval:** Naive in-batch negatives train a Two-Tower encoder that silently suppresses viral hits (or warps tail scores) because batch frequency differs from uniform corpus frequency.
- **Python GIL and interpreter overhead in tabular scoring:** Wrapping an XGBoost model inside a FastAPI loop with per-row pandas DataFrames burns tens of milliseconds in serialization alone when compiled trees finish in microseconds.
- **Point-forecast blindness:** Predicting only a single mean demand number forces inventory and capacity systems to guess safety margins during promotional spikes or cold-start launches.

---

## Core Concepts

### Two-Tower Retrieval (Dual Encoders)

A **Two-Tower model** splits ranking into two independent neural encoders: a user tower `f(u)` and an item tower `g(i)`. Both project their inputs into the same `d`-dimensional vector space so relevance is simply a dot product `f(u) · g(i)` or cosine similarity.

Because the towers **only interact at the final dot product**, item embeddings can be precomputed offline, pushed into an ANN index, and queried in a few milliseconds at request time. As a backend engineer, treat this like a **materialized view joined on a single key**: you pay for expensive projection work asynchronously so the hot path only runs the user tower once per request.

```mermaid
flowchart LR
    subgraph Offline["Offline Batch / Streaming Path"]
        Items["Item Catalog + Metadata"] --> ItemTower["Item Tower g(i)"]
        ItemTower --> VecIdx["ANN Index (HNSW / ScaNN / IVF)"]
    end
    subgraph Online["Online Hot Path (Sub-20 ms)"]
        Req["User Request + Recent Context"] --> UserTower["User Tower f(u)"]
        UserTower --> Query["Dot Product / Cosine ANN Search"]
        VecIdx --> Query
        Query --> TopK["Top 500-2,000 Candidates"]
    end
```

![Diagram 1](./images/diagram-1.svg)


During training, scanning the full softmax denominator across 50 million items is intractable, so teams use **in-batch negatives**: every other item in a mini-batch of size `B` serves as a negative example for user `u`. Because popular items appear in batches far more often than niche items, importance sampling subtracts **`log(q_j)`** (the item's batch sampling probability) from each logit during training — the **logQ correction** — so serving-time dot products stay unbiased.

### Wide & Deep, DeepFM, and DLRM

Once Two-Tower retrieval narrows millions of items to hundreds, you can finally afford **early feature interaction** between user, item, and context features. Three canonical tabular/CTR architectures solve this:

| Architecture | How It Combines Features | Primary Strength | Typical Bottleneck |
|---|---|---|---|
| **Wide & Deep** | Linear model over manual cross-products (wide) + dense MLP over embeddings (deep) | Strong memorization of rare exact pairs plus generalization | Manual cross-product engineering does not scale |
| **DeepFM** | Replaces manual wide crosses with a Factorization Machine (FM) sharing embeddings with the MLP | Learns degree-2 interactions automatically without hand-tuning | Fixed at pairwise crosses; weaker on high-order signals |
| **DLRM / DCNv2** | Sparse categorical embedding tables + explicit dot-product or low-rank CrossNet layers + dense MLP | Built for massive high-cardinality ID tables and ad/CTR scale | All-to-all network collective and HBM/DRAM capacity |

Here is the hardware reality that surprises backend engineers coming from LLMs: LLMs are **compute-bound** (dense matmuls), whereas DLRM-style recommenders are **memory-capacity and memory-bandwidth bound**. A single `user_x_category` table with 500 million rows easily exceeds an 80 GB GPU once optimizer states are added.

Production frameworks therefore use **hybrid parallelism**: **model-parallel sparse embedding tables** sharded across GPUs (or tiered into CPU DRAM/NVMe SSD with hot-row HBM caches), connected via an **all-to-all collective** to **data-parallel dense MLPs** replicated on every GPU. Think of it as a sharded Redis cluster sitting in front of stateless Node.js workers, communicating inside a single training step.

```mermaid
flowchart TD
    Dense["Dense Features (price, age, ratios)"] --> BottomMLP0["Bottom MLP (Data Parallel - Replica 0)"]
    Dense --> BottomMLP1["Bottom MLP (Data Parallel - Replica 1)"]
    Sparse["High-Cardinality IDs (user_id, item_id, cross_id)"] --> Shard0["Embedding Tables Shard 0 (GPU 0 HBM)"]
    Sparse --> Shard1["Embedding Tables Shard 1 (GPU 1 HBM)"]
    Shard0 --> A2A["All-to-All Collective (Shuffle Rows to Owners)"]
    Shard1 --> A2A
    BottomMLP0 --> Inter["Feature Interaction (Dot / CrossNet)"]
    BottomMLP1 --> Inter
    A2A --> Inter
    Inter --> TopMLP["Top MLP + Sigmoid (Data Parallel)"]
```

![Diagram 2](./images/diagram-2.svg)


To shrink TB-scale tables without destroying recall, teams apply the **hash trick** (modulo/multi-hash collision buckets), **quotient-remainder (QR) compositional embeddings**, **row-wise Adagrad** (one scalar state per row instead of two full vectors in AdamW), and **FP16/INT8/INT4 post-training or QAT quantization**.

### Sequence and Session Recommenders

Static bag-of-IDs features flatten order: watching "baby crib" then "crib mattress" means something very different from watching them in reverse two months apart. **Sequence recommenders** treat a user's recent event log (`click`, `skip`, `dwell`, `cart`, timestamp delta) as an ordered token stream.

Architectures evolved from **GRU4Rec** (gated recurrent units) to **SASRec** (causal self-attention) to **HSTU-style generative transducers** (encoding item, action, and relative time gap together with fused attention kernels). Serving a 500-event sequence on every click looks expensive, so systems **cache incremental user KV/history states** and keep **LLM semantic understanding offline**: a strong LLM reads titles, transcripts, and images once on ingest, distills dense semantic vectors or discrete **semantic IDs** (e.g., RQ-VAE codes) into fast lookup tables, and the sub-20 ms recommender consumes those table rows as ordinary sparse features.

```mermaid
sequenceDiagram
    participant Ingest as Offline LLM / VLM Distiller
    participant Table as Fast Feature / Semantic Table
    participant API as Ranking Gateway (Node.js)
    participant Seq as Sequence Encoder (HSTU / SASRec)

    Ingest->>Table: Write distilled semantic IDs & vectors on item publish
    API->>Table: Batch MGET recent 128 action events + item semantic IDs
    Table-->>API: Cached sequence tensor (sub-3 ms)
    API->>Seq: Score 500 candidates (shared user prefix / KV cache)
    Seq-->>API: Calibrated CTR / dwell / skip logits
    Note over API,Seq: On timeout, fall back to cached Two-Tower + GBDT scores
```

![Diagram 3](./images/diagram-3.svg)


### GBDTs in Production (Sub-5 ms Tabular Scoring)

For dense, structured tabular data — fraud risk, credit underwriting, dynamic pricing, churn, ETA prediction — **gradient-boosted decision trees** (XGBoost, LightGBM, CatBoost) routinely match or beat deep nets with a fraction of the training cost and cleaner missing-value handling.

The trap is serving raw Python pickle objects. In production, teams compile trained forests into **Treelite**, **ONNX Runtime**, or standalone **C++ `if/else` codegen**, eliminating Python overhead and keeping hot tree nodes inside CPU L1/L2 cache. A 500-tree LightGBM ensemble typically evaluates a single request in tens of microseconds to a couple of milliseconds (exact latency varies with tree depth, batch size, and CPU cache pressure).

### Time-Series Forecasting & Anomaly Detection

Forecasting inventory demand, cloud spend, or traffic spikes requires **temporal feature engineering** (lags like `t-1`, `t-7`, `t-28`, rolling means/stddevs, calendar holidays, promo flags) and **probabilistic quantile outputs** (P10 / P50 / P90 via pinball loss) rather than a lone point estimate. New stores or newly listed SKUs hit **cold-start**, solved with **hierarchical reconciliation** (borrowing category/region seasonality priors until SKU history accumulates).

For streaming anomaly detection — catching payment outages or bot bursts within seconds — batch retraining cannot track sudden regime shifts. Systems pair lightweight online baselines (EWMA, STL seasonal-trend decomposition, streaming Isolation Forest / robust z-scores over Kafka windows) with **drift monitors** that distinguish a real outage from a planned flash sale or holiday reset.

```mermaid
flowchart LR
    Stream["Kafka Metrics / Orders Stream"] --> Flink["Windowed Aggregator (lags, EWMA, seasonality)"]
    Flink --> Model["Quantile Forecaster (P10 / P50 / P90)"]
    Model --> Recon["Hierarchical Reconciliation (SKU -> Store -> Region)"]
    Recon --> Alert["Anomaly Gate (residual outside P10-P90 + promo suppression)"]
    Alert --> Ops["Auto-Scaling / Fraud Hold / Inventory Order"]
```

![Diagram 4](./images/diagram-4.svg)


---

## How It Works (Step by Step)

Here is how a single personalized recommendation request flows through a hybrid classic-ML stack:

1. **Context extraction:** The API gateway reads the user ID, device/geo, and last `N` session interactions (sub-2 ms Redis fetch).
2. **User-tower inference:** The online user tower emits a normalized `d`-dim vector (e.g., `d=128`). Item embeddings already live in the ANN index, updated on a 5-minute to hourly cadence.
3. **ANN candidate retrieval:** Multiple shards return the top 500–2,000 item IDs by dot product, merged with lexical/freshness generators (covered in Chapter 03).
4. **Sparse + dense hydration:** A feature service runs batched `MGET`s for dense counters, categorical IDs, and pre-distilled LLM semantic IDs.
5. **Cross-feature scoring:** A DLRM/DCNv2 or sequence ranker scores the narrowed candidates on GPU (micro-batched across concurrent requests for throughput) or a compiled GBDT scores fraud/tabular rules on CPU.
6. **Freshness & fallback guard:** If the heavy ranker breaches its deadline budget, a circuit breaker immediately falls back to the cached Two-Tower dot-product order or a fast Treelite/GBDT baseline.

---

## Hands-On Example

This self-contained **Python 3.9+** script (standard library only) demonstrates two core production calculations: (1) Two-Tower **in-batch negative logits with `logQ` sampling-bias correction**, and (2) **DLRM sparse embedding-table HBM sizing** across optimizers and precisions.

```python
# Two-tower logQ bias correction and DLRM embedding-table VRAM calculator (Python 3.9+ stdlib)
import math
from typing import Dict, List, Tuple

dot = lambda a, b: sum(x * y for x, y in zip(a, b))

def in_batch_logits(users: List[List[float]], items: List[List[float]], q: List[float], temp: float = 0.2, logq: bool = True) -> List[List[float]]:
    return [[dot(u, v) / temp - (math.log(max(p, 1e-12)) if logq else 0.0) for v, p in zip(items, q)] for u in users]

def softmax_ce(logits: List[List[float]]) -> float:
    return sum(-math.log(math.exp(r[i] - max(r)) / sum(math.exp(x - max(r)) for x in r)) for i, r in enumerate(logits)) / len(logits)

def emb_memory(tables: List[Tuple[str, int, int]], b: int, opt_mult: float, hbm: float = 80.0, reserve: float = 20.0) -> Dict[str, object]:
    w_gib = sum(rows * dim * b for _, rows, dim in tables) / (1024 ** 3)
    tot_gib = w_gib * (1.0 + opt_mult)
    usable = hbm - reserve
    return {"weights_gb": w_gib, "training_gb": tot_gib, "min_gpus_train": math.ceil(tot_gib / usable), "min_gpus_serve": math.ceil(w_gib / usable)}

users = [[0.9, 0.4, 0.1], [0.1, 0.9, 0.4], [0.4, 0.1, 0.9]]
items = [[0.88, 0.45, 0.12], [0.15, 0.92, 0.36], [0.42, 0.15, 0.89]]
sample_probs = [0.50, 0.08, 0.01]  # Item 0 is viral (50x more likely in a batch than item 2)
raw = in_batch_logits(users, items, sample_probs, logq=False)
corr = in_batch_logits(users, items, sample_probs, logq=True)

print("=== Two-Tower In-Batch Logits (row=user, col=item) ===")
print("Raw in-batch logits (ignores item sampling probability q_i):")
for i, r in enumerate(raw):
    print(f"  u{i}: {[round(x, 2) for x in r]}")
print(f"  batch loss (raw): {softmax_ce(raw):.4f}")
print("logQ-corrected logits (subtracts log(p_i) during training):")
for i, r in enumerate(corr):
    print(f"  u{i}: {[round(x, 2) for x in r]}")
print(f"  batch loss (logQ): {softmax_ce(corr):.4f}")

tables = [("user_id", 200_000_000, 64), ("item_id", 50_000_000, 64), ("user_x_category", 500_000_000, 32), ("ad_creative_id", 100_000_000, 128)]
print("\n=== DLRM Sparse Table Memory (80 GB HBM GPU, 20 GB reserved for dense/activations) ===")
for label, b, opt in [("FP32 + AdamW (2 states)", 4, 2.0), ("FP32 + Adagrad (1 state)", 4, 1.0), ("FP16 + Row-wise Adagrad (~0.03x)", 2, 0.03), ("INT8 Serving Only", 1, 0.0)]:
    res = emb_memory(tables, b, opt)
    print(f"  {label:34s} | weights={res['weights_gb']:6.1f} GiB | total={res['training_gb']:6.1f} GiB | min_GPUs(train)={res['min_gpus_train']:2d} | min_GPUs(serve)={res['min_gpus_serve']:2d}")
```

Verified output (`python3`):

```text
=== Two-Tower In-Batch Logits (row=user, col=item) ===
Raw in-batch logits (ignores item sampling probability q_i):
  u0: [4.92, 2.7, 2.63]
  u1: [2.71, 4.94, 2.67]
  u2: [2.52, 2.38, 4.92]
  batch loss (raw): 0.1796
logQ-corrected logits (subtracts log(p_i) during training):
  u0: [5.61, 5.22, 7.24]
  u1: [3.4, 7.46, 7.27]
  u2: [3.22, 4.91, 9.53]
  batch loss (logQ): 0.8450

=== DLRM Sparse Table Memory (80 GB HBM GPU, 20 GB reserved for dense/activations) ===
  FP32 + AdamW (2 states)            | weights= 166.9 GiB | total= 500.7 GiB | min_GPUs(train)= 9 | min_GPUs(serve)= 3
  FP32 + Adagrad (1 state)           | weights= 166.9 GiB | total= 333.8 GiB | min_GPUs(train)= 6 | min_GPUs(serve)= 3
  FP16 + Row-wise Adagrad (~0.03x)   | weights=  83.4 GiB | total=  85.9 GiB | min_GPUs(train)= 2 | min_GPUs(serve)= 2
  INT8 Serving Only                  | weights=  41.7 GiB | total=  41.7 GiB | min_GPUs(train)= 1 | min_GPUs(serve)= 1
```

- **Why `logQ` raises batch loss from `0.1796` to `0.8450`:** Subtracting `log(0.01) = -4.605` boosts the negative logit of rare item `i2` from `2.63` to `7.24` inside row `u0`, telling SGD not to rely on rarity to distinguish pairs. Without it, the learned encoder shifts by `-log(q_i)` and systematically penalizes popular items at serving time.
- **Note on units:** The script uses `1024^3` (GiB) and reserves `20 GiB` per 80-GB-class GPU for dense layers, gradients, and activations (actual usable HBM varies slightly by vendor SKU and NCCL buffers).
- **Optimizer dominance:** Moving from `FP32 + AdamW` to `FP16 + Row-wise Adagrad` cuts the training cluster minimum from **9 GPUs down to 2**, and INT8 quantization lets the entire serving table fit on **1 GPU**. (In practice, teams add extra replicas for QPS and failover headroom, not just minimum memory.)

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **TorchRec / FBGEMM** | Distributed RecSys framework | Productionized hybrid model/data parallelism, dynamic embedding sharding, and fused quantized embedding-bag kernels |
| **NVIDIA Merlin HugeCTR** | GPU recommender engine | High-throughput sparse embedding caches (HBM -> CPU -> NVMe) tuned for click-through-rate training and inference |
| **HSTU / Meta-style Transducers** | Sequence recommender | Unifies action types, item IDs, and time gaps into streaming self-attention with lower overhead than vanilla Transformers |
| **Treelite + Triton / ONNX Runtime** | GBDT compilation & serving | Compiles XGBoost/LightGBM/CatBoost forests to native C shared libraries or graph runtimes for sub-5 ms CPU scoring |
| **Nixtla StatsForecast / Chronos-class hybrids** | Forecasting stack | Combines fast statistical baselines (ARIMA/ETS/LightGBM) with foundation time-series priors for cold-start SKUs |

**Important nuance:** Large-scale recommender teams rarely run a single architecture end to end. A mature feed pairs **Two-Tower + lexical retrieval** (hundreds of millions -> thousands) with a **sequence/DLRM ranker** (thousands -> dozens) and **compiled GBDTs** for trust/safety, fraud gating, and calibration — while keeping LLMs strictly offline for metadata enrichment and semantic ID distillation.

### Practical Meaning for Node.js Backend Engineers

Your Node.js/TypeScript service should **never execute model math on the event loop**. Treat compiled GBDT sidecars (Treelite/ONNX over Unix domain socket or gRPC) and GPU scoring clusters like external databases: enforce strict `AbortSignal` deadlines, batch concurrent lookups, and degrade gracefully to deterministic rules.

```typescript
// Illustrative Node.js 22+ scoring gateway with strict timeout & rule fallback (not runnable without sidecar)
interface FraudFeatures { amountCents: number; txCount1h: number; newDevice: boolean; }
interface ScoreResult { risk: number; source: "gbdt-sidecar" | "fallback-rule"; latencyMs: number; }

async function scoreFraud(feat: FraudFeatures, sidecarUrl: string): Promise<ScoreResult> {
  const start = performance.now();
  try {
    const res = await fetch(`${sidecarUrl}/score`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(feat),
      signal: AbortSignal.timeout(8), // 8 ms hard cap inside a 50 ms checkout budget
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as { risk: number };
    return { risk: data.risk, source: "gbdt-sidecar", latencyMs: performance.now() - start };
  } catch {
    // Fail-safe deterministic heuristic prevents checkout outages if the ML sidecar stalls
    const fallbackRisk = feat.newDevice && feat.amountCents > 50_000 ? 0.85 : feat.txCount1h > 10 ? 0.7 : 0.1;
    return { risk: fallbackRisk, source: "fallback-rule", latencyMs: performance.now() - start };
  }
}
```

- **Tight `AbortSignal.timeout(8)`:** Prevents slow ML retries from saturating your Node.js HTTP keep-alive pool and triggering checkout timeouts.
- **Explicit `source` tagging:** Emit `gbdt-sidecar` vs `fallback-rule` to metrics so dashboards catch silent fallbacks immediately.
- **No dynamic schema churn:** Validate feature payloads with fixed field ordering before hitting Treelite/ONNX, because silent column permutation ruins predictions without throwing an error.

---

## Trade-offs and When NOT to Use It

| Decision | Use It When | Skip It When |
|---|---|---|
| **Two-Tower Retrieval** | Catalog > 50k items and strict sub-30 ms latency | Small catalog (< 10k) where exact scoring or SQL filters suffice |
| **DLRM / DeepFM** | Massive sparse ID spaces (10M+ IDs) and high impression volume | Low-data B2B tabular problems (< 100k rows) — GBDTs win decisively |
| **Sequence Models (HSTU/SASRec)** | User intent shifts rapidly inside a session (video, feeds, e-commerce) | Slow-moving domains (insurance renewal) where aggregated windows suffice |
| **Online LLM Scoring** | Rare, high-value, cold-start reasoning (hundreds of calls/min) | High-QPS feeds or fraud gating where p99 and cost explode |

Do **not** shard a 2 GB embedding table across 8 GPUs with all-to-all networking. Collective communication latency will dominate your step time when the whole table fits comfortably on one GPU with FP16.

---

## Failure Modes and Debugging

- **Index staleness / disappearing new items (Two-Tower):** Newly published items miss the hourly item-tower batch rebuild and get zero impressions. *Diagnose:* compare catalog publish timestamp vs ANN index commit version. *Fix:* run an incremental streaming upsert queue for fresh items or attach a dedicated fresh-item explore bucket.
- **Embedding-table skew / hot-shard stragglers (DLRM):** One GPU hosting the giant `user_id` table finishes lookup 4x slower than peers, stalling the all-to-all barrier. *Diagnose:* profile per-rank NCCL wait time. *Fix:* split hot tables across multiple shards (table-column or row-wise sharding) and enable planner-driven cost balancing.
- **Collapsed retrieval diversity:** Without `logQ` correction or temperature tuning, either mega-popular items swamp every query or niche garbage floods retrieval. *Diagnose:* plot impression Gini coefficient and logQ-adjusted vs raw score distributions across popularity deciles.
- **Silent feature-order mismatch (Treelite/ONNX):** Deploying a retrained GBDT with one added column shifts subsequent indices, returning valid floats that mean nonsense. *Diagnose:* embed a SHA-256 schema fingerprint inside model metadata and fail startup on mismatch.
- **Anomaly-detector storm on planned events:** Black Friday traffic triggers thousands of false P90 breaches. *Diagnose:* overlay alert timestamps on marketing/release calendars. *Fix:* include explicit `is_promo` / `is_holiday` exogenous features and hierarchical baseline damping.

---

## Common Misconceptions

**"Deep learning replaced GBDTs everywhere."**
Wrong. On structured, dense, medium-sized tabular datasets (fraud, underwriting, pricing, churn), LightGBM/XGBoost/CatBoost remain faster to train, simpler to debug, cheaper to serve at sub-5 ms, and routinely equal or stronger in AUC/log-loss.

**"Two-Tower models can capture fine-grained user-item interaction."**
Wrong by geometry. Compressing a user's entire history and an item's rich attributes into a single vector dot product is an information bottleneck. Two-Tower maximizes *recall* in candidate generation; cross-feature DLRM/sequence rankers recover fine-grained interactions downstream.

**"Calling an LLM in real time gives better recommendations than classic ML."**
Rarely at scale. LLMs lack memorized collaborative-filtering statistics across billions of user-item pairs and cost orders of magnitude more per impression. The winning pattern is **distilling LLM semantics offline** into fast IDs/vectors consumed by Two-Tower, sequence, and DLRM models.

**"INT8 quantizing embeddings requires retraining the entire stack from scratch."**
Usually false for serving. Post-training row-wise INT8 quantization (storing a tiny scale and zero-point per row) often cuts serving VRAM by ~4x with minimal AUC drop, though you should always validate offline calibration and run an online A/B shadow test.

---

## Choosing Two-Tower vs DLRM vs GBDT vs Sequence Models

1. **How big is the candidate set you must score per request?**
   - Over ~50,000 items -> **Two-Tower** (decoupled offline indexing + ANN).
   - Already narrowed to ~100–2,000 candidates -> **DLRM**, **sequence encoder**, or **GBDT**.
2. **What dominates your input signal?**
   - High-cardinality sparse IDs with billions of interactions -> **DLRM / DeepFM / DCNv2**.
   - Ordered intra-session behavior (clicks, skips, dwell gaps) -> **SASRec / GRU / HSTU-style sequence model**.
   - Dense numerical/tabular business features (balances, counts, ratios) -> **GBDT** compiled to Treelite/ONNX.
3. **Do you need an LLM in the loop?**
   - Cold-start text/image/video understanding -> run the **LLM offline once per item**, store semantic vectors/IDs, and serve via classic ML.
   - Zero-shot conversational explanation for top-5 results -> optional online LLM on the final tiny slate only.

---

## Interview Tips

Interviewers ask: *"Design a TikTok/Amazon recommendation engine at 100k QPS and 500M items — why not just use one big Transformer or GPT?"*

- **Open with the latency-cardinality wall:** Explicitly separate *candidate generation* (Two-Tower, `O(log N)` ANN) from *heavy ranking* (DLRM/sequence, `O(K)` with `K≈500`) and *tabular gating* (compiled GBDTs).
- **Drop the two differentiators:** Mention **logQ correction** for in-batch negative bias in Two-Tower, and **hybrid parallelism** (model-parallel sparse tables + all-to-all + data-parallel dense MLP) for TB-scale DLRM embeddings.
- **Anchor memory math out loud:** `100M rows * 64 dims * 4 bytes = 25.6 GB` for weights alone — times 3 for AdamW (`~77 GB`). That proves instantly why you know systems, not just Keras calls.
- **Address LLMs pragmatically:** Place LLMs in an *offline distillation lane* (semantic IDs / dense priors) and mention graceful fallbacks when online GPUs hiccup.

---

## Exercises

1. **Easy:** Your company has 8,000 B2B SKUs and 50 QPS. Would you build a Two-Tower ANN cluster or score all eligible SKUs directly with a GBDT/lightweight linear ranker? Justify with latency and operational cost.
   <details><summary>Answer</summary>
   Skip Two-Tower and ANN infrastructure. Filtering by tenant/category eligibility reduces 8,000 SKUs to a few hundred or low thousands, which a compiled Treelite/ONNX GBDT or vectorized dot-product matrix scores directly in a few milliseconds without index staleness, sync pipelines, or logQ tuning.
   </details>

2. **Medium:** Using the sizing formula from the hands-on script, calculate the minimum number of 80-GiB GPUs (reserving 20 GiB for dense/activations) to train a single `user_id` table of `1,000,000,000` rows at dimension `128` using **FP32 + Adagrad** (1 optimizer state).
   <details><summary>Answer</summary>
   Weights = `1e9 * 128 * 4 bytes = 512,000,000,000 bytes ≈ 476.84 GiB`. Adagrad adds 1 state (`+1.0x`), so total = `~953.67 GiB`. With `60 GiB` usable HBM per GPU, `ceil(953.67 / 60) = 16 GPUs` minimum (before accounting for replica headroom, hot-shard skew, or quotient-remainder compression).
   </details>

3. **Medium:** Your Two-Tower model looks amazing offline (high batch accuracy), yet online it under-serves top-selling products and recommends weird niche items. Which training detail did you likely omit, and what sign does the fix use?
   <details><summary>Answer</summary>
   You likely omitted **logQ sampling-bias correction** for in-batch negatives. Because popular items appear frequently as negatives, the model learns to subtract `log(q_j)` internally unless you explicitly compute `logit_corrected = raw_logit - math.log(q_j)` during training (subtracting the negative log, i.e., dividing `exp(logit)` by sampling probability `q_j`).
   </details>

4. **Hard:** Design a hybrid architecture to incorporate a multimodal LLM into a 15 ms video feed ranker so brand-new uploaded videos (zero clicks) get fair distribution immediately without adding LLM latency to serving.
   <details><summary>Answer</summary>
   Trigger an async ingestion job on video upload: sample keyframes + transcript, pass through a VLM/LLM to generate dense content embeddings and discrete semantic IDs (e.g., RQ-VAE codes + category tags), and store them in the fast feature/semantic table alongside an immediate streaming upsert into the fresh-item ANN index. The online Two-Tower/sequence ranker consumes these precomputed vectors/IDs via ordinary `MGET` lookups (sub-3 ms), bridging cold-start items until collaborative interaction signals accumulate.
   </details>

---

## Key Takeaways

- **Decouple retrieval from interaction:** Two-Tower encoders trade early cross-features for `O(log N)` offline-indexed ANN recall; cross-feature DLRM/sequence nets recover accuracy on the narrowed shortlist.
- **Correct in-batch negative bias:** Always apply **`logQ` correction** (`logit - log(q_j)`) when item batch frequency deviates from uniform corpus frequency.
- **DLRM is memory-bound, not FLOP-bound:** Shard sparse embedding tables **model-parallel** (and quantize or use row-wise Adagrad) while replicating dense MLPs **data-parallel** across an all-to-all collective.
- **Distill LLMs offline:** Extract semantic embeddings and discrete IDs asynchronously on publish; feed them to classic sub-20 ms rankers as ordinary lookup features.
- **Compile tabular GBDTs:** Export XGBoost, LightGBM, and CatBoost to **Treelite, ONNX Runtime, or C++** for predictable sub-5 ms scoring, and enforce schema fingerprints on load.
- **Forecast distributions, not means:** Quantile outputs (P10/P50/P90), hierarchical cold-start priors, and exogenous promo flags make time-series alerts actionable instead of noisy.

---

## Learning Resources

### YouTube (Search Terms)
- `Two Tower recommendation system logQ correction Google`
- `DLRM TorchRec hybrid parallelism embedding tables Meta`
- `HSTU generative recommenders Actions Speak Louder than Words`
- `Treelite XGBoost sub millisecond production serving`

### Books & Courses
- *Designing Machine Learning Systems* — Chip Huyen (model serving, tabular vs deep, drift)
- *Machine Learning System Design Interview* — Ali Aminian & Alex Xu (Two-Tower, feeds, ads, fraud)
- *Practical Recommender Systems* — Kim Falk (foundations of collaborative + hybrid pipelines)

### Articles
- Yi et al. (2019), *"Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations"* (YouTube / Google)
- Naumov et al. (2019), *"Deep Learning Recommendation Model for Personalization and Recommendation Systems"* (Meta DLRM)
- Zhai et al. (2024), *"Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations"* (HSTU)

---

[Next: Feature Stores & Point-in-Time Correctness →](../02-feature-stores-and-point-in-time-correctness/README.md) | [Back to 03 - Classic ML & Data Platforms Index](../README.md)
