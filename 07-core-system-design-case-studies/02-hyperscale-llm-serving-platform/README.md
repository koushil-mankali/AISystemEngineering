# Hyperscale LLM Serving Platform

> **Track:** P0 — Core Architect | **Estimated Time:** 2 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01-01 - Disaggregated Prefill-Decode Architecture](../../01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md), [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md), [01-03 - Production Quantization & Multi-LoRA](../../01-distributed-inference-and-serving/03-production-quantization-and-multi-lora/README.md), [01-04 - Speculative Decoding & Parallel Drafting](../../01-distributed-inference-and-serving/04-speculative-decoding-and-parallel-drafting/README.md), [04-02 - Autoscaling, Cold Starts & Multi-Region Fleets](../../04-fleet-ops-reliability-and-finops/02-autoscaling-cold-starts-and-multi-region-fleets/README.md), [04-03 - Multi-Tenant Metering, Fairness & AI FinOps](../../04-fleet-ops-reliability-and-finops/03-multi-tenant-metering-fairness-and-ai-finops/README.md)

---

## 1. Problem Statement & Requirements

Running one vLLM container behind Nginx is easy until a 32k-token RAG request stalls 60 streaming chat users in the same continuous batch, one whale customer drains your GPU quota, and 500 tenant fine-tunes blow past VRAM budgets.

This blueprint designs a **multi-model, multi-tenant LLM inference platform** (OpenRouter / Bedrock / dedicated vLLM-fleet class) serving **50,000 RPS peak** across 20 open-weight models and 500 LoRA adapters—with disaggregated prefill-decode (P/D), tiered KV pooling, FP8/FP4 quantization, adaptive speculative decoding, noisy-neighbor fairness, double-entry billing, and multi-region failover. For single-node sampling and prompt caching fundamentals, see [Inference and Sampling](../../../AIEngineering/01-ml-foundations/12-inference-and-sampling/README.md), [Prompt Caching and Batch](../../../AIEngineering/02-working-with-llms/17-prompt-caching-and-batch/README.md), and [Gateways, Routing, and Fallbacks](../../../AIEngineering/07-production/02-gateways-routing-fallbacks/README.md).

### Functional Requirements

- **Unified OpenAI-compatible API:** Support streaming SSE chat/completions, tool calling, structured JSON outputs, model aliases, and explicit tenant LoRA adapter selection (`model: "llama70b:lora/acme-legal-v4"`).
- **Tiered traffic classes:** Separate **Interactive** (strict TTFT/TPOT latency SLO), **Standard** (cost-optimized throughput), and **Batch/Async** (spot-backed 24-hour completion SLA) workloads.
- **Cross-request KV prefix reuse:** Share immutable system prompts, tool schemas, and RAG prefixes safely *within tenant isolation boundaries* across nodes without recomputing attention.
- **Exact usage metering & hard spend caps:** Track cached vs uncached input tokens, output tokens, speculative drafts, and LoRA surcharge via an immutable double-entry ledger supporting real-time prepaid holds.
- **Regional routing & automatic failover:** Drain unhealthy AZs/regions and spill spot evictions onto on-demand or partner upstream APIs without dropping active streams where preventable.

### Non-Functional Requirements & SLOs

| Tier | Traffic Share | TTFT P95 | TPOT (Inter-Token) P95 | Availability |
|---|---|---|---|---|
| Interactive (low-batch + spec decode) | 20% | **< 250 ms** (short prompt) | **< 20 ms/tok** (50+ tok/s) | **99.99%** multi-region |
| Standard (high-batch P/D) | 65% | **< 700 ms** | **< 45 ms/tok** (22+ tok/s) | **99.95%** regional |
| Batch / Async (spot queue) | 15% | N/A (queued) | Best-effort | **99.9%** / 24h SLA |

*Scale targets:* **50,000 RPS peak**, **20 open-weight models** (7B–8B, 32B–70B, frontier MoE ~671B class), **500 tenant LoRA adapters**, **~100 TB warm KV prefix pool**.

### AI-Specific Constraints

- **Compute vs bandwidth bifurcation:** Prefill is **compute-bound** (FLOPs saturate Tensor Cores); decode is **memory-bandwidth-bound** (reading weights + KV cache for every token). Co-locating them causes head-of-line interference.
- **Stochastic request lengths:** A single `max_tokens=16384` reasoning request holds a KV slab 80× longer than a 200-token summary, requiring preemption-safe KV offload rather than naive HTTP concurrency limits.
- **Non-deterministic exact billing:** Stream disconnects, retries, and provider fallbacks must never double-charge tenants or silently leak free GPU cycles.
- **Numerical quality floor:** FP8/FP4 quantization and aggressive speculative drafting cannot violate per-model eval gates (tool-call schema validity, perplexity drift, refusal accuracy).

---

## 2. Back-of-the-Envelope Estimation

Run this self-contained Python 3.9+ script to size prefill vs decode GPUs, RDMA KV transfer bandwidth, LoRA memory footprint, and double-entry ledger write QPS. All throughput figures, KV precisions, and hourly GPU rates are **illustrative placeholder inputs** (actual numbers vary widely across GPU generations, TP/PP topologies, and cloud contracts in December 2026).

```python
# Run with: python3 -c "..."
import math
peak_rps = 50_000
# Illustrative FP8 KV bytes/token:
# 8B GQA (32L, 8 KV heads, d=128): 2*32*8*128*1B = 65,536 B (64 KiB)
# 70B GQA (80L, 8 KV heads, d=128): 2*80*8*128*1B = 163,840 B (160 KiB)
# Frontier MoE MLA-style (61L, latent 512 + rope 64, 1B FP8): 61*576*1B = 35,136 B (~34.3 KiB)
kv_8b = 2 * 32 * 8 * 128
kv_70b = 2 * 80 * 8 * 128
kv_mla = 61 * (512 + 64)
tiers = [
    ("Small-8B",     0.55, 1200, 200, kv_8b,  220_000, 14_000, 3.00),
    ("Medium-70B",   0.35, 2500, 400, kv_70b,  65_000,  3_200, 4.50),
    ("Frontier-MoE", 0.10, 4000, 600, kv_mla,  45_000,  2_400, 6.00),
]
hit_rate, headroom = 0.60, 1.25
tot_raw = tot_unc = tot_out = tot_kv_gbs = cost_hr = 0.0
tot_p = tot_d = 0
for name, share, in_t, out_t, kv_b, p_tps, d_tps, usd_hr in tiers:
    rps = peak_rps * share
    raw_in = rps * in_t
    unc = raw_in * (1 - hit_rate)
    out = rps * out_t
    p_gpus = math.ceil(unc / p_tps * headroom)
    d_gpus = math.ceil(out / d_tps * headroom)
    kv_gbs = (unc * kv_b) / 1e9  # decimal GB/s
    tot_raw += raw_in; tot_unc += unc; tot_out += out
    tot_p += p_gpus; tot_d += d_gpus; tot_kv_gbs += kv_gbs
    cost_hr += (p_gpus + d_gpus) * usd_hr
    print(f"{name:12s} | RPS={rps:6,.0f} | RawIn={raw_in/1e6:5.2f}M/s | Uncached={unc/1e6:5.2f}M/s | Out={out/1e6:4.2f}M/s | P={p_gpus:3d} | D={d_gpus:4d} | KV={kv_gbs:7.1f} GB/s")
d_m, kv_d, d_ff, layers, r = 8192, 1024, 28672, 80, 32
lora_mb = (layers * r * ((d_m+d_m)*2 + (d_m+kv_d)*2 + (d_m+d_ff)*2 + (d_ff+d_m)) * 2) / 1e6
print(f"TOTAL        | RPS={peak_rps:6,} | RawIn={tot_raw/1e6:5.2f}M/s | Uncached={tot_unc/1e6:5.2f}M/s | Out={tot_out/1e6:4.2f}M/s | P={tot_p:3d} | D={tot_d:4d} | TotalGPUs={tot_p+tot_d:,}")
print(f"RDMA P->D uncached KV: {tot_kv_gbs:,.1f} GB/s ({tot_kv_gbs*8:,.0f} Gbps) | Avg/P-GPU: {tot_kv_gbs/tot_p:.2f} GB/s")
print(f"70B LoRA r=32 all-linear BF16: {lora_mb:.1f} MB/adapter | 500 adapters = {lora_mb*500/1000:.1f} GB")
print(f"100 TB warm KV pool in 80GB GPUs (40 GB allocable KV/GPU): {math.ceil(100_000/40):,} GPUs")
print(f"Illustrative 100% on-demand peak: ${cost_hr:,.0f}/hr | Ledger events @4x RPS: {peak_rps*4:,}/s")
```

Actual output from Python 3.9.6:

```text
Small-8B     | RPS=27,500 | RawIn=33.00M/s | Uncached=13.20M/s | Out=5.50M/s | P= 76 | D= 492 | KV=  865.1 GB/s
Medium-70B   | RPS=17,500 | RawIn=43.75M/s | Uncached=17.50M/s | Out=7.00M/s | P=337 | D=2735 | KV= 2867.2 GB/s
Frontier-MoE | RPS= 5,000 | RawIn=20.00M/s | Uncached= 8.00M/s | Out=3.00M/s | P=223 | D=1563 | KV=  281.1 GB/s
TOTAL        | RPS=50,000 | RawIn=96.75M/s | Uncached=38.70M/s | Out=15.50M/s | P=636 | D=4790 | TotalGPUs=5,426
RDMA P->D uncached KV: 4,013.4 GB/s (32,107 Gbps) | Avg/P-GPU: 6.31 GB/s
70B LoRA r=32 all-linear BF16: 828.4 MB/adapter | 500 adapters = 414.2 GB
100 TB warm KV pool in 80GB GPUs (40 GB allocable KV/GPU): 2,500 GPUs
Illustrative 100% on-demand peak: $26,244/hr | Ledger events @4x RPS: 200,000/s
```

Key architectural takeaways directly from the math:

- **Prefix caching saves ~950+ prefill GPUs:** Without the 60% KV hit rate, raw uncached input leaps from 38.7M to 96.75M tok/s (~2.5× larger P-pool). Retaining **100 TB of warm KV** directly in HBM would waste ~2,500 GPUs; offloading to Host DRAM + NVMe (LMCache/Mooncake style) saves orders of magnitude in capex.
- **RDMA P→D transfer is very manageable per GPU:** Moving 4.0 TB/s across 636 prefill GPUs averages only **6.31 GB/s per GPU**—well inside a single 400 Gbps (50 GB/s) InfiniBand/RoCE NIC.
- **500 LoRA adapters cannot stay pinned in GPU HBM:** All-linear rank-32 BF16 adapters on a 70B model weigh **828.4 MB each (414.2 GB total)**, forcing a CPU-DRAM pinned LoRA slab cache with on-demand async PCIe prefetch into hot GPU slots.
- **Double-entry billing hits 200,000 ledger writes/s:** Synchronous OLTP Postgres inserts on the hot path will lock-convoy immediately; reserve/hold state must sit in Redis/TigerBeetle-class memory shards with async Kafka settlement.

---

## 3. Interface / API Design

Keep the external contract OpenAI-compatible so SDK adoption is zero-friction, while adding explicit routing, idempotency, and priority headers in the Node.js/TypeScript edge gateway.

```typescript
// POST /v1/chat/completions (Node.js/Fastify edge gateway contract)
export interface InferenceRequestHeaders {
  authorization: string;                 // Bearer API key -> tenantId, projectId, spendTier
  "idempotency-key"?: string;            // Safe client retry without double-billing
  "x-service-tier"?: "interactive" | "standard" | "batch";
  "x-kv-namespace"?: string;             // Defaults to tenantId; prevents cross-tenant cache sharing
  "x-max-cost-microusd"?: string;        // Per-request budget ceiling before prefill starts
  "x-region-pin"?: "us" | "eu" | "any";  // Data residency enforcement
}

export interface ChatCompletionRequest {
  model: string; // e.g., "llama-3.3-70b-fp8" or "llama-3.3-70b:lora/acme-legal-v4"
  messages: Array<{ role: "system" | "user" | "assistant" | "tool"; content: string }>;
  max_tokens?: number;
  stream?: boolean;
  temperature?: number;
  response_format?: { type: "json_schema"; json_schema: Record<string, unknown> };
  prompt_cache_key?: string; // Optional sticky hint folded into KV-aware router key
}

export interface UsageAccountingChunk {
  prompt_tokens: number;
  cached_prompt_tokens: number;  // Billed at discounted cache-read rate
  completion_tokens: number;
  spec_accepted_tokens?: number; // Internal observability metric
  lora_adapter_id?: string;
  region: string;
  ledger_tx_id: string;
}
```

- **Why `x-kv-namespace` defaults strictly to `tenantId`:** Sharing prefix KV blocks across different customers creates subtle side-channel timing attacks (probing whether another tenant already loaded a sensitive document prefix).
- **Why `x-max-cost-microusd` is checked pre-dispatch:** Before allocating a single GPU slot, the gateway computes `worstCaseHold = (estInputTok * priceIn + maxTokens * priceOut)` and rejects unfunded requests in <2 ms via Redis Lua—never mid-generation.

---

## 4. Data Model

Control-plane state splits cleanly between **strong-consistency billing/metadata** and **high-throughput telemetry + KV block directory**.

```mermaid
erDiagram
    TENANT_ACCOUNT ||--o{ API_KEY : issues
    TENANT_ACCOUNT ||--o{ LORA_ADAPTER : owns
    TENANT_ACCOUNT ||--o{ LEDGER_ENTRY : posts
    MODEL_DEPLOYMENT ||--o{ KV_BLOCK_META : indexes
    LEDGER_ENTRY }o--|| INFERENCE_TX : settles
    TENANT_ACCOUNT {
        uuid tenant_id PK
        bigint balance_microusd
        bigint active_hold_microusd
        int drr_weight
        text residency_policy
    }
    LORA_ADAPTER {
        uuid adapter_id PK
        uuid tenant_id FK
        text base_model_id
        int rank
        text s3_safetensors_uri
        text tier "hot | warm_dram | cold_s3"
    }
    INFERENCE_TX {
        uuid tx_id PK
        uuid tenant_id FK
        text idempotency_key UK
        text model_id
        text state "HELD | STREAMING | SETTLED | VOIDED"
        int cached_tok
        int uncached_tok
        int output_tok
    }
    LEDGER_ENTRY {
        bigint entry_seq PK
        uuid tx_id FK
        text account_code "tenant_prepaid | rev_inference | gpu_cogs | refund"
        bigint debit_microusd
        bigint credit_microusd
        timestamptz created_at
    }
    KV_BLOCK_META {
        bytea block_hash PK "sha256(tenant_ns, model_ver, token_chunk)"
        text storage_tier "hbm | dram | nvme"
        text node_id
        int ref_count
        bigint last_access_ms
    }
```

![Diagram 1](./images/diagram-1.svg)


- **Double-entry invariant:** Every settled `INFERENCE_TX` creates balanced entries where `SUM(debit_microusd) == SUM(credit_microusd)`. Discrepancies trigger automated reconciliation halts rather than silent invoice drift.
- **KV directory key:** Block hashes include `(tenant_ns, model_ver, lora_id_if_non_zero, parent_block_hash, token_ids[0..15])`—chaining hashes just like a Merkle/prefix tree so identical token suffixes under *different* system prompts never collide!
- **Cold analytics (ClickHouse / Iceberg):** Per-token TPOT, TTFT, speculative accept rate, and cache hit ratio stream asynchronously over Kafka into partitioned ClickHouse tables for FinOps margin attribution per tenant and per GPU SKU.

---

## 5. High-Level Architecture

The data plane decouples edge admission (TypeScript/Envoy), **KV-aware cluster routing**, specialized **Prefill (P) and Decode (D) pools**, a **hierarchical RDMA KV cache fabric (LMCache / Mooncake style)**, and an **async settlement ledger**.

```mermaid
flowchart LR
    Client["API Clients (50k RPS)"] --> GSLB["Global GSLB + Anycast Edge"]
    GSLB --> GW["Node.js Gateway (Auth, Lua Budget Hold, DRR)"]
    GW --> KVR["KV-Aware Prefix Router (Consistent Hash + Load)"]

    KVR -->|"Miss / Partial Hit"| PPool["Prefill Pool (FP8, High Compute, TP)"]
    KVR -->|"Prefix Hit Hint"| DPool["Decode Pool (FP8/FP4, High MemBW + SpecDecode)"]

    PPool -->|"NIXL / RDMA KV Push"| DPool
    PPool <--> KVPool["Tiered KV Fabric (Host DRAM + Local NVMe Pool)"]
    DPool <--> KVPool

    LoRAReg["LoRA Registry (S3 + Pinned DRAM Slab)"] --> PPool
    LoRAReg --> DPool

    GW --> Kafka["Kafka Metering + Trace Bus"]
    PPool --> Kafka
    DPool --> Kafka
    Kafka --> Ledger["Double-Entry Ledger (Sharded DB / TigerBeetle)"]
    Kafka --> CH["ClickHouse FinOps + SLO Telemetry"]
```

![Diagram 2](./images/diagram-2.svg)


**Why P and D scale on independent axes:** Prefill GPU count scales with *uncached prompt tokens/sec*, whereas Decode GPU count scales with *concurrent active streams × output tokens/sec* (here **636 P-GPUs vs 4,790 D-GPUs** at peak!). Running them in separate Kubernetes node pools lets autoscalers react to long-context bursts without over-provisioning decode capacity, and lets you pack **FP4/EAGLE-3** differently on the interactive decode pool than on the compute-heavy prefill pool.

---

## 6. Deep Dive into Core Components

### 6.1 Disaggregated Prefill-Decode Handshake & RDMA KV Transfer

During prefill, a prompt consumes massive Matrix-Multiply FLOPs for ~50–300 ms and produces a KV cache. During decode, generating each token takes 10–40 ms and is bottlenecked by reading weights and KV blocks from HBM.

```mermaid
sequenceDiagram
    participant R as KV-Aware Router
    participant K as KV Pool Directory
    participant P as Prefill Worker (GPU)
    participant D as Decode Worker (GPU)
    participant G as Gateway SSE Stream

    R->>K: LookupLongestPrefix(tenantHash, tokenBlocks)
    K-->>R: 60 pct hit on Node D-42 (DRAM tier), 40 pct miss
    R->>P: Dispatch uncached suffix + target=D-42 (requestId)
    P->>K: Fetch hit prefix blocks via RDMA (or P warms D)
    P->>P: Run FP8 prefill on uncached 40 pct + sample 1st token
    P->>D: RDMA push new KV blocks (NIXL/NCCL) + 1st token
    P-->>G: Emit 1st token immediately (TTFT minimized)
    loop Decode steps until EOS or max_tokens
        D->>D: Continuous-batch decode (EAGLE-3 if Interactive)
        D-->>G: Stream delta token over gRPC
    end
```

![Diagram 3](./images/diagram-3.svg)


**Critical design detail — chunked prefill fallback:** When a single prompt is tiny (<512 tokens) or the RDMA link saturates (>80% NIC utilization), transferring KV across hosts costs more than recomputing it. The router bypasses disaggregation and runs **colocated chunked prefill+decode** on the Small-8B pool whenever `transferMs > recomputeMs`.

### 6.2 KV-Aware Prefix Routing & Hierarchical Caching

Standard round-robin load balancers destroy prefix caching: 10 requests sharing a 16k-token RAG context scatter across 10 workers and trigger 10 redundant prefills. Pure sticky hashing causes hot-spot overload when one viral customer hammers a single replica.

Use **bounded-load prefix consistent hashing** in the Node.js/Rust router: hash the first *N* token blocks (e.g., 256-token window) combined with `tenant_ns`, pick the top 2 candidate worker groups owning that prefix (or DRAM-pool affinity rack), and spill over to the least-loaded replica whenever active KV utilization exceeds a threshold (e.g., 85%).

```typescript
// Bounded-load prefix-aware router (TypeScript control-plane logic)
export interface WorkerState {
  id: string;
  kvUsedRatio: number;       // 0.0 - 1.0 (HBM + active queue reservation)
  queueDepthTokens: number;
  healthy: boolean;
}

export function selectDecodeWorker(
  prefixDigest: string,
  hashRingLookup: (key: string, replicas: number) => string[],
  workers: Map<string, WorkerState>,
  overloadCap = 0.85,
): WorkerState {
  const candidates = hashRingLookup(prefixDigest, 3)
    .map((id) => workers.get(id))
    .filter((w): w is WorkerState => Boolean(w && w.healthy));

  // Prefer warmest affinity worker unless it crosses the load-shed threshold
  const underCap = candidates.find((w) => w.kvUsedRatio < overloadCap);
  if (underCap) return underCap;

  // Bounded-load fallback: pick globally least-loaded healthy worker (power-of-two choices)
  const healthy = [...workers.values()].filter((w) => w.healthy);
  if (healthy.length === 0) throw new Error("No healthy workers in model pool");
  healthy.sort((a, b) => a.queueDepthTokens - b.queueDepthTokens);
  return healthy[0];
}
```

- **Why `overloadCap = 0.85` matters:** Waiting until 100% HBM triggers vLLM preemption/recompute thrashing—far more expensive than paying a one-time prefix miss on a cool sibling replica.
- **Hierarchy:** L1 = GPU HBM (hot active batches), L2 = pinned Host CPU DRAM (tens of TB across rack nodes), L3 = local NVMe SSD pool (warm 100+ TB multi-hour prefixes, written asynchronously off the critical path).

### 6.3 Quantization, Multi-LoRA Hot-Slot Paging & Speculative Decoding

- **FP8 / FP4 quantization policy:** Serve 70B+ **prefill/standard decode in FP8** (minimal accuracy loss, ~2× memory/FLOP boost on Tensor Core GPUs) and evaluate **FP4 (NVFP4/MXFP4)** strictly on throughput-bound Standard/Batch tiers after passing automated JSON-schema, coding, and perplexity eval gates. Keep sensitive KV/attention logits or outlier layers in higher precision where models show degradation.
- **Multi-LoRA paging (500 adapters = 414 GB at r=32):** Pin base FP8 weights once per GPU group. Hold the top-100 active adapters in pinned CPU DRAM slabs, prefetch rarely used ones from S3/local NVMe with ~200–500 ms cold load budget, and keep **16–32 hot LoRA slots** resident in GPU HBM. Dispatch heterogeneous adapters in the same fused **Punica / S-LoRA segmented GEMM** batch—never spin up dedicated GPU replicas per tenant unless a whale pays for isolation!
- **Adaptive speculative decoding (EAGLE-3 / MTP):** Speculative drafting shines when **decode is memory-bandwidth-bound at small batch sizes** (Interactive tier, batch ≤ 16–32), turning 1 weight-load step into 2–4 accepted tokens and slashing TPOT. At saturated Standard-tier batch sizes (batch 128+), draft verification burns spare compute and *hurts* total throughput. Gate spec decoding dynamically by queue depth: ON for Interactive low-batch pools, OFF during batch saturation.

### 6.4 DRR Noisy-Neighbor Fairness & Double-Entry Metering

Token-bucket RPM limits fail for LLMs because 1 request of 100k tokens equals 100 requests of 1k tokens. Use **Deficit Round Robin (DRR) weighted by estimated token cost** inside the admission queue.

```typescript
// Deficit Round Robin (DRR) scheduler for token-weighted fairness
export interface TenantQueue<T> {
  tenantId: string;
  weight: number;     // Contractual tier multiplier (e.g., 1 = starter, 4 = enterprise)
  deficit: number;
  items: Array<{ costTokens: number; payload: T }>;
}

export class DrrFairScheduler<T> {
  private queues: Array<TenantQueue<T>> = [];
  private cursor = 0;
  private readonly baseQuantum: number;

  constructor(baseQuantum = 4096) {
    this.baseQuantum = baseQuantum;
  }

  enqueue(q: TenantQueue<T>): void {
    if (!this.queues.includes(q)) this.queues.push(q);
  }

  next(): T | null {
    let checked = 0;
    while (checked < this.queues.length) {
      const q = this.queues[this.cursor % this.queues.length];
      if (q.items.length === 0) {
        q.deficit = 0;
        this.cursor++;
        checked++;
        continue;
      }
      if (q.deficit < q.items[0].costTokens) {
        q.deficit += this.baseQuantum * q.weight;
      }
      if (q.deficit >= q.items[0].costTokens) {
        const job = q.items.shift()!;
        q.deficit -= job.costTokens;
        return job.payload;
      }
      this.cursor++;
      checked++;
    }
    return null;
  }
}
```

- **Why DRR protects small tenants:** A whale firing 64k-token prompts stops consuming slots the moment its `deficit` drains; small 1k-token Interactive tenants keep cycling smoothly with zero starvation.
- **Double-entry hold-stream-settle lifecycle:**

```mermaid
stateDiagram-v2
    [*] --> HELD : Redis Lua atomic reserve (worst-case cost)
    HELD --> VOIDED : Rejected pre-prefill or 5xx before 1st token
    HELD --> STREAMING : Prefill complete, 1st token emitted
    STREAMING --> SETTLED : Stream done -> settle actual tok, refund delta
    STREAMING --> PARTIAL_SETTLED : Client disconnect -> bill emitted tok only
    SETTLED --> [*]
    VOIDED --> [*]
    PARTIAL_SETTLED --> [*]
```

![Diagram 4](./images/diagram-4.svg)


---

## 7. Scaling

- **Fast cold-start image/weight boot:** Loading 140 GB of 70B FP8 weights from S3 takes minutes over standard NICs. Use **pre-warmed NVMe host caches, Run:ai/Tensorizer-style streamed tensor loaders, or peer-to-peer RDMA weight broadcast** from healthy sibling nodes plus pre-compiled CUDA graphs cached on disk.
- **Spot + Multi-Region Failover:** Run **100% of Batch** and **~30–40% of burst Standard** decode capacity on spot/preemptible GPUs; keep Interactive pools on reserved/on-demand capacity split across ≥ 2 regions (active-active behind GSLB). On a 2-minute cloud spot-termination notice, drain new routing instantly, finish short in-flight decodes, and migrate long streams via gateway **idempotent reconnect** or upstream partner fallback (e.g., managed API burst valve).
- **What breaks first at 10x scale (500k RPS, ~50k GPUs):**
  1. **Single global KV block directory:** Becomes a metadata hot-spot. Shard the radix directory by `(model_family, tenant_bucket)` with **client-side bloom filters** so misses skip the lookup RPC completely.
  2. **Cross-AZ RDMA egress cost/latency:** P/D pairs must sit inside the **same leaf-spine InfiniBand/RoCE pod**! Never let a prefill GPU in AZ-a push 160 KiB/tok KV tensors to a decode GPU in AZ-b.
  3. **Model sprawl stranding:** 200 unpopular models waste idle VRAM. Bin-pack cold/low-QPS models into a serverless scale-to-zero pool using NVMe weight snapshots, dedicating pinned pools only to the top ~15 models driving >90% of RPS.

---

## 8. Edge Cases & Failures

| Failure Scenario | Symptoms | Mitigation |
|---|---|---|
| **RDMA link flap / packet drop** | P→D transfer stalls; TTFT spikes >10 s | Circuit breaker switches pool dynamically to colocated chunked P+D; abort hanging RDMA transfers after 500 ms and recompute locally |
| **KV pool thrashing (cache hit drops 60% → 15%)** | Sudden 2× surge on P-pool, cascading queue timeout | Separate eviction queues for **short one-shot prefixes** vs **repeated system/tool prefixes** (SLRU / Tinylfu admission filter) |
| **Client aborts SSE mid-stream** | Ghost decoding wastes GPU HBM until `max_tokens` | Propagate HTTP disconnect / gRPC `CANCELLED` directly down to engine `abort_request()` within <200 ms and void unemitted hold |
| **One giant LoRA adapter burst** | 150 tenants wait for GPU hot-slot eviction | Dynamically clone the hot LoRA onto 2–4 extra GPU slots when queue age >100 ms; cap concurrent batch share per single adapter |
| **Poison prompt / GPU CUDA XID crash** | Single replica crashes loop on malformed input or OOM | Isolate crashing inputs via `request_id` dead-letter quarantine; drain node automatically on XID 79/48/31 errors; retry *once* on healthy node (never infinite retry storms!) |
| **Ledger lag vs prepaid balance** | Tenant spends past $0 during a 10 s Kafka blip | Synchronous **Redis Lua prepaid reservation** enforces hard cap inline; reconciler audits Redis vs durable ledger every 60 s |

---

## 9. Monitoring & Alerting

Separate **platform reliability alerts** (page on-call) from **unit-economics / FinOps drift** (Slack/ticket). Illustrative thresholds:

- **Latency & throughput:** `ttft_p95` by model & tier (page on Interactive >350 ms for 5 min), `tpot_p95` (>25 ms Interactive, >60 ms Standard), `goodput_ratio` (% requests meeting *both* TTFT and TPOT SLOs simultaneously—much sharper than averages!).
- **Disaggregation & cache health:** `kv_prefix_hit_rate` (alert if drops >15% vs 7-day baseline), `pd_rdma_transfer_p99_ms > 150 ms`, `hbm_kv_preemption_count` (nonzero sustained = under-provisioned D-pool!).
- **Fairness & billing:** `drr_starvation_wait_p99`, `ledger_imbalance_microusd != 0` (**Sev-1 page**), `orphan_hold_age_sec > 300`, `gross_margin_by_model` (spot price spikes can invert unit margin silently!).
- **Hardware health:** GPU memory ECC uncorrected errors, NVLink/IB symbol errors, `spec_decode_accept_rate` (if <1.5 tokens/step on a model, disable spec decoding automatically!).

---

## 10. Technology Choices

| Layer | Recommended Choice | Alternative | Trade-Off |
|---|---|---|---|
| Inference Engine | **vLLM / SGLang (P/D + radix KV + FP8)** | TensorRT-LLM | SGLang/vLLM iterate fastest on new open-weight architectures & LoRA; TRT-LLM squeezes peak speed on stable models at higher build/compile friction |
| KV Tiering & Transfer | **LMCache / Mooncake-style + NIXL (RDMA)** | Pure per-node GPU HBM cache | Shared DRAM/NVMe pool boosts cache hits across restarts & multi-turn hops; adds RDMA pod topology constraints |
| Control Gateway & DRR | **Rust/Go proxy + Node.js/TypeScript control API** | Python FastAPI gateway | Node/Rust avoid Python GIL/GC stalls under 50k streaming SSE connections |
| Metering Ledger | **TigerBeetle or sharded Postgres + Kafka + ClickHouse** | Direct Postgres per request | Dedicated ledger handles 200k balanced writes/s with strict double-entry serializability |
| Orchestration | **Kubernetes + Kueue / LeaderWorkerSet (LWS)** | Raw ASGs + custom daemon | LWS models multi-node TP/PP + P/D pairs atomically; default Deployments tear down half a TP group during upgrades |
| Quantization | **FP8 (default), FP4 (gated Batch/Standard)** | BF16 everywhere | BF16 doubles GPU cost and halves KV residency; FP4 needs strict model-by-model quality gating |

---

## 11. Interview Tips

- **Start by separating Prefill from Decode—with numbers.** Saying "636 prefill GPUs vs 4,790 decode GPUs at 60% prefix hit rate" immediately demonstrates you understand LLM arithmetic intensity, not just API wrappers.
- **Name the *exact* failure mode of speculative decoding at high batch.** Every mediocre answer says "turn on speculative decoding for free speedup." Staff engineers specify: it helps memory-bandwidth-bound low-batch Interactive tiers and *hurts* compute-saturated batch tiers.
- **Never skip multi-tenant isolation inside shared KV caches.** Always include `tenant_id` in the Merkle/radix prefix hash—and mention cache timing side channels.
- **Connect Node.js/backend primitives naturally.** Describe KV-aware routing as bounded-load consistent hashing, billing as double-entry hold/settle via Redis Lua + Kafka, and preemption safety as abort propagation + DRR scheduling.
- **Show you remember real-world ops.** Mention RDMA leaf-spine locality (never P/D across AZs!), CUDA graph cold starts, `goodput`, and upstream API burst valves.

---

## Key Takeaways

- **Disaggregation matches physics:** Splitting compute-bound prefill from bandwidth-bound decode prevents long RAG prompts from stalling streaming chat users and lets each pool autoscale independently.
- **Tiered KV caching cuts fleet cost massively:** A 60% prefix hit rate drops uncached prefill by 2.5×; keeping 100 TB of warm KV in DRAM/NVMe beats dedicating ~2,500 80 GB GPUs purely to HBM cache.
- **Bounded-load prefix routing balances hits and hotspots:** Route to affinity replicas up to ~85% KV capacity, then spill over before preemption thrashing begins.
- **500 all-linear r=32 LoRAs on 70B weigh ~414 GB:** Keep base weights pinned once, store adapters in a CPU-DRAM slab cache, and hot-swap active adapters via segmented GEMM kernels.
- **Speculative decoding is a dynamic knob, not a switch:** Run EAGLE-3/MTP strictly on low-batch Interactive pools and disable it when batch saturation or acceptance rate drops.
- **Token-weighted DRR beats RPM limits:** Measure fairness in estimated compute/KV tokens so one giant context cannot starve thousands of interactive prompts.
- **Decouple billing from the hot path without losing consistency:** Pair inline Redis Lua prepaid holds with an async Kafka-fed double-entry ledger reconciling `debits == credits`.

---

## Learning Resources

### YouTube (Search Terms)
- `DistServe Splitwise disaggregated prefill decode inference`
- `Mooncake Kimi KV cache centric architecture FAST 25`
- `SGLang RadixAttention LMCache prefix caching talk`
- `EAGLE-3 speculative decoding multi-token prediction explained`
- `S-LoRA Punica multi-tenant adapter serving`

### Books & Courses
- *Systems Performance* (Brendan Gregg) — diagnosing NIC/PCIe/NVMe bottlenecks and tail latency
- *Designing Data-Intensive Applications* (Martin Kleppmann) — double-entry ledgers, consistent hashing, and backpressure

### Articles
- Zhong et al.: *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*
- Qin et al.: *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- Sheng et al.: *S-LoRA: Serving Thousands of Concurrent LoRA Adapters*
- vLLM, SGLang, LMCache, and NIXL architecture docs on disaggregated serving and KV-aware routing

---

[← Previous: Billion-Scale Enterprise RAG & Copilot](../01-billion-scale-enterprise-rag-and-copilot/README.md) | [Next: Large-Scale Recommendation & Ranking Engine →](../03-large-scale-recommendation-and-ranking-engine/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
