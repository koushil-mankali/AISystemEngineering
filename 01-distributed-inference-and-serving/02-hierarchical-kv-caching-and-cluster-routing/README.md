# Hierarchical KV Caching & Cluster Routing

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Disaggregated Prefill-Decode Architecture](../01-disaggregated-prefill-decode-architecture/README.md), [Prompt Caching and Batch APIs](../../../AIEngineering/02-working-with-llms/17-prompt-caching-and-batch/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Architect a **4-tier KV cache hierarchy** (GPU HBM → Host DRAM → Local NVMe → Distributed KV Pool) and calculate the exact **fetch-vs-recompute break-even bandwidth**.
- Build a **bounded-load consistent-hash prefix router** with a radix-tree replica registry and singleflight coalescing to avoid both cache misses and hot-node meltdowns.
- Apply **KV eviction and sparsity policies** (StreamingLLM attention sinks, H2O, SnapKV) only where their accuracy trade-offs are acceptable.
- Prevent **cache-stampede delay hits** and enforce **multi-tenant KV isolation** against cross-tenant timing side-channels.

---

## Introduction

Your web backend does not query Postgres from scratch for every page load, nor does it cache everything exclusively inside V8's heap. You layer L1 in-process memory, L2 Redis, L3 CDN edge, and L4 disk/origin — and you route hot keys with consistent hashing so every replica does not duplicate the same cached object.

API-level prompt caching (covered in [Prompt Caching and Batch APIs](../../../AIEngineering/02-working-with-llms/17-prompt-caching-and-batch/README.md)) hides that storage hierarchy behind a vendor header. When you run your own fleet, you build it yourself: **hierarchical KV caching** turns expensive prefill FLOPs into cheap memory/SSD reads, and **prefix-aware cluster routing** sends requests to the worker that already holds their prefix blocks.

---

## The Problem It Solves

Even after splitting P and D pools (Chapter 01), naive stateless clusters waste massive GPU capacity recomputing identical system prompts, tool definitions, RAG corpora, and multi-turn conversation histories:

- **Round-robin cache thrashing:** Spraying a shared prefix across `N` workers multiplies its HBM footprint by `N`, forcing constant eviction and driving prefix hit rates down.
- **HBM-only myopia:** A single 80 GB GPU holds only a few dozen long-context prefixes in free HBM; evicting a cold-for-30-seconds document forces hundreds of milliseconds of wasted prefill later.
- **Hot-prefix stampede (unbounded stickiness):** Naive sticky hashing pins 100% of traffic for a viral document or company-wide system prompt onto *one* node, creating huge queues while sibling GPUs sit idle.
- **Cross-tenant data/timing leaks:** Sharing prefix blocks blindly across tenants reveals whether another customer already queried a sensitive document (via fast TTFT timing deltas).

---

## Core Concepts

### The 4-Tier KV Cache Hierarchy

Think of KV blocks as immutable content-addressed pages keyed by `(tenant_salt, model_version, token_prefix_hash)` — identical to git objects or CDN cache keys, usually grouped in fixed block sizes (e.g., 16, 64, or 256 tokens).

```mermaid
flowchart TD
  T0["GPU HBM (L1: sub-ms, GBs, TB/s)"]
  T1["Host CPU DRAM (L2: PCIe5, 100s GB-TB, ~50 GB/s)"]
  T2["Local NVMe RAID (L3: 10s TB, ~10-14 GB/s)"]
  T3["Distributed KV Pool: LMCache / Mooncake (L4: RDMA cluster pool)"]
  M["Cache Miss -> Prefill Pool Recompute"]
  T0 -->|"Miss"| T1
  T1 -->|"Miss"| T2
  T2 -->|"Miss"| T3
  T3 -->|"Miss or slower than recompute"| M
```

![Diagram 1](./images/diagram-1.svg)


| Tier | Typical Capacity per Node | Effective Read BW (Illustrative) | Fixed Latency | Best For |
|---|---|---|---|---|
| GPU HBM | Tens–hundreds GB | 1–8 TB/s | <0.1 ms | Active decode + hot system/turn prefixes |
| Host CPU DRAM | 0.5–2 TB | ~35–60 GB/s (PCIe5 x16) | ~0.1–0.3 ms | Recently evicted multi-turn sessions, warm RAG docs |
| Local NVMe SSD | 4–30 TB | ~6–14 GB/s (RAID0) | ~0.3–1 ms | Large immutable doc corpora & long-context RAG |
| Distributed Pool (RDMA) | Cluster-wide (tens TB DRAM) | ~30–100 GB/s (400G/800G IB) | ~0.2–0.5 ms | Cross-node sharing without duplicating P prefill |
| Object Store (S3/GCS) | Effectively unlimited | ~1–4 GB/s/node | ~15–50 ms | Offline pre-warmed snapshots (only if recompute > fetch) |

*Hardware bandwidth figures vary widely by SKU, PCIe topology, and concurrent load.*

### Recompute-vs-Fetch Break-Even Law

Fetching a prefix is worth it **only** when transfer latency beats prefill recompute time:

`t_fixed + (N * bytes_per_tok) / BW_eff  <  N * (2 * Params_active) / FLOPs_eff`

For long prefixes where `t_fixed` becomes negligible, `N` cancels out! The **break-even bandwidth** reduces to a constant ratio of your model's KV size per token to its prefill compute time per token:

`BW_breakeven ≈ bytes_per_tok / t_prefill_per_tok`

For a BF16 70B-GQA model (`320 KiB/tok`, `~0.071 ms/tok` on 4 Hopper-class GPUs at 50% MFU), break-even sits near **4.6 GB/s**. Any tier slower than ~4.6 GB/s (like a typical network object store) loses to recompute — unless you compress KV (FP8/MLA drops the threshold to ~1.3–2.3 GB/s) or pre-warm asynchronously in the background.

### Prefix-Aware Cluster Routing

Two production designs dominate global KV routing:

1. **Consistent-hash ring with bounded loads:** Hash a canonical prefix chunk (e.g., first 512 tokens or tenant+doc hash) onto a ring with virtual nodes. Route to the primary owner unless `owner.active >= ceil((totalInflight / N) * (1 + epsilon))`; if overloaded, **spill over** to the next ring clockwise neighbor. Zero global index lookup latency, and mathematically bounds worst-case node load to `(1 + epsilon) * average`.
2. **Distributed radix-tree replica registry:** Workers asynchronously publish prefix-block add/evict events (via gossip, Redis Streams, or NATS/ZeroMQ) to a router holding an in-memory **radix tree** mapping token-chunk hashes to replica sets. Higher hit rates on variable-length overlaps (multi-turn trees, RAG sharing chunks mid-prompt), at the cost of gossip staleness and router memory.

In practice, top systems combine both: query the radix-tree registry for *exact* cached replicas, score candidates by `(matched_tokens * weight) - (queue_depth * penalty)`, and fall back to bounded-load consistent hashing on misses.

### Delay-Hit / Cache-Stampede Coalescing

Suppose 50 identical requests arrive within 50 ms right after a hot prompt expires (a **thundering herd**). Without coordination, all 50 miss simultaneously and trigger 50 redundant prefills — identical to a Redis cache stampede.

With **singleflight delay-hit routing**, the router marks `(tenant_salt, prefix_hash)` as `inflight` on leader worker `W1`. Followers arriving while `W1` is prefilling are either:
- **Coalesced onto `W1`** (waiting briefly for `W1` to populate HBM/DRAM, saving 49 prefills), or
- **Spilled** to a cold replica only if `W1` exceeds its strict queue cap (`delay_hit_wait > recompute_time`).

### KV-Cache Eviction & Sparsity Policies

Tiering preserves **exact** math. When even DRAM/NVMe budgets run out on ultra-long single requests, approximate **eviction/sparsity** policies drop KV tokens inside HBM — with real accuracy trade-offs:

- **StreamingLLM (attention sinks):** Keeps the first ~4 "sink" tokens (where softmax dumps unused attention mass) plus a sliding local window. Great for infinite-length streaming chat coherence; forgets facts outside the window.
- **H2O (Heavy-Hitter Oracle):** Retains recent tokens plus tokens with highest cumulative attention scores ("heavy hitters"). Preserves key entities better than sliding windows, though requires tracking attention weights (incompatible with pure FlashAttention unless approximated).
- **SnapKV:** Observes attention patterns during an observation window at the end of the prompt to cluster and retain salient KV positions permanently before decode. Strong on needle-in-a-haystack summarization, yet risks dropping subtle details needed by *future* unforeseen follow-up questions in multi-turn chat.

### Multi-Tenant Isolation & Timing Side-Channels

If Tenant A and Tenant B share a global radix cache, Tenant B can craft a prompt guessing a confidential prefix (e.g., `"Project Helios merger terms..."`) and measure TTFT: 40 ms means Tenant A cached it; 350 ms means a miss. That is a **cross-tenant timing side-channel** (plus prefix-block metadata leakage).

Mitigation is identical to partitioned CDN caches: key every KV block with **`HMAC-SHA256(cluster_secret, tenant_id + model_id + adapter_id + token_ids)`** unless the prefix is explicitly public (e.g., global system instruction for a shared product). Add constant-time jitter only for high-security tiers when tenant partitioning itself isn't enough.

---

## How It Works (Step by Step)

1. **Canonicalize and hash chunks:** The gateway tokenizes the prompt (using the exact model tokenizer revision) and slices tokens into fixed blocks (e.g., 256 tokens), computing chained hashes `H_i = HMAC(secret, H_{i-1} || block_i || tenant_id || model_id)`.
2. **Lookup replica locality:** The router walks its local radix-tree index (synced via worker add/evict deltas) to find workers holding the longest matched prefix in HBM, DRAM, or the remote KV pool.
3. **Score locality vs queue depth:** For each candidate, compute `effective_ttft = fetch_or_recompute_ms + expected_queue_wait_ms`. Apply the **bounded-load cap** so a hot prefix cannot starve unrelated tenants.
4. **Coalesce cold misses:** If 0 replicas hold the prefix and an identical key is already `inflight`, route to the leader via singleflight (bounded by max wait).
5. **Prefetch / promote asynchronously:** If the hit resides in L2 DRAM, L3 NVMe, or L4 Mooncake/LMCache pool, issue an async DMA/RDMA read straight into pre-allocated GPU HBM pages, overlapping layer `l` fetch behind layer `l-1` compute when possible.
6. **Evict with tiering, not deletion:** When HBM drops below a free-block watermark, evict cold LRU blocks *down* to pinned host DRAM (and NVMe for high-reuse prefixes), publishing a delta message so the router updates its radix tree.

```mermaid
flowchart LR
  Req["Incoming Prompt"] --> Tok["Tokenize + Chained HMAC(tenant, model, blocks)"]
  Tok --> Rad["Radix-Tree Registry Lookup"]
  Rad --> SF{"Prefix inflight?"}
  SF -->|"Yes & leader < cap"| Join["Coalesce onto Leader (Singleflight)"]
  SF -->|"No"| Cap{"Best hit worker < bounded cap?"}
  Cap -->|"Yes"| Hit["Route to Replica (Promote L2/L3/L4 -> HBM)"]
  Cap -->|"No"| Spill["Spill via Consistent-Hash Ring"]
  Hit --> Run["Prefill Suffix + Decode"]
  Join --> Run
  Spill --> Run
  Run --> Evict["Publish Block Add/Evict Delta"]
```

![Diagram 2](./images/diagram-2.svg)


```mermaid
sequenceDiagram
  participant A as Req A (Cold)
  participant B as Req B (Same Prefix +10ms)
  participant R as Prefix Router
  participant W as Worker 1
  participant L2 as DRAM / LMCache Pool
  A->>R: Route (tenant:doc42)
  R->>R: Miss, mark inflight leader=W1
  R->>W: Dispatch A
  W->>L2: Async lookup (doc42)
  B->>R: Route (tenant:doc42)
  R->>R: Hit inflight map -> Singleflight!
  R->>W: Queue B behind A on W1 (delay hit)
  L2-->>W: L2 hit or miss -> prefill once
  W-->>R: Block doc42 ready in HBM
  R->>R: Clear inflight flag
  W-->>A: Decode stream
  W-->>B: Reuse doc42 KV (zero duplicate prefill)
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable **TypeScript / Node.js 22+** script calculates fetch-vs-recompute break-even bandwidth across 5 storage tiers, then simulates 300 requests (35% hot-prefix stampede, 65% spread across 18 warm docs) across 6 workers with bounded LRU caches (`cap = 4` prefixes per node), comparing `round-robin`, `unbounded` prefix hashing, and `bounded-load + singleflight`.

```ts
// Hierarchical KV break-even + bounded-load prefix router (Node.js 22.18+/24+ TS)
import { createHash } from "node:crypto";
const KV_BYTES_PER_TOK = 320 * 1024; // Illustrative 70B-GQA FP16 KV
const PREFILL_MS_PER_1K = ((2 * 70e9 * 1000) / (4 * 989e12 * 0.5)) * 1000;
const tiers = [
  { name: "GPU HBM (local)", readGBs: 3350, fixedMs: 0.02 },
  { name: "Host DRAM (PCIe5 x16)", readGBs: 50, fixedMs: 0.15 },
  { name: "Local NVMe (RAID0 Gen5)", readGBs: 12, fixedMs: 0.35 },
  { name: "Remote DRAM (400G RDMA)", readGBs: 40, fixedMs: 0.25 },
  { name: "Network Object Store", readGBs: 2.5, fixedMs: 18 },
];
const prefixToks = 4096, prefixBytes = prefixToks * KV_BYTES_PER_TOK;
const recomputeMs = (prefixToks / 1000) * PREFILL_MS_PER_1K;
console.log(`=== Recompute vs KV Fetch (4,096-token prefix, illustrative 70B-GQA) ===`);
console.log(`Prefix KV size: ${(prefixBytes / 1048576).toFixed(0)} MiB | Recompute time: ${recomputeMs.toFixed(1)} ms`);
for (const t of tiers) {
  const fetchMs = t.fixedMs + (prefixBytes / (t.readGBs * 1e9)) * 1000;
  const minBw = prefixBytes / ((recomputeMs - t.fixedMs) * 1e6);
  console.log(`${t.name.padEnd(25)} fetch=${fetchMs.toFixed(1).padStart(6)} ms | break-even BW=${minBw.toFixed(1).padStart(5)} GB/s | ${fetchMs < recomputeMs ? "FETCH WINS" : "RECOMPUTE WINS"}`);
}

const hash32 = (s: string) => createHash("sha256").update(s).digest().readUInt32BE(0);
class LruSet {
  private cap: number; private map = new Map<string, true>();
  constructor(cap: number) { this.cap = cap; }
  has(k: string) { if (!this.map.has(k)) return false; this.map.delete(k); this.map.set(k, true); return true; }
  add(k: string) { if (this.map.has(k)) this.map.delete(k); else if (this.map.size >= this.cap) this.map.delete(this.map.keys().next().value!); this.map.set(k, true); }
}
interface Worker { id: string; active: number; cache: LruSet }
class BoundedPrefixRouter {
  private workers: Worker[]; private epsilon: number;
  private ring: Array<{ pos: number; worker: Worker }> = [];
  private inflight = new Map<string, string>();
  constructor(workers: Worker[], vnodes = 64, epsilon = 0.25) {
    this.workers = workers; this.epsilon = epsilon;
    for (const w of workers) for (let i = 0; i < vnodes; i++) this.ring.push({ pos: hash32(`${w.id}#${i}`), worker: w });
    this.ring.sort((a, b) => a.pos - b.pos);
  }
  route(tenant: string, prefix: string, totalInflight: number) {
    const key = `${tenant}:${prefix}`, maxCap = Math.ceil(((totalInflight + 1) / this.workers.length) * (1 + this.epsilon));
    const leaderId = this.inflight.get(key);
    if (leaderId) {
      const leader = this.workers.find((w) => w.id === leaderId)!;
      if (leader.active < maxCap + 2) return { worker: leader, hit: false, spilled: false, coalesced: true };
    }
    let idx = this.ring.findIndex((e) => e.pos >= hash32(key)); if (idx === -1) idx = 0;
    const seen = new Set<string>(); let spilled = false;
    for (let s = 0; s < this.ring.length; s++) {
      const c = this.ring[(idx + s) % this.ring.length].worker;
      if (seen.has(c.id)) continue; seen.add(c.id);
      if (c.active < maxCap || seen.size === this.workers.length) {
        const hit = c.cache.has(key); if (!hit) this.inflight.set(key, c.id);
        return { worker: c, hit, spilled, coalesced: false };
      }
      spilled = true;
    }
    throw new Error("no_workers");
  }
  finishPrefill(tenant: string, prefix: string, w: Worker) {
    const key = `${tenant}:${prefix}`; w.cache.add(key);
    if (this.inflight.get(key) === w.id) this.inflight.delete(key);
  }
}
function simulate(mode: "round-robin" | "unbounded" | "bounded") {
  const workers: Worker[] = Array.from({ length: 6 }, (_, i) => ({ id: `decode-${i}`, active: 0, cache: new LruSet(4) }));
  const router = new BoundedPrefixRouter(workers, 64, mode === "unbounded" ? 100 : 0.25);
  let hits = 0, spills = 0, coalesced = 0, maxLoad = 0, seed = 1234567;
  const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 0x100000000);
  const running: Array<{ warmAt: number; endAt: number; w: Worker; p: string; warmed: boolean }> = [];
  for (let i = 0; i < 300; i++) {
    for (let j = running.length - 1; j >= 0; j--) {
      const r = running[j];
      if (!r.warmed && r.warmAt <= i) { r.warmed = true; mode === "round-robin" ? r.w.cache.add(`acme:${r.p}`) : router.finishPrefill("acme", r.p, r.w); }
      if (r.endAt <= i) { r.w.active--; running.splice(j, 1); }
    }
    const p = rand() < 0.35 ? "hot-handbook-v3" : `doc-${Math.floor(rand() * 18)}`;
    const chosen = mode === "round-robin" ? { worker: workers[i % 6], hit: workers[i % 6].cache.has(`acme:${p}`), spilled: false, coalesced: false } : router.route("acme", p, running.length);
    chosen.worker.active++; maxLoad = Math.max(maxLoad, chosen.worker.active);
    if (chosen.hit) hits++; if (chosen.spilled) spills++; if (chosen.coalesced) coalesced++;
    running.push({ warmAt: i + 6, endAt: i + 24, w: chosen.worker, p, warmed: false });
  }
  console.log(`${mode.padEnd(12)} | hitRate=${((hits / 300) * 100).toFixed(1).padStart(5)}% | maxNodeLoad=${String(maxLoad).padStart(2)} | spills=${String(spills).padStart(3)} | coalesced=${String(coalesced).padStart(3)}`);
}
console.log("\n=== Routing Simulation (6 workers, LRU=4/node, 300 reqs, 35% hot burst) ===");
simulate("round-robin"); simulate("unbounded"); simulate("bounded");
```

Verified output from executing the simulation above:

```text
=== Recompute vs KV Fetch (4,096-token prefix, illustrative 70B-GQA) ===
Prefix KV size: 1280 MiB | Recompute time: 289.9 ms
GPU HBM (local)           fetch=   0.4 ms | break-even BW=  4.6 GB/s | FETCH WINS
Host DRAM (PCIe5 x16)     fetch=  27.0 ms | break-even BW=  4.6 GB/s | FETCH WINS
Local NVMe (RAID0 Gen5)   fetch= 112.2 ms | break-even BW=  4.6 GB/s | FETCH WINS
Remote DRAM (400G RDMA)   fetch=  33.8 ms | break-even BW=  4.6 GB/s | FETCH WINS
Network Object Store      fetch= 554.9 ms | break-even BW=  4.9 GB/s | RECOMPUTE WINS

=== Routing Simulation (6 workers, LRU=4/node, 300 reqs, 35% hot burst) ===
round-robin  | hitRate= 40.3% | maxNodeLoad= 4 | spills=  0 | coalesced=  0
unbounded    | hitRate= 93.0% | maxNodeLoad=17 | spills=  0 | coalesced=  2
bounded      | hitRate= 64.3% | maxNodeLoad= 7 | spills= 95 | coalesced= 27
```

- **Constant break-even BW:** Every low-latency tier shares the **4.6 GB/s** threshold; object storage crosses over and loses by almost 2× (`554.9 ms` vs `289.9 ms`).
- **Load-vs-locality trade-off:** `unbounded` hits **93.0%** cache hits, yet pins **17 concurrent requests** on one hot worker (4.25× `round-robin`'s max load of 4). `bounded` caps worst-case load at **7**, keeps **64.3%** hits (vs 40.3% round-robin), and coalesces **27** stampede misses.
- **Note on production routing:** Real clusters avoid `spills` hitting cold workers by **replicating** hot prefixes (creating 2–3 owners automatically when hit rate crosses a threshold, like CDN origin shielding).

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| LMCache | Open-source KV cache layer | Plugs into vLLM/SGLang to tier KV across CPU DRAM, local NVMe, Redis/Mooncake, and P2P RDMA |
| Mooncake Store | Distributed KV pool | Aggregates spare CPU DRAM/SSD across inference hosts over RDMA into a shared cluster pool |
| SGLang RadixAttention / Router | Cache-aware engine + router | Maintains approximate radix tree at router level; blends matched-prefix score with active queue load |
| NVIDIA Dynamo KVBM / Router | KV block manager + router | Publishes block add/evict events across tiered storage (HBM/DRAM/SSD/object) to drive exact routing |

**Important nuance:** Prefix-aware routing assumes **tokenization determinism**. If your gateway renders a JSON tool list with non-deterministic key order or embeds a `Date.now()` timestamp at position 20 of the system prompt, cache hit rate collapses to 0% regardless of how sophisticated your radix router is.

### Practical Meaning for Node.js Backend Engineers

The highest-ROI cache work happens in your **Node.js prompt builder and edge router**: canonicalize prompts, HMAC-salt tenant keys, and collapse stampedes with a distributed singleflight key before a request ever touches GPU queues.

```ts
// Illustrative Node.js 22+ tenant-safe chained prefix block hasher
import { createHmac } from "node:crypto";

export function hashPrefixBlocks(
  clusterSecret: Buffer,
  tenantId: string,
  modelRev: string,
  tokenIds: number[],
  blockSize = 256,
): string[] {
  const hashes: string[] = [];
  let prevHash = `${tenantId}:${modelRev}`; // Tenant + model-rev salt blocks cross-tenant probing
  for (let i = 0; i + blockSize <= tokenIds.length; i += blockSize) {
    const slice = tokenIds.slice(i, i + blockSize).join(",");
    const h = createHmac("sha256", clusterSecret).update(prevHash).update("|").update(slice).digest("hex");
    hashes.push(h.slice(0, 24)); // 96-bit truncated key (negligible collision risk at millions of blocks)
    prevHash = h;
  }
  return hashes;
}
```

- **Chained hashes:** Block `k` includes the hash of block `k-1`, guaranteeing identical KV only when the *entire* preceding context matches (causal attention depends on all prior tokens).
- **Partial tail left unhashed:** Stopping at full `blockSize` chunks matches PagedAttention physical block boundaries and avoids caching volatile final user tokens.
- **Model revision in salt:** Shipping a new quantized checkpoint or LoRA adapter automatically invalidates stale KV blocks without an error-prone `FLUSHALL`.

---

## Trade-offs and When NOT to Use It

| Optimization | Skip It When | Why |
|---|---|---|
| Local NVMe / SSD KV tiering | Small models (<14B) on fast GPUs | Prefill of a 4K prompt takes <20 ms; NVMe reads and PCIe bounces cost more than recompute |
| Distributed L4 KV Pool (LMCache/Mooncake) | Single-turn unrelated queries (<5% overlap) | Extra NIC/RAM metadata complexity yields zero hit rate |
| Eviction / sparsity (H2O, SnapKV) | High-stakes legal/code/RAG QA | Dropping "low-attention" tokens silently misses exact clauses or edge-case facts later |
| Sticky prefix routing (unbounded) | One hot tenant drives >30% of traffic | Guaranteed hot-shard queue explosion; always use bounded loads or hot-prefix replication |

---

## Failure Modes and Debugging

- **Silent 0% hit rate after prompt refactor:** *Symptom:* Prefill compute spikes overnight; `kv_cache_hit_ratio` falls from 75% to <2%. *Diagnose:* Log first-differing token index across consecutive requests for the same tenant. *Fix:* Move dynamic values (timestamps, request UUIDs, user locale) to the *end* of the prompt, and sort JSON object keys deterministically.
- **Router-state split-brain / stale radix tree:** *Symptom:* Router sends traffic to Worker 2 expecting a warm hit, yet Worker 2 reports miss (`evicted 200ms ago`). *Diagnose:* Compare `router_predicted_hit_rate` vs `worker_actual_hit_rate`. *Fix:* Add periodic snapshot resyncs alongside incremental evict events, and treat router hits as **hints**, never hard correctness guarantees.
- **PCIe bus contention:** *Symptom:* Offloading/fetching KV from CPU DRAM slows down active decode TP all-reduce or embedding lookups. *Diagnose:* Monitor `pcie_rx/tx_bytes` and decode ITL spikes correlated with L2 promotions. *Fix:* Separate pinned async DMA streams, throttle promotion concurrency, and ensure NUMA-local host RAM allocation (GPU 0 talks to Socket 0 DRAM).
- **Singleflight deadlock:** *Symptom:* 40 coalesced requests hang forever when the leader P-worker crashes mid-prefill. *Diagnose:* Spike in `inflight_map_size` with zero leader progress. *Fix:* Tie singleflight entries to short lease timeouts (`prefill_slo_ms * 2`) and fail over followers cleanly on leader health check failure.

---

## Common Misconceptions

**"Long-context models with KV eviction policies like H2O are lossless."**
No. Multi-tier offloading (HBM → DRAM → NVMe) is mathematically lossless. Token-dropping eviction policies (StreamingLLM, H2O, SnapKV) are *lossy* approximations; they degrade sharply on needle-in-a-haystack recall, multi-hop reasoning, and unpredictable follow-up turns.

**"Consistent hashing eliminates hot spots automatically."**
Consistent hashing balances *distinct keys* uniformly — not *hot keys*. If 50% of traffic targets one system prompt or popular document, consistent hashing faithfully routes 50% of traffic to one worker. You still need **bounded loads** (`epsilon`) and **dynamic hot-key replication**.

**"Caching the KV block of a document in the middle of a RAG prompt works out of the box."**
Causal attention means a document's KV depends on every token *before* it (plus its RoPE position indices). Reusing middle chunks (sometimes called **Blend / CacheBlend / position-independent KV**) requires recomputing cross-attention on a subset of tokens to repair accuracy; plain prefix matching works strictly from token 0 onward.

---

## Choosing Consistent Hash vs Radix-Tree Router

1. **Do your workloads share only fixed prefixes (1 system prompt + 1 document per tenant) or arbitrary branching trees (multi-turn agents, shared RAG snippets)?**
   - *Fixed prefixes:* Consistent hashing with bounded loads (`epsilon = 0.25`) is simpler, stateless, and scales horizontally across gateway pods with zero gossip traffic.
   - *Branching multi-turn trees:* A radix-tree replica registry yields substantially higher hit rates by matching the deepest shared ancestor.
2. **How large is your inference fleet?**
   - *<16 workers:* Central in-memory radix router (e.g., SGLang/Dynamo router) keeps state tiny and fresh within milliseconds.
   - *100+ workers across regions:* Shard by consistent hash into worker *cells* (e.g., 8–16 GPUs per cell), running a radix router inside each cell.

---

## Interview Tips

When asked *"How would you reduce TTFT by 5× for a multi-tenant RAG product hitting 100K-token contexts?"*:

1. **Start at the prompt layer:** Canonicalize templates, put static corpus/tool definitions before dynamic queries, and salt keys per tenant (`HMAC`).
2. **Draw the 4-tier hierarchy:** HBM → NUMA-local pinned DRAM → Gen5 NVMe → RDMA KV pool (LMCache/Mooncake), and derive the **break-even bandwidth** (`bytes/tok ÷ prefill_ms/tok`) to justify which tiers pay off.
3. **Add routing + stampede defense:** Combine radix-tree/consistent-hash locality with bounded-load spillover, hot-prefix replication, and singleflight coalescing.
4. **Call out security and accuracy:** Explicitly contrast lossless tiering against lossy H2O/SnapKV eviction, and highlight timing side-channel protection.

---

## Exercises

1. **(Easy)** Why must a cached KV hash include the *chained* hash of all prior blocks rather than hashing each 256-token block independently?
   <details><summary>Answer</summary>Transformer causal attention computes K and V for token `t` as a function of all tokens `0..t`. Two identical 256-token blocks appearing after different prior text have completely different K/V vectors and different RoPE position offsets.</details>

2. **(Medium)** A model stores **FP8 KV** (`160 KiB/tok` for a 70B-GQA model) and runs prefill at `0.045 ms/tok` on newer GPUs. What is the approximate break-even read bandwidth (GB/s) ignoring fixed latency? Does a 4 GB/s SSD tier beat recompute?
   <details><summary>Answer</summary>`160 * 1024 bytes = 163,840 bytes`. Dividing by `0.000045 s` gives `3.64e9 bytes/s ≈ 3.64 GB/s`. A 4 GB/s SSD barely beats recompute — once you include fixed I/O latency, queue jitter, and PCIe overhead, it likely ties or loses, proving faster GPUs push the break-even bar *higher* unless KV shrinks too.</details>

3. **(Medium)** Explain why `bounded-load` routing in the Hands-On simulation dropped hit rate from 93% to 64% — and describe a production mechanism that gets *both* ~90% hit rate and low `maxNodeLoad`.
   <details><summary>Answer</summary>When the hot prefix hit its `maxCap` on `decode-x`, the router spilled requests onto cold workers that didn't hold the prefix (causing cache misses). The fix is **hot-prefix replication** (origin-shielding/adaptive fan-out): when a prefix's RPS exceeds a worker's single-node capacity, proactively promote its KV from the L4 RDMA pool (or trigger one prefill copy) onto 2–3 ring replicas and spread traffic across *those* warm owners.</details>

4. **(Hard)** An enterprise customer reports that switching their multi-tenant coding assistant to shared prefix caching reduced TTFT, yet a security audit flags cross-tenant cache probing. How do you preserve cache reuse for public SDK docs *without* leaking private repo prefixes?
   <details><summary>Answer</summary>Partition the cache namespace by explicit visibility scope: (1) **public tier** keyed only by `(model_rev, public_doc_id)` for versioned vendor SDK docs explicitly marked non-confidential, and (2) **tenant-private tier** keyed with `HMAC(cluster_secret, tenant_id, repo_acl_epoch, model_rev, chained_tokens)` for customer code. Never promote private repository chunks into the global namespace, and enforce ACL epoch bumps whenever a user leaves a repo/org so revoked users cannot probe old warm prefixes.</details>

---

## Key Takeaways

- **Tiering beats recompute only above break-even BW:** Calculate `bytes_per_tok / prefill_time_per_tok`; faster GPUs make slow network/SSD tiers obsolete unless KV shrinks (FP8/MLA).
- **Locality and load balance conflict:** Round-robin kills hit rates; unbounded sticky hashing melts one node. Combine bounded-load consistent hashing, radix-tree hints, and adaptive hot-key replication.
- **Singleflight stops thundering herds:** Coalesce concurrent cold misses for the same `(tenant, prefix)` onto one prefill leader with a strict wait timeout.
- **Canonical prompts are mandatory:** One timestamp or unordered JSON key at token 15 destroys your entire caching investment.
- **Separate lossless tiering from lossy eviction:** DRAM/NVMe/RDMA tiers keep exact model outputs; StreamingLLM, H2O, and SnapKV trade recall accuracy for HBM savings.
- **Always salt KV keys:** Chained `HMAC(tenant, model_rev, tokens)` prevents cross-tenant timing side-channels and stale-model collisions.

---

## Learning Resources

### YouTube (Search Terms)
- "SGLang RadixAttention prefix caching deep dive"
- "LMCache hierarchical KV cache vLLM"
- "Consistent hashing with bounded loads Vimeo Google paper"

### Books & Courses
- *Designing Data-Intensive Applications* — consistent hashing, request coalescing, and cache stampede avoidance
- *Systems Performance* — PCIe, NUMA locality, and NVMe I/O tuning

### Articles
- "Consistent Hashing with Bounded Loads" (Mirrokni, Thorup, Zadimoghaddam)
- "Efficient Streaming Language Models with Attention Sinks (StreamingLLM)" (ICLR 2024)
- "H2O: Heavy-Hitter Oracle for Efficient Generative Inference" (NeurIPS 2023)
- "SnapKV: LLM Knows What You are Looking for Before Generation" (NeurIPS 2024)
- "CacheBlend / LMCache Documentation" (open-source engineering docs)

---

[← Previous: Disaggregated Prefill-Decode Architecture](../01-disaggregated-prefill-decode-architecture/README.md) | [Next: Production Quantization & Multi-LoRA →](../03-production-quantization-and-multi-lora/README.md) | [Back to 01 - Distributed Inference & Serving Index](../README.md)
