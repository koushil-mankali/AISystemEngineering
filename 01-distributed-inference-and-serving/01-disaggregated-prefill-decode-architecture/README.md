# Disaggregated Prefill-Decode Architecture

> **Track:** P0 — Core Architect | **Estimated Time:** 2 hrs | **Difficulty:** Advanced
> **Prerequisites:** [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md), [00-02 - AI Capacity Estimation & SLA Engineering](../../00-systems-math-and-storage/02-ai-capacity-estimation-and-sla-engineering/README.md), [Self-Hosted Serving](../../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Explain why colocating prefill and decode destroys **goodput** even when continuous batching and chunked prefill are enabled.
- Size asymmetric **Prefill (P) and Decode (D) pools** independently from TTFT and ITL SLOs using Little's Law and the roofline model.
- Compare **layer-wise streaming** versus **bulk KV push/pull** across NVLink, InfiniBand/RoCE, and TCP Ethernet, including how MLA shrinks transfer payloads relative to GQA.
- Design control-plane mechanics for dynamic **P:D rebalancing**, lease-based KV handoff, and abort propagation across separate GPU fleets.
- Diagnose P/D imbalance, RDMA saturation, orphaned KV blocks, and tail-latency spikes in production.

---

## Introduction

Think of a restaurant kitchen with a single stove handling both giant catering trays and single-plate à la carte orders. Whenever a 12-page catering order hits the burners, every diner waiting on a side of toast stalls for twenty minutes. You can slice the catering tray into smaller pans (chunked prefill), which helps a little, yet the prep chef and plating chef still fight over the same burners and counter space.

In LLM serving, the catering order is **prefill** (compute-bound parallel prompt ingestion) and the single-plate order is **decode** (memory-bandwidth-bound autoregressive token generation). **Disaggregated Prefill-Decode (P/D) architecture** separates those two phases onto distinct GPU pools connected by high-speed interconnects that stream the KV cache from P-workers to D-workers.

As a backend engineer, you already run CQRS, read/write database replicas, and separate CPU-heavy transcoding queues from low-latency API pods. P/D disaggregation is that exact separation applied inside the inference engine.

---

## The Problem It Solves

Single-node engines with PagedAttention and continuous batching (covered in [Self-Hosted Serving](../../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md)) batch requests well at modest scale. When traffic grows and prompt lengths vary from 200 to 32,000 tokens, colocation breaks down along four axes:

- **Prefill-decode interference:** A single long prefill saturates Tensor Cores for hundreds of milliseconds, stalling active decode steps and blowing past **inter-token latency (ITL)** SLOs.
- **Chunked prefill overhead:** Slicing prefill into small chunks (for example, 512 tokens) caps decode stalls, but reloads model weights repeatedly and breaks FlashAttention efficiency on long prompts, lowering **prefill throughput** and raising **time-to-first-token (TTFT)**.
- **Coupled parallelism and hardware:** Prefill wants **compute-heavy GPUs** and small tensor parallelism (`TP`) or pipeline parallelism (`PP`) to minimize communication. Decode wants **HBM-capacity and bandwidth-heavy GPUs** with larger `TP` or expert parallelism (`EP`) to fit large batches and cut step latency. Colocation forces one compromised topology on both.
- **Wasted goodput:** Throughput alone lies. **Goodput** counts only requests that simultaneously meet *both* TTFT and ITL SLOs; colocated clusters routinely push high tokens/sec while failing p99 ITL during prompt spikes.

---

## Core Concepts

### Prefill vs Decode Roofline Asymmetry

Prefill processes `N` prompt tokens in parallel, giving high **arithmetic intensity** (roughly `2 * N` FLOPs per weight read before attention terms). It sits on the **compute-bound** ceiling of the roofline.

Decode generates one token per active request per step, so arithmetic intensity scales with **batch size** `B`. Even at `B = 64`, weight reads from HBM dominate runtime, keeping decode firmly **memory-bandwidth-bound**.

```mermaid
flowchart LR
  C["Client Gateway"] --> R["P/D Coordinator"]
  R -->|"1. Prompt tokens"| P["Prefill Pool (Compute-bound, Low TP)"]
  P -->|"2. KV cache via NVLink / RDMA"| D["Decode Pool (Bandwidth-bound, High TP/EP)"]
  R -->|"3. Metadata + Lease"| D
  D -->|"4. Streaming SSE tokens"| C
```

![Diagram 1](./images/diagram-1.svg)


### Asymmetric P-Pool and D-Pool Topology

Disaggregation decouples **instance count**, **GPU SKU**, and **parallelism strategy** across pools:

| Dimension | Prefill Pool (P) | Decode Pool (D) | Why They Differ |
|---|---|---|---|
| Bottleneck | Tensor Core FLOPs | HBM bandwidth and capacity | Parallel prompt matmuls vs sequential token reads |
| Typical Parallelism | Lower TP (e.g., TP=1-4), PP for huge models | Higher TP/EP (e.g., TP=4-8, wide EP for MoE) | Decode must shrink per-GPU weight read time to meet ITL |
| Batching Goal | Small batch of uncached tokens near saturation | Large continuous batch capped by ITL and VRAM | Prefill saturates quickly; decode needs concurrency |
| Scale Metric | Incoming uncached prompt tokens/sec | Active concurrent sequences × ITL budget | RAG boosts P demand; reasoning/chat boosts D demand |

### KV-Cache Transfer Mechanics: Bulk vs Layer-Wise Streaming

Once P finishes forward passes, the generated **KV cache** must reach the assigned D-worker before decode can start generating tokens. Two transfer strategies dominate production stacks (**DistServe**, **Mooncake**, **NVIDIA Dynamo**):

- **Bulk push/pull:** P runs all `L` transformer layers, holds the full KV tensor in HBM, and ships it in one transfer (`RDMA WRITE` or `RDMA READ` via GPUDirect/NIXL). Simple lifecycle, but the entire transfer time sits directly on TTFT.
- **Layer-wise streaming:** As soon as layer `l` finishes on P, an async DMA stream pushes layer `l`'s KV pages to D while P computes layer `l + 1`. Transfer for layers `0..L-2` hides behind prefill compute; only the final layer and tail jitter stay exposed on TTFT.

Layer-wise streaming assumes D has **pre-allocated KV blocks** before layer 0 completes. That requires a lightweight reservation handshake, just like reserving a staging buffer before streaming a multipart upload.

### MLA vs GQA Transfer Footprint

Network transfer cost depends directly on **KV bytes per token**. Standard **Grouped-Query Attention (GQA)** stores separate K and V tensors per KV head per layer:

`KV_GQA = 2 * L * H_kv * d_head * bytes_per_elem`

**Multi-Head Latent Attention (MLA)** stores one compressed latent vector plus a decoupled RoPE key per layer (`d_latent`, e.g., 576 elements in DeepSeek-V3-style architectures). For an 80-layer, 70B-equivalent model at FP16, MLA cuts transfer bytes by roughly **3.6×** (from 320 KiB/tok down to 90 KiB/tok) — making 400 GbE/IB RDMA handoffs dramatically cheaper and allowing far larger D-pool batches.

### Interconnect Hierarchy and Transfer Budget

Transfer fabrics dictate whether P/D disaggregation even fits inside your TTFT budget:

- **Intra-node NVLink-class (~400 GB/s effective unidirectional per GPU):** Moves multi-gigabyte KV payloads in single-digit milliseconds; ideal for P and D splits on separate GPUs within one supernode/rack.
- **InfiniBand / RoCEv2 400 Gb/s NIC (~45 GB/s effective per NIC):** Standard cross-node disaggregation fabric via **GPUDirect RDMA** (zero CPU bounce-buffer copies), exposed through transport libraries like **NIXL**, **Mooncake Transfer Engine**, or **NCCL/UCX**.
- **Standard 100 GbE TCP (~11 GB/s effective):** Hits head-of-line blocking and kernel copy overhead; only viable with layer-wise overlap, MLA/FP8 KV compression, or relaxed multi-second TTFT budgets.

---

## How It Works (Step by Step)

1. **Admission and scheduling:** The coordinator estimates uncached prompt tokens and KV footprint, selects a P-worker with low queue depth (factoring in prefix cache locality from Chapter 02), and selects a D-worker with enough free paged KV blocks.
2. **Block reservation and fencing token:** The coordinator issues a `request_id` and monotonic `lease_epoch` to D, reserving physical KV block slots (with a hard TTL). No bytes move until D returns slot pointers and RDMA memory-region (`rkey`) metadata.
3. **Prefill execution and async KV handoff:** P processes the uncached prompt suffix. Under layer-wise streaming, each layer's K/V slice is RDMA-written directly into D's pre-allocated GPU HBM pages over a dedicated CUDA stream and NIC queue pair.
4. **First-token emission:** Either P computes the very first decode token logits (common in DistServe-style handoff to shave one step) or signals completion after layer `L-1` lands on D. D immediately samples token 1 and begins streaming SSE chunks to the client gateway.
5. **P-slot release and D-loop execution:** As soon as the transfer completion fence (`CQE`) fires, P releases its temporary KV blocks and returns to the next prompt. D inserts the request into its continuous decode batch until `EOS`, max tokens, or client abort.
6. **Dynamic P:D rebalancing:** A cluster autoscaler watches separate queue-depth, TTFT p99, and ITL p99 signals. During daytime RAG traffic (long inputs, short outputs), it reassigns flexible nodes (draining active batches first) from D to P; during nighttime reasoning traffic (short inputs, long outputs), it flips them back from P to D.

```mermaid
sequenceDiagram
  participant G as Gateway
  participant C as Coordinator
  participant P as Prefill Worker
  participant D as Decode Worker
  G->>C: POST /v1/completions (request_id)
  C->>D: Reserve KV blocks (TTL + lease_epoch)
  D-->>C: Block handles + RDMA rkey
  C->>P: Dispatch prompt + D block handles
  loop Layers 0..L-1
    P->>P: Compute layer l attention + FFN
    P-->>D: Async RDMA WRITE layer l KV
  end
  P-->>D: Completion fence (epoch verified)
  P->>C: P-slot released
  D-->>G: Stream token 1..N (SSE)
  D->>C: Release KV lease on finish/abort
```

![Diagram 2](./images/diagram-2.svg)


```mermaid
stateDiagram-v2
  [*] --> Queued
  Queued --> Reserved: D blocks allocated
  Reserved --> Prefilling: Dispatched to P
  Prefilling --> Transferring: Layer 0 KV ready
  Transferring --> Decoding: Fence ACK on D
  Prefilling --> Aborted: Client cancel or timeout
  Transferring --> Aborted: RDMA error or lease expiry
  Decoding --> Completed: EOS or max_tokens
  Decoding --> Aborted: Client cancel
  Aborted --> Cleanup: Free P and D blocks
  Completed --> Cleanup: Free D blocks (or keep prefix)
  Cleanup --> [*]
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable **TypeScript / Node.js 22+** calculator sizes P-pool and D-pool node counts for an illustrative 70B model across two diurnal traffic profiles and compares GQA versus MLA-style KV transfer times. All hardware numbers are **illustrative placeholder inputs** (actual GPU FLOPs, MFU/MBU, and RDMA efficiency vary by SKU and kernel version).

```ts
// Illustrative P/D pool sizing & KV transfer calculator (Node.js 22.18+/24+ TS)
// Run: node pd-pool-sizer.ts (use --experimental-strip-types on Node 22.6-22.17)
interface ModelShape { name: string; paramsB: number; layers: number; kvHeads: number; headDim: number; mlaLatentDim?: number; bytesPerElem: number }
interface GpuNode { name: string; gpuCount: number; denseTflopsBf16: number; hbmBandwidthGBs: number; mfuPrefill: number; mbuDecode: number }
interface Workload { name: string; rps: number; avgInputTokens: number; avgOutputTokens: number; prefixCacheHitRate: number; ttftSloMs: number; itlSloMs: number }

const kvBytesPerToken = (m: ModelShape) =>
  m.mlaLatentDim ? m.layers * m.mlaLatentDim * m.bytesPerElem : 2 * m.layers * m.kvHeads * m.headDim * m.bytesPerElem;
const estimatePrefillMs = (m: ModelShape, g: GpuNode, uncached: number) =>
  ((2 * m.paramsB * 1e9 * uncached) / (g.gpuCount * g.denseTflopsBf16 * 1e12 * g.mfuPrefill)) * 1000;
const transferTimeMs = (bytes: number, effGBs: number, overheadMs: number) =>
  (bytes / (effGBs * 1e9)) * 1000 + overheadMs;

function sizePools(m: ModelShape, g: GpuNode, w: Workload, rdmaGBs: number) {
  const kvPerTok = kvBytesPerToken(m);
  const prefillMs = estimatePrefillMs(m, g, w.avgInputTokens * (1 - w.prefixCacheHitRate));
  const pNodes = Math.ceil(w.rps / ((1000 / prefillMs) * 0.7)); // 70% target util

  const weightBytes = m.paramsB * 1e9 * 2; // BF16 weights
  const nodeBw = g.gpuCount * g.hbmBandwidthGBs * 1e9 * g.mbuDecode;
  const avgCtx = w.avgInputTokens + w.avgOutputTokens / 2;
  const maxBatchPerNode = Math.max(1, Math.floor((((w.itlSloMs * 0.9) / 1000) * nodeBw - weightBytes) / (avgCtx * kvPerTok)));
  const dNodes = Math.ceil((w.rps * ((w.avgOutputTokens * w.itlSloMs) / 1000)) / (maxBatchPerNode * 0.8)); // Little's Law

  const kvTotal = w.avgInputTokens * kvPerTok;
  return {
    kvKBPerTok: (kvPerTok / 1024).toFixed(1), kvMBPerReq: (kvTotal / 1048576).toFixed(1),
    prefillMs: prefillMs.toFixed(1), baseStepMs: ((weightBytes / nodeBw) * 1000).toFixed(1),
    maxBatchPerNode, pNodes, dNodes, ratio: `${pNodes}:${dNodes}`,
    bulkTransferMs: transferTimeMs(kvTotal, rdmaGBs, 0.25).toFixed(1),
    exposedLayerMs: transferTimeMs(kvTotal / m.layers, rdmaGBs, 0.05).toFixed(2),
  };
}

const gqa70B: ModelShape = { name: "70B-GQA-FP16KV", paramsB: 70, layers: 80, kvHeads: 8, headDim: 128, bytesPerElem: 2 };
const mlaEq: ModelShape = { name: "70B-eq-MLA-FP16KV", paramsB: 70, layers: 80, kvHeads: 1, headDim: 128, mlaLatentDim: 576, bytesPerElem: 2 };
const node4x: GpuNode = { name: "4x80GB", gpuCount: 4, denseTflopsBf16: 989, hbmBandwidthGBs: 3350, mfuPrefill: 0.50, mbuDecode: 0.65 };
const workloads: Workload[] = [
  { name: "Daytime-RAG (6k in / 400 out, 40% hit)", rps: 18, avgInputTokens: 6000, avgOutputTokens: 400, prefixCacheHitRate: 0.4, ttftSloMs: 500, itlSloMs: 35 },
  { name: "Nighttime-Reasoning (1k in / 1.5k out, 10% hit)", rps: 12, avgInputTokens: 1000, avgOutputTokens: 1500, prefixCacheHitRate: 0.1, ttftSloMs: 400, itlSloMs: 35 },
];
for (const w of workloads) {
  console.log(`\n=== ${w.name} @ ${w.rps} RPS ===`);
  for (const m of [gqa70B, mlaEq]) console.log(m.name, sizePools(m, node4x, w, 45));
}
console.log("\n=== Interconnect transfer time for 6,000-tok GQA vs MLA prompt ===");
for (const [label, gbs] of [["NVLink-class (400 GB/s)", 400], ["IB/RoCE 400G (45 GB/s)", 45], ["100GbE TCP (11 GB/s)", 11]] as const) {
  console.log(`${label}: GQA=${transferTimeMs(6000 * kvBytesPerToken(gqa70B), gbs, 0.2).toFixed(1)} ms | MLA=${transferTimeMs(6000 * kvBytesPerToken(mlaEq), gbs, 0.2).toFixed(1)} ms`);
}
```

Verified output from running `node pd-pool-sizer.ts`:

```text
=== Daytime-RAG (6k in / 400 out, 40% hit) @ 18 RPS ===
70B-GQA-FP16KV {
  kvKBPerTok: '320.0', kvMBPerReq: '1875.0', prefillMs: '254.8',
  baseStepMs: '16.1', maxBatchPerNode: 66, pNodes: 7, dNodes: 5,
  ratio: '7:5', bulkTransferMs: '43.9', exposedLayerMs: '0.60'
}
70B-eq-MLA-FP16KV {
  kvKBPerTok: '90.0', kvMBPerReq: '527.3', prefillMs: '254.8',
  baseStepMs: '16.1', maxBatchPerNode: 235, pNodes: 7, dNodes: 2,
  ratio: '7:2', bulkTransferMs: '12.5', exposedLayerMs: '0.20'
}

=== Nighttime-Reasoning (1k in / 1.5k out, 10% hit) @ 12 RPS ===
70B-GQA-FP16KV {
  kvKBPerTok: '320.0', kvMBPerReq: '312.5', prefillMs: '63.7',
  baseStepMs: '16.1', maxBatchPerNode: 234, pNodes: 2, dNodes: 4,
  ratio: '2:4', bulkTransferMs: '7.5', exposedLayerMs: '0.14'
}
70B-eq-MLA-FP16KV {
  kvKBPerTok: '90.0', kvMBPerReq: '87.9', prefillMs: '63.7',
  baseStepMs: '16.1', maxBatchPerNode: 833, pNodes: 2, dNodes: 1,
  ratio: '2:1', bulkTransferMs: '2.3', exposedLayerMs: '0.08'
}

=== Interconnect transfer time for 6,000-tok GQA vs MLA prompt ===
NVLink-class (400 GB/s): GQA=5.1 ms | MLA=1.6 ms
IB/RoCE 400G (45 GB/s): GQA=43.9 ms | MLA=12.5 ms
100GbE TCP (11 GB/s): GQA=178.9 ms | MLA=50.5 ms
```

- **Diurnal inversion:** Daytime RAG wants a **7:5** P:D ratio; nighttime reasoning flips to **2:4 (1:2)**. A static colocated or frozen P:D fleet wastes roughly a third of its GPUs half the day.
- **Pipeline gain:** On 400G RDMA, layer-wise pipelining shrinks exposed TTFT transfer penalty for GQA from **43.9 ms** down to **0.60 ms** (assuming prefill stays slower than one layer's transfer).
- **MLA multiplier:** Shrinking KV from 320 KiB/tok to 90 KiB/tok raises max D-batch from **66 to 235** (cutting D-pool nodes from 5 to 2) and makes 400G RDMA almost free (`12.5 ms` bulk).
- **Note on units:** Binary `MiB`/`KiB` are used for RAM reporting while decimal `1e9` bytes/s is used for link bandwidth — matching standard storage and networking specs. Also note the model ignores HBM capacity limits for clarity (covered in Chapter 03).

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| DistServe | Research architecture | Pioneered goodput-oriented P/D disaggregation with separate TP/PP ratios and bandwidth-aware placement |
| Mooncake | Production serving platform | KVCache-centric disaggregated cluster separating P/D pools over an RDMA-pooled DRAM/NVMe/SSD store |
| NVIDIA Dynamo | Distributed inference framework | Coordinates P/D pools, NIXL KV transfer, SLA-driven routing, and dynamic worker autoscaling |
| SGLang PD / vLLM P/D (`kv_transfer_config`) | Open-source engines | Built-in connector abstractions (`NixlConnector`, `MooncakeConnector`, `PyNcclConnector`) for P/D handoff |

**Important nuance:** Disaggregation works only when **total cluster traffic justifies dedicated pools**. On a 1-node or 2-node deployment, splitting P and D cuts fault tolerance in half and leaves one pool idle whenever traffic skews for ten seconds.

### Practical Meaning for Node.js Backend Engineers

Your TypeScript gateway does not run CUDA kernels — it owns **lease lifetimes, backpressure, and abort propagation**. Without explicit fencing tokens and `AbortController` wiring, a disconnected browser tab leaks gigabytes of reserved D-pool HBM until the TTL expires.

```ts
// Illustrative Node.js 22+ P/D coordinator lifecycle with fencing token + abort propagation
interface KvReservation { leaseId: string; epoch: number; decodeWorkerUrl: string; blockHandles: string[] }

async function runDisaggregatedRequest(
  reqId: string,
  prompt: string,
  clientSignal: AbortSignal,
  pickPrefillUrl: () => string,
  reserveDecode: (reqId: string, signal: AbortSignal) => Promise<KvReservation>,
): Promise<Response> {
  const abort = new AbortController();
  const onClientClose = () => abort.abort(new Error("client_disconnected"));
  clientSignal.addEventListener("abort", onClientClose, { once: true });

  let reservation: KvReservation | undefined;
  try {
    reservation = await reserveDecode(reqId, abort.signal); // Reserve D blocks with short TTL
    const prefillRes = await fetch(`${pickPrefillUrl()}/internal/prefill`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-lease-epoch": String(reservation.epoch) },
      body: JSON.stringify({ reqId, prompt, target: reservation }),
      signal: abort.signal,
    });
    if (!prefillRes.ok) throw new Error(`prefill_failed:${prefillRes.status}`);

    // Open SSE stream from D only after P confirms transfer fence (or stream immediately in overlapped mode)
    return await fetch(`${reservation.decodeWorkerUrl}/internal/decode/${reqId}`, {
      headers: { "x-lease-epoch": String(reservation.epoch) },
      signal: abort.signal,
    });
  } catch (err) {
    if (reservation) {
      // Best-effort explicit release; D-side TTL reaper backs this up if network partitions
      void fetch(`${reservation.decodeWorkerUrl}/internal/leases/${reservation.leaseId}`, {
        method: "DELETE",
        headers: { "x-lease-epoch": String(reservation.epoch) },
      }).catch(() => {});
    }
    throw err;
  } finally {
    clientSignal.removeEventListener("abort", onClientClose);
  }
}
```

- **Monotonic `epoch`:** Prevents a slow, retried prefill from overwriting KV blocks that D already recycled for a newer request (identical to distributed lock fencing tokens).
- **Explicit `DELETE` plus server-side TTL:** Immediate cleanup reclaims HBM in milliseconds on normal disconnects; a TTL reaper catches hard crashes where the gateway dies before sending `DELETE`.
- **Separate health probes:** Expose P-queue depth and D-free-KV-blocks independently so Kubernetes/Envoy never routes a 16K prompt to a saturated D-worker.

---

## Trade-offs and When NOT to Use It

| Scenario | Recommended Setup | Why |
|---|---|---|
| Single GPU or 1-2 nodes | Colocated + chunked prefill | Cannot absorb asymmetric P/D burst skew; zero RDMA fabric overhead |
| Homogeneous short prompts (<512 tok) | Colocated + continuous batching | Prefill cost is tiny; transfer latency outweighs interference savings |
| Large fleet with mixed RAG/chat/code (4K-128K prompts) | Disaggregated P/D + layer-wise RDMA | Maximizes SLO goodput and right-sizes GPUs per phase |
| Cross-datacenter / slow TCP Ethernet only | Colocated per AZ (or MLA/FP8 + bulk transfer if TTFT > 2s) | Uncompressed KV transfer over 100GbE TCP dominates TTFT |

Costs you accept with P/D disaggregation: **extra NIC/fabric investment**, **dual-pool autoscaling lag** (loading a 70B model into freshly reassigned nodes takes tens of seconds to minutes unless pre-cached in host RAM/NVMe), and **higher control-plane complexity** (distributed KV lease cleanup and failure recovery).

---

## Failure Modes and Debugging

- **P/D imbalance (one pool pinned at 100%, other idle):** *Symptom:* TTFT explodes while D-pool GPU util sits at 25% (or ITL explodes while P-pool idles). *Diagnose:* Track `p_queue_wait_ms` vs `d_batch_wait_ms` separately and plot input-to-output token ratio over time. *Fix:* Enable **flexible worker pool draining** (convert idle D nodes to P nodes) and enforce admission shedding on low-priority batch traffic before P-queue exceeds SLO.
- **RDMA fabric saturation / head-of-line blocking:** *Symptom:* `exposed_transfer_ms` jumps 10× while P compute and D compute stay flat; NCCL/RDMA retries spike. *Diagnose:* Compare `ibstat` / PFC pause frame counters and NIC egress bytes/s against aggregate `RPS * kv_bytes_per_req`. *Fix:* Move KV to **FP8** (2× less wire traffic), isolate KV traffic on a dedicated rail/VLAN separate from tensor-parallel collectives, and cap concurrent outbound transfers per P-worker.
- **Orphaned KV blocks (slow HBM leak):** *Symptom:* D-pool free KV blocks drift monotonically toward zero over hours until every request stalls or OOMs. *Diagnose:* Diff `active_decode_sequences` against `reserved_kv_blocks`; orphans appear when clients drop mid-prefill. *Fix:* Enforce mandatory lease TTLs (e.g., 5–15 seconds for prefill handoff) and monotonic fencing epochs on every block release.
- **Cascading abort lag:** *Symptom:* Client cancels after 100 ms, yet P finishes a 32K prefill and transfers 10 GB of useless KV. *Diagnose:* Measure `aborted_after_dispatch_tokens`. *Fix:* Check cancellation flags between chunked/layer steps on P and tear down the RDMA transfer stream immediately.

---

## Common Misconceptions

**"Chunked prefill makes P/D disaggregation unnecessary."**
Chunked prefill eliminates catastrophic stalls by slicing prompts, yet prefill and decode still share the same GPU FLOPs, HBM bandwidth, cache lines, and TP degree. Under high load and strict ITL SLOs, chunking shrinks decode throughput and drags out long-prompt TTFT; disaggregation removes the structural interference.

**"You always need an equal 1:1 number of Prefill and Decode GPUs."**
Rarely true. Long-input RAG pipelines often run 2:1 or 3:1 P-heavy ratios, while chain-of-thought reasoning workloads flip to 1:3 or 1:4 D-heavy ratios. The ratio must shift continuously with workload shape and KV compression (FP8/MLA).

**"Moving the KV cache over the network is always slower than recomputing it."**
Compute is often far more expensive than RDMA bandwidth. For a 70B-GQA model, 400G RDMA moves 6,000 tokens in ~44 ms bulk (under 1 ms exposed with layer-wise overlap), while full prefill takes ~255 ms on 4 Hopper-class GPUs. Chapter 02 formalizes the exact break-even formula.

---

## Choosing Colocated + Chunked Prefill vs Disaggregated P/D

1. **What is your total fleet size for this model?**
   - *1–2 nodes:* Use colocated serving with chunked prefill; keep pools simple and fault-tolerant.
   - *4+ nodes with bursty traffic:* Disaggregate so P and D scale and tune parallelism independently.
2. **How tight is your ITL SLO alongside long prompts (>4K tokens)?**
   - *Relaxed ITL (>100 ms) or short prompts (<1K):* Colocation handles it cleanly.
   - *Strict ITL (<35 ms) with mixed 8K–64K RAG/agent prompts:* Disaggregate P/D to protect goodput.
3. **What interconnect links your nodes?**
   - *NVLink or 400 Gb/s+ GPUDirect RDMA:* Use disaggregated P/D with layer-wise streaming.
   - *Only shared 25–100 GbE TCP:* Stay colocated until you add RDMA or adopt MLA/aggressive KV quantization.

---

## Interview Tips

Interviewers frequently ask: *"Design a low-latency serving cluster for 50K RPS mixing 100-token chat and 32K-token RAG documents."* Structure your answer in five beats:

1. **Separate goodput from raw throughput:** Define TTFT and ITL SLOs up front and explain why colocation fails goodput under bimodal prompt lengths.
2. **Sketch asymmetric P/D pools:** Assign lower TP / compute-optimized GPUs to P and higher TP / bandwidth-optimized GPUs to D, sizing counts from Little's Law and roofline math.
3. **Specify the transfer path:** Quantify KV bytes/token (compare GQA vs MLA / FP8 KV), pick layer-wise RDMA over bulk push, and state the interconnect bandwidth budget.
4. **Address lifecycle failures:** Mention block reservation, lease TTLs, fencing epochs, orphan cleanup, and client-abort propagation.
5. **Close with dynamic rebalancing:** Show how you shift nodes between P and D as input/output ratios swing over 24 hours — plus keeping a small warm-standby pool or fast weight reload path.

---

## Exercises

1. **(Easy)** Using the formula `2 * L * H_kv * d_head * bytes`, compute the KV cache size in MiB for a 16,384-token prompt on a model with 64 layers, 8 KV heads, `head_dim=128`, in FP8 (1 byte/elem).
   <details><summary>Answer</summary>`2 * 64 * 8 * 128 * 1 = 131,072` bytes/token (128 KiB/token). Multiply by `16,384` tokens = `2,147,483,648` bytes = **2,048 MiB (2 GiB)**.</details>

2. **(Medium)** In the Hands-On calculator, Daytime RAG gave `bulkTransferMs = 43.9 ms` for GQA on 400G RDMA. At what cluster RPS (with 6,000-token inputs) does a single 400G NIC (`45 GB/s` effective) running on one P-node become saturated?
   <details><summary>Answer</summary>Each 6,000-token GQA request moves `6000 * 320 * 1024 = 1.966 GB` decimal. `45 GB/s / 1.966 GB ≈ 22.9 RPS`. Above ~18 RPS (80% utilization margin), that single NIC rail saturates and creates head-of-line blocking, requiring multi-rail NIC striping or FP8/MLA KV compression.</details>

3. **(Medium)** Why can switching from bulk push to layer-wise streaming *fail* to hide transfer latency on a very short prompt (say 128 tokens) or on a slow 100 GbE TCP link?
   <details><summary>Answer</summary>Layer-wise hiding requires `t_compute(layer l) >= t_transfer(layer l)`. On a very short prompt (tiny FLOPs per layer, fixed RDMA handshake overhead dominates) or a slow TCP link (`t_transfer` exceeds `t_compute`), every layer stalls waiting for the previous DMA to finish, exposing nearly the entire transfer time.</details>

4. **(Hard)** Design a zero-downtime P-to-D node transition when daytime RAG shifts toward nighttime reasoning. What stops you from flipping a P-node to D instantly, and what metrics prevent oscillation (flapping)?
   <details><summary>Answer</summary>You cannot flip instantly because (a) active prefills and in-flight RDMA writes must drain cleanly without aborting users, and (b) D-pools often run a different TP/EP parallelism layout or CUDA graph batch shapes requiring engine reconfiguration/re-sharding (seconds to minutes unless standby processes keep weights in CPU DRAM). Prevent flapping with hysteresis windows (e.g., sustained P:D queue-wait imbalance for 3–5 minutes), minimum dwell time per pool, and draining only one shard/replica at a time.</details>

---

## Key Takeaways

- **Colocation sacrifices goodput:** Prefill saturates FLOPs while decode starves on HBM bandwidth; chunked prefill softens stalls but cannot eliminate structural interference.
- **Disaggregation decouples everything:** P and D pools independently choose GPU SKU, TP/PP/EP degree, batch size caps, and replica counts.
- **Size P and D separately:** Use uncached input tokens/sec for P and Little's Law concurrency under ITL budget for D — and expect the ratio to invert across diurnal workloads.
- **Layer-wise RDMA hides transfer latency:** Overlapping layer `l` DMA behind layer `l+1` compute turns tens of milliseconds of bulk transfer into sub-millisecond exposed tail latency on 400G fabrics.
- **Architecture dictates wire cost:** MLA and FP8 KV caches cut both transfer bandwidth and D-pool HBM consumption by 2×–4× compared to FP16 GQA.
- **Control-plane hygiene prevents leaks:** Treat KV handoffs like distributed leases with TTLs, monotonic fencing epochs, and end-to-end `AbortController` propagation.

---

## Learning Resources

### YouTube (Search Terms)
- "DistServe disaggregating prefill and decode OSDI"
- "NVIDIA Dynamo disaggregated inference NIXL architecture"
- "Mooncake KVCache-centric disaggregated serving FAST"

### Books & Courses
- *Designing Data-Intensive Applications* (Martin Kleppmann) — fencing tokens, leases, and backpressure patterns that map directly to P/D coordinators
- *Systems Performance* (Brendan Gregg) — queue theory, Little's Law, and network/PCIe bottleneck methodology

### Articles
- "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving" (OSDI 2024 paper)
- "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving" (FAST 2025 paper)
- "NVIDIA Dynamo Documentation — Disaggregated Serving & NIXL" (developer docs)
- "vLLM & SGLang P/D Disaggregation Design Docs" (official engine docs)

---

[Next: Hierarchical KV Caching & Cluster Routing →](../02-hierarchical-kv-caching-and-cluster-routing/README.md) | [Back to 01 - Distributed Inference & Serving Index](../README.md)
