# AI Capacity Estimation & SLA Engineering

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [01 - Memory Hierarchy, Roofline & Interconnects](../01-memory-hierarchy-roofline-and-interconnects/README.md), [AI System Design Overview](../../../AIEngineering/09-expert/01-ai-system-design/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Budget GPU VRAM completely across model weights, CUDA graphs, activations, runtime fragmentation, and the **KV-cache pool**.
- Apply **Little's Law** correctly to bursty, heavy-tailed LLM workloads where output length varies 10x across requests.
- Separate **throughput** from **goodput** — the fraction of requests meeting both TTFT and TPOT/ITL SLOs simultaneously.
- Account for **co-located prefill/decode clock sharing**, utilization derating (MFU/MBU), and TP interconnect sync inside one spreadsheet or Node.js script.
- Size multi-node replica fleets with **N+1/N+2 failover** and express cost cleanly in **GPU-hours** before plugging in vendor pricing.

---

## Introduction

Try sizing a restaurant for Saturday dinner by taking monthly revenue, dividing by 30 days, and dividing again by 12 open hours. You would buy two stove burners, hire one cook, and watch angry customers walk out by 7:15 PM.

In Node.js backend systems, you already reject "average RPS" sizing — you calculate peak RPS, connection-pool saturation, P99 latency, and failover capacity. AI serving adds a sharper constraint: every active request pins **hundreds of megabytes to multiple gigabytes of stateful KV cache** inside GPU HBM for 10 to 60 seconds, and one giant prompt steals compute from every other diner in the room.

Building that complete multi-node budget — from VRAM bytes to tail-latency **goodput** and failover GPU-hours — is **AI capacity estimation and SLA engineering**. (For basic API token cost estimates, see [AI System Design Overview](../../../AIEngineering/09-expert/01-ai-system-design/README.md).)

---

## The Problem It Solves

Naive "total tokens / GPU tok/s" math routinely under-sizes production clusters by 2x to 4x. Here is what breaks when you skip rigorous SLA sizing:

- **Forgetting co-located time sharing:** Prefill compute and decode bandwidth share the *same* GPU clock on standard replicas; taking `min(prefill_rps, decode_rps)` ignores that both eat into one 100% time budget.
- **Sizing VRAM for weights only:** Loading a 70B FP8 model onto an 80 GB card leaves barely enough room for runtime buffers and maybe two concurrent users.
- **Ignoring KV-cache heavy tails:** Sizing for an average 2K context while 1% of requests hit 32K silently triggers eviction, preemption, and cascading TTFT blowouts.
- **Optimizing throughput instead of goodput:** Pushing continuous batch size up always makes raw `tokens/s` look prettier on dashboards right up until P99 TTFT breaks your contract.

---

## Core Concepts

### Multi-GPU VRAM Anatomy

Never treat 80 GB (or 141 GB / 192 GB) of GPU HBM as usable KV space. Carve the per-replica VRAM budget top-down before quoting concurrency:

```mermaid
flowchart LR
    TOTAL["Total Replica VRAM (TP x GPU HBM)"]
    TOTAL --> W["Model Weights (params x bytes_per_param)"]
    TOTAL --> OH["Runtime Overhead (CUDA graphs, activations, NCCL buffers, margin)"]
    TOTAL --> KV["Usable KV-Cache Pool (paged blocks)"]
    KV --> AVG["Typical Active Sessions"]
    KV --> TAIL["P99 Long-Context Spike Buffer"]
```

![Diagram 1](./images/diagram-1.svg)


- **Weights:** `params * bytes_per_param` (plus modest quantization scale metadata).
- **Overhead:** Framework workspace, activation scratchpad (peaks during chunked prefill), NCCL communication buffers, and captured **CUDA graphs**. Plan **4–10 GB per GPU** illustratively depending on engine, batch cap, and TP size — measure on the real runtime.
- **KV pool:** Everything left over, multiplied by a **safe occupancy cap** (commonly 70–85% for sizing) so bursty arrivals do not trigger request preemption and recomputation storms.

For exact KV bytes per token (full attention formula):

```text
KV bytes / token = 2 (K and V) * num_layers * num_kv_heads * head_dim * kv_bytes_per_elem
```

Chapter 04 shows how GQA vs MHA vs **Multi-head Latent Attention (MLA)** shifts this multiplier by 8x–30x.

### Latency Metrics and Goodput

Production LLMs are graded on **four** latency metrics — never just "total latency":

```mermaid
flowchart LR
    Q["Queue Wait"] --> P["Prefill Compute"]
    P --> F["First Token Emitted (TTFT)"]
    F --> D1["Token 2 (ITL)"]
    D1 --> D2["Token 3 (ITL)"]
    D2 --> DN["Token N (Avg = TPOT)"]
    DN --> G{"Both TTFT <= SLO and TPOT <= SLO?"}
    G -->|Yes| OK["Goodput (+1)"]
    G -->|No| BAD["Wasted / Breached SLA"]
```

![Diagram 2](./images/diagram-2.svg)


- **TTFT (Time to First Token):** Queue wait + prefill time (+ any KV transfer time in disaggregated setups). Dominates perceived snappiness.
- **ITL (Inter-Token Latency):** Gap between any *two consecutive* tokens. A single 800 ms stall mid-stream ruins reading flow even when the average looks fine.
- **TPOT (Time Per Output Token):** `(end_to_end - TTFT) / (output_tokens - 1)`. Smooth average decode pace; easier to report, hides spiky ITL stalls.
- **Goodput:** Successful requests per second that **simultaneously meet every SLO** (`TTFT <= S_ttft` AND `TPOT/P99_ITL <= S_tpot`).

```mermaid
xychart-beta
    title "Illustrative Throughput vs Goodput Under Offered Load (RPS)"
    x-axis "Offered RPS per Replica" [1, 2, 3, 4, 5, 6]
    y-axis "Effective Requests / Sec" 0 --> 6
    line [1.0, 2.0, 3.0, 3.6, 4.1, 4.3]
    line [1.0, 2.0, 2.9, 2.4, 1.1, 0.3]
```

![Diagram 3](./images/diagram-3.svg)


The upper curve (raw throughput) keeps creeping up as queues deepen. The lower curve (**goodput**) plunges off a cliff the moment queueing pushes P99 TTFT past the SLO.

### Little's Law With Burstiness and Heavy Tails

From backend queueing theory, `L = lambda * W`: average concurrent active requests (`L`) equals arrival rate (`lambda`, req/s) times average residency time (`W`, seconds).

In AI serving, **two multipliers break textbook averages**:

1. **Poisson + traffic burstiness (`B_burst`):** Real SaaS users click "Generate" in waves (top-of-hour crons, Slack mentions). Using `1.3x–2.0x` on peak 1-minute RPS protects short-window P99 TTFT.
2. **Heavy-tailed prompt & output lengths:** Unlike 50 ms REST calls, LLM lengths follow log-normal / Pareto-like tails. A request with 8x more output tokens holds a KV slot **8x longer**; a 16K prompt holds **8x more VRAM** simultaneously. Always compute concurrency with **both** average residency *and* a P95/P99 KV footprint stress check.

### Utilization Derating (MFU / MBU) and Headroom

Never plug datasheet peaks into production spreadsheets:

- **MFU (Model FLOPs Utilization):** Realistic serving prefill achieves roughly **35%–60%** of peak dense tensor FLOPs (varies heavily by sequence length, kernel stack, and quantization).
- **MBU (Model Bandwidth Utilization):** Realistic decode achieves roughly **50%–75%** of peak HBM bandwidth before launch overhead, KV paging indirection, and TP sync.
- **Failover headroom (`N + 1` or `N + 2`):** One GPU/node dies every few weeks at scale, and Kubernetes rolling updates or AZ drains pull nodes offline. Add `+1` replica minimum per pool — `+2` for multi-AZ critical SLAs — *plus* an autoscaling warm buffer if cold image pulls + weight loading take 2–8 minutes.

---

## How It Works (Step by Step)

Follow this seven-step sizing loop on every architecture doc or design interview:

1. **Define SLOs and traffic shape:** Peak 1-minute RPS, burst multiplier, avg & P99 prompt tokens, avg & P99 output tokens, target `TTFT` and `TPOT` (at P95 or P99), and failover class (`N+1` or `N+2`).
2. **Pick precision and TP degree:** Choose weight format (e.g., FP8 vs BF16) and minimum `TP` inside a single scale-up domain so weights + overhead leave substantial KV headroom (typically >= 30–50% of total VRAM).
3. **Compute KV pool and safe concurrency:** Derive `kv_bytes_per_token`, divide usable KV pool by average request footprint, and apply a 70–85% safety cap (`activeBatch`). Cross-check against P99 context size.
4. **Apply Little's Law:** Compute residency `W = TTFT_target + avg_out * TPOT_target`, then `L = (peakRps * burstMultiplier) * W`.
5. **Compute derated step latency:** Verify `estTPOT = HBM_read_time / MBU + TP_AllReduce_time + jitter_ms <= TPOT_target`.
6. **Combine prefill & decode on the shared clock:** For co-located replicas, `replicaRpsCap = 1 / (1 / prefillRpsCap + 1 / decodeRpsCap)`. (If using disaggregated P/D from Section 01, size prefill and decode pools independently and add KV-transfer NIC bandwidth!)
7. **Take the binding constraint, add failover, quote GPU-hours:** `base = max(ceil(effRps / replicaRpsCap), ceil(L / activeBatch))`, add `N+k`, multiply by `tpSize * 730` for monthly GPU-hours (`cost = gpuHours * yourContractedRate`).

---

## Hands-On Example

Run this self-contained TypeScript capacity estimator directly with **Node.js 22+** (native type stripping; zero dependencies). All specs, derating ratios, and rates are illustrative planning inputs.

```ts
// Multi-node LLM capacity & SLA estimator (Node.js 22+ native TypeScript)
// All hardware specs, MFU/MBU derating factors, and rates are illustrative planning inputs.

interface ModelSpec {
  name: string; paramsB: number; weightBytesPerParam: number;
  layers: number; kvHeads: number; headDim: number; kvBytesPerElem: number;
}
interface GpuSpec {
  name: string; vramGB: number; hbmBwTBps: number; peakTflops: number; nvlinkBwGBps: number;
}
interface WorkloadSpec {
  peakRps: number; avgPromptTokens: number; avgOutputTokens: number; p99ContextTokens: number;
  burstMultiplier: number; targetTtftMs: number; targetTpotMs: number;
  mbuDerating: number; mfuDerating: number; failoverExtraReplicas: number;
}

const model: ModelSpec = {
  name: "70B-GQA-FP8", paramsB: 70, weightBytesPerParam: 1.0,
  layers: 80, kvHeads: 8, headDim: 128, kvBytesPerElem: 1.0,
};
const gpu: GpuSpec = {
  name: "80GB-HBM3e-class", vramGB: 80, hbmBwTBps: 3.35, peakTflops: 1980, nvlinkBwGBps: 450,
};
const workload: WorkloadSpec = {
  peakRps: 20, avgPromptTokens: 2048, avgOutputTokens: 512, p99ContextTokens: 8192,
  burstMultiplier: 1.6, targetTtftMs: 500, targetTpotMs: 35,
  mbuDerating: 0.6, mfuDerating: 0.45, failoverExtraReplicas: 2,
};

const tpSize = 2; // 2x80GB = 160GB VRAM per replica
const kvBytesPerToken = 2 * model.layers * model.kvHeads * model.headDim * model.kvBytesPerElem;
const replicaVramGB = tpSize * gpu.vramGB;
const weightVramGB = model.paramsB * model.weightBytesPerParam;
const runtimeOverheadGB = tpSize * 6.5; // CUDA graphs, activations, NCCL buffers, margin
const kvPoolGB = replicaVramGB - weightVramGB - runtimeOverheadGB;

const kvPerAvgReqGB = ((workload.avgPromptTokens + workload.avgOutputTokens) * kvBytesPerToken) / 1e9;
const kvPerP99ReqGB = (workload.p99ContextTokens * kvBytesPerToken) / 1e9;
const maxConcurrentAvg = Math.floor(kvPoolGB / kvPerAvgReqGB);
const maxConcurrentP99 = Math.floor(kvPoolGB / kvPerP99ReqGB);

const avgServiceTimeSec = (workload.targetTtftMs + workload.avgOutputTokens * workload.targetTpotMs) / 1000;
const effectivePeakRps = workload.peakRps * workload.burstMultiplier;
const requiredConcurrency = effectivePeakRps * avgServiceTimeSec; // Little's Law: L = lambda * W

const replicaPeakTflops = tpSize * gpu.peakTflops * workload.mfuDerating;
const replicaHbmBwGBps = tpSize * gpu.hbmBwTBps * 1000 * workload.mbuDerating;

const activeBatch = Math.floor(maxConcurrentAvg * 0.7); // 70% KV occupancy safety cap
const decodeBytesPerStepGB = weightVramGB + activeBatch * kvPerAvgReqGB;
const decodeStepMs = (decodeBytesPerStepGB / replicaHbmBwGBps) * 1000;
const tpAllReduceBytesMB = (activeBatch * 8192 * 2) / 1e6; // hidden_dim=8192 BF16 activation
const ringFactor = (2 * (tpSize - 1)) / tpSize; // bytes sent per GPU per ring AllReduce
const tpLayersSyncMs = ((2 * model.layers * ringFactor * tpAllReduceBytesMB) / (gpu.nvlinkBwGBps * 1000)) * 1000;
const estTpotMs = decodeStepMs + tpLayersSyncMs + 2.0; // +2ms illustrative launch/hop jitter

const prefillFlopsPerReqT = (2 * model.paramsB * workload.avgPromptTokens) / 1e3;
const prefillRpsCap = replicaPeakTflops / prefillFlopsPerReqT;
const decodeRpsCap = activeBatch / (workload.avgOutputTokens * (estTpotMs / 1000));
const colocatedRpsCap = 1 / (1 / prefillRpsCap + 1 / decodeRpsCap); // shared GPU clock

const activeReplicasByThroughput = Math.ceil(effectivePeakRps / colocatedRpsCap);
const activeReplicasByKv = Math.ceil(requiredConcurrency / activeBatch);
const totalReplicas = Math.max(activeReplicasByThroughput, activeReplicasByKv) + workload.failoverExtraReplicas;
const totalGpus = totalReplicas * tpSize;

console.log("=== Capacity Estimation Report ===");
console.log(`Model: ${model.name} | TP=${tpSize} x ${gpu.name} (${replicaVramGB} GB/replica)`);
console.log(`KV bytes/token: ${kvBytesPerToken.toLocaleString()} B (${(kvBytesPerToken / 1024).toFixed(1)} KiB)`);
console.log(`VRAM split: weights=${weightVramGB} GB | overhead=${runtimeOverheadGB} GB | KV pool=${kvPoolGB.toFixed(1)} GB`);
console.log(`KV/req: avg(2.5k)=${(kvPerAvgReqGB * 1000).toFixed(1)} MB | P99(8k)=${(kvPerP99ReqGB * 1000).toFixed(1)} MB`);
console.log(`Max KV concurrency: avg=${maxConcurrentAvg} | P99=${maxConcurrentP99} | 70% cap=${activeBatch}`);
console.log(`Little's Law L (eff ${effectivePeakRps} RPS * ${avgServiceTimeSec.toFixed(2)}s): ${requiredConcurrency.toFixed(1)} active reqs`);
console.log(`Est TPOT @ B=${activeBatch}: ${estTpotMs.toFixed(1)} ms (HBM=${decodeStepMs.toFixed(1)} ms, TP sync=${tpLayersSyncMs.toFixed(2)} ms, jitter=2.0 ms)`);
console.log(`Replica RPS cap: prefill=${prefillRpsCap.toFixed(2)} | decode=${decodeRpsCap.toFixed(2)} | co-located=${colocatedRpsCap.toFixed(2)}`);
console.log(`Replicas: by throughput=${activeReplicasByThroughput} | by KV=${activeReplicasByKv} | +N+${workload.failoverExtraReplicas}=${totalReplicas}`);
console.log(`Total GPUs: ${totalGpus} | Monthly GPU-hours (730h): ${(totalGpus * 730).toLocaleString()}`);
console.log(`Estimated goodput check: TPOT ${estTpotMs <= workload.targetTpotMs ? "PASS" : "FAIL"} (${estTpotMs.toFixed(1)} <= ${workload.targetTpotMs} ms)`);
```

Executed output (`node ch02_capacity.ts`):

```text
=== Capacity Estimation Report ===
Model: 70B-GQA-FP8 | TP=2 x 80GB-HBM3e-class (160 GB/replica)
KV bytes/token: 163,840 B (160.0 KiB)
VRAM split: weights=70 GB | overhead=13 GB | KV pool=77.0 GB
KV/req: avg(2.5k)=419.4 MB | P99(8k)=1342.2 MB
Max KV concurrency: avg=183 | P99=57 | 70% cap=128
Little's Law L (eff 32 RPS * 18.42s): 589.4 active reqs
Est TPOT @ B=128: 33.5 ms (HBM=30.8 ms, TP sync=0.75 ms, jitter=2.0 ms)
Replica RPS cap: prefill=6.22 | decode=7.46 | co-located=3.39
Replicas: by throughput=10 | by KV=5 | +N+2=12
Total GPUs: 24 | Monthly GPU-hours (730h): 17,520
Estimated goodput check: TPOT PASS (33.5 <= 35 ms)
```

- **The co-located clock shock:** Naive `min(6.22, 7.46) = 6.22 RPS` would buy 6 active replicas (12 GPUs). Adding the shared-clock formula `1 / (1/6.22 + 1/7.46) = 3.39 RPS` reveals you actually need **10 active replicas (+2 failover = 24 GPUs, 17,520 GPU-hours/month)**.
- **KV tail sanity check:** Average concurrency is 128 slots, yet just **57** simultaneous 8K prompts fill the entire 77 GB KV pool — proving why admission control matters.
- **Cost formula without fake pricing:** Multiply `17,520 GPU-hours` by your actual cloud on-demand, reserved, or bare-metal hourly rate (rates vary sharply by region, commitment, and GPU generation).

---

## Real-World Examples / In Practice

| Tool / Concept | Category | How Teams Use It for Capacity & SLAs |
|---|---|---|
| **Vidur / GenZ-style simulators** | Serving simulators | Model prefill/decode latency distributions across TP/PP grids before renting hardware |
| **vLLM / SGLang / TRT-LLM benchmarks** | Empirical load drivers | Replay *production prompt-length histograms* (not synthetic fixed lengths) to locate the goodput knee |
| **Sliding-window goodput SLO** | SRE metric | Alert on fraction of requests meeting `TTFT <= X` AND `ITL_P99 <= Y` instead of GPU % utilization |
| **Chunked prefill** | Scheduler control | Slices huge prefills into smaller chunks so decode ITL spikes stay bounded |
| **Queue-time admission control** | API gateway guard | Sheds low-priority batch jobs with `429 Retry-After` before queue wait triggers goodput collapse |

**Important nuance:** High GPU compute utilization (`>90%`) does **not** mean healthy serving. It often signals prefill overload or memory thrashing causing catastrophic P99 TTFT. Track **goodput**, **KV cache occupancy**, **preemption count**, and **queue depth** together.

### Practical Meaning for Node.js Backend Engineers

Just like a Node.js API enforces concurrency caps to protect event-loop lag and DB pools, your AI gateway needs an **admission guard driven by goodput**, not blind retries (retries amplify overload during goodput collapse):

```ts
// Rolling goodput & shed-load gate (Node.js 22+ TypeScript, illustrative middleware logic)
interface Sample { ttftMs: number; tpotMs: number; }

export function evaluateGoodputGate(samples: Sample[], ttftSloMs: number, tpotSloMs: number, minGoodput = 0.98) {
  if (samples.length === 0) return { goodput: 1, shedLowPriority: false };
  const ok = samples.filter((s) => s.ttftMs <= ttftSloMs && s.tpotMs <= tpotSloMs).length;
  const goodput = ok / samples.length;
  return { goodput, shedLowPriority: goodput < minGoodput };
}
```

- **Fail fast for batch traffic:** When `shedLowPriority` flips true, return `429` with jittered `Retry-After` to async summarization jobs while preserving GPU capacity for interactive chat.
- **No blind client retries:** Configure SDK retry policies with circuit breakers; retrying a timed-out 8K prefill doubles queue depth and keeps goodput pinned near zero.
- **Feed autoscalers with KV + queue metrics:** Kubernetes HPA on CPU % is useless for GPU pods; scale on **requests waiting in queue** and **KV-cache utilization %** (with conservative cool-downs for slow model-load cold starts).

---

## Trade-offs and When NOT to Use It

| Choice | Gain | Trade-off | Avoid When |
|---|---|---|---|
| **Aggressive over-provisioning (`+50%` headroom)** | Effortless P99 compliance during bursts | Burns GPU-hours idle off-peak | Batch/offline jobs tolerate minutes of queueing |
| **Strict admission control (`429` early)** | Protects P99 goodput for admitted users | Drops/delays excess traffic visibly | Traffic is soft async work best absorbed in BullMQ/Kafka |
| **Smaller KV safety cap (60% vs 85%)** | Zero preemptions during length spikes | Needs more replicas for same concurrency | Workloads have strictly capped, uniform prompt lengths |
| **Longer TPOT SLO (50 ms vs 25 ms)** | Much larger batch size, cuts GPU cost | Feels noticeably sluggish for live coding/voice | Real-time voice or interactive agent loops |

---

## Failure Modes and Debugging

- **Symptom: P99 TTFT spikes to 10s+ while average TTFT looks fine.**
  - *Cause:* **Head-of-line blocking** from unchunked 16K–64K prefills hogging compute, or a handful of huge contexts forcing KV preemptions.
  - *Fix:* Enable chunked prefill, cap max prompt tokens per pool, and route long contexts to a dedicated pool.
- **Symptom: Preemption counter jumps alongside flat tok/s.**
  - *Cause:* Active KV blocks exceeded HBM pool; the engine evicts/recomputes or swaps requests mid-generation, burning double compute.
  - *Fix:* Lower `max_num_seqs` / admission cap, verify `kv_cache_dtype` (e.g., FP8 KV after accuracy eval), or add replicas.
- **Symptom: Autoscaling reacts too late to morning traffic ramps.**
  - *Cause:* Pulling multi-GB container images and loading 70B+ weights into VRAM takes minutes, not seconds.
  - *Fix:* Schedule predictive pre-warming before known traffic peaks, cache model weights on local NVMe/node-local DaemonSets, and keep a warm standby pool.

---

## Common Misconceptions

- **"If average GPU utilization is 85%, our cluster is sized right."**
  Correction: Utilization ignores SLO compliance. You can sit at 98% utilization with **0% goodput** because every request queued past TTFT.
- **"Sizing for P50 prompt and output lengths leaves plenty of room if I add 20%."**
  Correction: LLM traffic is **heavy-tailed**; P99 contexts are commonly 4x–10x larger than P50, draining KV pools faster than linear buffers absorb.
- **"Scaling TP from 2 to 4 always doubles my replica RPS capacity."**
  Correction: At high concurrency, you pay extra `AllReduce` barriers across more ranks and may lose KV-efficiency gains if activations/buffers replicate. Benchmark TP=2 vs TP=4 explicitly.
- **"Goodput is the same as availability (`200 OK` rate)."**
  Correction: Returning `200 OK` after a 6-second TTFT on a 500 ms SLA counts as **100% availability and 0% goodput**.

---

## Choosing Vertical Scale (TP) vs Horizontal Scale (DP Replicas)

1. **Does one replica already hit your P99 TPOT SLO at realistic batch size?**
   - *No:* Scale **vertically** (`TP` up inside one NVLink/UALink node) to increase per-step HBM bandwidth per request.
   - *Yes:* Scale **horizontally** by adding independent DP replicas so blast radius stays small and throughput scales linearly.
2. **Are you handling short high-QPS traffic or sparse huge-context traffic?**
   - *Short high-QPS:* Prefer smaller TP (e.g., TP=1 or TP=2) with many DP replicas for maximum goodput per GPU-hour and graceful `N+1` failover.
   - *Sparse huge-context:* Use higher TP (e.g., TP=4 or TP=8) so a single replica carries enough HBM to hold massive KV sequences without hitting the preemption wall.

---

## Interview Tips

When asked to estimate GPU count for "50M requests/day chatbot with 500 ms TTFT":

1. **Convert daily volume to peak RPS explicitly:** Daily average (`50M / 86400 ≈ 579 RPS`) times a peak-to-average factor (`3x–5x` diurnal + burst). Never size for flat midnight traffic.
2. **Carve VRAM visibly:** Weights -> overhead -> usable KV pool -> 70–80% occupancy cap -> max concurrency per replica.
3. **Always run Little's Law:** Multiply peak RPS by residency (`TTFT + out_tokens * TPOT`), then compare KV-bound replicas vs throughput-bound replicas (remembering the **co-located clock** formula!).
4. **End with goodput, failover, and GPU-hours:** Mention `N+2` redundancy, multi-AZ drains, admission shedding, and give the cost formula in **GPU-hours** rather than guessing stale cloud prices.

---

## Exercises

1. **(Easy)** A serving pool runs at 100 RPS; 85 requests/s meet both TTFT and TPOT SLOs, 10 breach TTFT only, 3 breach TPOT only, and 2 return `503`. What are availability and goodput?
   <details><summary>Answer</summary>Availability = `98 / 100 = 98%`. Goodput = `85 / 100 = 85%` (only requests meeting *both* latency SLOs count).</details>

2. **(Easy)** A replica handles `10 req/s` average with `TTFT = 0.4 s` and generates `400` tokens at `30 ms/token`. By Little's Law, how many requests are resident on average?
   <details><summary>Answer</summary>Residency `W = 0.4 + 400 * 0.030 = 12.4 s`. `L = 10 * 12.4 = 124` concurrent requests holding KV slots.</details>

3. **(Medium)** Re-run the Chapter 02 model mental math if `kvBytesPerElem` changes from FP8 (`1 B`) to BF16 (`2 B`) on the same `TP=2 x 80GB` replica. What happens to `kvPerAvgReqGB`, `activeBatch`, and whether `TP=2` still works cleanly?
   <details><summary>Answer</summary>KV per token doubles from `160 KiB` to `320 KiB`, so avg request KV doubles to `~839 MB` (`P99 8K` = `~2.68 GB`). `77 GB / 0.839 GB = 91` max avg (`70%` cap = `63` concurrent, P99 cap = just `28`!). Concurrency drops in half, forcing nearly double the KV-bound replicas or moving to `TP=4` / FP8 KV cache.</details>

4. **(Medium)** A co-located replica has `prefillRpsCap = 8` and `decodeRpsCap = 8`. Compare the naive capacity estimate vs the shared-clock co-located estimate.
   <details><summary>Answer</summary>Naive `min(8, 8) = 8 RPS`. Shared-clock co-located `1 / (1/8 + 1/8) = 4 RPS` — half as much! Disaggregating prefill and decode recovers part of that gap at the cost of KV network transfer and routing complexity.</details>

5. **(Hard)** You serve a multi-tenant API: Tenant A sends 2K-token interactive chats (strict 400 ms TTFT), while Tenant B sends 16K-token async document summaries. How do you design queueing, admission control, and pool separation to guarantee Tenant A's goodput without paying 2x idle GPU cost?
   <details><summary>Answer</summary>Put Tenant B behind a durable queue (BullMQ/Kafka) with a separate consumer concurrency limit and looser SLOs. Route Tenant A to a priority pool (or priority lane in the scheduler) with KV quota reservations and strict `429`/shedding for overflow. When Tenant A is quiet off-peak, let Tenant B opportunistically drain into spare slots with preemption/chunked-prefill enabled so high-priority Tenant A always preempts background work cleanly.</details>

---

## Key Takeaways

- **VRAM is not "model size":** subtract weights, CUDA graphs, activations, NCCL buffers, and a 15–30% KV safety margin before claiming concurrency.
- **Co-located replicas share one GPU clock:** combine prefill and decode caps with `1 / (1/P + 1/D)`, not `min(P, D)`.
- **Little's Law needs tail checks:** average concurrency hides heavy-tailed prompt lengths that drain KV pools overnight.
- **Measure goodput, not just GPU % or throughput:** throughput climbs even after P99 queue wait destroys SLA compliance.
- **Always include `N+1`/`N+2` failover and cold-start buffers:** GPU replacement and multi-GB weight loading take minutes, not milliseconds.
- **Protect goodput with gateway admission control:** shed low-priority traffic early and ban blind retries during saturation.

---

## Learning Resources

### YouTube (Search Terms)
- `LLM serving goodput TTFT TPOT ITL explained`
- `DistServe goodput prefill decode disaggregation OSDI`
- `vLLM continuous batching preemption KV cache sizing`
- `Little's Law tail latency capacity planning backend`

### Books & Courses
- *Designing Data-Intensive Applications* by Martin Kleppmann (tail latency, queueing, backpressure)
- *Site Reliability Engineering* (Google — SLOs, error budgets, graceful degradation)
- *Full Stack Deep Learning* / MLSys serving lectures (deployment sizing and benchmarking)

### Articles
- Zhong et al. — "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving"
- Agrawal et al. — "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" (chunked prefill)
- Anyscale / vLLM engineering blogs — benchmark methodology for P99 TTFT and ITL

---

[← Previous: Memory Hierarchy, Roofline & Interconnects](../01-memory-hierarchy-roofline-and-interconnects/README.md) | [Next: AI Storage & State Architecture →](../03-ai-storage-and-state-architecture/README.md) | [Back to 00 - Systems Math, Roofline & AI Storage Index](../README.md)
