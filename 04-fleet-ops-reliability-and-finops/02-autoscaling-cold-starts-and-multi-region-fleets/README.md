# Autoscaling, Cold Starts & Multi-Region Fleets

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - GPU Cluster Orchestration & Scheduling](../01-gpu-cluster-orchestration-and-scheduling/README.md), [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Explain why **CPU and RAM Horizontal Pod Autoscalers (HPAs)** completely miss LLM saturation and trigger outages.
- Configure **KEDA / Prometheus custom-metric autoscaling** driven by **KV-cache utilization, waiting queue depth, preemption rate, and TTFT/ITL burn rate**.
- Dissect the **7-stage GPU cold start** and cut wake-up time from ~8 minutes to ~15–40 seconds using weight streaming, NVMe caches, lazy images, compiled-graph caches, and standby pools.
- Engineer **spot / preemptible GPU failover** with graceful drain hooks and multi-SKU fallback pools.
- Balance **latency, quota availability, data residency, and egress cost** across multi-region and multi-cloud GPU fleets.

---

## Introduction

Think of opening extra checkout lanes in a supermarket based solely on how sweaty the cashiers look. At 5:30 PM, the cashiers look calm — their arms barely move — while customers are backed up to the frozen-food aisle because the conveyor belts and bagging racks are 100% full. You leave two lanes open, customers abandon their carts, and by the time you call backup staff from the warehouse across town, the dinner rush is over.

That is CPU-based autoscaling on LLM servers. Serving throughput hits a wall on **GPU HBM (KV-cache slots) and memory bandwidth**, while container CPU hovers calmly around 35–45%. Solving both the **signal problem** and the **8-minute warehouse walk** defines modern GPU **autoscaling, cold starts, and multi-region fleet operations**.

---

## The Problem It Solves

Standard cloud autoscaling assumes a Node.js pod boots in 2 seconds and saturates CPU at 70%. Every part of that contract fails for inference fleets:

- **Silent saturation under CPU HPA:** Decode-bound LLM serving spends microseconds launching CUDA kernels while waiting on HBM bandwidth; CPU barely moves even as `waiting_queue` hits 200 requests and TTFT spikes to 30 seconds.
- **Scale-too-late cold starts:** Even with perfect metrics, booting a fresh GPU VM, pulling a 15 GB container image, downloading 140 GB of FP16/FP8 weights, and capturing CUDA graphs takes 5–10 minutes — longer than many traffic spikes last.
- **Flapping & thrashing:** Scaling down aggressively during a 3-minute lull evicts hot **prefix/KV caches** and pays the cold-start tax twice when the next burst arrives.
- **Sudden spot revocation:** Cloud providers reclaim spot GPUs with 30 seconds to 2 minutes warning; naive SIGTERM handling drops streaming SSE tokens mid-sentence and breaks agent tool workflows.
- **Single-region quota ceilings:** Unlike vCPUs, H100/H200/B200 quotas are physically scarce per availability zone. Auto-scaling past AZ quota fails silently with `InsufficientInstanceCapacity`.

---

## Core Concepts

### Why CPU/RAM HPA Breaks (and What to Scale On Instead)

Replace resource metrics with **saturation and SLA-burn signals** scraped from vLLM/SGLang/TensorRT-LLM Prometheus endpoints via **KEDA** or a custom Prometheus Adapter:

| Metric | Healthy Range (Illustrative) | Why It Beats CPU/RAM | Caveat |
|---|---|---|---|
| **KV-cache utilization %** | 60–80% target | Directly measures remaining HBM concurrency before preemption | Spike-sensitive; smooth with 30–60 s window |
| **Waiting queue depth** | 0–5 per replica | Leading indicator that current KV + batch budget is exhausted | Meaning varies with prompt length; normalize by token backlog |
| **Preemption / swap rate** | ~0 / sec | Catches KV thrash immediately before tail latency explodes | Reactive; scale up *before* sustained preemption |
| **TTFT / ITL burn rate** | `< 1.0` error budget burn | Ties scaling directly to user-facing SLA pain | Lagging during long-context bursts |
| **GPU-util / Duty cycle** | Secondary guard only | Useful to spot stalled replicas (0% util while queued!) | Can read 99% while severely overloaded or under-batched |

```mermaid
flowchart LR
    V["Inference Replicas (vLLM / SGLang)"] --> P["Prometheus Scrape (KV%, Queue, Preemptions, TTFT)"]
    P --> K["KEDA ScaledObject (Composite Target + Cooldown)"]
    K --> D["Replica Scale Decision"]
    D --> W["Warm Standby Pool (Fastest)"]
    D --> C["Cold Node Pool (Spot / On-Demand / Multi-AZ)"]
```

![Diagram 1](./images/diagram-1.svg)


Always pair **fast scale-up** (zero or 15 s stabilization window) with **slow, asymmetric scale-down** (5–15 min stabilization window, max 10–25% replicas per step) so hot KV prefix caches survive brief traffic dips.

### Anatomy of a GPU Cold Start (8 Minutes → 15–40 Seconds)

Every second of cold start is visible when your queue is backing up. Break the waterfall down stage by stage (durations below are **illustrative ranges** — exact times vary heavily by GPU SKU, model size, network NIC, and cloud region):

```mermaid
flowchart LR
    A["1. VM Boot + Quota (60-180s)"] --> B["2. Driver/CUDA Init (20-45s)"]
    B --> C["3. Image Pull 10-20GB (45-120s)"]
    C --> D["4. Weight Download 40-140GB (60-180s)"]
    D --> E["5. Deserialize to HBM (15-40s)"]
    E --> F["6. CUDA Graph + Compile (20-90s)"]
    F --> G["7. Readiness Probe (5-10s)"]
```

![Diagram 2](./images/diagram-2.svg)


Here is how high-maturity fleets crush each bottleneck without magic:

| Cold-Start Stage | Naive Time (Illustrative) | Optimization Lever | Optimized Time (Illustrative) |
|---|---|---|---|
| **1–2. VM Boot + Driver** | 80–225 s | **Pre-warmed standby pool** (already booted, daemonset ready; or lower-cost CPU-parked GPU reservation) | **0 s** (from warm pool) |
| **3. Container Image Pull** | 45–120 s | **SOCI / eStargz lazy snapshotter**, slim runtime layers (strip build compilers), node-local registry mirror | **3–8 s** |
| **4. Weight Download** | 60–180 s | **Local NVMe cache** (instance store) or **RDMA / GDS streaming (`Run:ai Model Streamer`, safetensors direct-to-GPU)** | **5–15 s** (10–40 GB/s NVMe/fabric dependent) |
| **5. Deserialization** | 15–40 s | Zero-copy `safetensors` memory-mapped / direct HBM scatter; skip Python pickle/PyTorch `.pt` | **2–5 s** |
| **6. CUDA Graph / Compile** | 20–90 s | Persist **`torch.compile` inductor / Triton kernel cache** on shared cache/NVMe; cap captured batch-size buckets | **5–15 s** |
| **7. Readiness Probe** | 5–10 s | Synthetic 1-token warmup prompt during init before adding pod to Service endpoints | **2–5 s** |

Total drops from **~4–10 minutes** down to **~15–40 seconds** when nodes are already booted — and **0–5 seconds** for hot-standby replicas running low-priority preemptible batch jobs (which swap weights or evict batch immediately on demand).

### Spot / Preemptible GPU Failover

Spot/preemptible GPUs often cut compute cost by 40–70% (varies wildly by SKU and zone), but clouds revoke them with short notice (typically 30–120 seconds). Build failover like graceful database failover, not hope:

1. **Interception daemon:** Watch the cloud metadata spot-interruption endpoint (e.g., AWS Instance Metadata Service / GCP preemption notice) every 2 seconds.
2. **Immediate drain mark:** Remove the pod from the inference router's active endpoints (`HTTP 503` on `/readyz`, keep `/healthz` alive briefly) so zero *new* prompts land on it.
3. **In-flight SSE handling:** Let short streaming responses finish inside the drain window; for long-running generations or batch jobs, emit a resumable stream offset/checkpoint and **re-queue** the remaining work cleanly.
4. **Tiered fallback pool:** Never run 100% spot for SLA-critical traffic. Typical split: **reserved/on-demand baseline** for steady floor + **spot across multiple AZs and equivalent instance families** (e.g. H100 ↔ H200 / L40S fallback if model fits) + **on-demand overflow** when spot reclamation spikes.

### Multi-Region & Multi-Cloud Capacity Arbitrage

Scaling past one region stops being a latency problem and becomes a **four-variable constraint optimization**:

```mermaid
flowchart TD
    R["Global AI Router"] --> DR{"Data Residency / PII Policy"}
    DR -- "EU-only" --> EU["EU Fleet (Primary + Warm Failover)"]
    DR -- "Global" --> Q{"Quota & Capacity Check"}
    Q -- "Local HBM < 80%" --> L["Nearest Region (Lowest TTFT)"]
    Q -- "Local Saturated / Outage" --> A["Alternate Region / Cloud (Arbitrage)"]
    A --> E["Check Egress Cost + Cross-Region Latency + Cache Warmth"]
```

![Diagram 3](./images/diagram-3.svg)


- **Latency:** User-facing TTFT budget suffers +40–150 ms cross-ocean RTT (often acceptable if local queue wait would otherwise be 3 seconds!).
- **Quota availability:** Maintain active small warm footprints in 2–3 regions/clouds (e.g. primary cloud + neocloud burst) so failover paths stay exercised.
- **Data residency:** Enforce hard routing fences (`eu-central` never fails over to `us-east` for regulated tenants — return graceful backpressure or queue instead).
- **Egress cost & weight replication:** Pushing 140 GB images cross-cloud on demand destroys arbitrage savings; replicate model weights once to region-local object buckets + NVMe caches.

---

## How It Works (Step by Step)

Trace a traffic burst hitting a KEDA-managed regional inference fleet:

1. **Metric emission:** Every 5 s, each serving pod exports `kv_cache_usage_ratio`, `num_requests_waiting`, and `num_preemptions_total`.
2. **Smoothing & formula evaluation:** KEDA evaluates the max replica count across all triggers (e.g., `ceil(sum(kv_usage) / 0.70)` vs queue-depth target) over a short rolling window.
3. **Warm-pool consumption:** New pods claim pre-booted, CUDA-ready standby nodes first (labeled `pool=warm-standby`), skipping VM boot entirely.
4. **Streaming load:** Init/startup streams `safetensors` shards directly from local NVMe cache (or parallel object-store S3/GCS + GDS/RDMA streamer) straight into GPU HBM while loading cached Triton/Inductor kernels.
5. **Synthetic warmup & prefix registration:** Pod runs a 1-token dummy decode to verify CUDA graphs, flips `/readyz` to `200`, and registers its warm model ID with the **KV-aware cluster router** (see [01-02](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md)).
6. **Overflow arbitrage:** If desired replicas exceed local cloud AZ quota, the global router shifts marginal overflow (non-sticky requests without EU-only residency flags) to a secondary region or cloud burst pool.
7. **Graceful cooldown:** Once demand subsides for 10 minutes, KEDA scales down one replica at a time, draining in-flight SSE streams and returning the GPU node to the warm pool (or low-priority batch pool).

---

## Hands-On Example

Let's simulate three autoscaling strategies over a 12-tick burst (`30 s` per tick, demand spiking from `80` to `420` units; each replica holds `100` units before hitting KV saturation). Observe how the **control loop reads state, decides, and launches replicas that only become ready after cold-start lag**.

```js
// ch02-autoscaler.mjs — CPU HPA vs KV/Queue KEDA across cold-start speeds.
const DEMAND = [80, 90, 120, 260, 380, 420, 400, 310, 180, 100, 90, 80];
const CAP_PER_REPLICA = 100;

function simulate(name, { mode, coldStartTicks, warmupPool }) {
  let ready = 2, standby = warmupPool, breachTicks = 0, idleReplicaTicks = 0, peakReady = 2;
  const booting = [], rows = [];
  for (let t = 0; t < DEMAND.length; t++) {
    for (let i = booting.length - 1; i >= 0; i--) {
      if (--booting[i] <= 0) { booting.splice(i, 1); ready++; }
    }
    const load = DEMAND[t];
    const kvUtil = Math.min(1, load / (ready * CAP_PER_REPLICA));
    const cpuUtil = 0.25 + 0.23 * kvUtil; // decode stays memory-bandwidth bound
    const queue = Math.max(0, load - ready * CAP_PER_REPLICA);
    const breached = kvUtil > 0.85 || queue > 0;
    if (breached) breachTicks++;
    idleReplicaTicks += Math.max(0, ready - Math.ceil(load / CAP_PER_REPLICA));
    peakReady = Math.max(peakReady, ready);
    rows.push(`t${String(t).padStart(2, "0")}: load=${load} ready=${ready} boot=${booting.length} kv=${(kvUtil * 100).toFixed(0)}% cpu=${(cpuUtil * 100).toFixed(0)}%${breached ? " [BREACH]" : ""}`);
    const desired = mode === "cpu-hpa"
      ? Math.max(2, Math.ceil((ready * cpuUtil) / 0.70))
      : Math.max(2, Math.ceil((load + queue * 0.2) / (CAP_PER_REPLICA * 0.70)));
    const inflight = ready + booting.length;
    if (desired > inflight) {
      let toAdd = desired - inflight;
      const fromWarm = Math.min(toAdd, standby);
      standby -= fromWarm; toAdd -= fromWarm;
      for (let i = 0; i < fromWarm; i++) booting.push(1);
      for (let i = 0; i < toAdd; i++) booting.push(coldStartTicks);
    } else if (desired < ready && t > 6) ready--; // slow scale-down
  }
  console.log(`\n=== ${name} ===\n${rows.join("\n")}\nSummary: breachTicks=${breachTicks}/12 | idleReplicaTicks=${idleReplicaTicks} | peakReady=${peakReady}`);
}

simulate("CPU-Only HPA (300s cold start)", { mode: "cpu-hpa", coldStartTicks: 10, warmupPool: 0 });
simulate("KV/Queue KEDA (300s cold start, no warm pool)", { mode: "kv", coldStartTicks: 10, warmupPool: 0 });
simulate("KV/Queue KEDA (30s streamed weights + 2 warm standby)", { mode: "kv", coldStartTicks: 2, warmupPool: 2 });
```

Verified output (`node ch02-autoscaler.mjs`):

```text
=== CPU-Only HPA (300s cold start) ===
t00: load=80 ready=2 boot=0 kv=40% cpu=34%
t01: load=90 ready=2 boot=0 kv=45% cpu=35%
t02: load=120 ready=2 boot=0 kv=60% cpu=39%
t03: load=260 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t04: load=380 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t05: load=420 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t06: load=400 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t07: load=310 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t08: load=180 ready=2 boot=0 kv=90% cpu=46% [BREACH]
t09: load=100 ready=2 boot=0 kv=50% cpu=37%
t10: load=90 ready=2 boot=0 kv=45% cpu=35%
t11: load=80 ready=2 boot=0 kv=40% cpu=34%
Summary: breachTicks=6/12 | idleReplicaTicks=5 | peakReady=2

=== KV/Queue KEDA (300s cold start, no warm pool) ===
t00: load=80 ready=2 boot=0 kv=40% cpu=34%
t01: load=90 ready=2 boot=0 kv=45% cpu=35%
t02: load=120 ready=2 boot=0 kv=60% cpu=39%
t03: load=260 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t04: load=380 ready=2 boot=2 kv=100% cpu=48% [BREACH]
t05: load=420 ready=2 boot=4 kv=100% cpu=48% [BREACH]
t06: load=400 ready=2 boot=5 kv=100% cpu=48% [BREACH]
t07: load=310 ready=2 boot=5 kv=100% cpu=48% [BREACH]
t08: load=180 ready=2 boot=5 kv=90% cpu=46% [BREACH]
t09: load=100 ready=2 boot=5 kv=50% cpu=37%
t10: load=90 ready=2 boot=5 kv=45% cpu=35%
t11: load=80 ready=2 boot=5 kv=40% cpu=34%
Summary: breachTicks=6/12 | idleReplicaTicks=5 | peakReady=2

=== KV/Queue KEDA (30s streamed weights + 2 warm standby) ===
t00: load=80 ready=2 boot=0 kv=40% cpu=34%
t01: load=90 ready=2 boot=0 kv=45% cpu=35%
t02: load=120 ready=2 boot=0 kv=60% cpu=39%
t03: load=260 ready=2 boot=0 kv=100% cpu=48% [BREACH]
t04: load=380 ready=4 boot=0 kv=95% cpu=47% [BREACH]
t05: load=420 ready=4 boot=2 kv=100% cpu=48% [BREACH]
t06: load=400 ready=6 boot=1 kv=67% cpu=40%
t07: load=310 ready=7 boot=0 kv=44% cpu=35%
t08: load=180 ready=6 boot=0 kv=30% cpu=32%
t09: load=100 ready=5 boot=0 kv=20% cpu=30%
t10: load=90 ready=4 boot=0 kv=23% cpu=30%
t11: load=80 ready=3 boot=0 kv=27% cpu=31%
Summary: breachTicks=3/12 | idleReplicaTicks=20 | peakReady=7
```

What this demonstrates:

- Notice `cpu` peaks at `48%` while KV cache slams into `100%`, so CPU-only HPA never scales above 2 replicas (`breachTicks=6/12`).
- Fixing metrics alone (`KV/Queue KEDA`, 300s cold start) **still suffers 6/12 breach ticks**: 5 replicas launch at `t03–t05` (logged from `t04` onward) and stay trapped in `boot` until after the spike has ended!
- Combining **KV/queue signals + 2 warm standby nodes + fast streamed weights** cuts breaches in half (`3/12`) and clears saturation by `t06` — at the explicit FinOps cost of `idleReplicaTicks=20` during cooldown.

---

## Real-World Examples / In Practice

| Tool / Pattern | Category | Why It Matters |
|---|---|---|
| **KEDA `ScaledObject` (Prometheus)** | K8s autoscaler | Multi-metric max scaling on `vllm:gpu_cache_usage_perc` and `vllm:num_requests_waiting` |
| **Run:ai Model Streamer** | Weight loader | Concurrent reads streaming `safetensors` directly into GPU HBM over S3/NFS/GDS |
| **SOCI / eStargz / Seekable OCI** | Image lazy-loader | Starts Python/CUDA container immediately while fetching untouched layers lazily |
| **Karpenter / GKE Autopilot GPU pools** | Node autoscaler | Multi-AZ, multi-instance-type spot+on-demand provisioning with fast consolidation |
| **Ray Serve / vLLM Production Stack** | Serving control plane | Request-queue-aware autoscaling + KV-affinity routing across replicas |

**Important nuance:** Pre-warming doesn't have to mean burning zero-revenue idle GPUs. Most large fleets keep **standby GPUs earning money running preemptible offline eval/batch** (Chapter 01), evicted within seconds whenever interactive serving needs a warm slot.

### Practical meaning for Node.js backend engineers

Here is an illustrative (untested config) KEDA `ScaledObject` alongside the lightweight Node.js spot-drain readiness hook you embed in your inference sidecar or proxy:

```yaml
# Untested illustrative config — verify metric names for your vLLM/SGLang version.
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llm-serve-kv-scaler
spec:
  scaleTargetRef:
    name: vllm-llama-70b
  minReplicaCount: 2
  maxReplicaCount: 16
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 15
        scaleDown:
          stabilizationWindowSeconds: 600
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring:9090
        query: avg(vllm:gpu_cache_usage_perc{app="vllm-llama-70b"})
        threshold: "0.70"
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring:9090
        query: sum(vllm:num_requests_waiting{app="vllm-llama-70b"})
        threshold: "8"
```

```ts
// Spot-drain hook concept (run in Node.js sidecar beside inference engine).
let draining = false;
export function handleSpotNotice() {
  draining = true; // Flip /readyz -> 503 immediately so router stops sending new prompts
  setTimeout(() => process.exit(0), 25_000); // Allow short SSE streams to finish within 30s notice
}
export const readyHandler = () => ({ status: draining ? 503 : 200 });
```

- Think of `stabilizationWindowSeconds: 600` on scale-down like **Postgres shared-buffers warmth**: killing replicas too early wipes hot KV prefix blocks and hurts P95 TTFT.
- KEDA takes the **maximum** desired replica count across triggers — if KV is 65% but `waiting` spikes to 30 due to long prompts, it scales up immediately.
- Separating `/readyz` (router membership) from `/healthz` (liveness kill-switch) prevents kubelet from prematurely SIGKILLing in-flight SSE responses during a spot drain.

---

## Trade-offs and When NOT to Use It

| Lever | Payoff | Hidden Cost | When NOT to Use |
|---|---|---|---|
| **Pre-warmed standby GPUs** | Near-zero cold-start breaches | Paying idle $/GPU-hr (unless filled by batch) | Low-SLA internal batch jobs tolerant of 5-min wait |
| **Multi-cloud arbitrage** | Dodges single-cloud quota walls & lowers $/hr | Duplicate weight storage, egress fees, ops drift | Tiny single-team fleets (< 8 GPUs) where SRE toil dominates |
| **Aggressive spot ratio (80%+)** | Massive compute discount | Frequent revocations & tail-latency spikes | Interactive regulated workloads with strict 99.95% SLO |
| **Lazy OCI (`SOCI`)** | Cuts image pull startup dramatically | Minor runtime read latency if hot files aren't prefetched | Very tiny images (< 1 GB) or air-gapped local mirrors |

---

## Failure Modes and Debugging

- **Symptom: Replicas scale up to `maxReplicaCount`, yet all new pods sit stuck `Pending` with `FailedScheduling`.**
  - *Cause:* Region/AZ cloud GPU quota exhausted or spot capacity pool empty.
  - *Fix:* Wire Cluster Autoscaler / Karpenter **multi-SKU fallback NodePools**, emit `unschedulable_gpu_pods` alerts, and automatically spill non-residency traffic to secondary region/hosted API overflow.
- **Symptom: Scaling oscillates every 5 minutes (4 → 10 → 4 → 10).**
  - *Cause:* Cold pods start pulling traffic after burst fades, or scale-down cooldown is shorter than batch duration.
  - *Fix:* Raise `scaleDown.stabilizationWindowSeconds` to 10–15 min, set step cap (e.g. `max 1–2 pods/3 min`), and check whether `kv_cache_usage_perc` fluctuates because a single tenant fires periodic giant prompts.
- **Symptom: Spot replacement finishes loading weights, then takes 90 seconds on its first user prompt.**
  - *Cause:* `torch.compile` / CUDA graph capture ran lazily on the first live request instead of inside startup probe.
  - *Fix:* Persist Triton/Inductor caches on NVMe/shared cache and run a dummy warmup matrix across target batch buckets before flipping `/readyz`.
- **Symptom: Multi-region failover drops EU traffic into US endpoints during an outage.**
  - *Cause:* Global failover rule lacked tenant residency tag enforcement.
  - *Fix:* Encode residency constraints as hard predicates in the gateway router, with automated canary chaos tests verifying EU-tagged requests fail closed (503/queue) rather than crossing borders.

---

## Common Misconceptions

- **"Once we switch from CPU HPA to KEDA KV-cache metrics, scaling outages are solved."**
  As our simulator proved, perfect metrics with a 5-minute cold start still drop half a spike. You must pair **right metrics** with **cold-start compression and warm/overflow buffers**.
- **"Downloading model weights from S3 in parallel is always faster than local NVMe."**
  Only if your instance NIC bandwidth exceeds NVMe speed and object-store throttling isn't triggered by 20 replicas booting simultaneously (**thundering herd**!). Always front object stores with regional caches, rate limits, or peer-to-peer distribution alongside local NVMe.
- **"Adding a second cloud for failover is basically free capacity insurance."**
  Cross-cloud failover demands replicated container registries, model digests, secret stores, observability parity, and continuous **dark-traffic drip** — cold DR regions fail when you actually flip them.

---

## Choosing a Capacity Strategy for Your Situation

1. **Can requests tolerate 3–8 minutes of queuing?**
   - Yes (async batch, document ingestion) → Scale to zero on **spot GPUs**, skip warm standby pools completely.
   - No (interactive chat/agent UX) → Keep baseline on **reserved/on-demand** + warm standby pool (reclaimed from batch) + fast streaming weight loader.
2. **Are you hitting cloud GPU quotas in your primary region?**
   - Yes, and data residency allows cross-region hops → Add **multi-region / neocloud burst pool** with pre-replicated weights.
   - No, or strict single-region sovereignty → Negotiate **capacity reservations** and add hosted-API fallback for extreme tail bursts.

---

## Interview Tips

When designing autoscaling for an LLM platform in an interview, walk the numbers explicitly:

1. **Reject CPU/RAM immediately** — name KV-cache utilization, waiting queue depth, preemption rate, and TTFT/ITL burn rate.
2. **Draw the 7-step cold-start waterfall** and quote realistic levers: **pre-warmed pool** for boot, **SOCI** for image, **NVMe / RDMA direct-to-GPU streaming** for weights, **cached `torch.compile` / CUDA graphs** for warmup.
3. **Add asymmetric hysteresis** (fast up, slow down) to protect hot prefix KV caches.
4. **Address capacity ceilings:** spot interruption 30 s drain hooks + multi-AZ/multi-region overflow gated by **data residency** and **egress math**.

---

## Exercises

1. *(Easy)* Why does `vllm:gpu_cache_usage_perc` sit at 98% while container CPU stays at 40% during a traffic spike?
   <details><summary>Answer</summary>Autoregressive decoding is memory-bandwidth and HBM-capacity bound on the GPU. Each decode step spends most time streaming weights and KV tensors out of HBM, leaving host CPU threads lightly loaded scheduling tiny kernel launches.</details>

2. *(Medium)* Twenty `TP=4` replicas simultaneously autoscale from cold state against the same S3 bucket containing 140 GB of weights. What failure occurs, and list two fixes?
   <details><summary>Answer</summary>A **thundering herd** (2.8 TB simultaneous pull) saturates NAT/VPC gateway bandwidth or triggers S3 503 SlowDown throttling, extending cold starts past 15 minutes. Fix with node/AZ-local **NVMe caches**, **VPC endpoints** (zero NAT hop), peer-to-peer weight distribution, or staggered admission.</details>

3. *(Medium)* Your global router detects EU primary region KV utilization at 99%. An EU enterprise customer sends a request marked `residency=eu-only`, while US regions sit at 30%. What should the router do?
   <details><summary>Answer</summary>Never route `eu-only` traffic to US regions — that violates legal/contractual residency. Instead, check secondary EU AZ/region/cloud pools, shed lower-priority batch jobs inside EU to reclaim warm GPUs, or apply bounded queuing / 429 backpressure with `Retry-After`.</details>

4. *(Hard)* In `ch02-autoscaler.mjs`, the warm-pool strategy cut breach ticks from 6 to 3 but jumped `idleReplicaTicks` from 5 to 20. Design a hybrid policy that cuts breaches to `<= 2` without quadrupling idle GPU cost.
   <details><summary>Answer</summary>Back the standby slots with **preemptible low-priority offline batch** (earning revenue while idle rather than sitting empty), add a **predictive ramp trigger** tied to diurnal schedules or upstream gateway RPM derivative (`d(req)/dt`), and route overflow spikes beyond warm-pool capacity temporarily to a **hosted API fallback** while cold replicas boot.</details>

---

## Key Takeaways

- **Scale on KV saturation, not CPU:** CPU stays deceptively flat during decode-bound outages; track KV%, waiting queue depth, preemption rate, and TTFT/ITL burn rate.
- **Metrics cannot outrun cold-start physics:** A 5-minute startup makes even perfect autoscalers miss sudden bursts.
- **Attack all 7 cold-start stages:** Combine warm standby pools, SOCI lazy images, NVMe/RDMA `safetensors` streaming, and persisted compiled-graph caches to reach ~15–40 s.
- **Make scaling asymmetric:** Scale up fast, scale down slowly (10–15 min cooldown) to preserve warm KV prefix caches and stop flapping.
- **Engineer spot for revocation:** Poll interruption metadata, flip `/readyz` to `503` immediately, drain short SSE streams, checkpoint/re-queue long jobs, and never run 100% spot on strict SLOs.
- **Multi-region is a 4-way trade-off:** Balance RTT latency, quota headroom, hard data-residency fences, and weight/egress costs — and keep failover regions warm with drip traffic.

---

## Learning Resources

### YouTube (Search Terms)
- "KEDA autoscaling vLLM KV cache metrics Kubernetes"
- "Run:ai Model Streamer fast LLM cold start"
- "Cutting GPU cold starts SOCI eStargz safetensors RDMA"
- "Spot GPU failover Karpenter multi-region inference"

### Books & Courses
- *Site Reliability Engineering* (Error budget burn-rate alerting & cascading overload)
- CNCF / KEDA documentation labs on Prometheus triggers & HPA scaling behavior

### Articles
- KEDA `ScaledObject` Scaling Behavior & Prometheus Scaler docs
- AWS / GCP documentation on Seekable OCI (SOCI) / Image Streaming and Spot Interruption Notices
- vLLM & SGLang production deployment guides (Prometheus metrics reference)

---

[← Previous: GPU Cluster Orchestration & Scheduling](../01-gpu-cluster-orchestration-and-scheduling/README.md) | [Next: Multi-Tenant Metering, Fairness & AI FinOps →](../03-multi-tenant-metering-fairness-and-ai-finops/README.md) | [Back to 04 - Fleet Ops, Reliability & FinOps Index](../README.md)
