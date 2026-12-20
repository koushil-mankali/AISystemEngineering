# Memory Hierarchy, Roofline & Interconnects

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [Self-Hosted Serving](../../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md), [Transformer Architecture](../../../AIEngineering/01-ml-foundations/09-transformer-architecture/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Map every tier of an AI node's memory and storage pyramid (SRAM, HBM, CPU DRAM, NVMe, object storage) to its backend equivalent and order-of-magnitude bandwidth ratio.
- Compute **arithmetic intensity** (`FLOPs / byte`) and a GPU's **ridge point** to tell immediately whether a phase is compute-bound or memory-bandwidth-bound.
- Explain why LLM prefill and decode sit on opposite sides of the roofline and why batching shifts decode toward the ridge.
- Choose between **scale-up interconnects** (NVLink/NVSwitch, UALink) and **scale-out fabrics** (InfiniBand, RoCEv2, Ultra Ethernet) based on latency and collective traffic.
- Identify when each of the four NCCL collectives (`AllReduce`, `AllGather`, `ReduceScatter`, `All-to-All`) runs during serving and training.

---

## Introduction

Picture a busy restaurant kitchen at dinner service. Ingredients in the chef's hands take milliseconds to use. Things in the under-counter fridge take seconds. Walking down the hall to the pantry takes half a minute. Driving to the warehouse across town ruins the dinner order.

Modern GPU servers obey the exact same geography. You can bolt faster burners onto the stove, yet the chef still stands idle if the fridge door is narrow. That balance between **math speed** and **data-movement speed** across tiers is the **memory hierarchy and roofline model** — and once you scale past one GPU, the hallway between kitchens is your **interconnect fabric**.

As a Node.js backend engineer, you already think this way about L1 CPU cache, RAM, Postgres buffer pools, SSDs, and S3. What changes in AI systems is scale and violence: a single token decode pulls tens or hundreds of gigabytes through HBM in a few milliseconds, and a slow network link stalls an entire cluster simultaneously.

---

## The Problem It Solves

If you size AI systems by parameter count and marketing TFLOPs alone, you will repeatedly buy the wrong hardware and miss your latency SLAs. Without the roofline and interconnect mental model, teams fall into four predictable traps:

- **Buying compute when starved for bandwidth:** Upgrading to a GPU with 2x higher peak TFLOPs barely speeds up low-batch decode if HBM bandwidth stayed nearly flat.
- **Treating all latency as "model size":** Engineers assume a 70B model runs at one fixed speed, ignoring that a 4,096-token prefill and a 1-token decode hit completely different physical walls.
- **Running tensor parallelism across slow networks:** Splitting layers across nodes over standard Ethernet turns every transformer block into a stop-the-world network wait.
- **Confusing interconnect capacity with effective throughput:** A 400 Gb/s NIC equals 50 GB/s *unidirectional* raw wire rate — less after protocol headers, congestion, and tail jitter — not 400 GB/s.

---

## Core Concepts

### The Memory and Storage Pyramid

Every tier trades **capacity and cost per GB** for **bandwidth and latency**. In serving, data only produces FLOPs once it lands in on-chip SRAM; every hop down the pyramid costs time and energy.

```mermaid
flowchart TD
    SRAM["On-Chip SRAM (Registers, L1, Shared Memory) - tens of MB, tens of TB/s, ns"]
    HBM["GPU HBM (HBM3e/HBM4 class) - 80-288 GB/GPU, multi-TB/s"]
    DRAM["CPU Host DRAM (PCIe / C2C) - 512 GB-2 TB/node, 50-900 GB/s"]
    NVME["Local NVMe SSD - 4-30 TB/node, 3-14 GB/s per drive"]
    OBJ["Object Storage (S3 / GCS / MinIO) - Petabytes, HTTP RTT, GB/s aggregate"]
    SRAM --> HBM
    HBM --> DRAM
    DRAM --> NVME
    NVME --> OBJ
```

![Diagram 1](./images/diagram-1.svg)


Note the two order-of-magnitude cliffs (exact specs vary by SKU; check current vendor datasheets):

- **SRAM to HBM:** roughly an order of magnitude drop in bandwidth, huge jump in capacity. This is why kernel fusion and FlashAttention (covered in Section 10) minimize HBM round trips.
- **HBM to CPU DRAM:** across standard PCIe Gen5, bandwidth drops ~50x compared to HBM (tighter coherent chip-to-chip links narrow this gap, but still lag HBM significantly). Offloading KV cache to host RAM only pays off when compute or prefix recomputation costs more than that transfer.
- **DRAM to NVMe/Object:** suitable for cold model weights, checkpoints, RAG blobs, and async KV spill tiers — never inside the synchronous per-token decode loop.

Backend parallel: SRAM is CPU registers/L1, HBM is your hot in-memory working set, CPU DRAM is a warm Redis/buffer-pool tier, NVMe is local Postgres disk, and object storage is S3.

### Arithmetic Intensity and the Roofline Model

**Arithmetic intensity (AI)** measures how much useful math you do for every byte moved out of memory:

```text
Arithmetic Intensity (FLOPs/byte) = Total FLOPs executed / Total bytes transferred from HBM
```

A GPU has two ceilings: **peak compute** (`P_peak`, in FLOPs/s) and **peak memory bandwidth** (`B_mem`, in bytes/s). The **ridge point** is the exact arithmetic intensity where both ceilings meet:

```text
Ridge Point (FLOPs/byte) = P_peak / B_mem
Achievable Performance   = min(P_peak, AI * B_mem)
```

If your kernel's AI sits **left of the ridge point**, adding more FLOPs helps zero — you are **memory-bandwidth-bound**. If it sits **right of the ridge point**, adding more HBM bandwidth helps zero — you are **compute-bound**.

```mermaid
xychart-beta
    title "Illustrative FP8 Roofline (Peak 1980 TFLOPs, 3.35 TB/s, Ridge ~591 FLOPs/byte)"
    x-axis "Arithmetic Intensity (FLOPs/byte)" [0, 100, 200, 300, 450, 591, 800, 1000]
    y-axis "Achievable Throughput (TFLOPs)" 0 --> 2200
    line [0, 335, 670, 1005, 1508, 1980, 1980, 1980]
```

![Diagram 2](./images/diagram-2.svg)


Look closely at why this matters for LLMs. Linear projections perform roughly `2 * N` FLOPs per token (`1` multiply + `1` add per parameter `N`).

- **During batch-1 decode**, you read `N * bytes_per_param` bytes from HBM to produce **one** token. For BF16 (2 bytes/param), AI is roughly `2N / 2N = 1 FLOP/byte`. For FP8 (1 byte/param), AI is `2 FLOPs/byte`. Against a ridge point of 300–600 FLOPs/byte, batch-1 decode uses less than 1% of the GPU's tensor cores.
- **During prefill** of a 2,048-token prompt, you read the weights **once** and multiply them by 2,048 tokens simultaneously. AI jumps straight past 1,000 FLOPs/byte — squarely compute-bound.
- **Wait:** moving from BF16 to FP8 doubles `P_peak` on tensor cores while leaving HBM bandwidth fixed, pushing the ridge point **right**. FP8 still speeds up decode because it halves weight bytes read from HBM, not because you ran out of FLOPs.

### Scale-Up vs Scale-Out Interconnects

Once a model or KV pool exceeds one GPU, traffic splits into two fabrics with different jobs:

```mermaid
flowchart LR
    subgraph NodeA["Scale-Up Domain (Node A)"]
        direction TB
        G0["GPU 0"] <--> SW1["NVSwitch / UALink Switch"]
        G1["GPU 1"] <--> SW1
        G2["GPU 2"] <--> SW1
        G3["GPU 3"] <--> SW1
    end
    subgraph NodeB["Scale-Up Domain (Node B)"]
        direction TB
        G4["GPU 4"] <--> SW2["NVSwitch / UALink Switch"]
        G5["GPU 5"] <--> SW2
    end
    SW1 -. "Scale-Out: InfiniBand / RoCEv2 / UEC" .-> NIC1["RDMA NICs"]
    NIC1 <--> SPINE["Spine-Leaf Fabric"]
    SPINE <--> NIC2["RDMA NICs"]
    NIC2 -. "Inter-node collectives & KV transfer" .-> SW2
```

![Diagram 3](./images/diagram-3.svg)


- **Scale-up (intra-node / rack-scale):** Ultra-low-latency, high-bandwidth, memory-semantic fabrics like **NVLink + NVSwitch** (proprietary NVIDIA) and **UALink** (open industry consortium accelerator fabric). This is where **Tensor Parallelism (TP)** lives because TP synchronizes twice inside every transformer layer.
- **Scale-out (inter-node):** RDMA-capable network fabrics like **InfiniBand**, **RoCEv2** (RDMA over Converged Ethernet), and emerging **Ultra Ethernet (UEC)** designs built to handle packet spraying, tail latency, and lossless/loss-tolerant AI traffic. Scale-out carries **Pipeline Parallelism (PP)**, **Data Parallelism (DP)** gradients, **Prefill-to-Decode KV transfers**, and large-scale **Expert Parallelism (EP)** `All-to-All` traffic.

Backend parallel: scale-up is IPC / shared memory / CPU socket interconnects inside a single Postgres box; scale-out is your VPC network between microservices and read replicas.

### NCCL Collectives Intuition

Multi-GPU jobs rarely send raw ad-hoc TCP messages. They run synchronized group operations called **collectives** (via NCCL on NVIDIA, RCCL on AMD, or similar libraries). Think of them as distributed array reductions where every rank participates in lockstep:

```mermaid
flowchart TD
    AR["AllReduce: sum partial results across ranks, every rank gets full sum (TP after Attn/MLP, DDP grads)"]
    AG["AllGather: collect shards from all ranks, every rank gets full tensor (FSDP/ZeRO-3 weight gather)"]
    RS["ReduceScatter: sum partial results, scatter equal shards to each rank (FSDP grad sharding, SP)"]
    AA["All-to-All: personalized matrix transpose, each rank sends distinct slice to every rank (MoE EP dispatch/combine)"]
    AR --> TP["Used in: Tensor Parallelism"]
    AG --> FSDP["Used in: FSDP / ZeRO Gather"]
    RS --> SP["Used in: FSDP / Sequence Parallelism"]
    AA --> MOE["Used in: MoE Expert Parallelism"]
```

![Diagram 4](./images/diagram-4.svg)


Notice the mathematical link: a **ring `AllReduce`** is literally a **`ReduceScatter` followed by an `AllGather`**, moving roughly `2 * (N - 1) / N * tensor_bytes` per GPU across `N` ranks. That is why every extra layer synchronized across `TP=8` stays manageable inside NVSwitch, yet collapses if one GPU hangs (straggler) or crosses a congested Ethernet switch.

---

## How It Works (Step by Step)

Trace what happens physically when a single 2,048-token prompt arrives and generates 1 output token on a `TP=2` replica:

1. **Ingress & tokenization (Host CPU):** The Node.js gateway forwards text to the serving runtime. Token IDs land in CPU DRAM and copy across PCIe into GPU HBM (tiny payload — kilobytes).
2. **Prefill weight & activation load (HBM -> SRAM):** Both GPUs stream their half of each layer's weights from HBM into tensor-core SRAM. Because all 2,048 prompt tokens run as one big matrix multiply (`GEMM`), arithmetic intensity sits well right of the ridge point — **compute-bound**.
3. **Intra-layer sync (`AllReduce` over scale-up):** Twice per transformer layer (after attention output projection and after MLP down-projection), GPU 0 and GPU 1 exchange partial sums over NVLink/NVSwitch. Latency per collective matters here because 80 layers trigger 160 barrier syncs.
4. **KV-cache write (SRAM -> HBM):** Each layer writes computed K and V tensors for all 2,048 prompt tokens into the GPU's HBM KV pool (addressed via virtual blocks, as covered in [Self-Hosted Serving](../../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md)).
5. **Decode step (HBM -> SRAM):** Generating token 2,049 runs a matrix-vector product (`GEMV` or skinny `GEMM`). Both GPUs must re-read *all* weights plus the entire 2,048-token KV cache just to emit 1 token per sequence — **memory-bandwidth-bound**.
6. **Batching & KV spill:** If 128 sequences run together in one continuous batch, weights are read **once** and reused across 128 tokens, pushing AI upward toward the ridge point — until KV cache size fills HBM or per-step time blows the TPOT SLA.

---

## Hands-On Example

Run this self-contained Python 3.9+ calculator locally to see where decode and prefill land on the roofline for an illustrative 70B dense model. All hardware numbers are **illustrative HBM3e-class planning inputs** — check current vendor datasheets before buying hardware.

```python
# Illustrative roofline calculator for dense LLM inference (Python 3.9+)
# Hardware numbers are illustrative HBM3e-class reference inputs; check current vendor datasheets.

MODEL_PARAMS_B = 70.0  # Illustrative 70B dense model

def roofline_stats(peak_tflops, hbm_bw_tb_s, bytes_per_param, batch_sizes,
                   avg_kv_bytes_per_token=327680, ctx_len=2048):
    # Ridge point: FLOPs / Byte where compute ceiling equals memory bandwidth ceiling
    ridge = (peak_tflops * 1e12) / (hbm_bw_tb_s * 1e12)
    print(f"Peak: {peak_tflops:.0f} TFLOPs | HBM BW: {hbm_bw_tb_s:.2f} TB/s | Ridge Point: {ridge:.1f} FLOPs/byte")
    print(f"{'Phase':<14} {'Batch/Seq':>10} {'FLOPs (T)':>10} {'Bytes (GB)':>11} {'AI (F/B)':>10} {'Regime':<14} {'Max tok/s':>10}")
    print("-" * 85)

    weight_bytes = MODEL_PARAMS_B * 1e9 * bytes_per_param

    # Decode: 1 new token per sequence per step; must read all weights + KV cache for all sequences
    for b in batch_sizes:
        flops = 2.0 * MODEL_PARAMS_B * 1e9 * b
        kv_bytes = b * ctx_len * avg_kv_bytes_per_token
        total_bytes = weight_bytes + kv_bytes
        ai = flops / total_bytes
        regime = "Memory-bound" if ai < ridge else "Compute-bound"
        step_time_s = max(flops / (peak_tflops * 1e12), total_bytes / (hbm_bw_tb_s * 1e12))
        tok_s = b / step_time_s
        print(f"{'Decode':<14} {f'B={b}':>10} {flops/1e12:>10.2f} {total_bytes/1e9:>11.1f} {ai:>10.1f} {regime:<14} {tok_s:>10.0f}")

    # Prefill: 1 prompt of length S processed in parallel (weights read once; omits quadratic attention FLOPs)
    for s in [512, 2048, 8192]:
        flops = 2.0 * MODEL_PARAMS_B * 1e9 * s
        total_bytes = weight_bytes + s * avg_kv_bytes_per_token
        ai = flops / total_bytes
        regime = "Memory-bound" if ai < ridge else "Compute-bound"
        step_time_s = max(flops / (peak_tflops * 1e12), total_bytes / (hbm_bw_tb_s * 1e12))
        tok_s = s / step_time_s
        print(f"{'Prefill':<14} {f'S={s}':>10} {flops/1e12:>10.2f} {total_bytes/1e9:>11.1f} {ai:>10.1f} {regime:<14} {tok_s:>10.0f}")
    print()

if __name__ == "__main__":
    print("=== Single-GPU equivalent FP8 weights (1 byte/param, illustrative ideal no-TP-split) ===")
    roofline_stats(1980.0, 3.35, bytes_per_param=1.0,
                   batch_sizes=[1, 8, 32, 128, 512, 1024],
                   avg_kv_bytes_per_token=163840, ctx_len=2048)

    print("=== 4-GPU TP (ideal linear aggregate) BF16 weights (2 bytes/param) ===")
    roofline_stats(4 * 990.0, 4 * 3.35, bytes_per_param=2.0,
                   batch_sizes=[1, 8, 32, 128, 512],
                   avg_kv_bytes_per_token=327680, ctx_len=2048)
```

Executed output (`python3 ch01_roofline.py`):

```text
=== Single-GPU equivalent FP8 weights (1 byte/param, illustrative ideal no-TP-split) ===
Peak: 1980 TFLOPs | HBM BW: 3.35 TB/s | Ridge Point: 591.0 FLOPs/byte
Phase           Batch/Seq  FLOPs (T)  Bytes (GB)   AI (F/B) Regime          Max tok/s
-------------------------------------------------------------------------------------
Decode                B=1       0.14        70.3        2.0 Memory-bound           48
Decode                B=8       1.12        72.7       15.4 Memory-bound          369
Decode               B=32       4.48        80.7       55.5 Memory-bound         1328
Decode              B=128      17.92       112.9      158.7 Memory-bound         3796
Decode              B=512      71.68       241.8      296.4 Memory-bound         7094
Decode             B=1024     143.36       413.6      346.6 Memory-bound         8294
Prefill             S=512      71.68        70.1     1022.8 Compute-bound       14143
Prefill            S=2048     286.72        70.3     4076.5 Compute-bound       14143
Prefill            S=8192    1146.88        71.3    16075.8 Compute-bound       14143

=== 4-GPU TP (ideal linear aggregate) BF16 weights (2 bytes/param) ===
Peak: 3960 TFLOPs | HBM BW: 13.40 TB/s | Ridge Point: 295.5 FLOPs/byte
Phase           Batch/Seq  FLOPs (T)  Bytes (GB)   AI (F/B) Regime          Max tok/s
-------------------------------------------------------------------------------------
Decode                B=1       0.14       140.7        1.0 Memory-bound           95
Decode                B=8       1.12       145.4        7.7 Memory-bound          737
Decode               B=32       4.48       161.5       27.7 Memory-bound         2656
Decode              B=128      17.92       225.9       79.3 Memory-bound         7593
Decode              B=512      71.68       483.6      148.2 Memory-bound        14187
Prefill             S=512      71.68       140.2      511.4 Compute-bound       28286
Prefill            S=2048     286.72       140.7     2038.2 Compute-bound       28286
Prefill            S=8192    1146.88       142.7     8037.9 Compute-bound       28286
```

- **Why `Max tok/s` bends below linear at high batch:** Once `B=512` or `B=1024`, KV-cache reads (`171–343 GB` at 2K context) overtake weight reads (`70 GB`), flattening AI around ~347 FLOPs/byte — note also that `413.6 GB` exceeds a single 80GB/192GB GPU, so those large-batch FP8 rows represent an idealized aggregate pool ceiling before TP sync overhead.
- **Why FP8 prefill stays flat at 14,143 tok/s:** Every prefill length above 512 hits the compute ceiling (`1980 TFLOPs / 140 GFLOPs per token`), ignoring quadratic attention FLOPs (`4 * L * d * S^2`, which adds ~15% at `S=8192`).
- **Why real throughput is lower:** This idealized roofline ignores kernel launch latency, KV fragmentation, `AllReduce` barriers, and scheduler jitter — Chapter 02 applies realistic MFU/MBU derating factors.

---

## Real-World Examples / In Practice

| Technology | Category | Why Architects Care |
|---|---|---|
| **HBM3e / HBM4-class memory** | GPU high-bandwidth memory | Dictates decode tokens/s ceiling and max KV-cache footprint per GPU (exact specs vary by SKU) |
| **NVLink + NVSwitch** | Proprietary scale-up fabric | High-bisection-bandwidth intra-node/rack-scale fabric enabling low-jitter TP and fast All-to-All |
| **UALink** | Open scale-up interconnect | Multi-vendor alternative targeting memory-semantic scale-up pools without single-vendor lock-in |
| **InfiniBand (NDR / XDR class)** | Lossless RDMA scale-out | Predictable tail latency for multi-node training collectives and KV transfer; higher switch cost |
| **RoCEv2 / Ultra Ethernet (UEC)** | Ethernet-based RDMA scale-out | Reuses Ethernet ops teams and switches; requires careful ECN/PFC tuning (or UEC packet spraying) |
| **NCCL / RCCL** | Collective comms library | Implements topology-aware ring/tree `AllReduce`, `AllGather`, `ReduceScatter`, `All-to-All` |

**Important nuance:** Hardware vendors publish *bidirectional* aggregate interconnect numbers (for example, summing TX + RX across every link). Always divide by two for **unidirectional streaming**, and budget another 15–30% off raw wire rate for protocol framing, collective algorithm factor (`2*(N-1)/N` for ring AllReduce), and tail congestion.

### Practical Meaning for Node.js Backend Engineers

Your Node.js gateway never runs NCCL, yet its **routing decisions** determine whether GPUs sit on the right side of the roofline. Here is a lightweight TypeScript request classifier that tags jobs before dispatching them to prefill-heavy vs decode-heavy worker pools (illustrative heuristic — pair with real Prometheus latency feedback):

```ts
// Control-plane request regime classifier (Node.js 22+ TypeScript, illustrative heuristic)
type PoolRoute = "prefill-compute-pool" | "decode-balanced-pool" | "long-context-pool";

export function classifyRequest(promptTokens: number, expectedOutTokens: number, cachedPrefixTokens: number): {
  route: PoolRoute;
  uncachedPromptTokens: number;
  estimatedWeightReuse: string;
} {
  const uncachedPromptTokens = Math.max(0, promptTokens - cachedPrefixTokens);
  if (promptTokens >= 32_768) {
    return { route: "long-context-pool", uncachedPromptTokens, estimatedWeightReuse: "kv-capacity-bound" };
  }
  if (uncachedPromptTokens >= 2_048 && expectedOutTokens <= 256) {
    return { route: "prefill-compute-pool", uncachedPromptTokens, estimatedWeightReuse: "high-ai-compute-bound" };
  }
  return { route: "decode-balanced-pool", uncachedPromptTokens, estimatedWeightReuse: "low-ai-hbm-bound" };
}
```

- **Prefix-cache awareness changes routing:** A 10K-token prompt with 9.5K cached prefix tokens behaves like a 500-token prefill, not a heavy compute spike.
- **Separating long-context traffic protects P99:** Routing 32K+ prompts away from interactive chat pools stops one request's HBM footprint and quadratic attention step from stalling short replies.
- **Zero hidden GPU stalls:** Tagging these buckets in OpenTelemetry lets you correlate `TTFT` spikes with prefill saturation vs HBM bandwidth saturation before autoscaling blindly.

---

## Trade-offs and When NOT to Use It

| Optimization | Upside | Cost / Trade-off | Skip When |
|---|---|---|---|
| **Quantizing weights (BF16 -> FP8/FP4)** | Halves/quarters HBM read bytes and raises peak TFLOPs | Accuracy drift on sensitive reasoning/tool schemas; calibration overhead | Model already fits easily and SLO has wide margin |
| **Increasing Tensor Parallelism (TP=2 -> TP=8)** | Cuts per-GPU weight reads and adds aggregate HBM BW | `2 * L` barrier collectives per step; failure domain expands to 8 GPUs | Single/dual GPU already meets TTFT/TPOT; scale out DP instead |
| **KV offload to CPU DRAM / NVMe** | Avoids recomputing long shared prefixes | PCIe/C2C transfer can rival recomputation time if prompt is short | Uncached prefix is shorter than the recompute break-even length |
| **RoCEv2 over InfiniBand** | Lower CapEx and familiar Ethernet operations | Sensitive to microbursts, PFC pause storms, and ECMP hash collisions | Running tightly coupled multi-thousand-GPU jobs without neteng specialists |

---

## Failure Modes and Debugging

- **Symptom: Decode throughput stalls far below HBM roofline.**
  - *Cause:* Host CPU Python overhead, small kernel launch bubbles, or PCIe host-to-device copies inside the step loop.
  - *Fix:* Enable CUDA Graphs, check GPU SM/memory-copy timelines (Nsight Systems), and ensure continuous batching keeps GPU queues fed asynchronously.
- **Symptom: Sudden cluster-wide step-time spikes on `TP=8` or multi-node runs.**
  - *Cause:* Single **straggler GPU** (thermal throttling, ECC memory errors) or RoCEv2 **PFC pause storm / link flaps** stalling an `AllReduce` barrier.
  - *Fix:* Check per-rank collective skew, `nvidia-smi` clock/throttle/Xid logs, NIC ECN/PFC counters, and cordon degraded nodes automatically via Kubernetes node-problem-detector.
- **Symptom: Adding batch size stops increasing tok/s and starts hurting TPOT.**
  - *Cause:* KV-cache reads overtook weight reads, or eviction/preemption thrashing kicked in when HBM filled up.
  - *Fix:* Monitor KV-pool occupancy and preemption count alongside HBM utilization; cap `max_num_seqs` below the thrash knee.

---

## Common Misconceptions

- **"A GPU with 2x the TFLOPs will decode my chatbot 2x faster."**
  Correction: Low-to-moderate batch decode is **HBM-bandwidth-bound**, far left of the ridge point. Check HBM bandwidth and capacity deltas first; TFLOPs dominate prefill and very large batches.
- **"400 Gb/s Ethernet gives me 400 GB/s of KV-cache transfer."**
  Correction: Divide bits by 8 (`400 Gb/s = 50 GB/s` unidirectional max *before* framing and congestion). A single 4 GB KV cache still takes ~100 ms+ at realistic link utilization.
- **"All collectives cost the same network time."**
  Correction: `AllReduce` scales cleanly with hidden size on fixed TP groups, while `All-to-All` (MoE) scales quadratically in connection patterns and amplifies hot-expert congestion across switches.
- **"CPU DRAM is basically just slower HBM — I can freely spill active decode KV there."**
  Correction: Streaming gigabytes of active KV over PCIe *every token* collapses TPOT by 10x–50x. CPU DRAM is for **cold/warm prefix reuse** fetched once before decode, not active per-step scanning.

---

## Choosing Scale-Up (TP) vs Scale-Out (DP / PP)

1. **Does the model + minimum KV pool fit inside a single GPU (or 2–4 GPUs)?**
   - *Yes:* Prefer **Data Parallelism (DP) replicas** across GPUs first — zero inter-GPU barrier sync and smaller blast radius.
   - *No:* Use **Tensor Parallelism (TP)** strictly inside a single **scale-up domain** (NVLink/NVSwitch/UALink) until it fits with healthy KV headroom.
2. **Are you failing TTFT/TPOT SLOs on a single replica, or running out of aggregate RPS?**
   - *Single-request latency too high:* Increase TP within the node (cuts weight bytes read per GPU) or add speculative decoding.
   - *Aggregate RPS too low:* Scale horizontally with more independent replicas over scale-out networking; never stretch TP across ordinary Ethernet switches just to chase RPS.

---

## Interview Tips

When asked "How would you speed up our slow LLM service?" or "Why doesn't BF16->FP8 give 2x decode latency everywhere?":

1. **Start with the phase split:** Separate **TTFT** (usually prefill / compute-bound + queueing) from **TPOT/ITL** (usually decode / HBM-bandwidth-bound).
2. **Quote the ridge-point test:** Compute `peak_FLOPs / HBM_BW` and compare against batch-level arithmetic intensity (`~2 * B / bytes_per_param` when weights dominate).
3. **Mention interconnect boundaries:** State clearly that TP stays inside scale-up (NVLink/NVSwitch/UALink) while DP, KV disaggregation, and multi-node EP ride scale-out (IB/RoCEv2/UEC).
4. **Call out the KV cliff:** Strong candidates note that at long context + large batch, **KV reads surpass weight reads**, shifting optimization priorities from weight quantization toward GQA/MLA, FP8 KV, and prefix caching.

---

## Exercises

1. **(Easy)** An illustrative GPU has 1,000 TFLOPs BF16 peak and 4.0 TB/s HBM bandwidth. What is its ridge point?
   <details><summary>Answer</summary>`1,000 TFLOPs / 4.0 TB/s = 250 FLOPs/byte`. Any kernel doing fewer than 250 FLOPs per byte transferred from HBM is memory-bandwidth-bound on this chip.</details>

2. **(Easy)** Match each collective to its primary workload: (a) TP output sync, (b) FSDP weight reconstruction, (c) MoE token dispatch to remote experts.
   <details><summary>Answer</summary>(a) `AllReduce`, (b) `AllGather`, (c) `All-to-All` (and `ReduceScatter` handles sharded gradient accumulation during FSDP backward passes).</details>

3. **(Medium)** Using the Chapter 01 formula, estimate the minimum ideal decode time per step at `B=1` for a 70B model in BF16 (2 bytes/param) on a single hypothetical GPU with 3.5 TB/s HBM bandwidth (ignore KV cache for `B=1` short context). What if you quantize weights to FP8?
   <details><summary>Answer</summary>BF16 reads `140 GB`: `140 / 3,500 = 0.040 s = 40 ms/token` (25 tok/s max). FP8 reads `70 GB`: `70 / 3,500 = 0.020 s = 20 ms/token` (50 tok/s max). Real achieved throughput is ~60–75% of that ceiling after kernel overhead and KV reads.</details>

4. **(Medium)** You move a 70B dense model from `TP=4` inside one NVLink node to `TP=8` split across two nodes connected by a 400 Gb/s NIC (`~50 GB/s` unidirectional). Assume hidden dim `8192`, BF16 activations, `B=64`, and 80 layers (`2` AllReduces/layer). Estimate the *pure wire transfer* floor per decode step from the ring AllReduce factor `2*(N-1)/N`.
   <details><summary>Answer</summary>Activation tensor per sync = `64 * 8192 * 2 B = 1.05 MB`. For `N=8`, ring factor = `2*7/8 = 1.75`, so each GPU sends `1.84 MB` per collective. Across `160` collectives = `294 MB` per step. Even at full 50 GB/s unidirectional wire speed, that is `~5.9 ms` of pure serialization *before* network latency, hop overhead, or congestion — easily 15–30 ms+ in reality across Ethernet. Never run TP across standard scale-out links.</details>

5. **(Hard)** Explain why increasing batch size from `B=128` to `B=1024` at `ctx_len=8192` shows sharply diminishing tokens/sec gains even though the GPU is still left of the ridge point.
   <details><summary>Answer</summary>Weight bytes stay constant (`~70 GB` in FP8) and are amortized over larger `B`, driving arithmetic intensity up *only* while weights dominate total HBM reads. At long context (`8192` tokens), KV-cache bytes grow linearly with `B` (`B * ctx_len * kv_bytes_per_token`). Once KV reads eclipse weight reads, every additional token brings its own full KV read cost, so AI plateaus asymptotically near `2 * params / (ctx_len * kv_bytes_per_token)` rather than climbing to the ridge point.</details>

---

## Key Takeaways

- **Two walls govern every GPU:** compute ceiling (`TFLOPs`) and HBM bandwidth ceiling (`TB/s`); their ratio is the **ridge point** (`FLOPs/byte`).
- **Prefill and decode obey opposite physics:** prefill is compute-bound (high weight reuse across prompt tokens); low-batch decode is HBM-bandwidth-bound (weights + KV re-read per output token).
- **Large batches shift toward the KV ceiling:** once KV reads exceed weight reads, raising batch size gives diminishing returns and risks HBM eviction thrashing.
- **Scale-up beats scale-out for barriers:** keep Tensor Parallelism inside NVLink/NVSwitch/UALink domains; reserve InfiniBand, RoCEv2, and Ultra Ethernet for DP, PP, KV transfer, and large-scale EP.
- **Know your four collectives:** `AllReduce` (TP, DDP), `AllGather` (FSDP gather), `ReduceScatter` (FSDP/SP), and `All-to-All` (MoE routing).
- **Always convert bits to bytes and derate:** `400 Gb/s` is `50 GB/s` unidirectional peak before framing, ring factor, and tail congestion.

---

## Learning Resources

### YouTube (Search Terms)
- `roofline model GPU arithmetic intensity explained`
- `LLM inference prefill decode roofline Stanford MLSys`
- `NCCL AllReduce AllGather ReduceScatter All-to-All explained`
- `NVLink NVSwitch vs InfiniBand vs RoCEv2 AI cluster`

### Books & Courses
- *How to Scale Your Model* (JAX/TPU scaling book — principles apply directly to GPUs and rooflines)
- *EfficientML.ai* lecture series (MIT — roofline, quantization, and serving efficiency)
- *Systems Performance* by Brendan Gregg (memory hierarchy and tail-latency intuition)

### Articles
- Williams, Waterman, Patterson — "Roofline: An Insightful Visual Performance Model for Multicore Architectures"
- NVIDIA Developer Blog — NCCL collectives and topology-aware communication guides
- Ultra Ethernet Consortium (UEC) and UALink Consortium architecture whitepapers

---

[Next: AI Capacity Estimation & SLA Engineering →](../02-ai-capacity-estimation-and-sla-engineering/README.md) | [Back to 00 - Systems Math, Roofline & AI Storage Index](../README.md)
