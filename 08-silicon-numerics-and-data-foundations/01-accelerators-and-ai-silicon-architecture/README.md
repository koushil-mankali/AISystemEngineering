# Accelerators & AI Silicon Architecture

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Compare **NVIDIA GPUs**, **AMD Instinct GPUs**, **Google TPUs**, **AWS Trainium**, and **SRAM-first LPUs / wafer-scale ASICs** using architecture, interconnect fabric, and compiler maturity rather than marketing TFLOPS.
- Map a concrete LLM workload (compute-bound prefill vs memory-bound single-user decode vs high-batch serving) to the right accelerator class using capacity, bandwidth, and collective latency math.
- Explain why **software moats (CUDA/cuBLAS/NCCL)** often dominate total cost of ownership (TCO) over raw chip price.
- Evaluate **multi-chip SRAM-first deployments** against HBM-based clusters when designing ultra-low-latency serving APIs.
- Build a Node.js/TypeScript control-plane placement table that routes requests to heterogeneous silicon pools without coupling product code to a single vendor.

---

## Introduction

Think about moving freight across a country. A cargo ship carries massive tonnage at pennies per ton-mile but takes weeks to dock; a cargo plane lands in hours at ten times the fuel cost per kilogram; a city courier van carries almost nothing but hits a single downtown address in four minutes. Picking the wrong vehicle does not just waste money — it breaks your SLA.

Modern AI accelerators follow the exact same specialization curve. A **GPU** is a programmable general-purpose fleet engine, a **TPU** or **Trainium** chip is a rail-bound matrix factory built for massive synchronous batches, and an **SRAM-first LPU** or **wafer-scale engine** is an express courier that eliminates external DRAM stalls at the cost of holding far fewer weights per chip. Choosing between them is **workload-to-silicon architecture selection**.

---

## The Problem It Solves

If you already know the roofline model from [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md), you know that LLM prefill is compute-bound while decode is memory-bandwidth-bound. What breaks in procurement and Staff-level architecture reviews is treating every accelerator as an interchangeable box of "TFLOPS and GB."

Teams that skip silicon-level architecture evaluation repeatedly hit the same walls:

- **Buying on peak sparse TFLOPS**: Datasheets frequently headline 2:4 structured sparsity FP8/FP4 numbers (double the dense figure), even though most production LLM stacks run dense weights.
- **Ignoring the software ecosystem tax**: Saving 25% on hardware hourly rates evaporates quickly if engineers spend three months chasing kernel regressions, missing FlashAttention variants, or degraded collective efficiency.
- **Overlooking scale-up topology**: A chip with huge local compute stalls in multi-node tensor parallelism if its scale-up fabric lacks the bandwidth or latency of NVLink, ICI, or NeuronLink.
- **Chasing single-user decode latency with the wrong memory tier**: Buying HBM GPUs to hit 3 ms/token hits physical bandwidth walls; buying SRAM-first racks for high-concurrency batch jobs blows up cost per token.

---

## Core Concepts

### NVIDIA GPUs: SMs, Warps, Tensor Cores, and the CUDA Moat

An NVIDIA data-center GPU splits its die into dozens to over a hundred **Streaming Multiprocessors (SMs)**. Each SM schedules **warps** (groups of 32 threads executing in lockstep) and switches between warps in zero cycles to hide HBM memory latency — much like the Node.js event loop keeps CPU cores busy across thousands of pending I/O sockets, except implemented in hardware registers with massive parallelism.

Inside each SM sit two distinct math engines. **CUDA Cores** handle scalar FP32/INT32 ops (softmax tails, activations, index math), while **Tensor Cores** execute fused matrix-multiply-accumulate tiles (`D = A * B + C`) in a single instruction cycle. Tensor Cores deliver an order of magnitude more FLOPs than CUDA Cores, which is why kernel engineers obsess over keeping matrix shapes aligned and fused.

Across generations, the architectural trajectory is driven by **inter-die bandwidth, lower precision, and rack-scale scale-up domains**:

- **Hopper-class (H100/H200-tier)**: Mature FP8 Tensor Cores, Transformer Engine dynamic scaling, HBM3/HBM3e stacks, and NVLink 4 across 8-GPU nodes.
- **Blackwell-class (B200/GB200-tier)**: Dual-reticle packaging connected by high-bandwidth chip-to-chip links, native **FP4/FP6 Tensor Cores**, larger HBM3e pools, and rack-scale NVLink domains (e.g. NVL72) that treat 72 GPUs as one logical tensor-parallel fabric.
- **Rubin-class (next-gen roadmap)**: Continues shifting the bottleneck toward HBM4 bandwidth, higher-radix scale-up networking, and tighter CPU-GPU-NIC co-design (verify current datasheets as shipped silicon details evolve in 2026–2027).

The real moat is **CUDA + cuBLAS + cuDNN + NCCL + CUTLASS + Triton targets**. Every major open-weight release hits day-zero optimized kernels on NVIDIA first.

```mermaid
flowchart TD
  subgraph GPU["NVIDIA GPU Die (Conceptual)"]
    L2["Shared L2 Cache (Tens of MB)"]
    HBM["HBM3e Stacks (Off-die, TB/s class)"]
    subgraph SM["Streaming Multiprocessor (SM) x N"]
      WS["Warp Scheduler (32 threads/warp)"]
      REG["Register File + Shared Mem (SRAM)"]
      CC["CUDA Cores (FP32 / INT32 / control)"]
      TC["Tensor Cores (BF16 / FP8 / FP4 MMA)"]
    end
  end
  HBM <-->|"High-latency TB/s"| L2
  L2 <--> REG
  WS --> CC
  WS --> TC
  REG <--> CC
  REG <--> TC
```

![Diagram 1](./images/diagram-1.svg)


### AMD Instinct: CDNA, Big HBM, and the ROCm Trade-off

AMD's **CDNA architecture** (MI300X, MI325X, MI350-class) bets heavily on **chiplet packaging (3D-stacked compute dies over I/O dies)** and aggressive **HBM capacity per package**. Where a competing GPU requires two chips to hold a 70B FP8 model plus a large KV cache, a single high-memory Instinct package often fits the entire workload without cross-chip tensor-parallel overhead.

Their matrix units (Matrix Cores) and **Infinity Fabric** scale-up links are genuinely competitive on raw hardware roofline, especially for memory-bandwidth-bound decode and large-context serving. The trade-off is **ROCm** vs CUDA. ROCm and PyTorch/vLLM support improved dramatically through 2025–2026, and **Triton / hipBLASLt** close much of the gap for standard Transformer layers — yet bleeding-edge custom kernels (new MoE routing, experimental FP4 schemes, speculative tree attention) still tend to land on CUDA first and port to ROCm weeks or months later.

### Google TPUs: Systolic Arrays and Optical Circuit Switches

Instead of coordinating thousands of independent thread warps via instruction schedulers, Google TPUs strip out much of that general-purpose control logic in favor of massive **systolic arrays** called **Matrix Multiply Units (MXUs)**. Weights stay loaded inside a grid of arithmetic cells while activations pump rhythmically across the grid from left to right and partial sums flow top to bottom — reusing every byte fetched from memory dozens or hundreds of times without hitting registers on every multiply.

That rigidity makes TPUs extraordinarily efficient in **perf-per-watt and perf-per-dollar** for regular, compiler-visible graphs compiled with **XLA (OpenXLA / JAX / Pallas)**, and less forgiving for dynamic branching or variable-shape workloads. Just as important is Google's pod networking: TPUs connect directly over a **2D/3D torus Inter-Chip Interconnect (ICI)** augmented by **Optical Circuit Switches (OCS)** that dynamically reconfigure rack-to-rack topology around failed chips or job shapes without passing through traditional Clos spine switches.

- **v5p-class**: Heavy HBM and high ICI bandwidth aimed at massive dense/MoE pre-training pods.
- **Trillium (v6e-class)**: Inference- and cost-efficiency-oriented single-host/pod chips with doubled per-chip HBM/compute ratios relative to v5e.
- **Ironwood (v7-class)**: Positioned for large-scale inference and FP8/reasoning-era serving pods (verify current Google Cloud datasheets for exact HBM capacity, FP8/FP4 support, and pod pricing).

### AWS Trainium & Inferentia: NeuronCore Economics

AWS's custom silicon (**Trainium / Trainium2 / Trainium3-class** and **Inferentia2**) splits each chip into programmable **NeuronCores** containing a systolic TensorEngine, VectorEngine, ScalarEngine, and **high-speed local SRAM**, glued together with **NeuronLink** interconnects and **EFA (Elastic Fabric Adapter)** for scale-out networking.

The pitch is vertical integration and supply resilience: when flagship GPUs are back-ordered or carry steep cloud margins, Trainium offers competitive $/token on AWS-native clusters running Hugging Face, PyTorch-NeuronX, or vLLM-Neuron. The engineering tax is **ahead-of-time graph compilation (Neuron compiler)** — recompilation times, operator fallback gaps on novel architectures, and tighter coupling to AWS rather than portable multi-cloud Kubernetes manifests.

### SRAM-First LPUs & Wafer-Scale ASICs: Crushing Latency, Hitting Capacity Walls

What happens if you throw out off-die HBM entirely and place **hundreds of megabytes to tens of gigabytes of SRAM directly on silicon**? You jump memory bandwidth from ~5–8 TB/s (HBM3e) to **tens or hundreds of TB/s per chip**, erasing the single-user decode memory wall.

- **Groq LPU (deterministic SRAM-first)**: Replaces dynamic hardware caches, branch predictors, and warp schedulers with a **statically scheduled compiler** that choreographs every byte movement cycle-by-cycle. Zero cache-miss jitter gives ultra-predictable low latency — ideal for interactive voice agents and real-time reasoning chains. The catch is tiny per-chip SRAM (~230 MB class), meaning a 70B FP8 model needs **hundreds of chips** wired into a rack just to hold the weights.
- **Cerebras WSE (wafer-scale engine)**: Leaves an entire silicon wafer uncut as a single monolithic accelerator with tens of gigabytes of on-wafer SRAM and ultra-short mesh interconnect. That eliminates off-chip hops inside the wafer, enabling blistering single-stream token generation and simplified large-model parallelism, while creating **exotic power/cooling, yield-cost, and cloud availability constraints** compared to commodity rack servers.

### CPU / NPU Edge Silicon

For small models (1B–8B quantized), embeddings, rerankers, and privacy-sensitive local agents, **server CPUs (AVX-512 / AMX / ARM SME)** and **client NPUs (Apple Neural Engine, Qualcomm Hexagon, Intel/AMD NPUs)** remove the network hop entirely. They lose badly on large-batch throughput, yet win on **marginal cost ($0/token on user devices)** and zero data egress. For architectural guidance on client/edge runtimes, see [01-05 - Constrained Decoding & Native Edge Runtimes](../../01-distributed-inference-and-serving/05-constrained-decoding-and-native-edge-runtimes/README.md).

```mermaid
flowchart LR
  Req["LLM Workload"] --> Q1{"Single-user TTFT/TPOT\n< 5ms/token?"}
  Q1 -->|"Yes (Voice / Real-time)"| LPU["SRAM-First LPU / Wafer-Scale\n(Low latency, high $/rack)"]
  Q1 -->|"No"| Q2{"Locked into\nGCP or AWS?"}
  Q2 -->|"GCP + JAX/XLA"| TPU["Google TPU (ICI / OCS)\n(High efficiency on static graphs)"]
  Q2 -->|"AWS + standard Transformer"| TRN["AWS Trainium / Inferentia\n(Supply + cost leverage)"]
  Q2 -->|"No / Multi-cloud / Custom Kernels"| Q3{"Kernel novelty vs\nHBM cost priority?"}
  Q3 -->|"Day-0 CUDA / Novel Ops"| NV["NVIDIA Hopper / Blackwell\n(CUDA moat + NVLink scale-up)"]
  Q3 -->|"Standard vLLM / Memory-heavy"| AMD["AMD Instinct (CDNA)\n(Large HBM/chip, verify ROCm)"]
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

When running a **Staff-level workload-to-silicon evaluation**, treat it as a six-step engineering funnel rather than jumping straight to benchmarks:

1. **Quantify the exact serving/training envelope**: Specify parameter count, active MoE parameters, precision (BF16/FP8/FP4), target context length, expected batch distribution, and strict SLA targets (TTFT, TPOT/ITL, QPS).
2. **Compute hard memory capacity floor**: Total resident state equals `weights + KV_cache_at_peak_concurrency + 15% runtime headroom`. Divide by usable chip memory to get the minimum chip count, then round up to the platform's valid interconnect topology (e.g., 1, 2, 4, 8 GPUs or valid TPU pod slices).
3. **Classify arithmetic intensity (AI) per phase**: Calculate `AI = FLOPs / Bytes` for both prefill and decode separately; verify whether each chip is compute-bound, HBM-bandwidth-bound, or **interconnect-latency-bound**.
4. **Factor realistic utilization, not peak spec**: Apply empirical MFU (often 35–55% for dense training, 45–65% on compiled static paths) and HBM bandwidth efficiency (60–75%), plus multi-chip collective overhead (`2 * layers` all-reduces per decode step in tensor parallelism).
5. **Price the software & compiler risk**: Measure port effort for your exact model architecture, tokenizer/attention variant, LoRA/quantization kernels, and observability stack (DCGM vs rocm-smi vs Neuron Monitor vs Cloud Monitoring).
6. **Run a 48-hour canary benchmark with production traces**: Replay real bimodal prompt lengths (not synthetic uniform 1k/1k inputs) and record cost per million *goodput* tokens (tokens meeting the latency SLA).

```mermaid
sequenceDiagram
  participant A as Architect
  participant R as Roofline Model
  participant C as Topology & Comm Filter
  participant S as Software Risk Audit
  participant B as 48h Production Trace Canary

  A->>R: Workload (P, B, S, precision, SLA)
  R-->>A: Min chips, AI, bound phase
  A->>C: Round to valid TP/ICI slice + hop latency
  C-->>A: Realistic tok/s & $/1M tokens
  A->>S: Check kernels (FlashAttn, FP4, MoE, LoRA)
  S-->>A: Shortlist 2 silicon targets
  A->>B: Replay real bimodal traffic
  B-->>A: Goodput $/1M tok + P99 TPOT decision
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

Let's run a pure-Python **workload-to-silicon roofline matcher** that compares six illustrative accelerator tiers across four realistic 70B dense LLM workloads. All specs and $/chip-hr prices are **illustrative planning placeholders** — verify current vendor datasheets and negotiated cloud quotes before procurement. Note that dense FP8/FP4 TFLOPS are used (not 2:4 sparse headline figures).

```python
# Illustrative silicon-to-workload roofline & TCO matcher (Python 3.9+)
# All hardware specs, latencies, and $/chip-hr figures are illustrative planning placeholders;
# verify current vendor datasheets and negotiated cloud pricing before procurement.

import math

CHIPS = [
    # fp_tflops=0 means precision not natively accelerated on this illustrative tier.
    # hop_ms = per-layer collective latency penalty when sharding across chips.
    {"name": "Hopper-class GPU (H200-tier)",      "mem_gb": 141,  "bw_tbs": 4.8,  "bf16": 989,  "fp8": 1979, "fp4": 0,    "mfu": 0.55, "bw_u": 0.70, "hop_ms": 0.015, "usd_hr": 3.50},
    {"name": "Blackwell-class GPU (B200-tier)",   "mem_gb": 192,  "bw_tbs": 8.0,  "bf16": 2250, "fp8": 4500, "fp4": 9000, "mfu": 0.55, "bw_u": 0.72, "hop_ms": 0.010, "usd_hr": 5.50},
    {"name": "AMD Instinct-class (MI350-tier)",   "mem_gb": 288,  "bw_tbs": 8.0,  "bf16": 2300, "fp8": 4600, "fp4": 9200, "mfu": 0.45, "bw_u": 0.68, "hop_ms": 0.018, "usd_hr": 4.50},
    {"name": "Google TPU-class (v6e/Trillium)",   "mem_gb": 32,   "bw_tbs": 1.6,  "bf16": 918,  "fp8": 1836, "fp4": 0,    "mfu": 0.58, "bw_u": 0.70, "hop_ms": 0.008, "usd_hr": 2.70},
    {"name": "AWS Trainium-class (Trn2-tier)",    "mem_gb": 96,   "bw_tbs": 2.9,  "bf16": 650,  "fp8": 1300, "fp4": 0,    "mfu": 0.48, "bw_u": 0.65, "hop_ms": 0.018, "usd_hr": 2.10},
    {"name": "SRAM-first LPU-class (node slice)", "mem_gb": 0.23, "bw_tbs": 80.0, "bf16": 188,  "fp8": 750,  "fp4": 0,    "mfu": 0.65, "bw_u": 0.85, "hop_ms": 0.002, "usd_hr": 0.75},
]

# Simplified dense 70B LLM (80 layers, 2*P FLOPs/token; omits O(S^2) attention term)
WORKLOADS = [
    {"name": "70B FP8 Prefill (B=8, S=2048)",   "params_b": 70, "layers": 80, "bytes_p": 1.0,  "kv_gb_req": 0.64, "batch": 8,   "tokens_per_step": 16384, "prec": "fp8"},
    {"name": "70B FP8 Decode (B=1, live chat)", "params_b": 70, "layers": 80, "bytes_p": 1.0,  "kv_gb_req": 0.64, "batch": 1,   "tokens_per_step": 1,     "prec": "fp8"},
    {"name": "70B FP8 Decode (B=128, batch)",   "params_b": 70, "layers": 80, "bytes_p": 1.0,  "kv_gb_req": 0.64, "batch": 128, "tokens_per_step": 128,   "prec": "fp8"},
    {"name": "70B FP4 Decode (B=64, served)",   "params_b": 70, "layers": 80, "bytes_p": 0.55, "kv_gb_req": 0.32, "batch": 64,  "tokens_per_step": 64,    "prec": "fp4"},
]

MEM_HEADROOM = 0.85  # reserve 15% for runtime buffers, activations, collectives

def evaluate(chip, w):
    peak_tflops = chip[w["prec"]]
    if peak_tflops == 0:
        return None

    weight_gb = w["params_b"] * w["bytes_p"]
    kv_gb = w["kv_gb_req"] * w["batch"]
    total_gb = weight_gb + kv_gb
    min_chips = math.ceil(total_gb / (chip["mem_gb"] * MEM_HEADROOM))

    tp_eff = 1.0 if min_chips == 1 else (0.88 if min_chips <= 8 else (0.76 if min_chips <= 64 else 0.62))
    eff_tflops = min_chips * peak_tflops * chip["mfu"] * tp_eff
    eff_bw_tbs = min_chips * chip["bw_tbs"] * chip["bw_u"] * tp_eff

    step_flops_t = (2.0 * w["params_b"] * 1e9 * w["tokens_per_step"]) / 1e12
    step_bytes_tb = (weight_gb + kv_gb) / 1000.0
    ai = step_flops_t / step_bytes_tb

    t_compute_ms = (step_flops_t / eff_tflops) * 1000.0
    t_mem_ms = (step_bytes_tb / eff_bw_tbs) * 1000.0
    # 2 all-reduces per transformer block (attn + FFN), scaling with log2(chips)
    comm_ms = 0.0 if min_chips == 1 else (2 * w["layers"] * chip["hop_ms"] * math.ceil(math.log2(min_chips)))
    step_ms = max(t_compute_ms, t_mem_ms) + comm_ms
    if comm_ms > max(t_compute_ms, t_mem_ms):
        bound = "COMM"
    elif t_compute_ms >= t_mem_ms:
        bound = "COMPUTE"
    else:
        bound = "MEMORY"

    tok_per_s = w["tokens_per_step"] / (step_ms / 1000.0)
    usd_per_m_tok = ((min_chips * chip["usd_hr"]) / (tok_per_s * 3600.0)) * 1e6
    return min_chips, bound, ai, step_ms, tok_per_s, usd_per_m_tok

for w in WORKLOADS:
    print(f"\n=== {w['name']} ===")
    print(f"{'Silicon':<35} {'Chips':>5} {'Bound':>7} {'AI':>7} {'Step ms':>8} {'tok/s':>8} {'$/1M tok':>9}")
    for c in CHIPS:
        r = evaluate(c, w)
        if r is None:
            print(f"{c['name']:<35} {'N/A (no native ' + w['prec'].upper() + ')':>49}")
        else:
            chips, bound, ai, step_ms, tok_s, usd = r
            print(f"{c['name']:<35} {chips:>5} {bound:>7} {ai:>7.1f} {step_ms:>8.2f} {tok_s:>8.0f} {usd:>9.3f}")
```

**Verified output (`python3`):**

```text
=== 70B FP8 Prefill (B=8, S=2048) ===
Silicon                             Chips   Bound      AI  Step ms    tok/s  $/1M tok
Hopper-class GPU (H200-tier)            1 COMPUTE 30534.6  2107.36     7775     0.125
Blackwell-class GPU (B200-tier)         1 COMPUTE 30534.6   926.77    17679     0.086
AMD Instinct-class (MI350-tier)         1 COMPUTE 30534.6  1108.10    14786     0.085
Google TPU-class (v6e/Trillium)         3 COMPUTE 30534.6   818.47    20018     0.112
AWS Trainium-class (Trn2-tier)          1 COMPUTE 30534.6  3675.90     4457     0.131
SRAM-first LPU-class (node slice)     385 COMPUTE 30534.6    22.59   725227     0.111

=== 70B FP8 Decode (B=1, live chat) ===
Silicon                             Chips   Bound      AI  Step ms    tok/s  $/1M tok
Hopper-class GPU (H200-tier)            1  MEMORY     2.0    21.02       48    20.440
Blackwell-class GPU (B200-tier)         1  MEMORY     2.0    12.26       82    18.736
AMD Instinct-class (MI350-tier)         1  MEMORY     2.0    12.99       77    16.232
Google TPU-class (v6e/Trillium)         3  MEMORY     2.0    26.45       38    59.514
AWS Trainium-class (Trn2-tier)          1  MEMORY     2.0    37.47       27    21.860
SRAM-first LPU-class (node slice)     362    COMM     2.0     2.88      347   217.549

=== 70B FP8 Decode (B=128, batch) ===
Silicon                             Chips   Bound      AI  Step ms    tok/s  $/1M tok
Hopper-class GPU (H200-tier)            2  MEMORY   118.0    28.09     4557     0.427
Blackwell-class GPU (B200-tier)         1  MEMORY   118.0    26.38     4853     0.315
AMD Instinct-class (MI350-tier)         1  MEMORY   118.0    27.93     4583     0.273
Google TPU-class (v6e/Trillium)         6  MEMORY   118.0    29.53     4335     1.038
AWS Trainium-class (Trn2-tier)          2  MEMORY   118.0    48.67     2630     0.444
SRAM-first LPU-class (node slice)     778    COMM   118.0     3.28    39070     4.149

=== 70B FP4 Decode (B=64, served) ===
Silicon                             Chips   Bound      AI  Step ms    tok/s  $/1M tok
Hopper-class GPU (H200-tier)                                      N/A (no native FP4)
Blackwell-class GPU (B200-tier)         1  MEMORY   151.9    10.24     6250     0.244
AMD Instinct-class (MI350-tier)         1  MEMORY   151.9    10.84     5903     0.212
Google TPU-class (v6e/Trillium)                                   N/A (no native FP4)
AWS Trainium-class (Trn2-tier)                                    N/A (no native FP4)
SRAM-first LPU-class (node slice)                                 N/A (no native FP4)
```

Notice what jumps straight out of the numbers:

- **Single-user latency vs economics**: At `B=1`, the SRAM-first LPU drops step latency to **2.88 ms (347 tok/s)** — over 4x faster than Blackwell — but needs **362 chips**, pushing idle-unamortized cost to **$217.55 / 1M tok** unless you multiplex traffic across users.
- **Interconnect dominates giant chip counts**: Because a 70B model requires 362–778 tiny SRAM chips, the LPU shifts from memory-bound to **`COMM`-bound**, proving why ultra-low-latency chip-to-chip links matter more than peak chip FLOPs once you shard past dozens of dies.
- **HBM capacity eliminates TP overhead**: At `B=128`, Hopper (141 GB) spills onto **2 chips** while Blackwell (192 GB) and MI350 (288 GB) stay on **1 chip**, dodging collective latency entirely.
- **Topology rounding caveat**: The script computes theoretical minimum chips (e.g., 3 or 6 TPU v6e chips). In production, you round up to valid pod slices (4 or 8 chips), which widens the cost gap on small single-model footprints unless you serve multiple replicas or larger models.

---

## Real-World Examples / In Practice

| Platform | Category | Software Stack | Standout Strength | Primary Friction |
|---|---|---|---|---|
| NVIDIA Hopper / Blackwell | General-purpose GPU | CUDA, NCCL, TensorRT-LLM, vLLM | Day-0 kernels, NVLink rack scale-up | Supply lead times, high unit cost |
| AMD Instinct (MI300/325/350) | Chiplet HBM GPU | ROCm, hipBLASLt, Triton, vLLM | Massive HBM per socket, strong $/GB | Delayed support for brand-new ops |
| Google TPU (v5p/v6e/v7-class) | Systolic ASIC | XLA, JAX, Pallas, vLLM-TPU | ICI torus + OCS, strong perf/watt | GCP lock-in, static-shape compilation |
| AWS Trainium / Inferentia | Systolic NeuronCore | Neuron SDK, PyTorch-NeuronX | Supply resilience, AWS integration | Ahead-of-time compile times, AWS lock-in |
| Groq LPU | Deterministic SRAM ASIC | Groq Compiler / API | Zero-jitter ultra-fast single-stream decode | Tiny SRAM/chip; huge rack for 70B+ |
| Cerebras WSE | Wafer-scale SRAM ASIC | Cerebras Software Platform | Full-wafer SRAM bandwidth, fast decode | Specialized cooling/power, limited clouds |
| Apple / Qualcomm / Server CPU | Edge / CPU silicon | CoreML, MLX, llama.cpp, ONNX | $0 marginal token cost, local privacy | Low batch throughput on large models |

**Important nuance:** Never compare two vendors at "peak utilization of a single node." Frontier serving platforms increasingly run **heterogeneous fleets** — for example, routing interactive voice traffic to SRAM-first or Blackwell FP4 pools, running asynchronous batch embeddings/summarization on cheaper older GPUs or Trainium/TPU slices, and using CPUs for rerankers and PII filters. Also verify 2026–2027 roadmap specs directly from vendor datasheets before locking multi-year reservations; FP4 support, HBM4 capacities, and rack-scale interconnects shift rapidly between product announcements and general availability.

### Practical Meaning for Node.js Backend Engineers

Your Node.js/TypeScript API gateway should never hardcode `gpuType = "B200"`. Treat silicon pools like **database read replicas or multi-AZ compute classes** behind a capability-aware router:

```typescript
// Capability-based silicon pool router (Node.js 22+ TypeScript, illustrative)
type SiliconPoolId = 'lpu-realtime' | 'blackwell-fp4' | 'mi350-longctx' | 'trn2-batch';

interface PoolConfig {
  id: SiliconPoolId;
  maxContextTokens: number;
  supportsStructuredOutput: boolean;
  costPer1MTokUsd: number;
  p95TpotMs: number;
  healthy: boolean;
}

interface RouteRequest {
  slaTier: 'voice' | 'interactive' | 'batch';
  promptTokens: number;
  requiresJsonSchema: boolean;
}

export function selectSiliconPool(req: RouteRequest, pools: PoolConfig[]): SiliconPoolId {
  const eligible = pools.filter(
    (p) =>
      p.healthy &&
      p.maxContextTokens >= req.promptTokens &&
      (!req.requiresJsonSchema || p.supportsStructuredOutput),
  );
  if (eligible.length === 0) {
    throw new Error(`No healthy silicon pool satisfies context=${req.promptTokens}`);
  }
  if (req.slaTier === 'voice') {
    return eligible.sort((a, b) => a.p95TpotMs - b.p95TpotMs)[0].id;
  }
  if (req.slaTier === 'interactive') {
    const withinSla = eligible.filter((p) => p.p95TpotMs <= 25);
    const candidates = withinSla.length > 0 ? withinSla : eligible;
    return candidates.sort((a, b) => a.costPer1MTokUsd - b.costPer1MTokUsd)[0].id;
  }
  return eligible.sort((a, b) => a.costPer1MTokUsd - b.costPer1MTokUsd)[0].id;
}
```

- **Capability gating prevents silent bugs**: If `trn2-batch` lacks a particular LoRA or constrained-decoding kernel today, mark it in the registry rather than throwing 500s at runtime.
- **Health-checked failover mirrors circuit breakers**: When a TPU/ROCm pool degrades or triggers recompilation latency spikes, traffic seamlessly spills onto a baseline CUDA pool.
- **Bimodal routing pays for SRAM**: Only `voice` SLA requests pay the SRAM-first premium; background enrichment and summaries drain onto the cheapest HBM/ASIC pool.
- **Decouple prompt contracts from silicon**: Keep OpenAI-compatible wire formats at the gateway boundary so switching a pool from Hopper to MI350 or Trainium is a config flag, not a sprint.

---

## Trade-offs and When NOT to Use It

| Decision | When It Pays Off | When NOT to Use It |
|---|---|---|
| Buy/reserve non-NVIDIA ASICs (TPU, Trainium) | High steady-state volume (>500 chips or long committed spend), standard dense/MoE models | Small early-stage team (<10 GPUs) iterating weekly on novel architectures |
| Deploy SRAM-first LPUs / wafer-scale | Hard TPOT SLA (<5 ms/tok) for voice, real-time trading/ops copilots, deep sequential agent loops | High-concurrency batch summarization, offline evals, massive context windows |
| Multi-vendor fleet (CUDA + ROCm + ASIC) | Eliminating single-vendor pricing/supply risk at multi-million-dollar annual spend | Teams without dedicated ML infra engineers to maintain CI across two compiler stacks |
| Single-node big-HBM GPU (e.g. MI350/B200) | Avoiding TP collective latency on 70B+ FP8 models or huge KV pools | Serving tiny 8B models where memory goes 80% unutilized |

---

## Failure Modes and Debugging

| Symptom | Root Cause | How to Diagnose | Fix |
|---|---|---|---|
| Sudden 10x TTFT spike on first request after deploy | Ahead-of-time graph compilation miss (XLA/Neuron/Triton) on a new bucketed shape | Check compiler cache hit ratio and pod startup logs | Pre-warm padded shape buckets (`512, 2048, 8192`) in CI before serving traffic |
| High GPU/ASIC SM utilization metric but low goodput | Compute spent on padding, uncoalesced KV reads, or spinning in NCCL/ICI barriers | Profile with Nsight Systems, ROCm `rocprof`, or TPU XProf step trace | Pad/pack sequences (continuous batching), verify NVLink/ICI health, shrink TP degree |
| Intermittent 2x slower step time across identical pods | Thermal throttling, degraded optical transceiver, or ECC memory remap | Inspect `dcgm-exporter` / `rocm-smi` / link CRC error counters per rank | Cordon degraded rack, trigger NCCL/ICI all-reduce burn-in test before re-admitting |
| Accuracy drop after migrating CUDA -> ROCm/TPU/Trainium | Different default rounding, FP8 scaling recipe, or divergent FlashAttention kernel | Compare per-layer cosine similarity vs FP32/BF16 golden logits on 200 prompts | Pin deterministic reference tolerance gates in multi-silicon CI |

---

## Common Misconceptions

- **"A chip with 2x the datasheet TFLOPS runs my LLM twice as fast."** Most LLM traffic is **decode-bound on HBM bandwidth or interconnect latency**, not peak matmul TFLOPS — and half of headline TFLOPS figures assume 2:4 structured sparsity that dense serving stacks never turn on.
- **"SRAM-first LPUs replace GPUs for all inference."** They crush **single-user latency**, not **cost per token at high concurrency**. Once KV cache and model weights demand hundreds of chips, rack footprint and collective overhead reverse the $/token advantage.
- **"Triton completely erases the CUDA moat."** Triton lowers the barrier to writing fast elementwise and fused attention kernels, but production ecosystems still depend on **mature collectives (NCCL), quantization libraries (CUTLASS/FP4), profilers, and hardware errata stability** where CUDA retains a head start.
- **"Systolic arrays are universally better than GPUs."** They excel on **large, regular, statically shaped matrix multiplies**. Sparse routing, ragged dynamic batching, and brand-new ops with control flow reduce systolic utilization sharply unless carefully padded or compiled.

---

## Choosing HBM GPUs vs Custom ASICs vs SRAM-First LPUs

1. **What is your dominant SLA bottleneck?**
   - **Per-user token speed (<5 ms/tok) for voice or long sequential reasoning:** Route those flows to SRAM-first LPUs or wafer-scale endpoints.
   - **Cost per million tokens at steady throughput (batch or interactive chat at 20–50 tok/s):** Use HBM-based GPUs or cloud systolic ASICs (TPU/Trainium).
2. **How fast does your model architecture change?**
   - **Weekly experiments (custom MoE, bleeding-edge attention, new FP4 schemes):** Stay on NVIDIA CUDA for day-zero kernel support.
   - **Quarterly updates of standard dense/Llama/Qwen-class models:** Evaluate AMD Instinct, TPU, or Trainium to capture HBM/cost headroom.
3. **Can you commit to one hyperscaler?**
   - **Deeply committed to GCP or AWS with reserved capacity deals:** TPU (GCP) or Trainium (AWS) unlocks strong supply and discount leverage.
   - **Multi-cloud or self-hosted Kubernetes portability required:** Standardize on NVIDIA / AMD GPU nodes with container images you own.

---

## Interview Tips

- **Lead with the phase split**: Never say "Chip X is better than Chip Y." Immediately split the problem into **prefill (compute-bound)**, **low-batch decode (bandwidth/latency-bound)**, and **training (FLOPs + interconnect-bound)**.
- **Always check HBM capacity before bandwidth**: Dropping from 2 chips (TP=2) to 1 chip (TP=1) often yields a bigger real-world speedup than a 20% faster HBM spec because it eliminates `2 * layers` collective barriers.
- **Name the software tax honestly**: Strong Staff answers explicitly quantify engineering time to port kernels and debug compiler regressions alongside hourly $/chip quotes.
- **Sample answer skeleton**: (1) State capacity floor + precision, (2) check AI vs ridge point + comm hops, (3) shortlist two silicon targets matching SLA tier, (4) describe a heterogeneous pool + trace-replay canary to validate goodput $/1M tokens.

---

## Exercises

1. *(Easy)* A 14B model uses FP8 weights (~14 GB) and 0.25 GB of KV cache per request. How many concurrent requests fit on a single 32 GB TPU-class chip assuming 15% runtime headroom?
   <details><summary>Answer</summary>
   Usable memory = `32 * 0.85 = 27.2 GB`. Subtract 14 GB weights = `13.2 GB` left for KV cache. `floor(13.2 / 0.25) = 52` concurrent requests.
   </details>

2. *(Easy)* Explain in two sentences why a systolic array achieves higher perf-per-watt than a GPU SM on large dense GEMMs, and one workload pattern where that advantage shrinks.
   <details><summary>Answer</summary>
   A systolic array eliminates per-thread warp scheduling and repeatedly reuses weights/activations passed directly between neighboring MAC cells without round-tripping to register files on every multiply. Its advantage shrinks on dynamic, ragged, or control-flow-heavy workloads (e.g., irregular token routing or small unpadded batches) where many grid cells sit idle.
   </details>

3. *(Medium)* Modify the Python matcher above mentally (or run it locally) for **70B FP8 Decode at `B=1`** on an **SRAM-first LPU** vs **Blackwell-class GPU**: if your voice product serves 1 user at 347 tok/s vs 82 tok/s, what concurrency level would the LPU rack need to multiplex just to match Blackwell's $/1M tokens?
   <details><summary>Answer</summary>
   At `B=1`, LPU cost is `$217.55 / 1M tok` vs Blackwell `$18.74 / 1M tok` — roughly an `11.6x` ratio. Assuming KV cache fits in extra SRAM chips (watch `B=128` jumped from 362 to 778 chips!), the LPU must sustain roughly **12–20x higher aggregate token throughput** across concurrent streams on the same rack to reach $/token parity with HBM GPUs, which is why SRAM vendors batch aggressively behind fast interconnects.
   </details>

4. *(Hard)* You run a 405B FP8 model (~405 GB weights) on 8x H200-tier (141 GB each, 8x141 = 1,128 GB total) vs 8x MI350-tier (288 GB each, 2,304 GB total). Assuming identical hourly node cost, list three operational factors — beyond raw HBM bandwidth — that decide which cluster delivers lower P99 TPOT on 64K-context agent traffic.
   <details><summary>Answer</summary>
   (1) **KV cache headroom & preemption rate**: MI350's extra ~1.18 TB of HBM slashes KV eviction/recomputation stalls under bursty 64K-context queues. (2) **All-reduce interconnect latency**: NVLink generation vs Infinity Fabric efficiency governs the `2 * L` collective hops per decode step across all 8 chips. (3) **Kernel maturity**: Availability of fused FP8 FlashAttention/MLA, prefix caching, and chunked prefill kernels on CUDA vs ROCm determines whether real MFU matches theoretical HBM bandwidth.
   </details>

---

## Key Takeaways

- **Workload phase dictates silicon**: Prefill rewards dense Tensor Core / MXU FLOPs; single-user decode rewards memory bandwidth and minimal collective hops; batched decode rewards HBM capacity per chip.
- **Software moat equals real TCO**: CUDA's day-zero kernel and profiler lead often outweighs a 20–30% chip-price discount on ROCm, XLA, or Neuron when architectures evolve quickly.
- **SRAM-first silicon buys latency, not cheap capacity**: Putting weights in on-chip SRAM crushes single-stream decode latency but explodes chip count and interconnect traffic for 70B+ models.
- **Big HBM eliminates sharding overhead**: Fitting weights + KV cache on fewer dies removes `2 * layers` all-reduces per token, turning capacity into a latency feature.
- **Systolic arrays love static regularity**: Google TPUs and AWS Trainium win perf-per-watt on compiled, steady-state Transformer graphs but punish dynamic shape churn.
- **Read datasheets skeptically**: Always verify dense vs 2:4 sparse TFLOPS, chip topology rounding, and current vendor roadmap specs before committing reserved spend.
- **Abstract silicon behind a router**: Heterogeneous capability-aware routing lets your Node.js gateway match SLA tier to accelerator class without vendor lock-in.

---

## Learning Resources

### YouTube (Search Terms)
- `NVIDIA Blackwell vs Hopper architecture Tensor Core explained`
- `How Google TPU systolic array and Optical Circuit Switch work`
- `Groq LPU deterministic architecture vs GPU HBM`
- `AMD CDNA MI300X ROCm architecture deep dive`

### Books & Courses
- *Programming Massively Parallel Processors* — Hwu, Kirk & El Hajj (CUDA execution model, warps, memory coalescing)
- *Computer Architecture: A Quantitative Approach* — Hennessy & Patterson (roofline, systolic arrays, domain-specific accelerators)
- Stanford CS149 / Parallel Computing lectures (accelerator memory hierarchy and interconnects)

### Articles
- Google Cloud TPU system architecture documentation (search: `TPU v5p Trillium Ironwood ICI OCS architecture`)
- AWS Neuron architecture documentation (search: `Trainium NeuronCore systolic array NeuronLink`)
- SemiAnalysis public silicon deep dives (search: `SemiAnalysis Hopper Blackwell MI300X Trainium TPU comparison`)
- Epoch AI / vendor whitepapers on HBM3e/HBM4 bandwidth and inference economics

---

[Next: Low-Precision Numerics & Scaling Math →](../02-low-precision-numerics-and-scaling-math/README.md) | [Back to 08 - Silicon, Numerics & Data Foundations Index](../README.md)
