# Production Quantization & Multi-LoRA

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md), [Quantization and Model Formats](../../../AIEngineering/06-model-customisation/07-quantization-and-model-formats/README.md), [LoRA and QLoRA](../../../AIEngineering/06-model-customisation/04-lora-and-qlora/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Choose between **W4A16, W8A8, FP8, and FP4 (NVFP4/MXFP4)** based on Tensor Core ridge-point batch crossovers rather than bit-width marketing.
- Explain why **SmoothQuant** outlier migration and **KV-cache quantization** (FP8/INT8/INT4) multiply concurrency and where RoPE/long-context accuracy breaks first.
- Design a **Multi-LoRA dynamic serving fleet** using S-LoRA unified paging, Punica SGMV kernels, 3-tier adapter caching, and LoRA-aware routing.
- Set up calibration and regression gating tailored to reasoning, tool calling, and long-context retrieval before shipping quantized weights.

---

## Introduction

Shipping a warehouse full of fragile glass ornaments in half-size boxes saves shipping trucks only if you use molded foam inserts so nothing shatters. Crushing everything indiscriminately cuts freight bills today and explodes returns tomorrow.

Basic quantization formats (`INT8`, `INT4`, `AWQ`, `GPTQ`, `GGUF`, `safetensors`) and single-adapter LoRA fine-tuning are covered in [Quantization and Model Formats](../../../AIEngineering/06-model-customisation/07-quantization-and-model-formats/README.md) and [LoRA and QLoRA](../../../AIEngineering/06-model-customisation/04-lora-and-qlora/README.md). In production serving, two harder problems dominate: **matching numeric precision to hardware Tensor Cores across batch sizes**, and **serving hundreds of customer-specific LoRA adapters on one shared base model** without cloning 140 GB of base weights per tenant.

---

## The Problem It Solves

Teams moving BF16 checkpoints straight to production hit two cost walls immediately:

- **VRAM-bound concurrency ceiling:** A 70B BF16 model consumes ~140 GB just for weights before a single KV block or activation allocates. At 16K context, even a 4×80 GB node runs out of HBM at ~27 concurrent sessions.
- **Wrong quantization kernel for the workload:** Running `W4A16` (4-bit weights dequantized to BF16 inside registers) accelerates single-user decode, yet hits the **BF16 compute ceiling** far earlier than `FP8`, losing throughput at high batch sizes.
- **Model-per-tenant explosion:** Fine-tuning 200 enterprise tenants with separate merged 70B models turns one 4-GPU deployment into 200 idle GPU clusters. Multi-LoRA shares the frozen base model once and pages tiny adapter matrices (`ΔW = B @ A`) dynamically.

---

## Core Concepts

### SmoothQuant & Activation Outliers

Why is quantizing **activations** harder than quantizing **weights**? Transformer hidden states contain **systematic outlier channels** — a handful of feature dimensions whose magnitude is 20×–100× larger than every other channel. Naive per-tensor INT8 wastes almost all 256 buckets representing empty space between normal values and one spike.

**SmoothQuant** fixes this mathematically before serving with zero runtime overhead: multiply offending activation channels down by a smoothing factor `s_j`, and divide the corresponding weight column *up* by `s_j`:

`Y = (X * diag(s)^(-1)) @ (diag(s) * W)`

Because weights are static and better-behaved, they absorb the variance smoothly, leaving both `X` and `W` ready for hardware-native **W8A8** or **FP8** Tensor Cores.

### Production Formats: W4A16 vs W8A8 vs FP8 vs FP4

Not all 4-bit or 8-bit schemes hit the same hardware path. The key question is whether **both operands** run inside native low-precision Tensor Cores or dequantize back up to BF16:

| Format | Storage (incl. scales) | Tensor Core Path | Low-Batch Decode (B=1–32) | High-Batch / Prefill | Production Trade-off |
|---|---|---|---|---|---|
| **BF16** | ~2.0 B/param | BF16 TC | Baseline | Baseline | Gold-standard quality; high VRAM & bandwidth cost |
| **W4A16** (AWQ/GPTQ/Marlin) | ~0.56 B/param | **BF16 TC** (dequant on the fly) | Excellent (~3× faster reads) | **Worse ridge point** (compute-bound early) | Great for edge/low-concurrency; loses at saturated batch |
| **W8A8 INT8** (SmoothQuant) | ~1.02 B/param | INT8 TC | ~2× faster reads | ~2× peak FLOPs | Older GPUs (Ampere); trickier calibration than FP8 |
| **FP8** (`E4M3` / block-wise) | ~1.02 B/param | FP8 TC (Hopper+) | ~2× faster reads | ~2× peak FLOPs | Current production default; wide dynamic range, easy recipe |
| **FP4** (`NVFP4` / `MXFP4` microscaling) | ~0.56 B/param | FP4 TC (Blackwell+) | ~3.5× faster reads | Up to ~4× peak FLOPs (varies by SKU) | Highest density; requires careful scaling & eval gating |

Notice **block/group microscaling** (e.g., 16-element or 32-element shared exponents in `NVFP4`/`MXFP4`): keeping a tiny FP8/E8M0 scale per mini-block absorbs local outliers far better than a single per-tensor scale.

### The Compute-Bound Crossover (Ridge Point)

Read the Hands-On numbers below closely: every linear layer performs `2 * B` FLOPs per weight element read across batch `B`. Arithmetic intensity is `2 * B / bytes_per_param`.

- On `FP8`, bytes drop by `2×` *and* Tensor Core FLOPs rise by `2×` — so the **crossover batch size stays around ~300**.
- On `W4A16`, bytes drop by `3.6×` while BF16 Tensor Core FLOPs stay `1×` — so the **crossover batch collapses to ~83**! Past `B = 83`, W4A16 becomes compute-bound doing dequantization math while FP8 and FP4 keep scaling.

```mermaid
xychart-beta
  title "Illustrative Relative Throughput vs Batch Size (Normalized)"
  x-axis [1, 32, 64, 96, 160, 256, 350]
  y-axis "Relative tok/s" 0 --> 12
  line "BF16 Baseline" [1.0, 1.8, 2.5, 3.0, 3.6, 4.0, 4.0]
  line "W4A16 (BF16 TC)" [3.2, 4.8, 5.2, 4.8, 4.2, 3.9, 3.8]
  line "FP8 (FP8 TC)" [1.9, 3.4, 4.8, 5.8, 7.0, 7.9, 8.0]
  line "FP4 (FP4 TC*)" [3.4, 5.8, 7.8, 9.2, 10.8, 11.8, 12.0]
```

![Diagram 1](./images/diagram-1.svg)


*(Conceptual curve illustrating why W4A16 bends early while native FP8/FP4 Tensor Cores continue scaling; exact shapes depend on GPU SKU and fused kernel efficiency.)*

### KV-Cache Quantization (FP8 / INT8 / INT4)

Shrinking weights frees fixed VRAM once; **quantizing the KV cache multiplies max concurrency** because KV scales linearly with `batch_size * context_length`. Moving KV from FP16 to **FP8 E4M3** immediately halves KV footprint and halves attention bandwidth reads during decode — usually with near-zero perplexity loss when using per-head/per-token dynamic scales.

**INT4 KV caches** double concurrency again, *but* interact sharply with **RoPE (Rotary Position Embeddings)** and early-layer Key outliers: Key tensors carry large channel-wise spikes before/after RoPE, while Value tensors behave more smoothly along tokens. Systems that push KV below 8 bits often use **asymmetric schemes** (e.g., FP8 Keys + INT4 Values, or channel-wise quantization for K vs token-wise for V) and keep the first few sink tokens or recent window in FP16.

### Multi-LoRA Dynamic Serving (S-LoRA & Punica)

With Multi-LoRA, every request in a mixed batch can carry a *different* `adapter_id` while sharing one base model:

`y_i = W_base @ x_i + s_i * (B_{a(i)} @ (A_{a(i)} @ x_i))`

Two breakthroughs make mixed-adapter batching fast:

- **S-LoRA unified paging:** Stores variable-rank LoRA matrices (`r=8`, `r=32`, `r=64`) inside the same paged GPU memory pool concept as PagedAttention — eliminating fragmentation and letting thousands of adapters coexist across HBM and host DRAM.
- **Punica SGMV (Segmented Gather Matrix-Vector) kernels:** In a single fused kernel launch, Punica groups batch tokens targeting the same adapter and multiplies `x_i @ A_i @ B_i` using a shared tensor-core sweep — avoiding slow Python loops or launching 50 tiny cuBLAS GEMMs per layer.

---

## How It Works (Step by Step)

### Calibration & Regression Gating Pipeline

```mermaid
flowchart LR
  Data["Traffic-Matched Calibration Prompts (512-2K)"] --> PTQ["SmoothQuant / Block-Scale PTQ (or QAT)"]
  PTQ --> Gates["Stratified Gates: 32K Needle, Reasoning, JSON, Code"]
  Gates --> Shadow["Canary Shadow (1-5% live KL vs BF16)"]
  Shadow -->|"Pass"| Prod["Promote to Serving Fleet"]
  Shadow -->|"Fail"| Keep["Keep Sensitive Layers in BF16 & Re-calibrate"]
```

![Diagram 2](./images/diagram-2.svg)


1. **Collect representative calibration data:** Sample 512–2,048 real anonymized prompts reflecting **your traffic distribution** (code, JSON schemas, multi-turn long context, multilingual), never solely WikiText-2.
2. **Compute activation/weight scales (PTQ):** Run forward passes to capture per-channel/block outlier ranges (SmoothQuant smoothing factors or FP8/FP4 block scales). Optionally apply short QAT (quantization-aware training) for FP4 if accuracy dips.
3. **Run stratified eval gates:** Perplexity hides real bugs. Gate separately on: (a) **long-context needle-in-a-haystack** (32K–128K), (b) **multi-step math/reasoning**, (c) **strict JSON/tool-call schema compliance**, and (d) **exact copy/code edit benchmarks** — these degrade *first* under aggressive quantization.
4. **Canary shadow diff:** Route 1–5% of live prompts (async shadow) to BF16 baseline vs quantized candidate, measuring KL divergence / token-flip rate and rubric score before promotion.

### Multi-LoRA Request & Cache Lifecycle

```mermaid
flowchart LR
  G["Gateway (tenant -> adapter_id)"] --> LR["LoRA-Aware Router"]
  LR -->|"Warm adapter match"| W1["GPU Worker (Adapter in HBM pool)"]
  LR -->|"Cold miss"| W2["GPU Worker (Least-loaded + free slots)"]
  W2 --> L2["Host CPU DRAM (Pinned LRU Cache)"]
  L2 -->|"Miss (~100s ms)"| S3["Object Store (S3 / GCS Safetensors)"]
  W1 --> K["Base GEMM + Punica SGMV Batch"]
  W2 --> K
```

![Diagram 3](./images/diagram-3.svg)


1. **Resolve tenant to pinned adapter version:** Map `tenant_id -> (adapter_id, sha256)` at the gateway; isolate adapters cryptographically so Tenant A cannot invoke Tenant B's adapter ID.
2. **Route with LoRA affinity:** Prefer workers already holding `adapter_id` in HBM (preventing every worker from loading every tenant's 800 MB adapter), using bounded-load spillover when one tenant bursts.
3. **3-tier adapter LRU cache:** Keep hot adapters in **HBM**, warm adapters in **pinned CPU DRAM** (PCIe5 swaps ~800 MB in ~15–25 ms), and cold tail adapters in **S3/GCS** (cold fetch takes ~150–600 ms — prefetch asynchronously if the user opens a session).
4. **Verify rank/alpha and batch via SGMV:** Gather active adapter slice pointers into device metadata; execute shared `W_base @ X` once across the whole batch, then add `Punica SGMV` deltas in-place.

---

## Hands-On Example

This runnable **TypeScript / Node.js 22+** simulator models a 70B-GQA model on an illustrative `4×80 GB` node (`288 GB` usable after runtime/CUDA graph reserve), calculating VRAM usage, max concurrent 16K-context sessions with `0` vs `64` active rank-32 LoRA adapters, and each format's **decode ridge-point batch crossover**. All hardware figures are illustrative placeholders.

```ts
// Production quantization VRAM/concurrency & roofline crossover simulator (Node.js 22.18+ / 24+ TS)
// Illustrative hardware placeholders; real Tensor Core specs and kernel overheads vary.

interface QuantProfile {
  name: string;
  weightBytesPerParam: number; // includes scale factor overhead
  kvBytesPerElem: number;      // 2=FP16, 1.02=FP8+scale, 0.56=INT4+scale
  effectiveTflops: number;     // per GPU illustrative Tensor Core peak
}

const MODEL = { paramsB: 70, layers: 80, kvHeads: 8, headDim: 128, hiddenDim: 8192, intermediateDim: 28672 };
const USABLE_VRAM_GB = 4 * 80 * 0.9; // 288 GB usable
const PER_GPU_HBM_BW_GBS = 3350;     // illustrative Hopper-class HBM3
const CTX_LEN = 16_384;

function loraAdapterMB(rank: number, bytesPerElem = 2): number {
  const paramsPerLayer =
    2 * rank * (MODEL.hiddenDim + MODEL.hiddenDim) +                 // q, o
    2 * rank * (MODEL.hiddenDim + MODEL.kvHeads * MODEL.headDim) +   // k, v
    3 * rank * (MODEL.hiddenDim + MODEL.intermediateDim);            // gate, up, down
  return (MODEL.layers * paramsPerLayer * bytesPerElem) / (1024 * 1024);
}

const profiles: QuantProfile[] = [
  { name: "BF16 + FP16 KV", weightBytesPerParam: 2.0,  kvBytesPerElem: 2.0,  effectiveTflops: 989 },
  { name: "FP8  + FP8 KV",  weightBytesPerParam: 1.02, kvBytesPerElem: 1.02, effectiveTflops: 1979 },
  { name: "W4A16 + FP8 KV", weightBytesPerParam: 0.56, kvBytesPerElem: 1.02, effectiveTflops: 989 },
  { name: "FP4* + FP8 KV",  weightBytesPerParam: 0.56, kvBytesPerElem: 1.02, effectiveTflops: 3958 },
  { name: "FP4* + INT4 KV", weightBytesPerParam: 0.56, kvBytesPerElem: 0.56, effectiveTflops: 3958 },
];

console.log(`=== 70B-GQA on 4x80GB (${USABLE_VRAM_GB.toFixed(0)} GB usable) @ 16K ctx ===`);
for (const activeAdapters of [0, 64]) {
  const rank = 32;
  const loraGB = (activeAdapters * loraAdapterMB(rank)) / 1024;
  console.log(`\n-- Active LoRA adapters: ${activeAdapters} (rank=${rank}, FP16, ~${loraAdapterMB(rank).toFixed(0)} MB each = ${loraGB.toFixed(1)} GB total) --`);
  for (const p of profiles) {
    const weightsGB = (MODEL.paramsB * 1e9 * p.weightBytesPerParam) / 1e9;
    const freeGB = USABLE_VRAM_GB - weightsGB - loraGB;
    const kvPerSessionGB = (CTX_LEN * 2 * MODEL.layers * MODEL.kvHeads * MODEL.headDim * p.kvBytesPerElem) / 1e9;
    const maxSessions = freeGB > 0 ? Math.floor(freeGB / kvPerSessionGB) : 0;
    const ridgeFlopsPerByte = (p.effectiveTflops * 1e12) / (PER_GPU_HBM_BW_GBS * 1e9);
    const crossoverBatch = Math.round((ridgeFlopsPerByte * p.weightBytesPerParam) / 2);
    console.log(
      `${p.name.padEnd(15)} | wt=${weightsGB.toFixed(1).padStart(5)}GB | free=${freeGB.toFixed(1).padStart(5)}GB | kv/16K=${kvPerSessionGB.toFixed(2)}GB | maxConc=${String(maxSessions).padStart(3)} | ridgeB=${String(crossoverBatch).padStart(3)}`
    );
  }
}
```

Verified output from running `node ch03-quant-sim.ts`:

```text
=== 70B-GQA on 4x80GB (288 GB usable) @ 16K ctx ===

-- Active LoRA adapters: 0 (rank=32, FP16, ~790 MB each = 0.0 GB total) --
BF16 + FP16 KV  | wt=140.0GB | free=148.0GB | kv/16K=5.37GB | maxConc= 27 | ridgeB=295
FP8  + FP8 KV   | wt= 71.4GB | free=216.6GB | kv/16K=2.74GB | maxConc= 79 | ridgeB=301
W4A16 + FP8 KV  | wt= 39.2GB | free=248.8GB | kv/16K=2.74GB | maxConc= 90 | ridgeB= 83
FP4* + FP8 KV   | wt= 39.2GB | free=248.8GB | kv/16K=2.74GB | maxConc= 90 | ridgeB=331
FP4* + INT4 KV  | wt= 39.2GB | free=248.8GB | kv/16K=1.50GB | maxConc=165 | ridgeB=331

-- Active LoRA adapters: 64 (rank=32, FP16, ~790 MB each = 49.4 GB total) --
BF16 + FP16 KV  | wt=140.0GB | free= 98.6GB | kv/16K=5.37GB | maxConc= 18 | ridgeB=295
FP8  + FP8 KV   | wt= 71.4GB | free=167.2GB | kv/16K=2.74GB | maxConc= 61 | ridgeB=301
W4A16 + FP8 KV  | wt= 39.2GB | free=199.4GB | kv/16K=2.74GB | maxConc= 72 | ridgeB= 83
FP4* + FP8 KV   | wt= 39.2GB | free=199.4GB | kv/16K=2.74GB | maxConc= 72 | ridgeB=331
FP4* + INT4 KV  | wt= 39.2GB | free=199.4GB | kv/16K=1.50GB | maxConc=132 | ridgeB=331

*FP4 line represents Blackwell-class NVFP4/MXFP4 Tensor Core shape (illustrative 4x BF16 peak; actual ratios vary by SKU).
```

- **6× concurrency jump:** Moving from `BF16+FP16 KV` to `FP4+INT4 KV` lifts max 16K sessions from **27 to 165** — and `FP8+FP8 KV` alone already nearly **triples** concurrency (27 → 79) with far lower calibration risk.
- **Hidden LoRA tax:** 64 active `rank=32` adapters consume **49.4 GB** (cutting BF16 concurrency by a third!). Note `rank=16` halves that to ~24.7 GB; storing adapters in FP8 or restricting LoRA to attention projections only shrinks it further.
- **Why W4A16 bends early:** Notice `ridgeB = 83` vs `301` for FP8 — above batch 83, W4A16 stalls on BF16 compute while FP8 stays bandwidth-bound and keeps climbing.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| TensorRT-LLM Model Optimizer / llm-compressor | PTQ quantization toolkits | Generate calibrated SmoothQuant, FP8, and NVFP4/MXFP4 recipes with group scales |
| Marlin / CUTLASS FP8 & FP4 kernels | GPU serving kernels | Fused dequant + Tensor Core matmul avoiding separate intermediate HBM writes |
| vLLM Multi-LoRA / S-LoRA / LoRAX | Multi-adapter serving engines | Punica SGMV + unified HBM/DRAM paging + dynamic load/unload REST APIs |
| KVPress / QServe / KIVI | KV-cache quantization | Asymmetric K/V quantization schemes preserving accuracy below 8-bit KV |

**Important nuance:** Watch out for **LoRA-on-quantized-base** drift. Training a LoRA adapter on BF16 base weights and serving it live on an FP4 base model introduces small mismatches between the adapter's delta `B @ A` and the quantized weights — always run your tenant's eval suite on the exact *serving* base quantization, or train/calibrate with QLoRA/QAT against the quantized target.

### Practical Meaning for Node.js Backend Engineers

Multi-LoRA shifts tenant scaling from Kubernetes pod orchestration to **adapter cache eviction and admission control** in your TypeScript control plane.

```ts
// Illustrative Node.js 22+ LoRA admission & HBM-slot LRU controller
interface AdapterEntry { id: string; tenantId: string; mb: number; pinned: boolean; lastUsedMs: number; inFlight: number }

export class LoraAdmissionController {
  private budgetMb: number;
  private entries = new Map<string, AdapterEntry>();
  constructor(budgetMb: number) { this.budgetMb = budgetMb; }

  private usedMb(): number {
    let sum = 0; for (const e of this.entries.values()) sum += e.mb; return sum;
  }

  acquire(tenantId: string, adapterId: string, mb: number, pinned = false): { evict: string[]; load: boolean } {
    const existing = this.entries.get(adapterId);
    if (existing) {
      if (existing.tenantId !== tenantId) throw new Error("tenant_adapter_mismatch"); // Hard isolation check
      existing.lastUsedMs = Date.now(); existing.inFlight++;
      return { evict: [], load: false };
    }
    const evict: string[] = [];
    const candidates = [...this.entries.values()]
      .filter((e) => !e.pinned && e.inFlight === 0)
      .sort((a, b) => a.lastUsedMs - b.lastUsedMs);

    while (this.usedMb() + mb > this.budgetMb && candidates.length > 0) {
      const victim = candidates.shift()!;
      this.entries.delete(victim.id); evict.push(victim.id);
    }
    if (this.usedMb() + mb > this.budgetMb) throw new Error("lora_pool_saturated_spill_worker");
    this.entries.set(adapterId, { id: adapterId, tenantId, mb, pinned, lastUsedMs: Date.now(), inFlight: 1 });
    return { evict, load: true };
  }

  release(adapterId: string): void {
    const e = this.entries.get(adapterId);
    if (e && e.inFlight > 0) e.inFlight--;
  }
}
```

- **Refcount (`inFlight > 0`):** Never evict an adapter actively serving tokens mid-batch — throw `lora_pool_saturated_spill_worker` so the router spills the incoming request to another replica.
- **Enterprise pinning:** Pin top SLA tenants (`pinned: true`) so bursts of free-tier cold adapters cannot thrash paying tenants out of HBM.
- **Tenant verification at admission:** Double-checking `existing.tenantId !== tenantId` catches misrouted metadata before cross-tenant fine-tuned behavior leaks.

---

## Trade-offs and When NOT to Use It

| Technique | Avoid When | Better Alternative |
|---|---|---|
| Aggressive FP4 / INT4 weights | Small models (<8B) where quality margin is razor-thin or tiny fleet has spare VRAM | FP8 (simpler recipe, stronger reasoning retention) |
| INT4 KV cache | Long-context RAG/legal extraction or strict multi-hop reasoning | FP8 KV cache + P/D scaling |
| Dynamic Multi-LoRA (Punica) | Only 1–3 high-traffic tenants total | Merge adapters into base weights (`W + sBA`) for zero SGMV overhead |
| Huge adapter rank (`r=128+`) on 500 tenants | Adapter swaps dominate PCIe bandwidth and S-LoRA HBM pool | Lower rank (`r=16–32`) or target fewer modules (`q,v,o`) |

---

## Failure Modes and Debugging

- **Silent reasoning / tool-call regression under FP8/FP4:** *Symptom:* WikiText perplexity moves `<0.1`, yet JSON schema failures or multi-step math errors double. *Diagnose:* Diff greedy/low-temp outputs on long reasoning traces and check per-layer activation clipping counts (`absmax > E4M3_MAX`). *Fix:* Keep sensitive layers (embeddings, `lm_head`, router gates in MoE, final norm) in BF16/FP16 and switch to finer-grained block scales.
- **Adapter thrashing ("cold-swap storm"):** *Symptom:* GPU utilization drops to 15% while PCIe traffic pins at 100%; p99 TTFT hits 2+ seconds. *Diagnose:* Track `adapter_evictions_per_sec` and `adapter_hit_rate_hbm`. *Fix:* Add **LoRA-aware consistent routing** so each tenant sticks to 1–2 shards instead of randomly loading its 800 MB adapter on every GPU in the cluster.
- **Mixed-rank kernel fallback:** *Symptom:* Adding one `rank=64` adapter slows every `rank=16` tenant in the batch. *Diagnose:* Profile kernel dispatch — some engines pad all ranks to `max_rank` or drop out of fused SGMV when rank heterogeneity isn't tiled. *Fix:* Standardize rank tiers (e.g., all adapters `r=16` or `r=32`) or isolate high-rank adapters on a dedicated pool.

---

## Common Misconceptions

**"4-bit weights are always faster than 8-bit weights at any batch size."**
False for `W4A16`. Because W4A16 still executes inside BF16 Tensor Cores, it lowers the roofline ridge point dramatically (to ~83 in our 70B example). At high batch sizes or during long prefills, native FP8 Tensor Cores beat W4A16 decisively.

**"FP8 KV-cache quantization costs measurable quality across all tasks."**
In practice, well-calibrated per-head/per-token **FP8 E4M3 KV** is nearly indistinguishable from FP16 across most workloads while doubling concurrency. Degradation usually starts below 8 bits (INT4/FP4 KV), especially on RoPE-rotated Key outliers at long contexts.

**"Multi-LoRA has zero throughput cost compared to a merged model."**
Dynamic SGMV kernels add small extra memory reads and kernel-launch overhead (~5–15% typical depending on rank, batch diversity, and engine). For a single dominant tenant, merging `W_base + s * B @ A` offline eliminates that overhead completely.

---

## Choosing W4A16 vs FP8 vs FP4 for Your Situation

1. **What GPU generation runs your fleet?**
   - *Ampere-class (no native FP8/FP4 TC):* Use `W4A16` (Marlin) for latency/low-batch, or `W8A8 INT8` (SmoothQuant) for high-batch throughput.
   - *Hopper-class:* Default to **`FP8` weights + `FP8` KV** for balanced throughput, memory savings, and accuracy.
   - *Blackwell-class:* Pilot **`NVFP4`/`MXFP4` weights + `FP8` KV** behind strict reasoning/long-context eval gates.
2. **Are you mostly serving low-batch interactive chat (`B < 32`) or high-batch throughput (`B > 128`)?**
   - *Low-batch latency-sensitive:* Weight memory bandwidth dominates — 4-bit (`W4A16` or `FP4`) maximizes tokens/sec per user.
   - *High-batch / heavy prefill:* Native low-precision Tensor Cores (`FP8`/`FP4`) beat `W4A16` decisively.

---

## Interview Tips

When asked *"How do you cut inference cost per million tokens by 3× for a SaaS serving 300 fine-tuned customer models?"*:

1. **Eliminate replica sprawl first:** Replace 300 merged model deployments with **Multi-LoRA dynamic serving** (S-LoRA paging + Punica SGMV + 3-tier HBM/DRAM/S3 adapter cache + tenant-affinity routing).
2. **Pick precision via the roofline:** Contrast `W4A16` vs `FP8`/`FP4` Tensor Core crossover batch sizes; don't just say "quantize to INT4."
3. **Multiply concurrency with KV quant:** Move KV from FP16 to FP8 to double max batch size and halve attention read traffic before considering risky INT4 KV.
4. **Close with eval gating:** Explain why perplexity misses failures and list your stratified gates (long-context needle, tool calling, reasoning, BF16 shadow KL check).

---

## Exercises

1. **(Easy)** Using the simulator's `70B-GQA` shape, roughly how much HBM do 64 active adapters consume if you cut adapter rank from `r=32` to `r=16` (still FP16)?
   <details><summary>Answer</summary>LoRA parameter count scales linearly with rank `r`. Cutting `r=32` (`790 MB`, `49.4 GB` total for 64 adapters) in half gives ~**395 MB/adapter** and **~24.7 GB total** — freeing ~24.7 GB of HBM (roughly 9 extra 16K FP8 KV sessions).</details>

2. **(Medium)** On a GPU node with `288 GB` usable HBM running `FP8 + FP8 KV` (`71.4 GB` weights, `2.74 GB` per 16K session), you pin 16 enterprise LoRA adapters (`r=32`, FP16, `~0.77 GiB` each ≈ `12.6 GB`). How many concurrent 16K sessions remain?
   <details><summary>Answer</summary>`free = 288 - 71.4 - 12.6 = 204.0 GB`. `floor(204.0 / 2.74) = 74` concurrent 16K sessions (down only 5 sessions from 79 without LoRA).</details>

3. **(Medium)** Why does SmoothQuant move outliers from activations into weights rather than clipping the activation outliers to zero?
   <details><summary>Answer</summary>Systematic outlier channels carry disproportionate task information across transformer layers; hard-clipping them causes catastrophic accuracy collapse. Migrating their scale factor into weights (`diag(s)` absorbs the spike) is mathematically equivalent in full precision and preserves signal while letting both tensors fit inside INT8/FP8 dynamic ranges.</details>

4. **(Hard)** You serve 500 tenants via Multi-LoRA, and traffic follows a Zipf curve (5% of tenants drive 70% of requests). Your cluster runs 8 replicas. Design the adapter placement + routing policy to minimize both cold swaps and GPU imbalance.
   <details><summary>Answer</summary>Split placement by tier: (1) **Hot 5% tenants** — replicate & pin across multiple workers (or merge the single hottest tenant if it exceeds 1 full node), routing with bounded-load consistent hashing across those warm nodes; (2) **Warm 20% tenants** — route with single-owner consistent hashing so each adapter lives in exactly one GPU's HBM (spilling to a neighbor holding a copy in host DRAM on overload); (3) **Cold 75% tail** — store only in S3/GCS, asynchronously prefetch to pinned CPU DRAM when auth/session-open fires, and cap max concurrent cold fetches to protect PCIe bandwidth.</details>

---

## Key Takeaways

- **Match precision to Tensor Cores:** `W4A16` drops the roofline ridge point early (`B≈83` in our 70B example); native `FP8` and `FP4` scale both FLOPs and bandwidth together.
- **FP8 weights + FP8 KV is the pragmatic baseline:** Nearly triples concurrency over BF16+FP16 with low calibration friction and strong quality retention.
- **SmoothQuant tames activation spikes:** Migrating channel outliers into weights makes W8A8/FP8 viable without clipping information.
- **Quantization breaks reasoning and long context first:** Never trust WikiText perplexity alone — gate on tool calling, 32K+ retrieval, math/code, and shadow BF16 KL checks.
- **Multi-LoRA collapses fleet sprawl:** S-LoRA unified paging + Punica SGMV + 3-tier HBM/DRAM/S3 LRU caching turn hundreds of models into one shared deployment.
- **Adapter affinity prevents cold-swap storms:** Without LoRA-aware routing and refcounted eviction guards, PCIe thrashing erases your cost savings.

---

## Learning Resources

### YouTube (Search Terms)
- "SmoothQuant activation outliers W8A8 explained"
- "NVIDIA NVFP4 MXFP4 microscaling Tensor Core deep dive"
- "S-LoRA Punica SGMV multi-LoRA serving explained"

### Books & Courses
- *DeepLearning.AI — Quantization Fundamentals & Quantization in Depth*
- *EfficientML.ai (MIT 6.5940 Song Han lectures)* — quantization, SmoothQuant, and serving optimization

### Articles
- "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models" (ICML 2023)
- "S-LoRA: Serving Thousands of Concurrent LoRA Adapters" (MLSys 2024)
- "Punica: Multi-Tenant LoRA Serving" (MLSys 2024)
- "Microscaling Data Formats for Deep Learning (MX) / NVFP4 Technical Blogs" (OCP / NVIDIA docs)

---

[← Previous: Hierarchical KV Caching & Cluster Routing](../02-hierarchical-kv-caching-and-cluster-routing/README.md) | [Next: Speculative Decoding & Parallel Drafting →](../04-speculative-decoding-and-parallel-drafting/README.md) | [Back to 01 - Distributed Inference & Serving Index](../README.md)
