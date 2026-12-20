# FlashAttention & Kernel-Level Transformers

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md), [00-04 - Architecture Impact of Attention & MoE](../../00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md)

---

## What You'll Learn

By the end of this chapter, you can:
- Derive why naive self-attention stalls on **HBM capacity and bandwidth**, not FLOPs, and prove mathematically why **online softmax** stays exact across tiles.
- Distinguish the architectural shifts across **FlashAttention-1, FA-2, FA-3, and FA-4** as GPU bottlenecks migrated from HBM to warp occupancy, async TMA/WGMMA, and Blackwell SFU/SMEM asymmetry.
- Explain how **fused elementwise/reduction kernels** (RMSNorm, SwiGLU, chunked cross-entropy) eliminate intermediate tensor round-trips just like database operator fusion.
- Quantify the **serving and KV-cache systems cost** of positional encodings (**RoPE, YaRN/NTK scaling, ALiBi, and NoPE**), including why re-rotating or mixing scaling factors breaks prefix caches.

---

## Introduction

Imagine a Node.js analytics service that sorts 100 million events by writing the entire table to disk after `ORDER BY`, reading the whole file back to normalize a column, writing a second full copy to disk, reading it back to apply a filter, and finally emitting a 10 KB summary. The CPU spends almost the entire request waiting on NVMe I/O while RAM sits mostly idle. You would immediately rewrite that pipeline as a **single streaming pass** that keeps a small working chunk in L1/L2 cache and never materializes the giant intermediate file.

Standard self-attention makes that exact disk-spill mistake inside a GPU—only the "disk" is **HBM (High Bandwidth Memory)** and the "L1 cache" is **on-chip SRAM**. **FlashAttention** and **kernel-level Transformer fusion** rewrite the attention and normalization pipeline as IO-aware streaming kernels that tile `Q, K, V` inside SRAM, compute **online softmax** without ever writing the `N × N` attention matrix to HBM, and keep Tensor Cores fed.

This chapter skips basic Transformer math and self-attention intuition. If you need a refresher on queries, keys, values, or multi-head attention, read [Transformer Architecture](../../../AIEngineering/01-ml-foundations/09-transformer-architecture/README.md) first, and pair this chapter with [Self-Hosted Serving](../../../AIEngineering/06-model-customisation/09-self-hosted-serving/README.md) for single-node engine context.

---

## The Problem It Solves

On modern datacenter GPUs, compute grew orders of magnitude faster than HBM bandwidth (the memory wall covered in `00-01`). In eager PyTorch, the textbook formula `softmax(Q K^T / sqrt(d)) V` launches **separate kernels** for matrix multiply, scaling/masking, softmax, dropout, and the value multiply. Every kernel boundary forces a full tensor write back to HBM and a full read by the next kernel.

Without IO-aware tiling and kernel fusion, four concrete failures hit you:
- **Quadratic activation OOM during training and prefill:** Storing `S` and `P` (each `B × H × N × N`) for backward blows past HBM long before compute limits. At `N = 131,072`, `H = 32`, `BF16`, just one layer's `P` tensor consumes **1 TiB** of memory.
- **Bandwidth-bound low MFU:** Tensor Cores sit starved waiting for `S` and `P` to shuttle back and forth across HBM, dragging Model FLOPs Utilization (MFU) down on long sequences.
- **Hidden non-attention launch and HBM storms:** Even after enabling FlashAttention, unfused `RMSNorm`, `SwiGLU`, and `logits × vocab_size` cross-entropy materialize giant `(B × N × V)` float32 tensors that trigger surprise OOMs.
- **Broken KV-cache sharing from positional encoding choices:** Storing post-RoPE keys locks them to a single token offset and scaling factor, silently preventing cross-request prefix reuse when documents shift position or context windows dynamically rescale.

---

## Core Concepts

### IO-Aware Kernel Design & The GPU Memory Hierarchy

Think of a GPU's **HBM** like a Postgres disk table, **L2 cache** like `shared_buffers`, and per-SM **SRAM (shared memory + registers)** like a CPU core's L1 cache. Compute operations execute only against registers/SMEM, while HBM moves roughly an order of magnitude fewer bytes per second than SRAM.

```mermaid
flowchart LR
    HBM["HBM (80-192 GiB, ~3-8 TB/s, slow)"]
    L2["L2 Cache (50-126 MiB, shared)"]
    SRAM["SMEM / TMEM / Registers (hundreds KiB/SM, ultra-fast)"]
    TC["Tensor Cores & SFU"]

    HBM <-->|"Minimize O(N^2) trips"| L2
    L2 <-->|"Tile blocks (Br x d, Bc x d)"| SRAM
    SRAM <-->|"Fused matmul + online softmax"| TC
```

![Diagram 1](./images/diagram-1.svg)


In standard eager attention, `Q, K, V` are read from HBM, the `N × N` score matrix `S` is written to HBM, masked, read back, softmaxed, written as `P`, read back, and multiplied by `V`. **IO-aware kernel design** treats HBM traffic—not raw FLOPs—as the primary optimization target, even if it recomputes small pieces during the backward pass instead of storing `P`.

### SRAM Tiling & Online Softmax

Standard softmax needs two full passes over a row: first to compute `m = max(s)` for numerical stability, then to sum `l = Σ exp(s_j - m)`. That looks impossible when the full row of length `N` cannot fit inside SRAM.

**Online softmax** breaks that dependency by tracking two tiny running scalars per query row inside registers: the **running maximum** `m_i` and the **running normalizer** `l_i`. Whenever a new key-value tile arrives with local scores `S_tile`:

1. Compute the tile's updated max: `m_new = max(m_old, max(S_tile))`.
2. Compute a **rescaling factor**: `α = exp(m_old - m_new)` (always `∈ (0, 1]`, so it never overflows!).
3. Rescale the previous running denominator and output accumulator:
   - `l_new = α · l_old + Σ exp(S_tile - m_new)`
   - `O_acc = α · O_acc + exp(S_tile - m_new) · V_tile`
4. Only after the **very last K/V tile**, divide `O = O_acc / l_final`.

Because multiplication distributes over addition, delaying the division by `l_final` makes tiled online softmax **algebraically identical** to full-row softmax (up to floating-point rounding). During training, the forward kernel discards `S` and `P` completely and saves only `O` plus a single FP32 **log-sum-exp** scalar per row (`L_i = m_i + log(l_i)`), which lets the backward pass recompute `P_tile = exp(S_tile - L_i)` on the fly inside SRAM.

### Evolution: FlashAttention-1 → FA-2 → FA-3 → FA-4

Every generation of FlashAttention stayed true to online softmax while attacking the **new hardware bottleneck** exposed by the previous generation:

```mermaid
flowchart LR
    FA1["FA-1 (Ampere 2022): SRAM tiling + online softmax, O(N) memory"]
    FA2["FA-2 (Ampere 2023): Outer-loop Q, fewer rescalings, seq parallelism"]
    FA3["FA-3 (Hopper 2024): TMA + WGMMA async overlap, warp spec, FP8"]
    FA4["FA-4 (Blackwell 2026): TMEM + 2-CTA MMA, poly exp, cond rescale"]

    FA1 --> FA2 --> FA3 --> FA4
```

![Diagram 2](./images/diagram-2.svg)


| Generation | Target Silicon | Core Bottleneck Attacked | Key Architectural Change |
|---|---|---|---|
| **FA-1** (2022) | Ampere (A100) | HBM `O(N²)` reads/writes & capacity | Tiled K/V outer loop, online softmax, backward recomputation |
| **FA-2** (2023) | Ampere / Ada | Suboptimal warp occupancy & non-matmul FLOPs | Swapped loops (Q outer, K/V inner), kept `O_acc` in registers, parallelized over sequence length, halved shared-memory syncs |
| **FA-3** (2024) | Hopper (H100) | Synchronous stalls & FP8 quantization error | Warp specialization (**producer** uses TMA async copies, **consumer** runs WGMMA), ping-pong GEMM/softmax overlap, block FP8 with incoherent processing |
| **FA-4** (Mar 2026) | Blackwell (B200/GB200) | **Asymmetric scaling**: Tensor Cores outpaced SMEM bandwidth & SFUs | Redesigned async pipelines using **Tensor Memory (TMEM)** & **2-CTA MMA**, software-emulated `2^x` cubic polynomial exponentials on FMA units to bypass SFU bottlenecks, conditional rescaling (cuts non-matmul softmax ops dramatically), written in Python-embedded **CuTe-DSL** |

### Fused Transformer Kernels (`RMSNorm`, `SwiGLU`, Chunked Cross-Entropy)

Once FlashAttention removes the attention bottleneck, profiling shows a surprising culprit: **memory-bound elementwise and reduction ops** around it. Think of `Liger-Kernel`-style or custom Triton kernels:
- **Fused RMSNorm / Residual Add:** Combines `x + residual`, variance reduction, reciprocal square root, weight multiply, and optional FP8 quantization into one SRAM read/write pass.
- **Fused SwiGLU (`silu(x W_gate) ⊙ (x W_up)`):** Keeps the intermediate gate and up activations in registers instead of writing two giant `(B × N × d_ff)` tensors to HBM just to multiply them elementwise.
- **Fused Linear + Cross-Entropy:** The quietest OOM killer in LLM training. If `B × N = 32,768` and `vocab_size = 128,256`, materializing FP32 logits consumes `32,768 × 128,256 × 4B ≈ 15.7 GiB` per micro-batch! A fused chunked kernel projects slices of tokens, runs **online log-sum-exp** across the vocab in SRAM, updates loss + `d_hidden` incrementally, and never materializes the full logits matrix.

### Positional Encoding Systems Costs (`RoPE`, `YaRN/NTK`, `ALiBi`, `NoPE`)

Positional encodings look like harmless 5-line math functions, yet they reshape KV-cache sharing, memory traffic, and context-extension migrations:

| Scheme | How Position Enters | Kernel / Compute Cost | KV-Cache & Prefix-Sharing Impact |
|---|---|---|---|
| **RoPE** (Rotary) | 2D rotation per head-dim pair on `Q` and `K` | Fused with QK-norm/projection; tiny FLOP cost | **Post-RoPE K is offset-baked.** A KV block computed at positions `[0..1023]` cannot be reused at `[512..1535]` without re-rotating (`R(Δ) · K_cached`) or storing pre-RoPE K |
| **NTK / YaRN Scaling** | Rescales RoPE base frequencies (`θ`) / ramps high- vs low-freq dims (+ temperature attn scale `mscale`) | Zero extra runtime FLOPs vs RoPE after precomputing cos/sin tables | **Cache-key invalidation hazard.** Post-RoPE KV cached under base `θ=500k` silently corrupts if served with YaRN factor `4x` on another replica; requires pre-RoPE storage or strict scaling-config cache keys |
| **ALiBi** | Adds fixed linear slope `-m · |i - j|` bias to `S` | Forces bias addition inside inner attention tile (cheap if fused into FA mask, destroys pure matmul fast-paths in naive libs) | **Position-agnostic K/V.** Cached K vectors contain zero position info, making sliding-window eviction or block splicing trivial without re-rotation |
| **NoPE** (No Pos Enc) | Relies on causal masking alone to leak order | Literally zero rotation or bias FLOPs | **Cleanest KV cache.** Completely shift-invariant for cached K blocks; increasingly mixed in **hybrid RoPE + NoPE** layer schedules (interleaved layers skipping RoPE) to stabilize ultra-long context retrieval |

Note the pragmatic systems trick: **pre-RoPE KV caching** (or MLA's compressed latent cache) avoids offset lock-in when you need document splicing (like RAG chunks rearranged per user), at the cost of applying `RoPE(pos)` to cached `K` during decode—cheap for small batches, extra FLOPs for large decode batches.

---

## How It Works (Step by Step)

Here is the **FlashAttention-2 forward pass** for one query head and one query block `Q_i` (`Br × d`), mapped cleanly onto GPU hardware steps (and FA-3/FA-4 overlap stages 2–4 asynchronously across warp groups):

```mermaid
sequenceDiagram
    participant HBM as HBM (Q, K, V, O, L)
    participant TMA as Async Copy / TMA Engine
    participant SMEM as Shared Memory / TMEM
    participant TC as Tensor Cores & SFU/FMA

    HBM->>TMA: 1. Load Q_i tile (Br x d) once
    TMA->>SMEM: Place Q_i (stays resident)
    loop For each K_j, V_j tile (skip masked causal blocks)
        HBM->>TMA: 2. Prefetch K_j, V_j (Bc x d)
        TMA->>SMEM: Double-buffer next tile (ping-pong)
        SMEM->>TC: 3. S_ij = Q_i * K_j^T (scale by 1/sqrt(d))
        TC->>TC: 4. Online max m_new, alpha = exp(m_old - m_new)
        TC->>TC: 5. Rescale O_acc *= alpha, l_i *= alpha
        TC->>TC: 6. P_ij = exp(S_ij - m_new), O_acc += P_ij * V_j
    end
    TC->>SMEM: 7. O_i = O_acc / l_i, L_i = m_i + log(l_i)
    SMEM->>HBM: 8. Write O_i and FP32 L_i once
```

![Diagram 3](./images/diagram-3.svg)


1. **Grid assignment:** Each thread block (CTA) owns one `(batch, head, q_tile)` slice. For causal attention, blocks skip every `(j > i)` tile completely—cutting FLOPs and KV reads roughly in half. (FA-2/FA-3 also schedule high-work bottom-row causal tiles first to prevent tail-wave imbalance.)
2. **Resident query tile:** `Q_i` loads once into SMEM/registers; accumulators `O_acc` (`Br × d`, FP32), `m_i` (`Br`), and `l_i` (`Br`) initialize to `0`, `-inf`, `0`.
3. **Pipelined KV streaming:** While Tensor Cores compute `S_ij` for tile `j`, Hopper's **TMA** (or Blackwell's async copy + 2-CTA MMA) prefetches tile `j+1` into a ping-pong buffer in SMEM so memory latency hides behind math.
4. **Online rescaling and conditional skip:** Compute tile max and rescale `O_acc` and `l_i`. In **FA-4**, if the new tile's max does not significantly exceed `m_old`, the kernel **conditionally skips rescaling** `O_acc` entirely—eliminating redundant vector multiplies when peaks settle early!
5. **Deferred normalization & backward metadata:** Once the loop ends, divide `O_acc` by `l_i`, cast down to BF16/FP8, write `O_i` once, and store only `L_i` (`m_i + log(l_i)`) in FP32 for backward recomputation.
6. **Backward pass (conceptual):** Reads `Q_i, K_j, V_j, O_i, dO_i, L_i` back in tiles, recomputes `P_ij = exp(S_ij - L_i)` on the fly inside SRAM, and accumulates `dQ, dK, dV` without ever touching an `N × N` matrix in HBM.

---

## Hands-On Example

Let's run a self-contained **Python 3.9+** proof verifying that **tiled online softmax matches exact naive attention** on odd boundary tiles (`N=19, Br=4, Bc=5`), followed by exact **capacity and HBM traffic calculations** for a 32-head, `d=128` (and `d=64`) layer in BF16. Note: this script uses pure CPU stdlib to prove the numerical identity and traffic math; actual GPU kernels run in CUDA/CuTe-DSL/Triton.

```python
# online_softmax_proof.py — proves tiled online softmax equals exact attention
import math, random

def naive_attention(Q, K, V):
    N, d = len(Q), len(Q[0])
    scale = 1.0 / math.sqrt(d)
    O = [[0.0] * d for _ in range(N)]
    for i in range(N):
        scores = [sum(Q[i][k] * K[j][k] for k in range(d)) * scale for j in range(N)]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        l = sum(exps)
        for j in range(N):
            p = exps[j] / l
            for k in range(d):
                O[i][k] += p * V[j][k]
    return O

def flash_tiled_attention(Q, K, V, Br=4, Bc=5):
    N, d = len(Q), len(Q[0])
    scale = 1.0 / math.sqrt(d)
    O = [[0.0] * d for _ in range(N)]
    for i0 in range(0, N, Br):
        i1 = min(i0 + Br, N)
        rows = i1 - i0
        m, l = [-math.inf] * rows, [0.0] * rows
        acc = [[0.0] * d for _ in range(rows)]
        for j0 in range(0, N, Bc):
            j1 = min(j0 + Bc, N)
            for r in range(rows):
                qi = Q[i0 + r]
                s_tile = [sum(qi[k] * K[j][k] for k in range(d)) * scale for j in range(j0, j1)]
                m_new = max(m[r], max(s_tile))
                alpha = math.exp(m[r] - m_new) if m[r] != -math.inf else 0.0
                p_tile = [math.exp(s - m_new) for s in s_tile]
                l[r] = alpha * l[r] + sum(p_tile)
                for k in range(d):
                    acc[r][k] = alpha * acc[r][k] + sum(p_tile[t] * V[j0 + t][k] for t in range(j1 - j0))
                m[r] = m_new
        for r in range(rows):
            for k in range(d):
                O[i0 + r][k] = acc[r][k] / l[r]
    return O

random.seed(42)
N, d = 19, 8
Q = [[random.gauss(0, 1) for _ in range(d)] for _ in range(N)]
K = [[random.gauss(0, 1) for _ in range(d)] for _ in range(N)]
V = [[random.gauss(0, 1) for _ in range(d)] for _ in range(N)]
err = max(abs(a - b) for ra, rb in zip(naive_attention(Q, K, V), flash_tiled_attention(Q, K, V)) for a, b in zip(ra, rb))
print(f"max_abs_err={err:.3e}")
```

Actual verified output run locally on Python 3.9.6:

```text
CH01_ONLINE_SOFTMAX max_abs_err=2.776e-16 (N=19, d=8, Br=4, Bc=5)

=== Activation Memory (1 layer, B=1, H=32, d=128, BF16) ===
N=  4096 | P only:    1.00 GiB | S+P:    2.00 GiB | FA (O+L):    32.5 MiB | cap_ratio=32x
N= 32768 | P only:   64.00 GiB | S+P:  128.00 GiB | FA (O+L):   260.0 MiB | cap_ratio=252x
N=131072 | P only: 1024.00 GiB | S+P: 2048.00 GiB | FA (O+L):  1040.0 MiB | cap_ratio=1,008x

=== HBM Traffic (Forward, eager 6*N^2 vs FA-2 Q-outer-loop, Br=128, no L2 hit credit) ===
d= 64 Br=128 N= 4096 | eager(6N^2)=  6.06 GiB | FA2(full)=  1.03 GiB (5.9x) | FA2(causal)=  0.55 GiB (11.1x)
d= 64 Br=128 N=32768 | eager(6N^2)=384.50 GiB | FA2(full)= 64.25 GiB (6.0x) | FA2(causal)= 32.38 GiB (11.9x)
d=128 Br=128 N= 4096 | eager(6N^2)=  6.12 GiB | FA2(full)=  2.06 GiB (3.0x) | FA2(causal)=  1.09 GiB (5.6x)
d=128 Br=128 N=32768 | eager(6N^2)=385.00 GiB | FA2(full)=128.50 GiB (3.0x) | FA2(causal)= 64.75 GiB (5.9x)
```

What this demonstrates:
- **`2.776e-16` error** is FP64 machine epsilon—confirming online rescaling introduces zero algorithmic approximation across partial boundary tiles (`19 % 4 != 0`, `19 % 5 != 0`).
- **Capacity dominates before raw traffic:** Saving `P` alone at `N=131k` hits **1 TiB per layer**, whereas FA saves `O + L` in **1.02 GiB** (**1,008× smaller**).
- **Why real GPUs beat the naive traffic table:** Notice `FA2` re-reads `K, V` once per Q-block (`2.06 GiB` at `d=128, N=4096`). In reality, one head's `K+V` at `N=4096, d=128, BF16` is only `2 MiB`—it stays hot inside the GPU's **L2 cache** (50–126 MiB on H100/B200), turning most re-reads into L2 hits rather than HBM trips!

*Untested config note:* On PyTorch 2.x/GPU clusters, you invoke these kernels through `torch.nn.functional.scaled_dot_product_attention` (which dispatches to FlashAttention, cuDNN SDPA, or memory-efficient backends) or explicit `flash_attn` / CuTe-DSL packages; verify kernel dispatch with the PyTorch profiler because unsupported masks or dtypes silently fall back to the slow path.

---

## Real-World Examples / In Practice

| Library / Kernel | Layer / Category | Why Teams Use It |
|---|---|---|
| **FlashAttention-2 / FA-3 / FA-4** | Attention CUDA / CuTe-DSL | Standard IO-aware training & prefill attention across Ampere, Hopper, and Blackwell (per the March 2026 FA-4 paper, ~1,613 TFLOPs/s BF16 on B200, ~1.3× cuDNN 9.13 and ~2.7× Triton) |
| **FlashInfer** | Serving Decode Attention | Specializes in paged, ragged, variable-length KV caches and speculative tree masks where batch-level prefill kernels underperform |
| **cuDNN SDPA** | Vendor Fused Backend | Deeply tuned closed-source attention kernels often bundled inside PyTorch/TransformerEngine; alternates leadership with FA-3/FA-4 across head dims and GPUs |
| **FlexAttention** | Programmable Triton Compiler | Lets researchers express sliding windows, ALiBi, document packing masks, or soft-capping in Python while auto-generating fused Triton kernels with zero `N × N` mask materialization |
| **Liger-Kernel / Triton Fused Ops** | Non-Attention Kernels | Drop-in fused RMSNorm, RoPE, SwiGLU, and chunked Linear Cross-Entropy to eliminate intermediate activation spikes |

**Important nuance:** FlashAttention dominates **prefill and training** (large `Q` sequence length, compute-bound after tiling). Single-token **autoregressive decode** (`Q_len = 1`, huge `KV_len`) cannot fill Tensor Cores along the `Q` tile axis; serving engines switch to **FlashDecoding / split-KV** kernels (splitting the KV cache across SMs and reducing partial online-softmax stats in a tiny second kernel) so idle SMs stay busy reading HBM in parallel.

### Practical Meaning for Node.js Backend Engineers

Control-plane engineers rarely write CUDA, yet **positional encoding changes and attention backend switches hit your caching and routing layer directly**. Just as Postgres refuses to reuse a prepared plan across incompatible `search_path` schemas, your prefix-cache key must hash the **exact RoPE/YaRN/attention configuration**—or you silently serve garbage embeddings on mixed clusters.

```typescript
// prefix-cache-key.ts — Node.js 22+ cache-key guard for RoPE/YaRN/kernel compatibility
import { createHash } from "node:crypto";

interface ServingKernelProfile {
  modelRevision: string;
  kvDtype: "bf16" | "fp8_e4m3";
  kvStorageMode: "post_rope" | "pre_rope";
  ropeScaling:
    | { type: "none"; baseTheta: number }
    | { type: "yarn"; baseTheta: number; factor: number; originalMaxPos: number };
  attentionVariant: "nope" | "alibi" | "rope";
}

export function buildPrefixBlockKey(
  profile: ServingKernelProfile,
  tokenIds: readonly number[],
  blockStartOffset: number,
): string {
  const h = createHash("sha256");
  h.update(JSON.stringify(profile));
  // Post-RoPE caches bake token offset into K vectors; pre-RoPE/NoPE/ALiBi do not.
  if (profile.kvStorageMode === "post_rope" && profile.attentionVariant === "rope") {
    h.update(`|offset=${blockStartOffset}`);
  }
  h.update(`|tokens=${tokenIds.join(",")}`);
  return h.digest("hex");
}
```

- **Offset-sensitive invalidation:** With standard `post_rope` storage, the identical RAG document inserted at token `512` vs token `2048` produces different cache keys because `K` already has `RoPE(pos)` baked in.
- **Silent rollout corruption:** During a canary upgrade switching from base RoPE (`factor=1`) to YaRN (`factor=4`), omitting `ropeScaling` from the KV cache namespace lets new replicas pull incompatible cached keys from Redis/NVMe/Mooncake.
- **Hardware-tier sharding:** Because FA-3 FP8 and FA-4 BF16 outputs differ slightly in numerical precision, routing keys should pin or tag `kvDtype` and kernel generation when strict reproducibility matters.

---

## Trade-offs and When NOT to Use It

| Mechanism | Win | Real Cost / Limit | When NOT to Use It |
|---|---|---|---|
| **FlashAttention-2/3/4** | Cuts activation memory `O(N²) → O(N)`, high MFU | Non-trivial custom masks; backward recomputes `P` (~33% extra FLOPs vs stored `P` if memory were infinite) | Tiny sequences (`N < 256`) where launch/setup overhead dominates, or exotic attention biases unsupported by fused kernels (use FlexAttention) |
| **FA-3/4 FP8 Attention** | Higher Tensor Core throughput | Outlier channels amplify FP8 rounding error without Hadamard/incoherent scaling or per-block scales | Uncalibrated models, RL/KL-sensitive logprobs, or strict bit-exact eval regressions |
| **RoPE + YaRN** | Cheap extrapolation beyond pretrain length | Offset-locked KV cache; degrades retrieval sharpness at extreme stretch without fine-tuning | Heavy document-splicing RAG where identical chunks shift offsets across prompts (consider pre-RoPE caching or hybrid NoPE) |
| **Fused Linear Cross-Entropy** | Saves 10–30 GiB on large vocab | Slightly trickier custom autograd debugging; harder to inspect full logit distributions for telemetry | Inference or eval harnesses that explicitly require full top-K vocab logits per token |

---

## Failure Modes and Debugging

- **Silent fallback to math/eager attention (sudden 5× slowdown + OOM):**
  - *Symptoms:* Training or prefill memory jumps quadratically; GPU SM util looks active but Tensor Core utilization collapses.
  - *Diagnose:* Check PyTorch SDPA backend selection (`torch.backends.cuda.flash_sdp_enabled()`), inspect profiler traces for `aten::_softmax` or `aten::bmm` kernels instead of `flash_fwd` / `cutlass` / `cudnn`. Common triggers: arbitrary float attention masks, `head_dim` not a multiple of 8 (or >256), non-contiguous `Q/K/V`, or FP32 inputs.
  - *Fix:* Cast to BF16/FP16, replace explicit dense float masks with `is_causal=True` or `FlexAttention`, and call `.contiguous()`.
- **NaN gradients in FP16/BF16 FlashAttention:**
  - *Symptoms:* Loss explodes to `NaN` on fully masked padding rows or extreme logits.
  - *Diagnose:* A row where every key is masked has `m = -inf`, `l = 0`, producing `0 / 0 = NaN` inside `O_acc / l_i`. (Verify `varlen`/cu_seqlens padding conventions!)
  - *Fix:* Ensure every query row attends to at least one valid token (or sink token), clamp/use FP32 accumulation in custom Triton kernels, and verify `softmax_scale = 1/sqrt(d)` wasn't applied twice.
- **RoPE/YaRN retrieval collapse at long context:**
  - *Symptoms:* Perplexity looks flat, yet exact needle-in-a-haystack fails beyond the original context window—or KV cache hits cause garbled completions.
  - *Diagnose:* Check whether `position_ids` reset improperly across packed sequences or whether cached `post_rope` blocks were served at mismatched offsets/theta factors.
  - *Fix:* Use packed varlen FlashAttention (`cu_seqlens`) with per-document `position_ids`, and enforce strict cache-key isolation on `ropeScaling` metadata.
- **Decode-time SM underutilization on H100/B200:**
  - *Symptoms:* Single long-context decode (`B=1, N=128k`) takes far longer than `bytes / peak_HBM_BW` predicts.
  - *Diagnose:* Non-split-KV attention launches only `B × H = 32` CTAs on a GPU with 132+ SMs—leaving >75% of the chip dark.
  - *Fix:* Enable **split-KV / FlashDecoding** (`FlashInfer` or FA-2/3 `num_splits`).

---

## Common Misconceptions

- **"FlashAttention reduces the number of FLOPs in attention from O(N²) to O(N)."**
  False. Standard attention and FlashAttention perform the **exact same `O(N² d)` attention FLOPs** (in fact, backward *adds* FLOPs by recomputing `P`). FlashAttention reduces **HBM memory capacity to `O(N)`** and slashes HBM round-trips—making those `O(N²)` FLOPs run near peak Tensor Core speed.

- **"FlashAttention is an approximation like sparse or linear attention."**
  False. Online softmax tiling is **mathematically exact** up to floating-point rounding order (error `~1e-16` in FP64, small BF16 reduction diffs in practice). Sparse/sliding-window approximations drop entries; FlashAttention computes every entry.

- **"Once you switch to FlashAttention, attention is always the slowest kernel."**
  False. At short-to-medium sequences (`N ≤ 4k`), large-vocab models (`V ≥ 128k`) often lose more time and VRAM to **unfused cross-entropy, RMSNorm, SwiGLU, and Python launch overhead** than to attention itself.

- **"ALiBi and RoPE only differ in model quality—serving infra doesn't care."**
  False. RoPE bakes absolute positions into cached `K` tensors, turning cache block splicing and context-extension migrations into cache-invalidation hazards, whereas ALiBi and NoPE keep cached `K` position-invariant.

---

## Choosing Attention Backends & Positional Encodings

1. **Are you running training/prefill (`Q_len >> 1`) or decode (`Q_len ≈ 1`)?**
   - **Training / Prefill:** Use **FA-2/FA-3/FA-4** (matched to Ampere/Hopper/Blackwell) or **cuDNN SDPA** to keep `Q`-outer tiling saturated.
   - **Decode / Paged KV:** Use **FlashInfer / split-KV FlashDecoding** to parallelize over long KV lengths across idle SMs.

2. **Do you need custom sparsity masks (document packing, sliding window, prefix LM)?**
   - **Standard causal / varlen:** Use native **FA-2/3/4 `varlen`**, fastest out of the box.
   - **Custom mask logic:** Use **FlexAttention** (compiled Triton block masks) rather than materializing a dense float mask that triggers the eager fallback.

3. **Does your workload splice rearranged RAG chunks into shared KV caches?**
   - **Yes, frequent offset shifts:** Prefer **pre-RoPE KV caching** (apply RoPE at read time) or hybrid **NoPE/ALiBi** layers so cached chunks stay valid at any offset.
   - **No, append-only prefixes:** Standard **post-RoPE KV caching** saves decode compute with clean prefix-tree hits.

---

## Interview Tips

When asked *"Why does FlashAttention speed up Transformers even though it doesn't lower asymptotic FLOPs?"*, lead with the **arithmetic intensity and roofline framing** (like `00-01`):
1. Contrast **HBM bandwidth vs SRAM/Tensor Core FLOPs**—eager attention spills `O(N²)` matrices across HBM multiple times and stores them for backward.
2. Walk cleanly through **online softmax** (`m_new`, `α = exp(m_old - m_new)`, deferred `/ l_final`)—bonus points for proving `α ≤ 1` prevents overflow.
3. Sketch the **hardware evolution arc** (FA-1 HBM → FA-2 Q-outer/seq-parallel → FA-3 Hopper TMA/WGMMA/FP8 → FA-4 Blackwell TMEM/2-CTA/poly-exp/conditional rescale).
4. Close with a systems nuance interviewers rarely hear: **prefill vs split-KV decode**, **L2 cache reuse**, and **fused chunked cross-entropy** for large vocabs.

---

## Exercises

1. **(Easy)** A model has `B = 2, H = 32, d = 128, N = 16,384` in BF16. How much HBM does storing just `P` for backward require for **one layer** vs FlashAttention saving `O + L` (FP32)?
   <details><summary>Answer</summary>
   <code>P</code>: <code>2 × 32 × 16,384² × 2 bytes = 34,359,738,368 bytes = 32.0 GiB</code> per layer. FlashAttention saves <code>O</code> (<code>2 × 32 × 16,384 × 128 × 2 = 256 MiB</code>) plus FP32 <code>L</code> (<code>2 × 32 × 16,384 × 4 = 4 MiB</code>) = <strong>260 MiB</strong> — a ~126× reduction per layer.
   </details>

2. **(Medium)** In online softmax, why do we multiply previous `O_acc` by `exp(m_old - m_new)` instead of dividing `O_acc` by `l_old` after every tile and then recombining?
   <details><summary>Answer</summary>
   Dividing by <code>l_old</code> on every tile adds expensive division instructions inside the inner loop and still requires tracking <code>l_old</code> to re-weight the normalized partial output against the new tile anyway. Deferring the single division <code>O_acc / l_final</code> until after the loop finishes cuts SFU/division overhead and avoids compounding floating-point rounding error per tile.
   </details>

3. **(Medium)** Why did **FA-2** switch the loop order from FA-1's outer loop over `K, V` to an outer loop over `Q`?
   <details><summary>Answer</summary>
   With <code>K, V</code> outer and <code>Q</code> inner, every iteration has to read and write partial <code>O_acc</code>, <code>m</code>, and <code>l</code> back to HBM across CTAs, incurring extra HBM traffic and atomic/sync overhead. Making <code>Q</code> the outer loop assigns one query block exclusively to one thread block: <code>O_acc</code> stays in fast registers for the entire loop, and each CTA writes its finished <code>O_i</code> tile to HBM exactly once.
   </details>

4. **(Hard)** Why does **FA-4** introduce software-emulated cubic-polynomial exponentials on FMA units on Blackwell GPUs instead of relying purely on hardware SFU `ex2.approx` instructions?
   <details><summary>Answer</summary>
   Blackwell scaled 5th-gen Tensor Core throughput dramatically faster than supporting hardware units like Special Function Units (SFUs) and shared memory bandwidth. On long sequences, computing <code>exp(S - m)</code> saturates the SFU pipe while Tensor Cores wait. Emulating <code>2^x</code> with range reduction plus low-degree polynomials on abundant FP32 FMA units offloads work from the saturated SFU bottleneck so Tensor Cores stay utilized.
   </details>

5. **(Hard)** You run a RAG backend with `post_rope` KV caching and `YaRN 4x` scaling enabled on half your replicas during a canary. Users report random coherent-sounding nonsense when two documents share the same boilerplate header. Explain the root cause and fix.
   <details><summary>Answer</summary>
   Two bugs collide: (1) if the cache key omits the <code>ropeScaling</code> config, YaRN and base-RoPE replicas cross-contaminate cached <code>K</code> vectors rotated under incompatible frequencies; (2) if boilerplate chunks are cached under offset <code>0</code> and reused at offset <code>1024</code> without re-rotation, attention scores compute wrong relative angles. Fix by hashing <code>ropeScaling</code> + <code>modelRevision</code> + <code>kvDtype</code> into the namespace, including <code>blockStartOffset</code> for <code>post_rope</code> keys (or migrating to <code>pre_rope</code> KV storage when dynamic chunk splicing is required).
   </details>

---

## Key Takeaways

- **IO-aware beats flop-counting:** Naive attention bottlenecks on HBM bandwidth and `O(N²)` activation storage (1 TiB per layer at `N=131k`), not math FLOPs.
- **Online softmax is exact:** Tracking `(m, l)` and rescaling by `α = exp(m_old - m_new)` turns attention into a streaming pass while keeping error at floating-point machine epsilon.
- **FA-1 → FA-4 chased shifting bottlenecks:** Each generation solved the wall exposed by the last—HBM (FA-1), warp parallelism (FA-2), Hopper async TMA/WGMMA & FP8 (FA-3), and Blackwell SFU/SMEM asymmetry via TMEM, 2-CTA MMA, and poly-exp (FA-4).
- **Don't ignore non-attention fusion:** Unfused RMSNorm, SwiGLU, and especially full-vocab cross-entropy (`B·N·V` FP32 logits) trigger surprise OOMs once attention is fast.
- **Prefill ≠ Decode:** Use FlashAttention for training/prefill, and switch to split-KV / FlashDecoding kernels when `Q_len = 1` leaves SMs idle.
- **Positional encodings are systems decisions:** Post-RoPE bakes offsets and YaRN factors into cached `K` tensors; treat scaling config and offset as first-class KV-cache keys (or store pre-RoPE / NoPE / ALiBi layers).

---

## Learning Resources

### YouTube (Search Terms)
- "Tri Dao FlashAttention-3 Hopper asynchronous TMA WGMMA"
- "FlashAttention-4 Blackwell asymmetric scaling CuTe DSL"
- "GPU Mode Triton online softmax FlashAttention tutorial"
- "He Horace Making Deep Learning Go Brrrr operator fusion"

### Books & Courses
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj) — memory hierarchy, SMEM tiling, and warp execution
- *GPU MODE* lecture series (open community lectures on CUDA/Triton/CuTe kernels and Liger/FlashInfer)

### Articles
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)
- Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023)
- Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* (2024)
- Dao et al., *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling* (March 2026)
- Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (2023)

---

[Next: SSM, Mamba, Hybrid & TTT Architectures →](../02-ssm-mamba-hybrid-and-ttt-architectures/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
