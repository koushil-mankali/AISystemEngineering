# Architecture Impact of Attention & MoE

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [01 - Memory Hierarchy, Roofline & Interconnects](../01-memory-hierarchy-roofline-and-interconnects/README.md), [02 - AI Capacity Estimation & SLA Engineering](../02-ai-capacity-estimation-and-sla-engineering/README.md), [Transformer Architecture](../../../AIEngineering/01-ml-foundations/09-transformer-architecture/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Compare KV-cache memory and network-transfer cost across **MHA**, **MQA**, **GQA**, and **Multi-head Latent Attention (MLA)** (plus the intuition behind MLA's absorption trick).
- Evaluate **sliding-window, hybrid, and sparse attention** (such as Native Sparse Attention) purely on serving memory, latency, and quality trade-offs.
- Explain **Mixture-of-Experts (MoE)** systems economics: why **total parameters** set your VRAM floor while **active parameters** drive FLOPs and low-batch decode bandwidth.
- Describe why modern MoEs use **shared + fine-grained routed experts**, **auxiliary-loss-free load balancing**, and **Expert Parallelism (EP)** over `All-to-All` interconnects.

---

## Introduction

Imagine packing for a three-week trip. Packing 64 separate hard-shell suitcases for 64 shirts is **MHA** — zero sharing, massive luggage bill. Sharing 8 carry-ons across outfits is **GQA**. Vacuum-sealing your entire wardrobe into one tiny compressed capsule and only expanding the outfit you wear right now is **MLA**.

Now picture staffing a hospital. You keep **256 specialists** on payroll (your building size = **VRAM floor**), yet every incoming patient only sees 2 general triage doctors plus 8 relevant specialists (your active burn rate = **FLOPs and decode bytes**). That is **Mixture-of-Experts (MoE)** — astonishingly economical until a flu outbreak sends 80% of patients to cardiology at the same time (**routing imbalance and `All-to-All` stalls**).

This chapter focuses strictly on **practical serving economics** — no CUDA/Triton kernel code (optional kernel depth lives in Section 10). For vanilla self-attention math, review [Transformer Architecture](../../../AIEngineering/01-ml-foundations/09-transformer-architecture/README.md).

---

## The Problem It Solves

In 2023 you could estimate GPU RAM from parameter count alone. By 2026 that shortcut fails completely:

- **Long-context KV explosion:** Under classic MHA, a single 128K-token BF16 session eats ~275 GB of KV cache — *larger than the entire 70B model weights*. Moving KV over NICs for prefill/decode disaggregation becomes impossible.
- **Confusing MoE total vs active params:** Buying 1 GPU for a "37B-active" model fails instantly on OOM when you discover the total weights occupy ~671 GB in FP8.
- **Assuming MoE scales linearly with batch size:** Low-batch decode feels blazingly fast; high-batch decode wakes up nearly 100% of routed experts simultaneously, saturating HBM bandwidth just like a huge dense model.
- **Ignoring router skew:** A handful of overloaded "hot experts" creates straggler GPUs inside `All-to-All` barriers, slashing cluster throughput and hurting P99 ITL.

---

## Core Concepts

### Attention KV-Cache Evolution: MHA, MQA, GQA, and MLA

```mermaid
flowchart LR
    MHA["MHA: H query heads, H K-heads, H V-heads (largest KV cache)"]
    MQA["MQA: H query heads, 1 shared K-head, 1 V-head (tiny KV, quality drop)"]
    GQA["GQA: H query heads, G grouped KV-heads (balanced default, e.g. G=8)"]
    MLA["MLA: low-rank latent c_KV (d_c) + decoupled RoPE key k_R (massive compression)"]
    MHA --> GQA
    MQA --> GQA
    GQA --> MLA
```

![Diagram 1](./images/diagram-1.svg)


- **MHA (Multi-Head Attention):** Every query head stores its own K and V vector per token. Simple, highest representational freedom, brutal KV memory.
- **MQA (Multi-Query Attention):** All query heads share *one* K and *one* V head. Shrinks KV by `H`x (e.g., 64x) — fast decode, noticeable quality degradation at scale.
- **GQA (Grouped-Query Attention):** Groups of query heads share `G` KV heads (commonly `G = 4` or `8`). Retains most of MHA's quality while cutting KV by `H / G`x (e.g., 8x).
- **MLA (Multi-head Latent Attention):** Projects the token hidden state down into a **small low-rank latent vector `c_KV`** (e.g., `d_c = 512`) and caches *only* `c_KV` plus a tiny decoupled positional key `k_R` (e.g., `d_R = 64`) for RoPE — instead of separate K/V tensors for every head.
  - **The absorption trick (intuition):** Normally, you would have to decompress `c_KV` back into full K and V for every past token at every decode step — wasting HBM bandwidth and FLOPs. Because matrix multiplication is associative, during decode the up-projection matrices for K and V are **mathematically absorbed into the Query projection and Attention output projection**. You attend directly against the tiny cached `c_KV` latent, avoiding decompression altogether!
  - **System payoff:** Fewer bytes per token means **more concurrent users in HBM**, **smaller host-RAM prefix caches**, and **dramatically smaller NIC transfers** in disaggregated prefill/decode serving.

### KV-Cache Size Comparison (128K Context, Illustrative 64-Layer BF16)

Exact numbers computed in the script below:

```mermaid
xychart-beta
    title "KV Cache GB per 128K Sequence (BF16, 64-Layer Illustrative Configs)"
    x-axis "Attention Architecture" ["MHA-64", "GQA-8", "MLA-BF16", "MLA-FP8", "MQA-1"]
    y-axis "GB per 128K Sequence" 0 --> 290
    bar [274.88, 34.36, 9.66, 4.83, 4.29]
```

![Diagram 2](./images/diagram-2.svg)


### Sliding-Window, Hybrid & Sparse Attention

Even with MLA or GQA, standard dense attention still scales **quadratically (`O(S^2)`)** in prefill compute and scans every cached token during decode. Three architectural responses shrink that cost:

```mermaid
flowchart LR
    FULL["Full Attention: every token sees all past tokens (O(S^2) prefill, growing KV)"]
    SWA["Sliding Window / Hybrid: local W-token ring buffer + periodic full/global layers (or state-space layers)"]
    NSA["Sparse Attention (e.g. NSA): 3 parallel paths - compressed coarse blocks, top-k selected fine blocks, local sliding window"]
    FULL --> SWA
    FULL --> NSA
```

![Diagram 3](./images/diagram-3.svg)


- **Sliding-Window Attention (SWA):** Caps KV cache per layer at window `W` (e.g., 4K tokens) — constant memory per layer, risks forgetting distant exact needles.
- **Hybrid architectures:** Interleave cheap local-window or linear/state-space (e.g., Mamba/Gated-Delta style) layers with occasional full-attention layers (say 1 full layer every 4–8 layers). Slashes KV memory 4x–8x while keeping long-range recall mostly intact.
- **Hardware-aligned Sparse Attention (e.g., Native Sparse Attention / NSA):** Combines three branches — coarse compressed tokens, dynamically selected fine-grained blocks, and a local sliding window — reducing long-context prefill/decode compute dramatically while staying GPU block-friendly.
- **Architect trade-off:** Hybrid and sparse engines need **specialized serving runtime support** (custom paged-block layouts, ring-buffer slots, non-uniform metadata). Check runtime maturity (vLLM/SGLang/TRT-LLM) *before* committing a product roadmap to a novel attention variant.

### Mixture-of-Experts (MoE) Systems Economics

An MoE transformer replaces each dense MLP block with `E` parallel specialist MLPs (**experts**) plus a lightweight **router** that sends each token to only `top_k` experts (e.g., `8` of `256`).

```mermaid
flowchart TD
    TOK["Token Batch on Each GPU"] --> R["Router (gating + bias balancing)"]
    R --> SE["Shared Experts (always active, capture common syntax/facts)"]
    R --> A2A1["All-to-All Dispatch (send tokens to owning expert GPUs)"]
    A2A1 --> E0["EP Rank 0: Routed Experts 0..31"]
    A2A1 --> E1["EP Rank 1: Routed Experts 32..63"]
    E0 --> A2A2["All-to-All Combine (return weighted outputs)"]
    E1 --> A2A2
    SE --> SUM["Residual Add"]
    A2A2 --> SUM
```

![Diagram 4](./images/diagram-4.svg)


Five systems facts every AI architect must memorize about modern MoEs:

1. **VRAM floor = total params; compute = active params:** A 671B-total / 37B-active FP8 MoE needs **>= 671 GB of VRAM just for weights** (forcing a full multi-GPU node or multi-node pool), yet burns only ~`2 * 37B = 74 GFLOPs/token`!
2. **Low-batch decode vs high-batch decode:** At `B=1`, decode reads only ~`37 GB` (active weights). At `B=128`, 128 diverse tokens collectively activate almost **all 256 experts**, pulling ~`660 GB` out of HBM — losing the low-batch memory-bandwidth advantage!
3. **Shared + fine-grained routed experts:** Modern designs (DeepSeek-V3/R1-style and peers) split big experts into many smaller experts (`E=64–256+`, higher `top_k`) plus 1–2 always-on **shared experts** that handle universal patterns without wasting routed bandwidth.
4. **Capacity factor & token dropping vs aux-loss-free balancing:** Older MoEs added an **auxiliary load-balancing loss** during training (hurting model quality when pushed too hard) and capped tokens per expert (`capacity_factor`), **dropping** overflow tokens at runtime. Modern designs use **auxiliary-loss-free load balancing** — dynamically nudging a per-expert *routing bias term* (`score + bias_i`) outside gradients — to keep experts evenly fed with minimal quality penalty and zero dropped tokens.
5. **Expert Parallelism (EP) & `All-to-All`:** Placing different experts on different GPUs shrinks per-GPU weight reads and saves memory, but introduces **two `All-to-All` collectives per MoE layer** (dispatch + combine). At large EP degrees across nodes, overlapping `All-to-All` communication with shared-expert/attention compute (dual-batch / pipelining) becomes essential to hide latency.

---

## How It Works (Step by Step)

Trace what happens to a single prompt through an **MLA + MoE** serving cluster during **disaggregated P/D** inference:

1. **Prefill node receives prompt:** Runs fast compute-bound attention over all prompt tokens. Instead of storing bloated multi-head K/V matrices, each layer writes only the compact latent `c_KV` + RoPE key `k_R`.
2. **MoE router balances across EP ranks:** Shared experts run locally while `All-to-All` dispatches tokens to remote routed experts across the NVSwitch/IB/RoCEv2 fabric; `All-to-All` combines outputs back.
3. **KV transfer over scale-out NIC:** Because MLA shrunk KV by ~3.5x–28x relative to GQA/MHA (see calculator below), shipping a 128K-token prompt's cache from prefill node to decode node takes ~`9.7 GB` BF16 (or **`~4.8 GB` FP8**) instead of `34 GB`–`275 GB` — cutting network transfer time drastically!
4. **Decode node streams tokens (absorption active):** Each decode step keeps the latent cached in HBM, multiplies queries through absorbed projection weights, and skips expanding K and V back out to full head width.
5. **Dynamic batching balances EP overhead:** Too-small batches under-utilize expert GEMMs and hit `All-to-All` latency floors; too-large batches wake every expert and drive HBM reads toward `total_params`.

---

## Hands-On Example

Run this self-contained Python 3.9+ calculator locally (`python3 ch04_attn_moe.py`). Dimensions are **illustrative representative configs** — always verify exact values from each model's `config.json`.

```python
# Attention KV-cache & Dense vs MoE systems calculator (Python 3.9+)
# Dimensions are representative of modern open-weight model families; verify exact values in config.json.

def kv_bytes_per_token_standard(layers, kv_heads, head_dim, bytes_per_elem):
    return 2 * layers * kv_heads * head_dim * bytes_per_elem

def kv_bytes_per_token_mla(layers, d_c, d_rope_k, bytes_per_elem):
    # MLA caches compressed latent c_KV (d_c) + decoupled RoPE key (d_rope_k) per layer
    return layers * (d_c + d_rope_k) * bytes_per_elem

print("=== KV Cache per Sequence (GB, decimal) across Attention Designs (BF16 = 2 bytes/elem) ===")
configs = [
    ("MHA (64L, 64 KV heads, d=128)",  kv_bytes_per_token_standard(64, 64, 128, 2)),
    ("GQA-8 (64L, 8 KV heads, d=128)", kv_bytes_per_token_standard(64, 8, 128, 2)),
    ("MQA-1 (64L, 1 KV head, d=128)",  kv_bytes_per_token_standard(64, 1, 128, 2)),
    ("MLA (64L, dc=512, dR=64)",       kv_bytes_per_token_mla(64, 512, 64, 2)),
    ("MLA-FP8 (64L, dc=512, dR=64)",   kv_bytes_per_token_mla(64, 512, 64, 1)),
]
print(f"{'Architecture':<34} {'B/tok':>10} {'8K':>8} {'32K':>8} {'128K':>8} {'1M':>8}")
print("-" * 80)
for name, bpt in configs:
    vals = [bpt * s / 1e9 for s in (8192, 32768, 131072, 1_048_576)]
    print(f"{name:<34} {bpt:>10,} {vals[0]:>7.2f}G {vals[1]:>7.2f}G {vals[2]:>7.2f}G {vals[3]:>7.2f}G")

print("\n=== Dense vs MoE Serving Economics (FP8 weights = 1 byte/param, illustrative) ===")
models = [
    ("Dense-70B-FP8",     70.0, 70.0, 1.0, 1,   1),
    ("MoE-100B/12B-FP8", 100.0, 12.0, 1.0, 4,  64),
    ("MoE-671B/37B-FP8", 671.0, 37.0, 1.0, 8, 256),
]

def expected_unique_expert_fraction(total_experts, top_k, batch_tokens):
    # Coupon-collector approximation under uniform routing: 1 - (1 - k/E)^B
    if total_experts == 1:
        return 1.0
    return 1.0 - (1.0 - top_k / total_experts) ** batch_tokens

print(f"{'Model':<20} {'VRAM(GB)':>9} {'FLOPs/tok':>10} {'B=1 read':>10} {'B=128 read*':>12} {'B=128 uniq%':>12}")
print("-" * 78)
for name, total_b, active_b, bpp, k, E in models:
    vram_gb = total_b * bpp
    flops_g = 2.0 * active_b
    b1_read_gb = active_b * bpp
    frac_128 = expected_unique_expert_fraction(E, k, 128)
    b128_read_gb = (active_b + (total_b - active_b) * frac_128) * bpp if E > 1 else vram_gb
    print(f"{name:<20} {vram_gb:>9.0f} {f'{flops_g:.0f}G':>10} {f'{b1_read_gb:.0f} GB':>10} {f'{b128_read_gb:.0f} GB':>12} {frac_128*100:>11.1f}%")
print("*Approximate under uniform routing; real skewed traffic touches fewer unique experts but causes straggler GPUs.")
```

Executed output (`python3 ch04_attn_moe.py`):

```text
=== KV Cache per Sequence (GB, decimal) across Attention Designs (BF16 = 2 bytes/elem) ===
Architecture                            B/tok       8K      32K     128K       1M
--------------------------------------------------------------------------------
MHA (64L, 64 KV heads, d=128)       2,097,152   17.18G   68.72G  274.88G 2199.02G
GQA-8 (64L, 8 KV heads, d=128)        262,144    2.15G    8.59G   34.36G  274.88G
MQA-1 (64L, 1 KV head, d=128)          32,768    0.27G    1.07G    4.29G   34.36G
MLA (64L, dc=512, dR=64)               73,728    0.60G    2.42G    9.66G   77.31G
MLA-FP8 (64L, dc=512, dR=64)           36,864    0.30G    1.21G    4.83G   38.65G

=== Dense vs MoE Serving Economics (FP8 weights = 1 byte/param, illustrative) ===
Model                 VRAM(GB)  FLOPs/tok   B=1 read  B=128 read*  B=128 uniq%
------------------------------------------------------------------------------
Dense-70B-FP8               70       140G      70 GB        70 GB       100.0%
MoE-100B/12B-FP8           100        24G      12 GB       100 GB       100.0%
MoE-671B/37B-FP8           671        74G      37 GB       660 GB        98.3%
*Approximate under uniform routing; real skewed traffic touches fewer unique experts but causes straggler GPUs.
```

- **Why MLA transforms economics:** At 128K tokens, MLA-BF16 uses **9.66 GB** vs GQA-8's **34.36 GB** (~3.6x smaller) and MHA's **274.88 GB** (~28.5x smaller). In FP8, a **1M-token** context fits in **38.65 GB**.
- **The MoE batching surprise:** `MoE-671B/37B-FP8` reads just `37 GB` at `B=1` (~2x faster HBM read than `Dense-70B-FP8`), yet at `B=128` uniform routing hits **98.3% of all 256 experts**, pulling **~660 GB** out of HBM (9.4x *more* weight bytes than Dense-70B!). Of course its `74 GFLOPs/token` still cuts *compute* nearly in half during prefill — which is why MoE excels at **compute-bound prefill and moderate batches** while requiring high aggregate HBM across EP GPUs at large batch.

---

## Real-World Examples / In Practice

| Model / Design Pattern | Architecture Highlight | Serving Consequence |
|---|---|---|
| **Llama-style / Qwen-style dense** | GQA-8 (or GQA-4/8), dense FFN | Easiest to host; predictable VRAM/TP scaling, wide runtime support |
| **DeepSeek-V3 / R1 family** | MLA + fine-grained MoE (shared + routed) + aux-loss-free bias | Tiny KV per token unlocks huge concurrency & fast P/D transfer; high total VRAM floor drives multi-node EP |
| **Hybrid linear/SWA + full attention** | Mix of constant-memory local/SSM layers + periodic full layers | Cuts KV cache dramatically for ultra-long agent transcripts; verify exact runtime engine support |
| **Native Sparse Attention (NSA) designs** | Block-compressed + selected + sliding-window branches | Reduces long-context `O(S^2)` attention wall on training and prefill; requires specialized sparse kernels |
| **Mid-size MoEs (e.g., 30B–120B total, small active)** | Fits single node (1–4 GPUs), ultra-low FLOPs/token | Very cheap prefill and fast interactive decode for edge/single-node SaaS deployments |

**Important nuance:** Comparing two models on `active_params` alone misleads procurement. A `671B/37B` MoE can match or beat a dense 70B model on **prefill FLOPs** and **single-user latency**, yet demands **nearly 10x more HBM capacity** just to boot its weights — which often flips the cost winner depending on your RPS vs latency target!

### Practical Meaning for Node.js Backend Engineers

Your model-selection config and router in Node.js should encode **architecture-aware guards** instead of treating every open-weight model like a generic blob:

```ts
// Architecture-aware deployment guard (Node.js 22+ TypeScript, illustrative planner logic)
interface ArchProfile {
  name: string; totalParamsB: number; activeParamsB: number; bytesPerParam: number;
  kvBytesPerToken: number; isMoe: boolean;
}

export function planMinimumNodeFootprint(profile: ArchProfile, gpuVramGB: number, maxCtxTokens: number) {
  const minWeightVramGB = profile.totalParamsB * profile.bytesPerParam; // ALWAYS total params, never active!
  const minGpusForWeights = Math.ceil(minWeightVramGB / (gpuVramGB * 0.8)); // reserve 20% for overhead + KV
  const kvPerMaxCtxGB = (profile.kvBytesPerToken * maxCtxTokens) / 1e9;
  const recommendedPool = profile.isMoe && minGpusForWeights > 8 ? "multi-node-ep-with-rdma" : "single-node-tp-or-dp";
  return {
    model: profile.name,
    minWeightVramGB,
    minGpusForWeights,
    kvPerMaxCtxGB: Number(kvPerMaxCtxGB.toFixed(2)),
    recommendedPool,
    disaggKvFriendly: kvPerMaxCtxGB <= 10, // rough heuristic for fast NIC KV handoff
  };
}
```

- **Total params drive deployment topology:** Crossing `> 8` GPUs for weights forces multi-node RDMA (`InfiniBand`/`RoCEv2`/`UEC`), changing Ops complexity and blast radius completely.
- **KV size decides whether P/D disaggregation pays off:** Small MLA caches (`<= 10 GB` even at 128K) cross 400 Gb/s NICs fast enough to unlock disaggregated prefill/decode; huge MHA caches stall the network.
- **Gate context length per model:** Set stricter `max_model_len` limits on GQA/MHA endpoints than on MLA/hybrid endpoints in your API gateway validation schema.

---

## Trade-offs and When NOT to Use It

| Architecture Choice | Wins On | Pays With | Skip When |
|---|---|---|---|
| **MLA over GQA** | Tiny KV cache, huge concurrency, cheap P/D KV transfer | Extra projection/absorption runtime complexity; check engine support | Short-context (<4K) tasks where KV is already negligible vs weights |
| **MoE over Dense** | Huge model capacity per active FLOP; fast prefill and low-batch decode | Large VRAM floor (total params), `All-to-All` skew, multi-node EP ops | Low-RPS private deployment that only needs 1–2 GPUs |
| **Hybrid / Sparse Attention** | Bounded/sub-quadratic long-context cost | Retrieval drift on exact needle tasks; narrower kernel/runtime ecosystem | Strict exact-citation QA over legal/financial docs without eval proof |
| **Higher EP degree** | Spreads expert weights and reads across more GPUs | Sensitive to hot-expert stragglers and scale-out `All-to-All` tail latency | Total weights already fit cleanly inside one scale-up domain |

---

## Failure Modes and Debugging

- **Symptom: MoE cluster GPU utilization shows 90% on rank 3 and 25% on all other ranks.**
  - *Cause:* **Routing imbalance / hot expert** triggered by homogeneous batch traffic (e.g., all prompts are SQL or one language).
  - *Fix:* Enable dynamic **expert placement / replica balancing** (duplicate hot experts across ranks, e.g., EPLB-style rebalancing) and verify bias/load stats per expert.
- **Symptom: MLA model decodes *slower* than expected despite tiny KV footprint.**
  - *Cause:* Serving engine fell back to naive KV decompression instead of fused **absorbed attention** kernels.
  - *Fix:* Verify engine flags/kernel selection logs to confirm absorbed MLA kernels are active (and FP8 KV quantization matches supported hardware).
- **Symptom: Adding more tokens/req to an MoE batch causes sudden step-time jumps.**
  - *Cause:* All-to-All message size or unique experts touched per GPU crossed a threshold — shifting from active-only reads toward total-weight reads.
  - *Fix:* Cap per-step token budget (`max_num_batched_tokens`), overlap dispatch with shared-expert compute if supported, and tune EP vs TP split.

---

## Common Misconceptions

- **"A 37B-active MoE model fits on a single 48 GB or 80 GB GPU."**
  Correction: Inactive experts still sit in VRAM. The **VRAM floor is governed by total parameters** (plus KV + overhead), not active parameters.
- **"MoE always beats dense on decode bandwidth regardless of batch size."**
  Correction: At `B=1` MoE reads only `active_params`. At large batches, diverse tokens wake nearly **every expert**, making HBM weight reads approach `total_params`.
- **"MLA compresses KV by throwing away context tokens like sliding window."**
  Correction: MLA keeps **all tokens** in a learned low-rank latent vector `c_KV` + RoPE key `k_R`; it compresses the *feature dimension per token*, not the *sequence length*.
- **"Auxiliary-loss-free load balancing drops overflowing tokens."**
  Correction: It shifts router preference via per-expert bias offsets updated from observed load — balancing traffic smoothly *without* gradient interference or capacity-factor token dropping.

---

## Choosing Dense vs MoE (and GQA vs MLA)

1. **Can you dedicate a full high-VRAM node (or multi-node RDMA cluster) to serve this model?**
   - *No (1–2 GPUs, modest traffic):* Choose a **dense model** (or compact mid-size MoE that fits total weights comfortably inside 1–2 GPUs).
   - *Yes (high aggregate traffic justifying large VRAM pool):* Large **MoE** delivers far better intelligence-per-FLOP during prefill and strong throughput economics at scale.
2. **Is your workload long-context (32K–1M tokens) or heavy on multi-turn prefix sharing?**
   - *Yes:* Strongly favor **MLA** (or validated hybrid/sparse attention) to slash HBM KV cost and P/D transfer volume.
   - *No (mostly short <4K–8K prompts):* **GQA** keeps runtime simplicity maximal with minimal KV penalty.

---

## Interview Tips

When asked "Why did labs move to MLA and fine-grained MoE for frontier models?":

1. **Anchor on Chapter 01's walls:** Explain that GQA -> MLA directly attacks the **HBM capacity & bandwidth wall** (plus P/D network transfer), shrinking KV bytes per token by ~3.5x vs GQA-8 and ~28x vs MHA.
2. **Drop the absorption intuition in one crisp sentence:** "During decode, K/V up-projections absorb into Q/O projections so we attend over the tiny cached latent directly instead of expanding it from HBM."
3. **State the MoE paradox clearly:** "Total params = VRAM floor; active params = FLOPs & `B=1` decode bytes; at high batch, unique experts touched approaches 100%."
4. **Close with systems risk:** Mention `All-to-All` tail latency, **hot-expert skew**, and how **aux-loss-free bias routing** + dynamic expert replication protect serving stability.

---

## Exercises

1. **(Easy)** Calculate KV bytes/token for an illustrative **80-layer** GQA model with `8` KV heads, `head_dim=128`, stored in **FP8** (`1 B/elem`).
   <details><summary>Answer</summary>`2 * 80 * 8 * 128 * 1 = 163,840 bytes/token` (`160 KiB/tok`). At 128K tokens, one sequence uses `~21.47 GB` (binary `20 GiB`) — vs `~42.9 GB` in BF16.</details>

2. **(Easy)** A hypothetical MoE has `200B` total parameters and `20B` active parameters in FP8 (`1 B/param`). What is the minimum weight VRAM floor, and roughly how many FLOPs/token does its forward pass execute?
   <details><summary>Answer</summary>VRAM floor = `~200 GB` for weights alone (before KV + overhead). Active FLOPs/token = `~2 * 20B = 40 GFLOPs/token`.</details>

3. **(Medium)** Compare `MLA-BF16` (`dc=512, dR=64, 64L`) against `GQA-8-BF16` (`64L, 8 KV heads, d=128`) over a **400 Gb/s** NIC (`50 GB/s` raw, assume `35 GB/s` usable) when transferring a **128K-token** prompt KV cache from a prefill node to a decode node.
   <details><summary>Answer</summary>GQA-8 transfers `34.36 GB / 35 GB/s ≈ 982 ms` (~1 full second added to TTFT!). MLA-BF16 transfers `9.66 GB / 35 GB/s ≈ 276 ms` — and MLA-FP8 (`4.83 GB`) drops to `~138 ms`. MLA makes disaggregated P/D viable even at 128K context.</details>

4. **(Medium)** Using the uniform-routing formula `1 - (1 - k/E)^B` from `ch04_attn_moe.py`, what fraction of `E=64` experts (`top_k=4`) are activated when batch size is just `B=16` vs `B=64`?
   <details><summary>Answer</summary>At `B=16`: `1 - (60/64)^16 = 1 - 0.356 = 64.4%` of all experts touched. At `B=64`: `1 - (60/64)^64 = 98.4%`. Even modest batching activates most of the MoE weight matrix!</details>

5. **(Hard)** You serve a coding-assistant MoE using `EP=8` across 8 GPUs. P50 ITL is 22 ms, yet during peak hours P99 ITL spikes to 90 ms whenever large TypeScript/Python monorepo refactors hit simultaneously. Diagnose likely root causes and propose two mitigations.
   <details><summary>Answer</summary>Likely cause: domain-skewed traffic routes disproportionately to the same code-specialist experts on 1–2 EP ranks, turning every layer's `All-to-All` combine into a straggler barrier (plus HBM pressure if hot-expert token batches swell). Mitigations: (1) deploy dynamic **expert replication / load balancing** (place duplicate copies of hot experts on spare VRAM across multiple ranks), (2) use **router-aware / diverse micro-batching** and overlap `All-to-All` communication with shared-expert compute (dual-batch pipelining), and verify NIC ECN/PFC counters to rule out fabric congestion.</details>

---

## Key Takeaways

- **Attention design dictates KV capacity and network viability:** MLA shrinks KV ~3.6x vs GQA-8 and ~28x vs MHA by caching a low-rank latent `c_KV` + decoupled RoPE key `k_R`.
- **The absorption trick avoids decompression overhead:** queries attend directly against the compact latent during decode instead of expanding K/V from HBM.
- **Hybrid and sparse attention attack `O(S^2)` growth:** trade exact full-attention generality and runtime maturity for smaller KV caches and faster long prefills.
- **MoE separates memory floor from active compute:** VRAM = `total_params`, FLOPs & `B=1` decode bytes = `active_params` — never size GPU count from active params alone.
- **Batching wakes up the whole MoE:** under uniform routing at `B=128`, nearly 100% of routed experts get read from HBM.
- **Aux-loss-free bias balancing beats token dropping:** protects model quality while keeping EP `All-to-All` balanced without dropping overflow tokens.

---

## Learning Resources

### YouTube (Search Terms)
- `Multi-head Latent Attention MLA absorption trick explained`
- `DeepSeek V3 MoE auxiliary-loss-free load balancing explained`
- `Mixture of Experts inference All-to-All expert parallelism`
- `Native Sparse Attention NSA sliding window hybrid LLM`

### Books & Courses
- *How to Scale Your Model* (attention KV math and MoE parallelism chapters)
- *Stanford CS336* — Language Modeling from Scratch (architecture & systems trade-offs)

### Articles
- DeepSeek-V2 & DeepSeek-V3 technical reports (MLA, absorption math, fine-grained MoE, aux-loss-free balancing)
- Native Sparse Attention (NSA) technical report (hardware-aligned sparse branches)
- vLLM / SGLang engineering blogs — MLA fused kernels and Expert Parallelism load balancing (EPLB)

---

[← Previous: AI Storage & State Architecture](../03-ai-storage-and-state-architecture/README.md) | [Next: 01 - Distributed Inference & Serving →](../../01-distributed-inference-and-serving/README.md) | [Back to 00 - Systems Math, Roofline & AI Storage Index](../README.md)
