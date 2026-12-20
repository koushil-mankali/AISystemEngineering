# Diffusion, Flow Matching & Diffusion LLMs

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - FlashAttention & Kernel-Level Transformers](../01-flash-attention-and-kernel-level-transformers/README.md), [Generative Media Models](../../../AIEngineering/06-model-customisation/10-generative-media-models/README.md)

---

## What You'll Learn

By the end you can:

- Explain why **Latent Diffusion + DiT (Diffusion Transformer)** shifted generative media from CNN U-Nets to sequence-length-bound attention clusters.
- Contrast **DDPM/DDIM**, **Flow Matching (Rectified Flow)**, and **step distillation** (consistency models, DMD) by Number of Function Evaluations (NFEs) and FLOPs.
- Budget the **2x batch compute tax of Classifier-Free Guidance (CFG)** and eliminate it at inference via guidance distillation.
- Describe how **Diffusion LLMs (dLLMs)** generate blocks of tokens non-autoregressively, why bidirectional attention breaks standard KV caching, and how block-semi-autoregressive caching and confidence unmasking work.

---

## Introduction

Autoregressive LLMs write like a typist who can only press one key at a time from left to right and can never go back to fix word three. Diffusion and flow-matching models work like a sculptor starting with a rough block of marble — or an editor filling in a crossword puzzle where high-confidence clues lock in first and harder intersections resolve in parallel around them.

**Diffusion, Flow Matching, and Diffusion LLMs (dLLMs)** replace single-pass or strictly causal generation with iterative refinement over multiple denoising or unmasking steps. From a systems perspective, that single design choice multiplies every forward pass by the step count, trades KV-cache memory pressure for high-compute sequence passes, and changes how you batch, cache, and moderate requests.

---

## The Problem It Solves

[Generative Media Models](../../../AIEngineering/06-model-customisation/10-generative-media-models/README.md) introduced the basics of denoising from random noise. At production system scale, naive diffusion hits four walls:

- **Too many sequential steps.** Classic DDPM samplers need 50–1,000 steps because curved noise trajectories force small Euler steps; even 50 steps at 4,096 latent tokens burns seconds of H100 time per image.
- **2x Classifier-Free Guidance (CFG) tax.** Running both conditional and unconditional branches on every denoising step doubles batch memory and FLOPs.
- **VAE & DiT activation spikes.** Patchified high-resolution images or video frames push sequence lengths into tens of thousands of tokens, turning attention into the bottleneck, while VAE decoding spikes peak VRAM at the end of a job.
- **Autoregressive decode bottleneck in text/code.** Standard LLMs are memory-bandwidth bound during decode because they emit one token per weight read; dLLMs attempt to trade extra compute for parallel multi-token emission inside a block.

---

## Core Concepts

### Latent Diffusion & Diffusion Transformers (DiT)

Instead of running attention over millions of raw pixels, a **Variational Autoencoder (VAE)** compresses an image or video into a compact latent grid (for example, 8x spatial downsampling). A **DiT** patchifies that latent tensor into a sequence of tokens and runs bidirectional self-attention plus cross-attention or MM-DiT joint attention with text embeddings.

- **Why it matters:** Sequence length grows quadratically in attention cost (`N = (H/p) * (W/p)`). Doubling resolution quadruples token count and pushes DiT inference squarely into the **compute-bound** regime on the roofline.
- **Systems trap:** Peak VRAM often occurs during **VAE decoding** at the final step, not during DiT denoising — workers that fit the DiT weights and activations can still OOM when expanding latents back to 4K pixels.

### Flow Matching & Rectified Flow

Classic diffusion learns to reverse a curved stochastic differential equation (SDE/DDPM). **Flow Matching (and Rectified Flow)** trains a velocity field `v_theta(x_t, t)` along **straight linear paths** between Gaussian noise `x_0` and data `x_1`:

```
x_t = (1 - t) * x_0 + t * x_1,   target velocity = x_1 - x_0
```

Because straight paths have low curvature, an ODE solver can take large jumps in **15–30 steps** instead of 50–1,000, cutting NFEs directly without losing prompt adherence.

```mermaid
flowchart LR
    N["Noise x0"] -->|"DDPM curved path: 50-1000 steps"| D1["Data x1"]
    N -->|"Rectified Flow straight path: 15-30 steps"| D2["Data x1"]
    D2 -->|"Step Distillation: 1-8 steps"| D3["Fast Student Output"]
```

![Diagram 1](./images/diagram-1.svg)


### Classifier-Free Guidance (CFG) & Step Distillation

- **CFG compute tax:** At each step `t`, the model computes `v = v_uncond + w * (v_cond - v_uncond)`. That requires two forward passes (usually stacked as `batch = 2`) per request, doubling FLOPs and activation memory.
- **Guidance distillation:** Trains the student to accept the guidance scale `w` as an input conditioning vector, collapsing the two passes back into one.
- **Step distillation (Consistency Models, Progressive Distillation, DMD):** Trains a student to jump across multiple ODE segments in **1–8 NFEs**, turning multi-second batch jobs into interactive previews.

### Diffusion LLMs (dLLMs)

**Diffusion LLMs** apply discrete masked diffusion (or continuous/hybrid flow over token embeddings) to text and code. Instead of predicting token `t+1` from `1..t`, a dLLM starts with a block of `[MASK]` tokens and iteratively unmasks the highest-confidence positions in parallel over `K` refinement steps.

| Dimension | Autoregressive LLM | Diffusion LLM (dLLM) |
|---|---|---|
| Attention pattern | Causal (lower triangular) | Bidirectional within block |
| KV cache reuse | Exact prefix & step-by-step append | Standard KV cache breaks when earlier tokens update |
| Compute vs bandwidth | Decode is memory-bandwidth bound | Compute-heavy per step, emits multiple tokens/step |
| Editing & infilling | Needs FIM formatting tricks | Native bidirectional infilling and global revision |
| Safety surface | Sequential token-by-token filtering | Non-monotonic unmasking; filter finalized blocks |

**Important nuance:** Pure full-sequence bidirectional dLLMs cannot reuse KV caches across denoising steps because every token's key/value changes when any masked neighbor is unmasked. Production dLLM designs (block-diffusion / semi-autoregressive dLLMs) split generation into blocks (e.g., 32–128 tokens): finalized earlier blocks keep a cached KV prefix while only the active block runs bidirectional denoising.

```mermaid
sequenceDiagram
    participant C as "Client"
    participant B as "Block Scheduler"
    participant M as "dLLM Denoiser"
    participant K as "Prefix KV Cache"
    C->>B: "Prompt + max blocks"
    B->>K: "Prefill prompt into KV cache"
    loop "For each output block"
        B->>M: "Block of [MASK] tokens + cached prefix KV"
        loop "Refinement steps 1..K"
            M-->>B: "Logits + confidence scores"
            B->>B: "Unmask tokens above threshold"
        end
        B->>K: "Commit finalized block to KV cache"
        B-->>C: "Stream committed block tokens"
    end
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

1. **Conditioning & encoding.** A text encoder (or VLM) encodes the prompt once; for media models, the prompt embeddings are cached across all denoising steps.
2. **Latent or block allocation.** Image/video pipelines allocate a Gaussian latent tensor sized to resolution and frame count; dLLMs allocate a fixed block of `[MASK]` tokens and prefill the prompt KV cache.
3. **Iterative NFE loop.** At step `t`, the scheduler runs the DiT or dLLM denoiser (with batch=2 if un-distilled CFG is active), computes the velocity or token posteriors, and advances the state (`x_{t+dt}` or partial unmasking).
4. **Early-exit / dynamic step scheduling.** Step-distilled or confidence-thresholded dLLM schedulers stop early once all positions pass confidence, saving trailing NFEs on easy prompts.
5. **Finalization & guardrails.** Media pipelines run the VAE decoder (often tiled across spatial chunks to cap peak VRAM) and post-generation moderation/C2PA signing; dLLMs commit finalized blocks to the KV cache and run safety classifiers on the resolved block before releasing text to downstream tools.

```mermaid
stateDiagram-v2
    [*] --> EncodePrompt
    EncodePrompt --> StepLoop: "init noise or [MASK] block"
    StepLoop --> StepLoop: "NFE step (CFG or distilled)"
    StepLoop --> Finalize: "t == 1.0 or all unmasked"
    Finalize --> GuardrailCheck: "VAE decode / block commit"
    GuardrailCheck --> [*]: "emit asset or stream block"
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable Python script compares **FLOP budgets** across DDPM+CFG, Flow Matching+CFG, and Step-Distilled inference for an illustrative 8B DiT at 4,096 latent tokens, then simulates **confidence-thresholded block unmasking** in a toy dLLM.

```python
# diffusion_cost_and_dllm.py - Illustrative DiT NFE/FLOP comparison + toy dLLM unmasking
import random
random.seed(42)

# Illustrative 8B DiT @ 4096 latent tokens (~2 * P FLOPs per token per step)
P = 8e9
tokens = 4096
for name, steps, cfg in [
    ("DDPM + CFG", 50, 2),
    ("Flow Matching + CFG", 25, 2),
    ("Step-Distilled (no CFG)", 4, 1),
]:
    flops = 2 * P * tokens * steps * cfg
    print(f"{name:24s} steps={steps:2d} cfg={cfg}x -> {flops/1e15:6.2f} PFLOPs")

# Toy Masked Diffusion LLM (dLLM) confidence-based block unmasking
target = list("def add(a,b): return a+b")
state = ["_"] * len(target)
conf = [round(random.uniform(0.3, 0.99), 2) for _ in target]
step = 0
while "_" in state:
    step += 1
    masked_idx = [i for i, c in enumerate(state) if c == "_"]
    thresh = max(0.0, 0.90 - 0.25 * step)
    unmasked = [i for i in masked_idx if conf[i] >= thresh]
    if not unmasked:
        unmasked = [max(masked_idx, key=lambda i: conf[i])]
    for i in unmasked:
        state[i] = target[i]
    print(f"step {step} (thresh={thresh:.2f}, +{len(unmasked):2d} tok): " + "".join(state))
```

Real output (`python3`, Python 3.9.6):

```text
DDPM + CFG               steps=50 cfg=2x ->   6.55 PFLOPs
Flow Matching + CFG      steps=25 cfg=2x ->   3.28 PFLOPs
Step-Distilled (no CFG)  steps= 4 cfg=1x ->   0.26 PFLOPs
step 1 (thresh=0.65, +11 tok): d___add____)__re_ur_ a__
step 2 (thresh=0.40, + 8 tok): d_f add_a_b)_ retur_ a+b
step 3 (thresh=0.15, + 5 tok): def add(a,b): return a+b
```

- **25x FLOP swing:** Moving from 50-step CFG DDPM (`6.55 PFLOPs`) to 4-step guidance-distilled flow matching (`0.26 PFLOPs`) cuts compute by 25x — that is the difference between an async queue job and an interactive preview.
- **Parallel token emission:** The 24-character code snippet resolves in 3 parallel steps instead of 24 sequential decode steps, at the cost of running bidirectional attention over the active block on each step.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| FLUX / SD3.5 (Rectified Flow DiT) | Image generation | Straight-path flow matching + MM-DiT joint text/image attention |
| LLaDA / Mercury / Gemini Diffusion | Diffusion LLMs | Discrete masked / parallel block text & code generation |
| Consistency Models / DMD2 | Step distillation | Collapse 25–50 ODE steps down to 1–4 steps |
| Diffusers / ComfyUI / xDiT | Serving & parallelism | Sequence-parallel DiT execution and tiled VAE decoding |

**Important nuance:** Step count alone does not predict latency. A 4-step dLLM with a large block size can still lose to a speculative autoregressive model at high batch sizes if bidirectional block attention saturates Tensor Cores while autoregressive decode batches cleanly. Always benchmark **wall-clock TTFT/total latency and $/1M outputs at your actual production concurrency**.

### Practical meaning for Node.js backend engineers

Treat iterative denoising jobs like transcoding pipelines, not synchronous REST handlers — and never stream unfinalized dLLM blocks to tool executors:

```typescript
// Illustrative Node.js/TS dLLM block-commit gate (pseudocode: do not execute partial blocks)
type BlockUpdate = { blockId: number; finalized: boolean; text: string };

async function handleDllMBlock(u: BlockUpdate, guard: (s: string) => Promise<boolean>): Promise<string | null> {
  if (!u.finalized) return null; // Never parse JSON or run tools on mid-diffusion masks
  const safe = await guard(u.text);
  if (!safe) throw new Error(`Blocked unsafe finalized block ${u.blockId}`);
  return u.text;
}
```

- **Separate preview vs final tiers.** Route interactive UI previews to a 4-step distilled worker and final renders to a 25-step flow-matching pool.
- **Prevent OOM on VAE decode.** Enable tiled VAE decoding or isolate VAE decode on dedicated CPU-RAM-heavy workers when serving ultra-high resolutions.
- **Gate dLLM tool calls on finalized blocks.** Because earlier tokens in an active block can flip mid-diffusion, treat intermediate steps as ephemeral UI state only.

---

## Trade-offs and When NOT to Use It

| Workload | Better Choice | Why |
|---|---|---|
| Short interactive chat or JSON extraction | Autoregressive LLM + speculative decoding | Lower compute per token; standard prefix KV cache works out of the box |
| High-throughput text API at saturated batch | Autoregressive LLM | Bidirectional dLLM steps burn extra FLOPs when GPUs are already compute-bound |
| High-res images, video, audio, protein/3D | Flow-matching DiT + step distillation | Spatial/temporal coherence requires global iterative refinement |
| Fixed-template code infilling / fast parallel blocks | Block-semi-autoregressive dLLM | Parallel unmasking shines when low-batch latency matters more than compute |

---

## Failure Modes and Debugging

| Symptom | Likely Cause | Diagnose & Fix |
|---|---|---|
| Worker OOM only at the end of generation | VAE decode activation spike on full latent | Enable tiled VAE decode or move VAE decode to a separate stage |
| 2x latency jump after enabling prompt adherence | Un-distilled CFG doubled batch size | Distill guidance scale or reduce batch size per GPU |
| dLLM repeats or stalls on low-confidence tokens | Fixed unmasking threshold too high | Guarantee at least top-1 token unmasking per step + decay schedule |
| Safety filter bypassed in dLLM | Classifier ran on partial/noisy masks instead of finalized text | Run moderation and tool parsing only on committed blocks |

---

## Common Misconceptions

**"More denoising steps always mean better quality."**
Past the solver's convergence point (often 20–30 steps for rectified flow), extra steps waste FLOPs and add latency with negligible perceptual gain.

**"Diffusion LLMs eliminate the KV cache."**
Only pure full-sequence dLLMs drop KV caching — and they pay quadratic recompute over the prompt on every step. Practical dLLMs use semi-autoregressive blocks so the prompt and completed blocks stay KV-cached.

**"CFG is a free prompt-following knob."**
Without guidance distillation, CFG doubles the compute and activation footprint of every single step.

---

## Interview Tips

- Anchor your answer in **NFE × cost-per-NFE × CFG multiplier** (`1x` vs `2x`).
- Know why **flow matching** beat DDPM in production (straight trajectories allow 15–30 steps instead of 50–1,000).
- When asked about **dLLMs**, highlight the exact systems trade-off: parallel token emission vs bidirectional KV-cache invalidation, solved via **block-semi-autoregressive caching**.

---

## Exercises

1. **(Easy)** A flow-matching DiT takes 28 steps with CFG=2x. A guidance- and step-distilled student takes 4 steps with CFG=1x. What is the theoretical NFE FLOP reduction?
<details><summary>Answer</summary>

Original NFEs = `28 * 2 = 56` passes; distilled = `4 * 1 = 4` passes, a **14x** FLOP reduction (assuming identical per-pass architecture).
</details>

2. **(Medium)** Why does a production DiT image server sometimes OOM at step 28/28 rather than step 1?
<details><summary>Answer</summary>

Step 28 finishes latent denoising and invokes the **VAE decoder**, which expands compact latent channels back into full-resolution RGB pixels, creating large intermediate convolutional/attention activations.
</details>

3. **(Medium)** Why can a prompt prefix still use a standard KV cache in a block-semi-autoregressive dLLM, while tokens inside the active block cannot?
<details><summary>Answer</summary>

Prompt tokens are fixed and attended causally by all future blocks, so their K/V vectors never change. Inside the active block, attention is bidirectional: unmasking token `j` changes the hidden states and therefore the K/V vectors of every other token in that block on the next step.
</details>

4. **(Hard)** Design an async creative studio tiering strategy using 4-step distilled workers and 28-step flow-matching workers so free users get fast previews without starving paying batch renders.
<details><summary>Answer</summary>

Split into two bulkheads: a latency-targeted pool running 4-step guidance-distilled weights (low-latency queue, aggressive autoscaling) for interactive previews, and a throughput-targeted pool (spot/preemptible + checkpointing) running 28-step weights for paid final renders. Charge credits per NFE tier and share cached text-encoder embeddings across preview and final passes.
</details>

---

## Key Takeaways

- **Total diffusion cost = NFEs × per-step FLOPs × CFG factor (1x or 2x).**
- **Flow Matching (Rectified Flow)** straightens noise-to-data paths, cutting steps roughly in half compared with curved DDPM paths.
- **Step and guidance distillation** collapse 25–50 CFG steps into 1–4 single-pass steps for interactive products.
- **Peak VRAM often hits at VAE decode**, not inside the DiT loop; tile VAE decode at high resolutions.
- **Diffusion LLMs trade extra compute for parallel token emission**, requiring block-semi-autoregressive KV caching and finalized-block safety checks.

---

## Learning Resources

### YouTube (Search Terms)
- "Flow Matching and Rectified Flow explained"
- "Diffusion Transformers DiT architecture explained"
- "Diffusion LLMs LLaDA block diffusion explained"

### Books & Courses
- *Generative Deep Learning* by David Foster (diffusion chapters)
- Hugging Face Diffusers documentation (schedulers, CFG, VAE tiling)

### Articles
- "Scalable Diffusion Models with Transformers" (Peebles & Xie, DiT paper)
- "Flow Matching for Generative Modeling" (Lipman et al.)
- "Large Language Diffusion Models" (LLaDA / block diffusion literature)

---

[← Previous: SSM, Mamba, Hybrid & TTT Architectures](../02-ssm-mamba-hybrid-and-ttt-architectures/README.md) | [Next: Distributed Training & 5D Parallelism →](../04-distributed-training-and-5d-parallelism/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
