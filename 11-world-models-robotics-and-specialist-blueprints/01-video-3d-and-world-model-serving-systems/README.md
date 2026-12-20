# Video, 3D & World Model Serving Systems

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [10-03 - Diffusion, Flow Matching & Diffusion LLMs](../../10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md), [04-01 - GPU Cluster Orchestration & Scheduling](../../04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md), [Generative Media Models](../../../AIEngineering/06-model-customisation/10-generative-media-models/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

1. **Compute spatiotemporal token budgets, FLOPs, and activation footprints** for video Diffusion Transformers (DiT) and flow-matching pipelines, explaining why attention overtakes linear projections at 720p and 1080p.
2. **Design single-video multi-GPU serving topologies** using **Ulysses** and **Ring Attention** sequence/context parallelism, choosing between them based on head count and NVLink vs InfiniBand bandwidth.
3. **Apply denoising-step caching (TeaCache) and causal 3D VAEs** to cut redundant forward passes while protecting temporal coherence.
4. **Architect interactive world models** that generate playable frames at 15–30 fps using sliding KV/frame windows without exhausting VRAM or drifting into visual collapse.
5. **Contrast NeRF vs 3D Gaussian Splatting (3DGS)** for spatial reconstruction and WebGPU streaming, and distinguish **async vs streaming audio/music codec pipelines**.

---

## Introduction

Think of serving a text LLM like running a line of cashiers printing single receipts—each new token appends a tiny slice of work to a well-understood queue. Now imagine a film VFX render farm where a single customer asks for a 10-second 1080p shot, and the studio has to paint **all 241 frames simultaneously**, checking how pixel 12 on frame 1 relates to pixel 800 on frame 241 thirty times in a row before delivering the finished reel.

That is **video, 3D, and world-model serving**. Instead of memory-bandwidth-bound autoregressive decoding over a few thousand tokens, you are suddenly orchestrating **compute-bound, multi-GPU sequence-parallel jobs** over 100k–500k spatiotemporal tokens, alongside real-time rasterization buffers and audio-codec vocoders.

If you have built generative media prototypes or read [Generative Media Models](../../../AIEngineering/06-model-customisation/10-generative-media-models/README.md) and [10-03 - Diffusion, Flow Matching & Diffusion LLMs](../../10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md), you already understand latent denoising and flow-matching objectives. Here you learn what breaks in the serving stack when resolution, frame count, and interactivity jump by two orders of magnitude.

---

## The Problem It Solves

Standard LLM serving engines (continuous batching, prefix-KV sharing, single-GPU tensor-parallel replicas) assume short-to-medium requests whose compute scales roughly linearly with sequence length per decode step. Those assumptions shatter on visual and spatial media workloads:

- **Quadratic attention explosion**: Doubling height, width, and duration multiplies spatiotemporal tokens by `8×`, which multiplies full 3D self-attention FLOPs by `64×`. A single 10-second 1080p job hits hundreds of thousands of tokens—bigger than many LLM long-context prompts, executed **20–50 times per generation** (and doubled under Classifier-Free Guidance).
- **Single-request multi-GPU gang scheduling**: You can no longer put 8 independent requests on 8 GPUs. One 1080p video request must gang-schedule 4–8 GPUs synchronously over NVLink or high-speed fabric, like a distributed database query that cannot return until every shard finishes its join.
- **Step-level redundancy**: Neighboring denoising steps often change intermediate hidden states very little, yet naive schedulers recompute full 40-layer DiT passes on every step.
- **Temporal drift in interactive loops**: World models cannot wait 60 seconds for a batch render. Generating playable frames at 15–30 fps forces causal frame-by-frame prediction where compounding latent errors melt walls, teleport objects, or blow up KV caches within seconds.
- **Heterogeneous pipeline bottlenecks**: Text encoding, DiT denoising, 3D causal VAE decoding (which can spike VRAM independently of the DiT), neural audio vocoding, and WebGPU 3D asset streaming all have completely different hardware profiles.

---

## Core Concepts

### Spatiotemporal Patchification and 3D Causal VAEs

A **3D causal VAE** compresses raw RGB video `(F, H, W, 3)` into a smaller latent grid `(T_lat, H_lat, W_lat, C)` before the DiT ever sees a token. Unlike bidirectional temporal VAEs that require the entire clip upfront, a **causal** 3D VAE only attends backward in time—keeping frame 0 unmerged (`T_lat = 1 + ceil((F - 1) / t_comp)`). That lets the same latent representation serve both batch text-to-video and streaming/image-to-video workloads, just like an append-only write-ahead log lets you process frame 0 immediately without waiting for future frames.

The DiT then patchifies the latent grid with patch size `(p_t, p_h, p_w)`, producing:

`S = ceil(T_lat / p_t) * (H_lat / p_h) * (W_lat / p_w)`

Moving from an `8×` spatial VAE to a `16×` spatial VAE cuts spatial tokens by `4×` and full-3D attention cost by `16×`. In production video serving, **VAE compression ratio is often the single biggest latency lever**—far larger than kernel micro-tuning.

### Context / Sequence Parallelism: Ulysses vs Ring Attention

When `S` hits 100k–500k tokens, a 6B–30B DiT's *weights* still fit on a single 80 GB GPU, unlike a 405B LLM. What fails is **single-GPU compute time and activation memory** during full 3D attention. **Tensor parallelism** shards weights across GPUs and triggers two `all-reduce` collectives per layer; **context (sequence) parallelism** keeps weights replicated (or FSDP-sharded) and shards the **sequence dimension `S`** across `P` GPUs.

| Strategy | Partition Axis | Collective Pattern | Key Constraint | Best Interconnect |
|---|---|---|---|---|
| **DeepSpeed Ulysses** | Sequence → Heads during attention | Two `all-to-all` collectives per attention layer (before `QKV`, after `O`) | `num_heads` must be divisible by `P` (caps scaling at head count; e.g. GQA limits `P`) | Intra-node **NVLink** (high bisection BW) |
| **Ring Attention** | Sequence chunks circulating in a ring | Async point-to-point `send/recv` of `KV` blocks overlapped with FlashAttention | Must be compute-heavy enough per chunk to hide ring transfer latency | Multi-node **InfiniBand / RoCE** or hybrid |
| **Hybrid (USP)** | Ulysses inside node, Ring across nodes | Intra-node `all-to-all`, inter-node ring `P2P` | Complex topology-aware launcher; gang scheduling required | 2–8× 8-GPU nodes |

```mermaid
flowchart LR
  subgraph U["Ulysses (All-to-All Inside Node)"]
    U0["GPU 0: S/4 tok, all H"] --> U1["All-to-All Transpose"]
    U1 --> U2["GPU 0: all S, H/4 heads"]
    U2 --> U3["Local FlashAttention"]
    U3 --> U4["All-to-All Back"]
  end
  subgraph R["Ring Attention (KV Ring Across Nodes)"]
    R0["Node 0: Q0, KV0"] -->|"send KV0"| R1["Node 1: Q1, KV1"]
    R1 -->|"send KV1"| R2["Node 2: Q2, KV2"]
    R2 -->|"send KV2"| R0
  end
```

![Diagram 1](./images/diagram-1.svg)


### Denoising-Step Caching (TeaCache and Residual Reuse)

In flow matching and diffusion, the trajectory `x_t` moves smoothly across the middle timesteps. **Timestep Embedding Aware Cache (TeaCache)** observes that the relative L1 difference between consecutive **modulated inputs** (timestep-conditioned hidden states entering the DiT blocks) predicts whether the block outputs actually changed. When the accumulated change stays below a threshold `tau`, the worker **skips the entire DiT stack** and reuses the cached residual (`output - input`) from the previous step.

Think of it like HTTP `ETag` / conditional `304 Not Modified` caching across sequential steps of the same job. Unlike KV caching in LLMs, there is **no cross-user sharing**—each denoising job caches its own step residuals, typically cutting 30–50% of DiT forward passes with minor perceptual drift (if `tau` is kept conservative; crank it too high and fast motion smears or freezes).

### Interactive World Models: Sliding Windows and Drift

An **interactive world model** replaces offline prompt-to-clip rendering with a closed-loop **action-conditioned video predictor**: the user presses a key or moves a joystick at tick `t`, and the model predicts frame `t+1` (or a small latent chunk of frames) in 33–66 ms (**15–30 fps**). Architectures split into two families: **autoregressive token/latent predictors** with causal KV caches, and **diffusion-forcing / few-step causal DiTs** that denoise incoming frame chunks at staggered noise levels.

Because a live session runs indefinitely, unbounded attention history crashes VRAM quickly. Servers enforce a **sliding frame/KV window** (plus optional **sink frames**—pinning the initial layout frame or key anchor frames, similar to StreamingLLM's attention sinks) and evict older latents. Without careful noise augmentation during training or periodic anchor re-conditioning, autoregressive models suffer **exposure bias and drift**: tiny lighting or geometry errors compound until a corridor disappears behind a flickering texture.

### 3D Generation & Reconstruction: NeRF vs 3DGS

Serving 3D scenes separates **reconstruction/generation time** (seconds to hours on GPUs) from **real-time viewport rendering** (60–120 fps on a user's browser or headset).

| Dimension | NeRF (Neural Radiance Field) | 3D Gaussian Splatting (3DGS) |
|---|---|---|
| **Representation** | Implicit MLP / hash-grid queried along camera rays | Explicit cloud of anisotropic 3D Gaussians (position, rotation, scale, opacity, SH color) |
| **Render mechanism** | Volumetric ray marching (many MLP evals per pixel) | Tile-based differentiable rasterization / alpha blending |
| **Runtime latency** | Slower on web/mobile; hard to hit 60 fps without baking | **Real-time 60–120 fps** in WebGPU / native shaders |
| **Memory footprint** | Very compact (tens of MB for weights) | Heavy uncompressed (~59 FP32 floats/splat; **225–1,125 MB** for 2M–5M splats before compression) |
| **Streaming & compression** | Easy to download small MLP, heavy client GPU compute | Needs quantization, SH pruning, octree/LOD chunk streaming (similar to tiled map/video HLS) |
| **Editing / physics** | Hard to move or compose objects cleanly | Explicit primitives; easier cropping, composition, rigid transforms |

### Audio and Music Generation Pipelines

Audio/music servers mirror video's split between **semantic/acoustic generation** and **waveform decoding**. Discrete **neural audio codec** models (operating at 25–75 tokens/sec per codebook, with Residual Vector Quantization across 4–8 codebooks) use autoregressive transformers or masked/flow-matching generators to emit codec tokens, then pass them through a **flow/diffusion vocoder** or codec decoder to synthesize 24–48 kHz waveforms.

- **TTS / live voice** demands **streaming** (first audio chunk in `< 200–300 ms`), running tiny chunked causal decoders over rolling token windows.
- **Music / SFX** (2–4 minute stereo stems at 44.1–48 kHz) favors **async batch jobs** with multi-stage stem assembly, loudness normalization, and watermark embedding.

---

## How It Works (Step by Step)

Here is the end-to-end execution lifecycle of a multi-GPU video DiT request inside a production cluster:

```mermaid
sequenceDiagram
  participant API as "Gateway & Queue"
  participant Orch as "8-GPU Gang Coordinator"
  participant TE as "Text Encoder Pool"
  participant DiT as "DiT Workers (Ulysses/Ring)"
  participant VAE as "Tiled 3D Causal VAE"
  participant Obj as "Object Store + CDN"

  API->>Orch: Dispatch job (prompt, 1080p, 10s, seed)
  Orch->>TE: Encode prompt embeddings once
  TE-->>Orch: Condition tensor (BF16)
  Orch->>DiT: Broadcast condition + initial noise shard S/8
  loop Denoising Steps 1..N
    DiT->>DiT: Check TeaCache delta vs threshold tau
    alt Delta >= tau (cache miss)
      DiT->>DiT: QKV proj -> All-to-All -> FlashAttn -> All-to-All -> FFN
      DiT->>DiT: Update cached residual
    else Delta < tau (cache hit)
      DiT->>DiT: Reuse previous step residual
    end
  end
  DiT->>VAE: Gather denoised latents (FP16/BF16)
  VAE->>VAE: Spatially + temporally tiled decode
  VAE->>Obj: Encode H.264/HEVC MP4 + upload + sign manifest
```

![Diagram 2](./images/diagram-2.svg)


1. **Pre-encode text once off the DiT pool**: Giant text encoders (e.g. T5/UMT5-class, 5B–11B params) run on a separate, dynamically batched single-GPU pool so expensive 8-GPU DiT nodes never sit idle waiting on text tokenization.
2. **Shard the noise latent across the gang**: Each GPU initializes its `S/P` token slice with deterministic per-slice RNG seeded from `job_id + seed`, avoiding a huge broadcast of the full noise tensor.
3. **Denoise with CFG batching and TeaCache**: At each flow-matching step, workers evaluate unconditional and conditional branches (unless CFG-distilled), run Ulysses `all-to-all` (or Ring `send/recv`), and skip the DiT stack when TeaCache predicts low drift. Note that **every GPU in the gang must make the identical skip/run decision** via a scalar `all-reduce` of the delta metric; diverging branches deadlock NCCL collectives.
4. **Offload to tiled 3D VAE decoding**: A full 1080p 241-frame RGB tensor in FP32 exceeds 5.5 GB *before* conv3d intermediates. Tiled decoding slices overlapping spatial/temporal tiles, decodes them (often on dedicated VAE workers or the DiT rank 0–7 in parallel), and blends tile borders with feather masks to avoid seams.
5. **Mux, watermark, and emit completion**: Workers stream decoded frames directly into hardware NVENC encoders (`H.264`/`HEVC`/`AV1`) rather than writing raw YUV to disk, keeping CPU and I/O bottlenecks out of the GPU path.

And for an **interactive world model**, the loop switches from batch jobs to a stateful pinned session:

```mermaid
stateDiagram-v2
  [*] --> WarmSession
  WarmSession --> Conditioning: Initial frame encoded
  Conditioning --> Predicting: User action received
  Predicting --> Decoding: Few-step causal DiT pass
  Decoding --> Evicting: WebRTC frame emitted
  Evicting --> Predicting: Slide KV window (keep sink frames)
  Predicting --> Recovering: Frame deadline missed (>66ms)
  Recovering --> Predicting: Repeat or interpolate + drop stale input
  Evicting --> [*]: Session idle timeout or disconnect
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

Run this self-contained Python 3.9+ estimator to see **exact token counts, attention share, FLOPs, activation memory, Ulysses `all-to-all` traffic**, world-model KV cache size, and 3DGS memory footprints across realistic video resolutions. (All model dimensions—40 layers, `d=3072`, 6.0B DiT backbone excluding adaLN/text-encoder/VAE—and `gpu_tflops_eff` values are **illustrative**.)

```python
# Runnable on Python 3.9+: Video-DiT token, FLOP, Ulysses comm, KV, and 3DGS estimator
import math

def estimate_video_dit(
    name,
    frames,
    height,
    width,
    t_comp=4,
    s_comp=8,
    p_t=1,
    p_h=2,
    p_w=2,
    layers=40,
    hidden=3072,
    ffn_mult=4,
    steps=30,
    cfg=True,
    dtype_bytes=2,
    num_gpus=1,
    gpu_tflops_eff=350.0,  # illustrative effective BF16 TFLOPS/GPU
):
    lat_t = 1 + math.ceil((frames - 1) / t_comp)  # causal 3D VAE keeps frame 0
    lat_h = math.ceil(height / (s_comp * p_h)) * p_h
    lat_w = math.ceil(width / (s_comp * p_w)) * p_w
    tokens = math.ceil(lat_t / p_t) * (lat_h // p_h) * (lat_w // p_w)
    mlp_dim = int(hidden * ffn_mult)
    cfg_factor = 2 if cfg else 1

    linear_flops = tokens * (8 * hidden * hidden + 6 * hidden * mlp_dim)
    attn_flops = 4 * tokens * tokens * hidden
    total_tflops_job = (layers * (linear_flops + attn_flops) * cfg_factor * steps) / 1e12

    params_b = (layers * (4 * hidden * hidden + 3 * hidden * mlp_dim)) / 1e9
    tok_per_gpu = tokens / num_gpus
    act_gb = (24 * tok_per_gpu * hidden * dtype_bytes * cfg_factor) / (1024**3)
    # Ulysses transfers Q, K, V, and O once each per layer across P GPUs
    a2a_mb = ((num_gpus - 1) / num_gpus) * (4 * tok_per_gpu * hidden * dtype_bytes) / (1024**2)
    attn_share = attn_flops / (linear_flops + attn_flops)
    ideal_s = total_tflops_job / (num_gpus * gpu_tflops_eff)

    print(
        f"{name:24s} | lat={lat_t}x{lat_h}x{lat_w} | S={tokens:7,d} | "
        f"attn={attn_share*100:4.1f}% | job={total_tflops_job:9,.0f} TF | "
        f"g={num_gpus} | act/g={act_gb:5.2f}GB | a2a/L={a2a_mb:6.1f}MB | "
        f"ideal={ideal_s:6.1f}s (TC40%={ideal_s*0.6:5.1f}s)"
    )

print("=== Video-DiT Token / FLOP / Parallelism Estimator (6.0B DiT, BF16=11.2GB, illustrative) ===")
estimate_video_dit("480p 5s 16fps (30s CFG)", 81, 480, 832, num_gpus=1, steps=30)
estimate_video_dit("720p 5s 24fps (30s CFG)", 121, 720, 1280, num_gpus=4, steps=30)
estimate_video_dit("1080p 10s 24fps (naive)", 241, 1080, 1920, num_gpus=8, steps=30)
estimate_video_dit("1080p 10s (p_t=2)", 241, 1080, 1920, p_t=2, num_gpus=8, steps=30)
estimate_video_dit("1080p 10s (16xVAE,p_t=2)", 241, 1080, 1920, s_comp=16, p_t=2, num_gpus=8, steps=30)
estimate_video_dit("1080p 10s (distil 8s)", 241, 1080, 1920, s_comp=16, p_t=2, num_gpus=8, steps=8, cfg=False, gpu_tflops_eff=700.0)

lat_tokens_480p = (480 // 16) * (832 // 16)  # 30 * 52 = 1560 tokens/lat frame
window_frames = 32
kv_gb = (2 * 40 * (window_frames * lat_tokens_480p) * 3072 * 2) / (1024**3)
print(f"\nWorld-model sliding KV (480p, 32 lat frames = {window_frames*lat_tokens_480p:,} tok, 40L, d=3072, BF16): {kv_gb:.2f} GB")
for n_m in [0.5, 2.0, 5.0]:
    print(f"3DGS {n_m:.1f}M splats (SH3, 59 attrs): FP32={n_m*1e6*59*4/(1024**2):.0f} MB | FP16={n_m*1e6*59*2/(1024**2):.0f} MB")
```

Verified output from running the snippet locally:

```text
=== Video-DiT Token / FLOP / Parallelism Estimator (6.0B DiT, BF16=11.2GB, illustrative) ===
480p 5s 16fps (30s CFG)  | lat=21x60x104 | S= 32,760 | attn=57.1% | job=   55,394 TF | g=1 | act/g= 9.00GB | a2a/L=   0.0MB | ideal= 158.3s (TC40%= 95.0s)
720p 5s 24fps (30s CFG)  | lat=31x90x160 | S=111,600 | attn=82.0% | job=  448,185 TF | g=4 | act/g= 7.66GB | a2a/L= 490.4MB | ideal= 320.1s (TC40%=192.1s)
1080p 10s 24fps (naive)  | lat=61x136x240 | S=497,760 | attn=95.3% | job=7,667,652 TF | g=8 | act/g=17.09GB | a2a/L=1276.0MB | ideal=2738.4s (TC40%=1643.1s)
1080p 10s (p_t=2)        | lat=61x136x240 | S=252,960 | attn=91.1% | job=2,070,445 TF | g=8 | act/g= 8.68GB | a2a/L= 648.5MB | ideal= 739.4s (TC40%=443.7s)
1080p 10s (16xVAE,p_t=2) | lat=61x68x120 | S= 63,240 | attn=72.0% | job=  163,779 TF | g=8 | act/g= 2.17GB | a2a/L= 162.1MB | ideal=  58.5s (TC40%= 35.1s)
1080p 10s (distil 8s)    | lat=61x68x120 | S= 63,240 | attn=72.0% | job=   21,837 TF | g=8 | act/g= 1.09GB | a2a/L= 162.1MB | ideal=   3.9s (TC40%=  2.3s)

World-model sliding KV (480p, 32 lat frames = 49,920 tok, 40L, d=3072, BF16): 22.85 GB
3DGS 0.5M splats (SH3, 59 attrs): FP32=113 MB | FP16=56 MB
3DGS 2.0M splats (SH3, 59 attrs): FP32=450 MB | FP16=225 MB
3DGS 5.0M splats (SH3, 59 attrs): FP32=1125 MB | FP16=563 MB
```

What those numbers prove:

- At **naive 1080p 10s (`S=497,760`)**, **95.3% of all FLOPs are pure quadratic attention**, requiring ~45 minutes even on 8 GPUs. Nothing else matters until you shrink `S` or sparsify attention.
- Switching to a **`16×` spatial VAE + `p_t=2`** cuts tokens `~7.9×` and FLOPs **`46.8×`** (to `58.5s` ideal, `35.1s` with 40% TeaCache)—and adding **8-step CFG-free distillation** on FP8-class throughput drops pure DiT compute to `3.9s` (excluding VAE decode, text encoder, and NVLink comms).
- Notice the **padding detail**: `1080 / (8 * 2) = 67.5`, so production pipelines pad `1080` to `1088` (`lat_h = 136`), then center-crop back after VAE decode.
- A **32-latent-frame world-model sliding window** at 480p holds **22.85 GB** of BF16 KV cache *per concurrent session*—already a third of an 80 GB GPU before weights and activations.

---

## Real-World Examples / In Practice

| System / Framework | Category | Why It Matters in Production |
|---|---|---|
| **xDiT / USP** | Multi-GPU DiT serving | Combines Ulysses + Ring Attention + PipeFusion + TeaCache wrappers for HuggingFace-style video DiTs |
| **SGLang Diffusion / vLLM-Omni (ecosystems vary)** | Unified multimodal serving | Adapts scheduler abstractions and quantized kernels to DiT and omni-modal pipelines |
| **FastVideo / Sparse VideoGen** | Sparse attention & distillation | Exploits 3D block-sparse attention (windowed/spatial-temporal masks) plus step distillation to tame 100k+ tokens |
| **gsplat / Brush / WebGPU 3DGS viewers** | 3DGS rasterization | Fast CUDA training kernels and browser-side radix-sort WebGPU splat rendering with compressed `.splat` / `.ply` / SPZ formats |
| **EnCodec / DAC / Mimi-style codecs** | Neural audio codecs | Low-bitrate RVQ tokens (25–75 Hz) separating semantic generation from high-rate waveform synthesis |

**Important nuance:** Public benchmarks for video and world models shift every quarter (new sparse-attention kernels, 16×/32× temporal-spatial VAEs, and FP8/FP4 Blackwell-class hardware change exact seconds-per-clip dramatically). **Never hard-code vendor FPS or cost claims into capacity plans**—always benchmark your exact target resolution, duration, CFG ratio, and VAE tile settings on your pinned hardware pool.

### Practical Meaning for Node.js Backend Engineers

You rarely write Triton kernels in TypeScript, yet your **Node.js control plane** owns the queue routing, gang-pool placement, WebRTC session leases, and admission control that keep expensive GPUs saturated. Think of it as assigning different Postgres connection pools to OLTP vs analytics queries: mixing 2-second 480p previews and 90-second 8-GPU 1080p renders in one FIFO queue causes severe head-of-line blocking.

```typescript
// Node.js 22+ illustrative control-plane router: pool selection & token-budget admission
type JobRequest = {
  height: number;
  width: number;
  frames: number;
  mode: "preview" | "hq" | "world_live";
};

type DispatchPlan = {
  pool: "single-gpu-fast" | "node-4gpu-usp" | "node-8gpu-usp" | "pinned-webrtc-world";
  estTokens: number;
  parallelDegree: number;
  maxQueueWaitMs: number;
};

export function routeVisualJob(job: JobRequest): DispatchPlan {
  if (job.mode === "world_live") {
    return { pool: "pinned-webrtc-world", estTokens: 0, parallelDegree: 1, maxQueueWaitMs: 500 };
  }
  const sComp = job.mode === "hq" ? 16 : 8; // illustrative VAE spatial compression
  const pT = job.mode === "hq" ? 2 : 1;
  const latT = 1 + Math.ceil((job.frames - 1) / 4);
  const tokens =
    Math.ceil(latT / pT) *
    Math.ceil(job.height / (sComp * 2)) *
    Math.ceil(job.width / (sComp * 2));

  if (job.mode === "preview" || tokens <= 35_000) {
    return { pool: "single-gpu-fast", estTokens: tokens, parallelDegree: 1, maxQueueWaitMs: 15_000 };
  }
  if (tokens <= 65_000) {
    return { pool: "node-8gpu-usp", estTokens: tokens, parallelDegree: 8, maxQueueWaitMs: 180_000 };
  }
  // Reject or force downscale/tiling rather than OOMing the 8-GPU worker gang
  throw new Error(`Token budget exceeded (${tokens}); reduce duration or enable sparse/tiled pipeline`);
}
```

- **Fail fast at admission** using exact token math rather than letting a 20-second clip OOM an 8-GPU gang 40 seconds into denoising.
- **Separate pool classes**: interactive world-model WebRTC pods require pinned 1:1 GPU leases and zero batching interference, whereas async video jobs maximize throughput inside gang-scheduled `4×`/`8×` node pools.
- **Decouple auxiliary stages**: run text encoders, safety classifiers, C2PA signing, and ffmpeg muxing on separate autoscaled pools so an `8-GPU` node only computes denoising math.

---

## Trade-offs and When NOT to Use It

| Technique | Benefit | Hidden Cost / Failure | Skip When |
|---|---|---|---|
| **Ulysses seq parallel** | Simple drop-in `all-to-all`; scales well intra-node | Capped at `num_heads` (breaks on heavy GQA); saturates weak PCIe/Ethernet | Single-node latency is already under SLA, or `P > num_heads` |
| **TeaCache** | 30–50% faster denoising, zero retraining | High thresholds smear fast motion or flicker thin text/logos | Hero/final shots with rapid camera pans or small typography |
| **Step distillation (4–8 steps)** | 5–10× cheaper previews & world models | Lower prompt diversity, slightly flatter textures/lighting | Final film-grade renders where fidelity beats latency |
| **3DGS over NeRF** | 60–120 fps WebGPU rendering & explicit editing | 100s of MB raw payload; floating-splat artifacts off training views | Extreme bandwidth limits with server-side rendering available |
| **Streaming audio codec** | Sub-300 ms time-to-first-audio | Harder loudness normalization; occasional boundary clicks | Offline music tracks, podcasts, or SFX beds |

---

## Failure Modes and Debugging

- **NCCL hang/deadlock inside TeaCache + USP**: Symptom is all 8 GPUs pegged at 0% compute / 100% wait inside `all-to-all`. Cause: one rank hit the TeaCache skip branch while another rank entered attention (floating-point reduction nondeterminism). Fix: compute the cache delta on rank 0 or `all_reduce(MAX)` the boolean skip flag before branching.
- **VAE decode OOM after denoising succeeds**: Symptom is job crashes at 95% progress right after step `N`. Cause: DiT activations freed, then un-tiled 3D `conv3d` allocates multi-GB RGB feature maps. Fix: enable **spatial + temporal tiled VAE decode** and move VAE weights onto FP16/BF16 with explicit `torch.cuda.empty_cache()` or a separate VAE microservice.
- **Visible grid seams in tiled VAE output**: Cause: tile stride equals tile size without overlap feathering, or group-norm statistics differ per tile. Fix: use 15–25% overlap with linear/cosine blend ramps and global temporal stats where supported.
- **World-model "hallucination melt" after 15–30 seconds**: Cause: pure autoregressive rollout without noise augmentation, or evicting anchor frames from the KV window. Fix: retain 1–2 pinned **sink/key frames**, apply light latent noise/re-anchoring, or cap session duration with graceful scene reset checkpoints.
- **3DGS WebGPU tab crashes on mobile**: Cause: loading 3M uncompressed FP32 splats (~675 MB) plus GPU radix-sort scratch buffers exceeds mobile browser memory caps. Fix: prune low-opacity splats, quantize SH coefficients (degree 0–1 for distant LOD), and stream progressive octree chunks.

---

## Common Misconceptions

- **"If model weights fit on one GPU, you don't need multi-GPU parallelism."** Video DiTs flip the LLM rule: a 6B DiT is only 11.2 GB in BF16, yet one 1080p clip needs 100k–500k tokens of attention. Multi-GPU **sequence parallelism** buys compute parallelism and activation headroom, not weight capacity.
- **"Adding more GPUs with Ulysses scales linearly forever."** Once `P` hits `num_heads`, Ulysses cannot partition further, and crossing from NVLink (~hundreds of GB/s per GPU) to slower Ethernet/PCIe turns `all-to-all` into the dominant bottleneck.
- **"Causal 3D VAE means lower quality than image VAEs, so skip temporal compression."** Without temporal compression (`t_comp=4` or `8`), tokens multiply `4×–8×` and attention FLOPs jump `16×–64×`, pricing you out of serving altogether.
- **"3DGS replaces video models for everything."** 3DGS excels at *reconstructing and viewing* static or captured 3D scenes quickly; generating novel physics, fluid motion, and arbitrary camera actions from scratch still relies heavily on video/world models (or hybrid 4D representations).

---

## Choosing Ulysses vs Ring Attention vs PipeFusion

1. **Do all GPUs for a single video sit inside one NVLink node?**
   - Yes → Prefer **Ulysses** (lower latency overhead, clean implementation) as long as `P <= num_heads`.
   - No (spanning 2+ nodes) → Use **Hybrid USP** (Ulysses intra-node, Ring Attention inter-node) so massive `all-to-all` transposes never cross the top-of-rack switch.
2. **Is the workload interactive / single-shot lowest latency, or high-throughput async batch?**
   - Single-shot lowest latency → **Sequence parallelism (Ulysses/Ring)** splits the very first step across GPUs immediately.
   - Async batch of many steps → Consider **PipeFusion (displaced patch parallelism)**, which overlaps patch communication from step `t-1` with compute of step `t` and tolerates lower-bandwidth interconnects—at the cost of slight stale-activation error during early high-noise steps.

---

## Interview Tips

- **Lead with token math before architecture diagrams.** Writing `S = (T/4) * (H/16) * (W/16)` immediately separates candidates who built video systems from those who just scaled up an image API.
- **Name the gang-scheduling difference.** Explain why video DiT replicas look closer to MPI/Spark compute stages than stateless REST APIs—and why you decouple text encoding, VAE decode, and ffmpeg encoding out of the gang.
- **Offer a concrete latency ladder.** Show how you reach product SLAs: `16×` VAE → temporal patch `p_t=2` → sparse 3D attention → TeaCache → 4–8 step distillation for previews → USP multi-GPU for hero renders.
- **Watch for the sync gotcha.** Mention keeping TeaCache skip flags identical across ranks in sequence parallelism—instant production credibility.

---

## Exercises

1. **(Easy)** A video clip is `121` frames at `720×1280`. With a causal 3D VAE (`t_comp=4`, `s_comp=8`) and DiT patch `(p_t=1, p_h=2, p_w=2)`, compute `lat_t`, `lat_h`, `lat_w`, and total tokens `S`.
   <details><summary>Answer</summary>

   `lat_t = 1 + ceil(120 / 4) = 31`. `lat_h = 720 / 8 = 90`, `lat_w = 1280 / 8 = 160`. Patching by `(1, 2, 2)` gives `31 * 45 * 80 = 111,600` tokens.
   </details>

2. **(Medium)** Your DiT uses Grouped-Query Attention with `6` KV heads and `24` query heads, and you try running Ulysses across an `8-GPU` node. What breaks, and how do you fix it?
   <details><summary>Answer</summary>

   `6` KV heads are not divisible by `8` GPUs. Either replicate the KV heads inside each Ulysses group (`KV` heads repeated across GPUs via `repeat_interleave` or splitting groups into `P=4` Ulysses × `2` Ring), or fall back to Ring Attention which partitions sequences rather than heads.
   </details>

3. **(Medium)** An interactive world model keeps a sliding window of `48` latent frames at `1,560` tokens/frame, with `32` layers, `hidden=2048`, BF16 KV cache (no GQA). How much GPU memory does the KV cache consume per concurrent session?
   <details><summary>Answer</summary>

   Total tokens = `48 * 1,560 = 74,880`. Bytes = `2 (K+V) * 32 * 74,880 * 2,048 * 2 bytes = 19,629,342,720 bytes` ≈ **18.28 GiB** per session (before weights, frame buffers, or activations).
   </details>

4. **(Hard)** Why can running TeaCache independently on each GPU of a Ulysses-parallel job deadlock the cluster, and what minimal collective prevents it?
   <details><summary>Answer</summary>

   Floating-point reductions over different sequence shards can cause one GPU's accumulated relative L1 delta to cross threshold `tau` one step earlier than another GPU's. The rank that misses enters NCCL `all-to-all` inside attention while the rank that hits skips straight past the layer—causing an indefinite collective deadlock. Fix by running a 1-scalar `all_reduce` (or broadcasting rank 0's decision) so every rank executes the exact same branch.
   </details>

5. **(Hard)** Design a streaming delivery format for a 4M-splat 3DGS walkthrough that must open on a laptop browser over a 25 Mbps connection in under 3 seconds. What techniques do you combine?
   <details><summary>Answer</summary>

   A raw 4M FP32 SH3 cloud is ~900 MB (~288s at 25 Mbps). Combine: (1) opacity pruning and Gaussian merging to ~1.5M splats, (2) SH degree-0 base color first (`3 + 4 + 3 + 1 + 3` quantized bytes instead of 59 floats) with progressive higher-order SH loading, (3) quantized compressed formats (e.g. SPZ/chunked byte quantization reducing ~10×), and (4) **spatial octree / view-dependent LOD chunking** delivering the starting camera frustum (~5–8 MB) within ~2–3 seconds while background chunks stream via HTTP/2+ ranges.
   </details>

---

## Key Takeaways

- **Spatiotemporal token count drives everything**: `1080p 10s 24fps` hits nearly 500k tokens on an `8×` VAE, pushing pure quadratic attention past 95% of total FLOPs.
- **Shrink `S` before buying GPUs**: moving to a `16×` spatial VAE and `p_t=2` cuts FLOPs by ~47× in our worked model—dwarfing kernel-level tweaks.
- **Sequence parallelism solves compute/activation scale**, not weight size: use **Ulysses** inside NVLink nodes (bounded by head count) and **Ring/USP** across nodes.
- **TeaCache requires synchronized skip decisions** across parallel ranks, or NCCL collectives deadlock.
- **Interactive world models trade global history for fixed latency**: sliding KV windows plus pinned sink frames bound VRAM while slowing drift.
- **NeRF compresses better; 3DGS renders faster**: pick 3DGS for WebGPU/real-time viewports, paired with aggressive quantization and LOD streaming.
- **Decouple the auxiliary stages**: isolate text encoders, tiled 3D VAE decoding, audio vocoders, and NVENC muxing from expensive gang-scheduled DiT nodes.

---

## Learning Resources

### YouTube (Search Terms)
- `DeepSpeed Ulysses vs Ring Attention Unified Sequence Parallelism`
- `TeaCache video diffusion acceleration explained`
- `3D Gaussian Splatting real-time rasterization explained`
- `Interactive world models diffusion forcing causal video`

### Books & Courses
- *Diffusion Models and Flow Matching* lecture series (MIT / Stanford CS231n / modern generative modeling courses)
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj) — memory hierarchy and tiling fundamentals behind FlashAttention & 3DGS rasterizers

### Articles
- *Unified Sequence Parallelism (USP): A General Framework for Long-Context Sequence Parallelism* (paper & xDiT docs)
- *Timestep Embedding Aware Cache (TeaCache)* paper (CVPR)
- *3D Gaussian Splatting for Real-Time Radiance Field Rendering* (Kerbl et al.)
- *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (paper)

---

[Next: VLA Models & Embodied Robotics Architecture →](../02-vla-models-and-embodied-robotics-architecture/README.md) | [Back to 11 - World Models, Robotics & Specialist Blueprints Index](../README.md)
