# Case Study: Image, Video & World Model Studio

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Video, 3D & World Model Serving Systems](../01-video-3d-and-world-model-serving-systems/README.md), [04-02 - Autoscaling, Cold Starts & Multi-Region Fleets](../../04-fleet-ops-reliability-and-finops/02-autoscaling-cold-starts-and-multi-region-fleets/README.md), [06-03 - Enterprise AI Governance & Provenance Architecture](../../06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md)

---

## 1. Problem Statement & Requirements

Design a **multi-tenant creative media SaaS platform** that serves three distinct generative workloads through one unified studio UI and API: **photorealistic images**, **10-second 1080p videos**, and **low-concurrency interactive world-model sessions**. Users belong to Free, Pro, and Enterprise workspaces, upload custom **tenant LoRAs and ControlNet references**, pay via prepaid compute credits, and download watermarked, provenance-signed assets globally.

### Functional Requirements

- **Image generation**: Text-to-image, image-to-image, and ControlNet + up to 2 tenant LoRAs at 1–2 MP resolution (**2M images/day**).
- **Video generation**: Fast 480p **step-distilled preview** (4–8 steps) followed by full-quality **10-second 1080p 24 fps** render (**100k final videos/day**).
- **Interactive world models**: Live action-conditioned sessions streamed over WebRTC at 15–24 fps (up to **200 concurrent peak sessions**).
- **Trust & provenance**: Pre-generation prompt/reference checks, post-generation NSFW and copyright/likeness screening, invisible watermarking, and **C2PA Content Credentials** signing on exported assets.
- **Fair billing**: Prepaid credit holds placed *before* GPU dispatch, settled on verified delivery, and automatically refunded on system failure or preemption exhaustion.

### Non-Functional Requirements

| Workload | Latency SLA (p95) | Consistency / Reliability | Priority Tiering |
|---|---|---|---|
| **Image (fast)** | `< 4 s` end-to-end | Async webhook or SSE stream | Pro ahead of Free |
| **Video 480p preview** | `< 12 s` end-to-end | Async job; idempotent retries | Interactive UX gate before spending full credits |
| **Video 1080p HQ** | `< 3 min` (Pro), `< 15 min` (Free) | Checkpoint-resumable on **spot GPU preemption** | Weighted fair queues per tenant |
| **World-model live** | `< 66 ms` frame budget, `< 3 s` cold connect | Pinned 1:1 GPU session lease | Reserved pool (never spot) |
| **Billing ledger** | Atomic double-entry | **Zero double-charges** on retry | Strictly consistent Postgres txn |

---

## 2. Back-of-the-Envelope Estimation

In Chapter 01, we proved that naive `8×` spatial VAE + `p_t=1` 1080p 10s video eats ~45 minutes per job on 8 GPUs. Here we assume the **optimized production serving stack** (`16×` spatial VAE, `p_t=2`, sparse 3D attention + TeaCache, BF16/FP8-class throughput) yields **~60 s wall-clock on 8 GPUs = 480 GPU-seconds** per full-quality 10s 1080p video (illustrative planning inputs; exact numbers vary by model and silicon).

```python
# Runnable on Python 3.9+: Studio capacity, storage, egress, and cost-band estimator (illustrative)
import math

images_per_day = 2_000_000
videos_per_day = 100_000
world_concurrent = 200
seconds_per_day = 86_400
peak_factor = 2.5

img_gpu_sec_per_req = 1.6     # 4-8 step distilled image DiT, amortized batching
vid_gpu_sec_per_req = 480.0   # 10s 1080p HQ video (~60s wall-clock on 8 GPUs)
preview_ratio = 0.65          # 65% of video renders start with a 480p preview
preview_gpu_sec = 24.0        # single-GPU step-distilled 480p preview
utilization = 0.72            # headroom for retries, LoRA swaps, spot churn

img_avg_rps = images_per_day / seconds_per_day
vid_avg_rps = videos_per_day / seconds_per_day
img_peak_rps = img_avg_rps * peak_factor
vid_peak_rps = vid_avg_rps * peak_factor

img_gpu_hrs_day = (images_per_day * img_gpu_sec_per_req) / 3600
vid_gpu_hrs_day = (videos_per_day * vid_gpu_sec_per_req) / 3600
prev_gpu_hrs_day = (videos_per_day * preview_ratio * preview_gpu_sec) / 3600
world_gpu_hrs_day = world_concurrent * 0.45 * 24  # 45% diurnal occupancy

img_gpus_avg = img_gpu_hrs_day / 24
vid_gpus_avg = vid_gpu_hrs_day / 24
prev_gpus_avg = prev_gpu_hrs_day / 24

img_gpus_peak = (img_peak_rps * img_gpu_sec_per_req) / utilization
prev_gpus_peak = (vid_peak_rps * preview_ratio * preview_gpu_sec) / utilization
# Async HQ video absorbs 2.5x spikes in priority queues -> provision 1.25x avg
vid_gpus_fleet_8 = math.ceil(((vid_gpus_avg * 1.25) / utilization) / 8) * 8

img_avg_mb, vid_avg_mb = 0.85, 28.0  # outputs + thumbnails + preview MP4
daily_storage_tb = (images_per_day * img_avg_mb + videos_per_day * vid_avg_mb) / 1e6
cdn_egress_tb_day = daily_storage_tb * 6
cdn_origin_tb_day = daily_storage_tb * 1.25
total_gpu_hrs_day = img_gpu_hrs_day + vid_gpu_hrs_day + prev_gpu_hrs_day + world_gpu_hrs_day

print("=== Ch 03: Studio Back-of-the-Envelope Capacity (illustrative inputs) ===")
print(f"RPS: images avg={img_avg_rps:.1f} peak={img_peak_rps:.1f} | videos avg={vid_avg_rps:.2f} peak={vid_peak_rps:.2f}")
print(f"GPU-hrs/day: img={img_gpu_hrs_day:,.0f} | preview={prev_gpu_hrs_day:,.0f} | video={vid_gpu_hrs_day:,.0f} | world={world_gpu_hrs_day:,.0f} | TOTAL={total_gpu_hrs_day:,.0f}")
print(f"Avg GPUs: img={img_gpus_avg:.0f}, preview={prev_gpus_avg:.0f}, video={vid_gpus_avg:.0f}")
print(f"Fleet sizing (u={utilization}): img_peak={math.ceil(img_gpus_peak)}, prev_peak={math.ceil(prev_gpus_peak)}, video_8gpu_aligned={vid_gpus_fleet_8} ({vid_gpus_fleet_8//8} nodes), world_peak={world_concurrent}")
print(f"Total peak-provisioned GPUs: {math.ceil(img_gpus_peak) + math.ceil(prev_gpus_peak) + vid_gpus_fleet_8 + world_concurrent}")
print(f"Storage: {daily_storage_tb:.2f} TB/day ({daily_storage_tb*30:.1f} TB/mo) | CDN egress (6x): {cdn_egress_tb_day:.1f} TB/day | Origin: {cdn_origin_tb_day:.2f} TB/day")
print(f"Unit GPU-hrs: 1k images={img_gpu_sec_per_req*1000/3600:.2f} GPU-h | 1 video={vid_gpu_sec_per_req/3600:.3f} GPU-h | Video share of compute={vid_gpu_hrs_day/total_gpu_hrs_day*100:.1f}%")
print(f"Illustrative daily GPU spend (@$2.20-$3.50/GPU-h): ${total_gpu_hrs_day*2.20:,.0f} - ${total_gpu_hrs_day*3.50:,.0f}/day (varies)")
```

Verified output:

```text
=== Ch 03: Studio Back-of-the-Envelope Capacity (illustrative inputs) ===
RPS: images avg=23.1 peak=57.9 | videos avg=1.16 peak=2.89
GPU-hrs/day: img=889 | preview=433 | video=13,333 | world=2,160 | TOTAL=16,816
Avg GPUs: img=37, preview=18, video=556
Fleet sizing (u=0.72): img_peak=129, prev_peak=63, video_8gpu_aligned=968 (121 nodes), world_peak=200
Total peak-provisioned GPUs: 1360
Storage: 4.50 TB/day (135.0 TB/mo) | CDN egress (6x): 27.0 TB/day | Origin: 5.62 TB/day
Unit GPU-hrs: 1k images=0.44 GPU-h | 1 video=0.133 GPU-h | Video share of compute=79.3%
Illustrative daily GPU spend (@$2.20-$3.50/GPU-h): $36,994 - $58,854/day (varies)
```

Notice the **economic dominance**: 100k videos consume **79.3% of all GPU compute**—**15× more than 2M images**! That single ratio dictates the whole architecture: gate expensive 1080p renders behind cheap **480p previews** (`433 GPU-h/day`, just 2.6% of total compute), run async HQ video heavily on **preemptible/spot 8-GPU nodes** with step checkpointing, and aggressively price credits around GPU-seconds rather than "per prompt."

---

## 3. Interface / API Design

All generation endpoints are **asynchronous and idempotent** via `Idempotency-Key` headers (avoiding accidental double-renders when a browser retries over flaky Wi-Fi).

```http
POST /v1/jobs/video
Idempotency-Key: 9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d
Authorization: Bearer <tenant-jwt>
Content-Type: application/json

{
  "mode": "preview",                  // "preview" (480p fast) | "hq" (1080p 10s)
  "prompt": "Slow drone orbit over rain-soaked cedar cabin at dusk",
  "duration_sec": 10,
  "resolution": "1920x1080",
  "lora_refs": [{ "id": "lora_8842", "scale": 0.75 }],
  "control_asset_id": "ast_img_019",
  "webhook_url": "https://api.customer.com/hooks/studio"
}
```

- `202 Accepted` returns `{ job_id, status: "queued", credit_hold: 180, est_wait_sec: 45, stream_url }`.
- `GET /v1/jobs/:job_id` returns state (`queued -> moderating_in -> rendering -> decoding -> signing -> moderation_out -> ready | failed | policy_blocked`), denoising step progress, signed CDN URL (short TTL for private tenants), and C2PA manifest verification hash.
- `POST /v1/world/sessions` reserves a dedicated GPU pod via lease token and returns WebRTC SDP signaling info (`wss://world-edge/sig/:session_id`), failing with `429 Retry-After` when the reserved pool is full instead of degrading live sessions.

---

## 4. Data Model

Split **transactional money/state (PostgreSQL)**, **fast priority scheduling + hot caches (Redis)**, and **large binary blobs + checkpoints (S3-compatible Object Storage)**.

```mermaid
erDiagram
  TENANTS ||--o{ JOBS : submits
  TENANTS ||--o{ LORAS : owns
  TENANTS ||--o{ CREDIT_LEDGER : tracks
  JOBS ||--o{ ASSETS : produces
  JOBS ||--o{ CREDIT_LEDGER : reserves_or_settles
  JOBS ||--o{ CHECKPOINTS : resumes_from

  TENANTS {
    uuid id PK
    text tier "free | pro | enterprise"
    int max_concurrent_hq
    bigint balance_credits
  }
  JOBS {
    uuid id PK
    uuid tenant_id FK
    text idempotency_key UK
    text workload "image | video_preview | video_hq"
    text status
    int step_completed
    int credits_held
    timestamptz created_at
  }
  CREDIT_LEDGER {
    uuid id PK
    uuid tenant_id FK
    uuid job_id FK
    text entry_type "hold | capture | refund | topup"
    bigint delta_credits
    timestamptz created_at
  }
  LORAS {
    uuid id PK
    uuid tenant_id FK
    text s3_uri
    text base_model_ver
    int size_mb
  }
  CHECKPOINTS {
    uuid id PK
    uuid job_id FK
    int step_idx
    text s3_latent_uri
    text sha256
  }
  ASSETS {
    uuid id PK
    uuid job_id FK
    text cdn_key
    text c2pa_manifest_sha256
    text wm_payload_id
    text moderation_status
  }
```

![Diagram 1](./images/diagram-1.svg)


Every credit operation appends an **immutable ledger entry** inside a Postgres transaction (`SELECT ... FOR UPDATE` on tenant balance row or optimistic version guard), preventing negative balances under parallel submissions.

---

## 5. High-Level Architecture

```mermaid
flowchart LR
  C["Studio UI / API Clients"] --> GW["Node.js API Gateway (Auth, Idempotency, Rate Limits)"]
  GW --> PG["Postgres (Jobs + Double-Entry Credit Ledger)"]
  GW --> MOD_IN["Pre-Moderation (Text + Ref Image Classifiers)"]
  MOD_IN --> Q["Priority Queues (Free / Pro / Ent Weighted Fair)"]

  Q --> TE["Text Encoder Pool (Single-GPU Batched)"]
  TE --> IMG["Image DiT Pool (Fast 4-8 Step + LoRA Cache)"]
  TE --> PREV["Video Preview Pool (480p Distilled)"]
  TE --> HQ["Video HQ Pool (8-GPU USP Spot + Reserved)"]

  HQ <-->|"Checkpoint latents"| S3CK["S3 Checkpoint Bucket"]
  IMG --> POST["Post-Pipeline: Tiled VAE + NVENC + Watermark + C2PA + Out-Moderation"]
  PREV --> POST
  HQ --> POST
  POST --> S3["Object Storage (Assets + Manifests)"]
  S3 --> CDN["Multi-Region CDN (Signed URLs)"]

  C <-->|"WebRTC Media"| SIG["World Signaling + Lease Broker"]
  SIG <--> WPOOL["Dedicated World-Model GPUs (No Spot)"]
```

![Diagram 2](./images/diagram-2.svg)


Notice the strict **blast-radius isolation**: Free-tier bursts saturate the Free queue without touching Pro SLAs, spot preemptions only affect checkpoint-capable async pools (never WebRTC world sessions), and text encoders, safety classifiers, and C2PA signing scale on cheap CPU/small-GPU pools rather than stalling 8-GPU nodes.

---

## 6. Deep Dive into Core Components

### Weighted Fair Priority Queues (Free vs Pro vs Enterprise)

Simple FIFO starves paying users during viral signups; naive strict priority starves Free users completely during peak hours. Use **weighted fair queuing (WFQ)** across Redis/BullMQ or NATS/Kafka partitions (e.g. `Enterprise:Pro:Free = 6:3:1` dispatch ratio) plus **per-tenant concurrency caps** so one Pro customer submitting 500 batch jobs cannot starve 499 other Pro customers.

### Dynamic Tenant LoRA & ControlNet Caching

Loading a 300 MB–1.2 GB LoRA adapter cold from S3 takes 1–3 seconds per request—catastrophic for 1.6 GPU-s image jobs. Use a **3-tier cache** plus **affinity routing**:

1. **Consistent-hash routing**: Hash `lora_id` onto a small sticky subset of workers (with overflow to hot neighbors if queue depth exceeds threshold) so the same tenant's requests land on warm GPUs.
2. **GPU HBM LRU cache**: Keep top hot adapters pinned directly in pinned device memory (e.g. 8–16 GB budget per image GPU holding 20–50 LoRAs), swapping weights via fused LoRA kernels without reloading the base DiT.
3. **Node NVMe + S3 backing**: Misses pull from local NVMe RAID (~3–6 GB/s) before falling back to same-region S3.

### Spot-GPU Preemption Checkpoint-Resume

At `$37k–$59k/day`, running 968 HQ video GPUs 100% on-demand destroys gross margin. Keep **~30% base reserved** for guaranteed Pro SLAs and run **~70% on preemptible/spot 8-GPU nodes**. When cloud metadata signals a **30–120 s termination warning**, the coordinator snapshots only the **compact denoised latent tensor `x_t`**, RNG state, scheduler step `t`, and job metadata (~25–80 MB in BF16—*tiny* compared to raw video!) into same-region S3, releases the lease, and re-enqueues the job at **head-of-line elevated priority** with `resume_from_step = t`.

```typescript
// Node.js 22+ illustrative double-entry credit hold + spot checkpoint-resume state logic
export interface LedgerStore {
  txn<T>(fn: (tx: Tx) => Promise<T>): Promise<T>;
}
interface Tx {
  getBalance(tenantId: string): Promise<number>; // locked FOR UPDATE in Postgres
  insertLedger(row: { tenantId: string; jobId: string; type: string; delta: number }): Promise<void>;
  updateJob(jobId: string, patch: Record<string, unknown>): Promise<void>;
}

export async function placeCreditHold(store: LedgerStore, tenantId: string, jobId: string, cost: number) {
  return store.txn(async (tx) => {
    const balance = await tx.getBalance(tenantId);
    if (balance < cost) throw new Error("insufficient_credits");
    await tx.insertLedger({ tenantId, jobId, type: "hold", delta: -cost });
    await tx.updateJob(jobId, { status: "queued", credits_held: cost });
    return { held: cost, remaining: balance - cost };
  });
}

export async function handleSpotPreemption(
  store: LedgerStore,
  jobId: string,
  stepCompleted: number,
  checkpointUri: string,
  attempt: number
) {
  const maxAttempts = 4;
  if (attempt >= maxAttempts) {
    // Refund full credit hold on platform exhaustion (never penalize user for spot loss)
    return store.txn(async (tx) => {
      await tx.updateJob(jobId, { status: "failed_refunded" });
      return "refund_and_alert";
    });
  }
  await store.txn(async (tx) => {
    await tx.updateJob(jobId, { status: "requeued_resume", step_completed: stepCompleted, checkpoint_uri: checkpointUri });
  });
  return "requeue_head_of_line";
}
```

- **Refund on system exhaustion, charge on policy block?**: Decide policy explicitly up front—typically refund on *platform/spot failure*, hold/refund or partial charge on *post-gen NSFW hit* depending on whether abuse is detected (avoid letting abusers burn free GPU compute repeatedly with flagged prompts!).
- **Periodic micro-checkpoints**: Snapshot every 5–10 steps (async background CPU copy + S3 upload) so even *sudden* unwarned hardware crashes lose at most ~10 seconds of denoising.

### Moderation, Watermarking, and C2PA Provenance

1. **Pre-generation gate** (`< 50 ms`): Prompt text classifier, CSAM/extreme-harm hard block, known-IP/celebrity-likeness blocklist, and perceptual hash check on uploaded reference images—cheap insurance before lighting up 8 GPUs.
2. **Post-generation gate**: Frame-sampled NSFW/violence classifier (e.g. 1 fps + scene-change keyframes) and audio check before releasing the asset CDN link. Note: never publish the raw S3 URL to the client until `moderation_status === "approved"`.
3. **Invisible watermarking + C2PA Content Credentials**: Embed a robust frequency-domain/neural watermark resilient to JPEG/H.264 recompression inside the final RGB decode pass, then sign a **C2PA JUMBF manifest** (binding model version hash, generation timestamp, tenant disclosure policy, and HSM-backed signing key) right inside the MP4/PNG/WebP container. Remember: **C2PA proves provenance until metadata is stripped** by social platforms; the **invisible watermark** acts as the surviving secondary signal.

### S3 + CDN Asset Delivery

- Write final assets to a **private origin bucket** partitioned by date/tenant prefix with content-addressed SHA-256 keys (`assets/sha256/...`) to deduplicate identical re-exports.
- Serve through a **multi-region CDN with signed URLs/cookies** (`Cache-Control: immutable, max-age=31536000` for approved immutable renders) and automatic lifecycle rules: keep raw preview clips 7 days, hot HQ videos 90 days in standard tier, then transition to Infrequent Access / Archive.

---

## 7. Scaling

- **GPU-hour queue-depth autoscaling**: Standard CPU-based Kubernetes HPA fails completely on GPU workers (GPUs stay at 99% while the queue grows silently). Scale each pool using **estimated GPU-seconds of queued work** (`queue_backlog_gpu_sec / target_wait_sec`).
- **Cold-start mitigation**: Container images + 15–30 GB model weights take 2–8 minutes to pull cold. Use **baked AMIs / regional NVMe snapshots / peer-to-peer weight streaming** (e.g. Dragonfly/overlayfs lazy fetch) and keep warm standby buffers scaled to diurnal curve predictions rather than reacting only after spikes hit.
- **Multi-region strategy**: Terminate API Gateway, WebRTC world signaling, and CDN edges globally; **pin async HQ video training/inference pools to 2–3 GPU-rich regions** where spot capacity and InfiniBand/NVLink clusters exist, replicating finished assets lazily via CDN origin shield.
- **World-model scaling**: Horizontal pod scaling of pinned 1-GPU sessions with admission shedding when pool occupancy exceeds `90%` (reserving `10%` headroom for seamless reconnects after client network flaps).

---

## 8. Edge Cases & Failures

```mermaid
stateDiagram-v2
  [*] --> Queued
  Queued --> PreModBlocked: Prompt/Ref unsafe
  Queued --> Rendering: Worker claims lease
  Rendering --> Checkpointing: Spot termination notice
  Checkpointing --> Queued: Saved latent + head-of-line retry
  Rendering --> Rendering: OOM/crash -> recover last periodic latent
  Rendering --> PostPipeline: Denoising complete
  PostPipeline --> PostModBlocked: Generated frame flagged
  PostPipeline --> Ready: Watermark + C2PA + S3 verified
  Queued --> FailedRefunded: Max attempts exceeded
  PreModBlocked --> [*]
  PostModBlocked --> [*]
  Ready --> [*]
  FailedRefunded --> [*]
```

![Diagram 3](./images/diagram-3.svg)


- **Lost webhook or duplicate client retry**: `Idempotency-Key` returns the existing `job_id` without charging twice; webhooks use signed HMAC payloads with exponential retry + dead-letter replay button in the studio UI.
- **Poison-pill tenant LoRA**: A corrupted or mismatched-rank safetensors file crashes workers repeatedly. Sandbox LoRA loading (validate tensor keys/dtypes/shapes + safetensors header only—never `pickle`/`.ckpt`!) during upload ingestion before allowing queue dispatch.
- **Hotspot tenant saturating LoRA cache**: One enterprise account running 50 LoRAs evicts everyone else's adapters. Partition cache quotas (e.g. max 20% HBM per tenant) or route that tenant onto a dedicated burst slice.
- **Abusive free-tier post-mod spam**: Attackers craft obfuscated prompts that slip past pre-mod and intentionally waste GPU-seconds on blocked outputs. Enforce **strike-based GPU-second throttling** per account/IP/payment fingerprint even when credits are refunded.
- **C2PA signing HSM slowdown**: Never call a remote HSM synchronously inside an 8-GPU video worker! Hand off finished MP4s to a stateless CPU/KMS signing queue using short-lived delegated signing certs.

---

## 9. Monitoring & Alerting

| Signal | Threshold / Alert | Why It Matters |
|---|---|---|
| `queue_wait_gpu_sec{tier="pro"}` | `> 180 s` sustained 5 min | Pro SLA breach imminent; trigger spot/on-demand burst |
| `spot_preemption_rate_10m` | `> 25%` of HQ fleet | Risk of resume thrashing; shift weight to backup AZ/instance family |
| `lora_cache_hit_ratio` | `< 75%` on image pool | Affinity router misaligned or HBM cache undersized; latency spike |
| `ledger_hold_orphan_count` | `> 0` older than 30 min | Stuck job holding customer credits without settlement or refund |
| `c2pa_sign_failure_rate` | `> 0.1%` | Compliance break; block public export rather than silently shipping unsigned files |
| `world_frame_miss_pct` | `> 5%` frames `> 66 ms` | Playability collapse; stop admitting new sessions on degraded host |

Track **GPU-seconds per dollar of revenue** segmented by Free vs Pro vs Enterprise—the single most vital FinOps metric for generative media SaaS.

---

## 10. Technology Choices

| Layer | Recommended Choice | Rejected Alternative & Why |
|---|---|---|
| **Control Plane / API** | TypeScript / Node.js 22+ (Fastify/Hono) | Python sync workers — worse I/O multiplexing for thousands of SSE/webhook/ledger ops |
| **Queue / Fair Scheduling** | Redis Streams / BullMQ or NATS JetStream + WFQ | Single Postgres `SKIP LOCKED` table — chokes on priority weights + telemetry at peak |
| **Money / Job State** | PostgreSQL (double-entry ledger) | Eventually consistent NoSQL — unacceptable race conditions on credit holds |
| **Video DiT Serving** | Multi-GPU PyTorch/xDiT (USP + TeaCache + FP8) | Single-GPU replicas — cannot hit `< 60 s` SLA at 1080p 10s |
| **LoRA Storage** | `safetensors` only + NVMe LRU + HBM pinned cache | Arbitrary PyTorch `.pt`/pickle — RCE security vulnerability on untrusted uploads |
| **Provenance** | C2PA JUMBF + robust invisible watermark | Visible corner badge alone — trivial to crop out |

---

## 11. Interview Tips

- **Start with the `15×` cost asymmetry**: stating immediately that 100k videos consume ~79% of compute while 2M images consume ~5% anchors every architectural choice (previews, spot nodes, credit pricing).
- **Trace the exact spot preemption flow**: checkpoint the compact *latent* `x_t` (tens of MB), *not* raw RGB frames, upload asynchronously, re-enqueue at head of line, refund credits on exhausted retries.
- **Address security & provenance natively**: `safetensors`-only ingestion (anti-pickle RCE), pre- AND post-moderation gates, C2PA signing off the GPU path, and never returning raw unsigned/unmoderated S3 links.
- **Respect the interactive/batch split**: explain why WebRTC world-model sessions live on a reserved, non-spot, non-batched pool with strict `429` admission control.

---

## Key Takeaways

- **Video dominates studio economics**: in our illustrative sizing (`2M` images + `100k` 10s 1080p videos + `200` live world sessions = **16,816 GPU-hrs/day**), HQ video accounts for **79.3%** of all compute.
- **Preview-first UX is a FinOps superpower**: spending 2.6% of total compute on fast 480p step-distilled previews saves enormous wasted HQ renders.
- **Spot fleets need compact latent checkpoints**: saving `x_t` + RNG + step index lets preemptible 8-GPU nodes absorb interruptions with minimal wasted work.
- **3-tier LoRA caching + consistent-hash routing** prevents S3 cold-load latency from blowing up fast image SLAs; enforce `safetensors` validation to stop pickle RCE.
- **Double-entry credit ledgers in Postgres** protect revenue and user trust across retries, spot losses, and moderation blocks.
- **Separate GPU-heavy pools from ancillary stages**: text encoding, moderation, watermarking, C2PA signing, and ffmpeg muxing scale cheaply outside the 8-GPU DiT gang.

---

## Learning Resources

### YouTube (Search Terms)
- `Multi-tenant LoRA serving S-LoRA Punica architecture`
- `C2PA Content Credentials technical overview JUMBF signing`
- `Spot GPU preemption checkpoint resume ML infrastructure`
- `WebRTC interactive cloud gaming video streaming architecture`

### Books & Courses
- *Designing Data-Intensive Applications* (Kleppmann) — double-entry ledgers, idempotency, weighted queues, and consistent hashing
- *System Design Interview — An Insider's Guide Vol. 2* (Xu) — distributed job queues, CDN delivery, and payment ledger patterns

### Articles
- *C2PA Technical Specification* (Coalition for Content Provenance and Authenticity docs)
- *Safetensors Security & Zero-Copy Loading Design* (Hugging Face docs)
- *S-LoRA: Serving Thousands of Concurrent LoRA Adapters* (paper)

---

[← Previous: VLA Models & Embodied Robotics Architecture](../02-vla-models-and-embodied-robotics-architecture/README.md) | [Next: Case Study: Embodied Robotics VLA Platform →](../04-case-study-embodied-robotics-vla-platform/README.md) | [Back to 11 - World Models, Robotics & Specialist Blueprints Index](../README.md)
