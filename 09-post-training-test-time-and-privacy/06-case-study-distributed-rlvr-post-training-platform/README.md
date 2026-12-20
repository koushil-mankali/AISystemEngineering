# Case Study: Distributed RLVR Post-Training Platform

> **Track:** P1 — Staff Depth | **Estimated Time:** 2 hrs | **Difficulty:** Advanced
> **Prerequisites:** [02 - Reasoning Post-Training: GRPO & RLVR Systems](../02-reasoning-post-training-grpo-and-rlvr-systems/README.md), [04-01 - GPU Cluster Orchestration & Scheduling](../../04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md), [05-02 - Durable Execution & Sandbox Isolation Internals](../../05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md), [08-03 - Lakehouse, Lineage & Dataset Versioning](../../08-silicon-numerics-and-data-foundations/03-lakehouse-lineage-and-dataset-versioning/README.md)

---

## 1. Problem Statement & Requirements

Your company runs an internal post-training platform turning **32B dense** and **120B MoE (12B active)** open-weight base checkpoints into coding, math, and tool-use reasoning models via **GRPO / DAPO** with **Reinforcement Learning with Verifiable Rewards (RLVR)**. Earlier prototypes ran colocated sleep/wake training on 64 GPUs; now 32k-token chain-of-thought rollouts stall entire jobs behind 1% stragglers, untrusted generated code escapes weak Docker containers, and researchers cannot reproduce winning checkpoints.

### Functional Requirements
- Support multi-node **disaggregated rollout generation** (vLLM/SGLang) and **distributed policy optimization** (FSDP2 / Megatron-Core) across **256–512 GPUs**.
- Execute **untrusted code, test suites, math graders, and tool-use harnesses** in a **2,000-vCPU Firecracker microVM verifier farm** with deterministic pass/fail and shaped rewards.
- Run **asynchronous GRPO / DAPO** with partial-rollout preemption, bounded off-policy staleness, and **fast NCCL/RDMA weight sync**.
- Gate candidate checkpoints through an **anti-hack held-out evaluation suite** before promotion.
- Guarantee **full reproducibility**: every step links exact code SHA, prompt snapshot, rollout IDs, verifier image digest, RNG seed, and weight digest in LakeFS/Apache Iceberg.

### Non-Functional Requirements
- **Utilization:** Sustain >= 65%-75% GPU busy ratio despite heavy-tailed 32k-token rollouts.
- **Weight-sync pause:** Complete trainer-to-rollout weight sync in `< 5 s` (no S3 round-trip on the hot path).
- **Sandbox isolation:** Zero host/network egress, `< 100 ms` microVM snapshot restore, strict CPU/RAM/wall-clock caps.
- **Fault tolerance:** Survive single-node GPU XID crashes losing `< 1` trainer step of progress.
- **Scale envelope:** 512x 80 GB HBM3-class GPUs (400 Gbps/GPU RDMA fabric; note larger HBM3e/Blackwell GPUs shift TP/replica counts cleanly) + 21 bare-metal 96-vCPU/256 GB verifier hosts (`2,016` vCPUs).

### Out of Scope
- Base model pre-training (5D parallelism is Section 10).
- Customer-facing online inference serving (Section 01).
- Human preference labeling UI (covered in Chapter 01 of this section).

---

## 2. Back-of-the-Envelope Estimation

All hardware throughput and $/GPU-hr values below are **illustrative placeholder inputs** (actual numbers vary by kernel version, RoCE/IB topology, and vendor pricing as of December 2026). Let's run the sizing script directly:

```python
# Runnable on Python 3.9+: Sizing for 32B dense & 120B MoE (12B active) on 512x 80GB GPUs
P, G, avg_gen, prompt_len = 256, 16, 6000, 1000
rollouts_per_step = P * G
gen_tok_step = rollouts_per_step * avg_gen
total_tok_step = rollouts_per_step * (prompt_len + avg_gen)

def kv_bytes_per_tok(layers, kv_heads, head_dim, elem_bytes=2):
    return 2 * layers * kv_heads * head_dim * elem_bytes

print(f"Rollouts/step: {rollouts_per_step} | Gen tok: {gen_tok_step/1e6:.2f}M | Train tok: {total_tok_step/1e6:.2f}M")

models = [
    ("32B dense", 32, 32, 64, 8, 128, 4, 384, 128, 1200, 0.40, 1.0),
    ("120B MoE (3:1 split)", 120, 12, 80, 8, 128, 8, 384, 128, 1800, 0.35, 1.3),
    ("120B MoE (7:1 split)", 120, 12, 80, 8, 128, 8, 448, 64, 1800, 0.35, 1.3),
]
for name, tot_b, act_b, L, kv_h, hd, tp, r_gpu, t_gpu, tps_rep, mfu, comm in models:
    w_gb = tot_b * 2
    kv_tok = kv_bytes_per_tok(L, kv_h, hd, 2)
    usable_kv = tp * 80 * 0.90 - w_gb
    max_32k = int(usable_kv * 1e9 / (kv_tok * 32768))
    roll_s = gen_tok_step / ((r_gpu // tp) * tps_rep)
    static_per_gpu = (tot_b * 16) / t_gpu # BF16 w+g + FP32 master/m/v = 16 B/param
    flops = 8 * act_b * 1e9 * total_tok_step * comm
    train_s = flops / (t_gpu * 989e12 * mfu)
    print(f"{name:22s} | KV/rep@32k={max_32k:2d} | Roll={roll_s:5.1f}s | Train={train_s:5.1f}s | Ratio={roll_s/train_s:.2f} | Static={static_per_gpu:4.1f}GB/GPU")

for label, gb in [("32B BF16", 64), ("32B FP8", 32), ("120B BF16", 240), ("120B FP8", 120)]:
    print(f"Sync {label:9s} ({gb:3d} GB): RDMA@200GB/s={gb/200:.2f}s | S3@10GB/s+30s={30+gb/10:.1f}s")
```

Actual verified output (using the exact same formulas from our cluster sizing check):

```text
Rollouts/step: 4096 | Gen tok: 24.58M | Train tok: 28.67M
32B dense              | KV/rep@32k=26 | Roll=213.3s | Train=145.0s | Ratio=1.47 | Static= 4.0GB/GPU
120B MoE (3:1 split)   | KV/rep@32k=31 | Roll=284.4s | Train= 80.8s | Ratio=3.52 | Static=15.0GB/GPU
120B MoE (7:1 split)   | KV/rep@32k=31 | Roll=243.8s | Train=161.5s | Ratio=1.51 | Static=30.0GB/GPU
Sync 32B BF16  ( 64 GB): RDMA@200GB/s=0.32s | S3@10GB/s+30s=36.4s
Sync 32B FP8   ( 32 GB): RDMA@200GB/s=0.16s | S3@10GB/s+30s=33.2s
Sync 120B BF16 (240 GB): RDMA@200GB/s=1.20s | S3@10GB/s+30s=54.0s
Sync 120B FP8  (120 GB): RDMA@200GB/s=0.60s | S3@10GB/s+30s=42.0s
```

Key architectural conclusions straight from the arithmetic:
- **KV cache headroom:** 32B dense (`TP=4`, `256 KiB/tok` -> `8.59 GB` per 32k seq) leaves `224 GB` usable KV (`~26` concurrent 32k sequences, `~142` at 6k mean). 120B MoE (`TP=8`, `320 KiB/tok` -> `10.74 GB` per 32k seq) leaves `336 GB` (`~31` at 32k, `~170` at 6k).
- **Sparse MoE shifts your GPU split dramatically:** At 3:1 (384 rollout : 128 trainer), 120B MoE's trainer finishes 3.5x faster than rollouts because training FLOPs scale with **12B active** params! Moving to **7:1 (448 rollout : 64 trainer)** balances the pipeline (`ratio = 1.51`) while keeping FSDP/Megatron static state at `30.0 GB/GPU` — still fitting inside 80 GB HBM3 with activation checkpointing.
- **Verifier sizing:** `4,096` rollouts × `70%` code-execution tasks = `2,867` verifications/step. With 2 vCPU / 1.5 GB RAM per Firecracker microVM, `2,016` vCPUs yield **1,000 concurrent sandboxes** (`48` VMs/host, `~72 GB` RAM used per 256 GB host). At `4 s` mean exec (restore `50 ms` + tests `3.95 s`), peak drain cap is **`250 req/s`** — draining an entire burst in `11.5 s` while steady async arrival averages only `13.4 req/s`.
- **Daily budget & throughput (placeholder):** At `~240 s/step` async (`360` steps/day), the 32B run produces **8.85B generated tokens/day** (~`10-15 TB/day` of cold trajectory Parquet only if unpruned — compress Zstd). At an illustrative **$2.50/GPU-hr placeholder**, 512 GPUs cost **`$30,720/day`**, so eliminating a 25% straggler bubble saves **~$7,680/day**.

---

## 3. Interface / API Design

Use **TypeScript/JSON (REST)** for the low-QPS control plane (run submissions, eval gates, registry commits) and **gRPC / binary streaming** for high-QPS rollout↔verifier↔trainer traffic. Every mutating RPC carries an `idempotency_key` and monotonic `policy_version`.

```typescript
// Control-plane & Verifier RPC contracts (TypeScript 5+ / Node.js 22+)
export interface SubmitRunRequest {
  runId: string;                     // idempotency key
  baseCheckpointUri: string;         // lakefs://models/qwen-like-32b@rev12
  datasetSnapshot: string;           // iceberg://rlvr.prompts/snap_90412
  algorithm: "grpo" | "dapo" | "rloo";
  topology: { rolloutGpus: number; trainerGpus: number; tp: number; maxSeqLen: 32768 };
  stalenessMaxDeltaV: number;        // e.g., 2 (drop older trajectories)
  groupSize: number;                 // e.g., 16 (oversample to 20 for zero-var drop)
  verifierProfileId: string;         // pinned Firecracker rootfs SHA-256
  evalGateSuiteId: string;           // hidden anti-hack benchmark ID
}

export interface VerifyTaskRequest {
  idempotencyKey: string;            // `${runId}:${promptId}:${sampleIdx}:${attempt}`
  taskKind: "pytest" | "math_sympy" | "lean4" | "tool_trace";
  candidatePatchOrAnswer: string;
  testBundleDigest: string;          // immutable CAS hash (never writable by VM!)
  timeoutMs: number;                 // hard wall-clock cap, e.g. 15000
  policyVersion: number;
}

export interface VerifyTaskResponse {
  status: "PASS" | "FAIL" | "TIMEOUT" | "OOM" | "SANDBOX_ERROR";
  reward: number;                    // clipped to [-1.0, 1.0]
  testsPassed: number;
  testsTotal: number;
  hackFlags: Array<"test_tamper" | "empty_diff" | "loop_limit" | "format_exploit">;
  execMs: number;
  cacheHit: boolean;
}

export interface WeightSyncCommit {
  runId: string;
  policyVersion: number;             // fencing token; monotonic
  weightDigestSha256: string;
  quantFormat: "bf16" | "fp8_e4m3";
  ncclBroadcastGroupId: string;
  logprobSanityMae: number;          // |log pi_train - log pi_rollout| probe
}
```

- **Read-only test bundle:** `testBundleDigest` is mounted *outside* the patchable repo directory inside Firecracker so generated code cannot overwrite unit tests.
- **`SANDBOX_ERROR` ≠ `FAIL`:** Infrastructure timeouts or host crashes never emit negative RL reward — they retry once and drop cleanly so the policy never learns to dodge flaky tests.
- **Weight-sync fencing:** Rollout engines ignore any `WeightSyncCommit` with `policyVersion <= currentVersion` to eliminate split-brain regressions.

---

## 4. Data Model

Split state across **three storage tiers** matching access patterns: PostgreSQL for transactional run state and fencing tokens, Redis for ephemeral rollout/verifier coordination, and **LakeFS + Apache Iceberg** for reproducible trajectory Parquet datasets and weight-lineage manifests.

```mermaid
erDiagram
    RL_RUN ||--o{ POLICY_STEP : produces
    POLICY_STEP ||--o{ TRAJECTORY_GROUP : consumes
    TRAJECTORY_GROUP ||--o{ ROLLOUT_SAMPLE : contains
    ROLLOUT_SAMPLE ||--o| VERIFIER_RESULT : graded_by
    POLICY_STEP ||--o| EVAL_GATE_RESULT : checked_by

    RL_RUN {
        text run_id PK
        text git_sha
        text lakefs_branch
        text base_weight_sha256
        text status
        bigint current_policy_v
    }
    POLICY_STEP {
        text run_id FK
        bigint policy_v PK
        text iceberg_snapshot_id
        text weight_digest
        double kl_div
        double moe_router_cv
        timestamptz committed_at
    }
    TRAJECTORY_GROUP {
        text group_id PK
        text prompt_id
        bigint gen_policy_v
        double reward_std
        boolean dropped_zero_var
    }
    ROLLOUT_SAMPLE {
        text sample_id PK
        text group_id FK
        int tokens_generated
        boolean preempted_partial
        text zstd_blob_uri
        double rollout_logprob_mean
    }
    VERIFIER_RESULT {
        text sample_id PK
        text idempotency_key UK
        text status
        double reward
        text hack_flags_json
        int exec_ms
    }
    EVAL_GATE_RESULT {
        text run_id FK
        bigint policy_v
        double heldout_pass_at_1
        double reward_gap
        text verdict
    }
```

![Diagram 1](./images/diagram-1.svg)


Core PostgreSQL DDL excerpt (control plane):

```sql
-- Control-plane lineage & fencing schema (PostgreSQL 16+)
CREATE TABLE policy_steps (
  run_id               TEXT NOT NULL,
  policy_v             BIGINT NOT NULL,
  iceberg_snapshot_id  TEXT NOT NULL,
  dataset_commit_sha   TEXT NOT NULL,
  weight_digest        TEXT NOT NULL,
  logprob_mae          DOUBLE PRECISION NOT NULL,
  kl_div               DOUBLE PRECISION NOT NULL,
  moe_router_cv        DOUBLE PRECISION,
  eval_verdict         TEXT CHECK (eval_verdict IN ('PENDING','PASS','HOLD','FAIL')),
  committed_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, policy_v)
);

CREATE TABLE verifier_cache (
  patch_test_sha256    TEXT PRIMARY KEY, -- hash(canonical_patch + test_bundle_digest + image_sha)
  status               TEXT NOT NULL,
  reward               DOUBLE PRECISION NOT NULL,
  hack_flags           JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

- Notice **`verifier_cache`** keys on `hash(canonical_patch + test_bundle_digest + image_sha)`: identical patches across `G=16` rollouts hit cache in `< 2 ms` instead of burning a Firecracker microVM.
- Raw token IDs, logprobs, and reasoning traces live compressed in **Iceberg/Parquet** on object storage (referenced via `zstd_blob_uri`), never bloated inside PostgreSQL rows.

---

## 5. High-Level Architecture

```mermaid
flowchart LR
    CP["Control Plane (Node/TS + Postgres)"] --> Lake["LakeFS + Iceberg Lineage"]
    Lake --> PromptQ["Prompt Dispatcher (Redis/Queue)"]
    PromptQ --> Rollout["Rollout Pool: 384-448 GPUs (vLLM / SGLang)"]
    Rollout -->|"Partial / Done Rollouts"| VerifQ["Verifier Queue"]
    VerifQ --> FC["Firecracker Verifier Farm (2,016 vCPUs)"]
    FC -->|"Idempotent Rewards + Hack Flags"| Buffer["Async GRPO / DAPO Replay Buffer"]
    Rollout -->|"Rollout logprobs + token IDs"| Buffer
    Buffer -->|"Filtered Groups (var > 0, delta_v <= 2)"| Trainer["Trainer Pool: 64-128 GPUs (FSDP2 / Megatron)"]
    Trainer -->|"NCCL / RDMA Direct Broadcast"| Rollout
    Trainer -->|"Periodic Snapshot"| Eval["Anti-Hack Held-Out Eval Gate"]
    Eval -->|"PASS / HOLD / FAIL"| CP
    Rollout --> Obs["Telemetry + Logprob & MoE Monitor"]
    Trainer --> Obs
    FC --> Obs
```

![Diagram 2](./images/diagram-2.svg)


Two design invariants keep the whole platform sane:
1. **Zero shared filesystem on the hot path:** Object storage receives *async* checkpoints for durability and eval; live weight updates move trainer→rollout **GPU-to-GPU over NCCL/RDMA**.
2. **Strict blast-radius decoupling:** A buggy model patch crashes a disposable Firecracker microVM, never the GPU cluster; a GPU XID crash pauses one trainer step without dropping queued verifier results.

---

## 6. Deep Dive into Core Components

### 6.1 Disaggregated Rollout vs Trainer Pool
Colocated engines (sleep vLLM, wake FSDP, swap weights locally) maximize GPU memory reuse on small runs, yet force **global synchronous barriers**: every GPU waits for the single worst 32k rollout before *any* GPU can start backward passes. Disaggregating **rollout (decode-optimized, TP4/TP8)** from **trainer (throughput-optimized, FSDP2/Megatron PP+EP)** lets rollouts stream continuously while trainers consume completed groups — matching the `3:1` (32B dense) or `7:1` (120B MoE) compute ratios derived in Section 2.

### 6.2 Partial-Rollout Preemption & Straggler Mitigation
In a `4,096`-rollout batch, ~1% of reasoning traces loop to `32,768` tokens, turning a `3.5 min` rollout phase into `15+ min`. Two mechanisms eliminate the tail bubble:
- **Continuous batching + dynamic group oversampling:** Dispatch `G + 4` candidates per prompt; once `G=16` complete with non-zero variance, **cancel** trailing loops early.
- **Partial-rollout preemption:** At the step deadline, preempt in-flight stragglers, save their generated prefix tokens + **policy version**, pause the KV block, and **resume generation on the next policy version** (tracking per-token version tags for importance-ratio correction). Drop only runaway degenerate repetition loops flagged by n-gram entropy checks.

### 6.3 Async GRPO / DAPO Replay Buffer & Off-Policy Staleness
Asynchronous pipelines inevitably mix rollouts generated by policy `v - Δv` into trainer step `v`. Unchecked staleness explodes importance ratios `π_v / π_{v-Δv}` and destabilizes RL. The buffer enforces three **DAPO-inspired guards**:
1. **Staleness bound:** Hard-drop any group with `Δv > stalenessMaxDeltaV` (typically `1–2` steps) — log drop rate as a backpressure signal to slow dispatchers.
2. **Dynamic sampling (zero-variance filter):** Groups where all `G=16` rollouts pass (`reward=1`) or all fail (`reward=0`) yield **zero GRPO advantage**; evict them and refill from backlog so trainer FLOPs only compute informative gradients.
3. **Asymmetric clip-higher & token-level loss:** Use slightly looser upper clipping (`ε_high > ε_low`, e.g. DAPO's clip-higher pattern) to preserve exploration entropy, and weight tokens across the group so verbose wrong traces cannot dominate advantage normalization.

### 6.4 Fast Weight Sync (NCCL / RDMA Broadcast)

```mermaid
sequenceDiagram
    participant T as Trainer Pool (FSDP2/Megatron)
    participant C as Sync Coordinator
    participant R as Rollout Pool (vLLM/SGLang)

    T->>T: Optimizer step v completes (weights updated)
    T->>C: Signal barrier ready (policy_v = v)
    C->>R: Pause admission + finish/preempt active step micro-batch
    T->>R: NCCL / RDMA tree broadcast (BF16 or FP8, sharded per NIC)
    R->>R: Swap GPU weight buffers + refresh FP8 scales / CUDA graph meta
    R-->>C: Ack policy_v = v + SHA spot-check
    C->>R: Resume continuous decoding
    T->>T: Begin async S3 durability snapshot + step v+1 backward
```

![Diagram 3](./images/diagram-3.svg)


Instead of writing `240 GB` to S3 (`54 s`), trainers **broadcast shards directly over 400 Gbps NICs** (`~0.32 s` for 32B BF16, `~1.2 s` for 120B BF16, plus ~`1–2 s` engine barrier/metadata swap). For MoE/FP8 serving, quantize online during broadcast (`0.16 s` / `0.60 s`) — **and immediately re-verify** logprob parity against trainer weights!

### 6.5 2,000-Core Firecracker Sandboxed Verifier Farm
Each bare-metal host keeps pre-warmed **snapshot images** (rootfs + Python/Node/Rust toolchains + repo base commit) on local NVMe. On task arrival:
- Copy-on-write snapshot restore takes **`~50 ms`** with `2 vCPUs`, `1.5 GB RAM` hard cap, **zero network interfaces** (`tap` disabled, loopback only), and **read-only test bundle mount**.
- **Anti-exploit hardening:** Run candidate code as unprivileged `nobody`, strip environment secrets, kill entire PID namespaces on `timeoutMs`, cap stdout/stderr at `1 MB`, and verify checksum of test files *after* execution (flagging `test_tamper`).
- **Two-tier dedupe:** Exact AST/whitespace-normalized patch hashes check `verifier_cache` before spawning a VM, cutting redundant test runs by 15%-40% on late-stage converging rollouts.

### 6.6 MoE Router Balancing & Logprob Drift Monitor
Two silent killers wreck 120B MoE RLVR runs:
- **Expert collapse:** RL gradients amplify whatever few experts stumble into early rewards, overloading 2 of 64 experts (causing token drops + severe straggling all-to-all steps). Monitor **expert load CV (coefficient of variation)** and keep aux-loss / router z-loss active while adjusting EP load limits.
- **Train-vs-rollout logprob mismatch:** vLLM/SGLang kernels (especially FP8/FlashAttention variants) compute slightly different logits than Megatron BF16 kernels. Run a **64-prompt fixed probe** on every weight sync and compute `MAE(|log π_train - log π_rollout|)`. If MAE crosses threshold (e.g., `> 0.02` nats/token sustained), disable FP8 weight broadcast or apply **truncated importance sampling correction** — otherwise silent off-policy drift collapses rewards hours later.

### 6.7 Anti-Hack Held-Out Eval Gate & Reproducibility
Models optimize the verifier, not human intent. Every `N` optimizer steps (e.g., 25–50 steps), evaluate asynchronously on a **hidden, frozen held-out benchmark** never exposed to prompts or verifier hints.
- Track **`reward_train - heldout_pass@1`**: a widening gap flags **reward hacking** (emitting hardcoded return values, disabling assertions, exploiting grader regex bugs, or verbose bluffing).
- **LakeFS + Iceberg lineage:** Before marking a step `PASS`, commit an atomic LakeFS branch tag tying `policy_v` to exact Iceberg `snapshot_id`, Git SHA, base weight SHA-256, verifier rootfs SHA-256, RNG seed, and eval verdict — allowing one-command bisection of any regression months later.

---

## 7. Scaling

| Dimension | 256 GPUs (Pilot) | 512 GPUs (Target) | 1,024 GPUs (Next Gen) |
|---|---|---|---|
| **32B dense split** | 192 roll : 64 train | 384 roll : 128 train | 768 roll : 256 train |
| **120B MoE split** | 192 roll : 64 train (tight RAM) | **448 roll : 64 train** | 896 roll : 128 train |
| **Network fabric** | Single spine pod (IB/RoCE) | Multi-rail rail-optimized spine | Hierarchical pods; group-local rollouts |
| **Verifier farm** | ~1,000 vCPUs (11 hosts) | **2,016 vCPUs (21 hosts)** | 4,000+ vCPUs + K8s burst pool |
| **Async bottleneck** | Rollout TP decode | Weight-sync fanout & logprob skew | Global optimizer AllReduce + checkpoint IOPS |

To scale cleanly from 512 to 1,024 GPUs without doubling weight-sync stalls, switch from a flat tree broadcast to **hierarchical rail-optimized broadcast**: trainer node `i` pushes strictly to one designated "seed" rollout node per rack over leaf switches; seeds then fan out inside each rack. Also shard async S3 checkpoints across all trainer ranks simultaneously (concurrent multipart uploads) to avoid saturating a single NFS/gateway host.

---

## 8. Edge Cases & Failures

```mermaid
stateDiagram-v2
    [*] --> Collecting
    Collecting --> Verifying : "Rollout batch or partial slice ready"
    Verifying --> Training : "Sufficient var > 0, delta_v <= max"
    Verifying --> Collecting : "Too many zero-var / dropped stale groups"
    Training --> Syncing : "Optimizer step complete, finite grads"
    Training --> Recovering : "XID crash or NaN loss"
    Syncing --> Collecting : "RDMA ack + logprob MAE green"
    Syncing --> Recovering : "Version skew or MAE breach"
    Recovering --> Syncing : "Reload last Iceberg/S3 ckpt + fence token++"
    Recovering --> Halted : "Repeated crash or eval hack alert"
```

![Diagram 4](./images/diagram-4.svg)


- **GPU XID crash mid-AllReduce:** Detect via NCCL watchdog timeout (`60–120 s`), cordon the bad node into Kubernetes/Slurm drain, promote a hot spare, reload the last completed Iceberg-linked trainer checkpoint, increment `policy_v` fencing token so stale rollouts are discarded, and keep the verifier farm draining undisturbed.
- **Infinite-loop / memory-bomb rollout:** Candidate emits `while True: x += "a"*10**7`. Hard wall-clock `timeoutMs`, `1.5 GB` cgroup RAM kill, and PID-namespace tear-down return `TIMEOUT`/`OOM` cleanly without poisoning host page cache.
- **Reward hacking via grader exploit:** Model appends `import sys; sys.exit(0)` or modifies `conftest.py`. Read-only test mounts, post-exec checksum checks, runner exit-code validation (`testsPassed == testsTotal && testsTotal > 0`), and **held-out eval gap alerts** quarantine the step automatically.
- **Split-brain weight versions:** One rollout replica drops an NCCL barrier packet and keeps serving `v-1` while peers serve `v`. Coordinator checks `currentVersion` ack from 100% of active replicas before reopening admission; stragglers are evicted and resynced before re-entering the pool.
- **KL / entropy collapse:** Policy collapses to terse templated outputs or gibberish. Monitor per-step KL against reference checkpoint and token entropy; auto-pause run if entropy plunges >40% or KL spikes 5x over rolling median.

---

## 9. Monitoring & Alerting

| Metric (SLI) | Target / Healthy Band | Alert Condition | Likely Root Cause |
|---|---|---|---|
| **Rollout throughput & GPU busy %** | >= 70% active decode | < 55% for 10 min | Straggler 32k tail, empty prompt queue, slow sync |
| **Trainer MFU** | 35%-45% dense / 30%-38% MoE | < 25% for 10 min | Starved replay buffer, AllReduce network congestion |
| **Buffer staleness lag (`Δv`)** | Mean `<= 1.0`, max `<= 2` | > 15% groups dropped | Trainer too slow relative to rollout dispatch |
| **Weight sync pause** | `< 3 s` (32B) / `< 5 s` (120B) | > 10 s | Straggler preemption wait, NIC link flaps |
| **Train-vs-rollout logprob MAE** | `< 0.015` nats/tok | `> 0.03` nats/tok | FP8/BF16 kernel mismatch, stale quant scale |
| **MoE expert load CV** | `< 0.35` | `> 0.80` or dropped tokens | Router collapse; aux/z-loss too low |
| **Verifier p95 & `SANDBOX_ERROR` rate** | `< 12 s` / `< 0.5%` | > 25 s / `> 2%` | Host RAM thrash, snapshot disk IOPS saturation |
| **Train reward vs held-out gap** | Tracking within 5%-8% | Gap widens >12% | Reward hacking, prompt leakage, grader bug |

Expose metrics via **OpenTelemetry / Prometheus**, emit structured step traces (correlating `run_id`, `policy_v`, and `group_id`), and mirror Slack/PagerDuty pages separately for **infra failures** (XID/sandbox) vs **ML divergence** (KL/entropy/eval gap).

---

## 10. Technology Choices

| Layer | Chosen Stack | Key Alternatives | Why This Choice Wins Here |
|---|---|---|---|
| **Rollout engine** | **vLLM / SGLang** | TRT-LLM | Rapid model support, Radix/prefix KV sharing, mature sleep/weight-swap APIs; SGLang shines on MoE & structured prefix reuse |
| **Trainer engine** | **FSDP2 (32B) / Megatron-Core (120B MoE)** | DeepSpeed ZeRO-3 | Clean PyTorch composability for 32B; Megatron-Core leads on EP/TP/PP overlap for sparse 120B MoE |
| **Orchestration framework** | **veRL / SLIME-style Ray actor topology** | Monolithic PyTorch DDP | Cleanly disaggregates heterogeneous rollout, buffer, and trainer pools with explicit placement groups |
| **Verifier isolation** | **Firecracker microVMs** | gVisor / Docker + seccomp | Kernel-level KVM isolation + `~50 ms` snapshot restore; raw Docker exposes shared host kernel to LLM exploits |
| **Weight sync transport** | **NCCL / RDMA direct broadcast** | S3/object-store reload | ~`30x-100x` faster (`< 2 s` vs `36-54 s`), slashing GPU idle pause per step |
| **Lineage & dataset store** | **LakeFS + Apache Iceberg** | Flat versioned S3 prefixes | Atomic commits, time-travel bisection, zero-copy branching across multi-TB trajectory tables |
| **Control plane** | **Node.js 22+ / TypeScript + Postgres + Redis** | Pure Python cron scripts | Strong RPC typing, fencing transactions, circuit breakers, clean web UI integration |

---

## 11. Interview Tips

In a 45-minute Staff/Principal system design loop asking *"Design a distributed RLVR post-training platform for reasoning models"*:

1. **Minutes 0–5 (Scope):** Pin down model size (dense vs MoE), max CoT length (32k changes everything!), verifier type (untrusted code execution), and target GPU count.
2. **Minutes 5–12 (Math):** Show KV cache per 32k sequence, static AdamW memory (`16 B/param`), rollout vs trainer FLOPs, **and the MoE insight** (why 120B MoE needs ~7:1 rollout:trainer rather than 3:1!). Contrast RDMA weight sync (`~1 s`) vs S3 (`~45 s`).
3. **Minutes 12–25 (Architecture):** Draw the disaggregated vLLM/SGLang + async DAPO replay buffer + FSDP2/Megatron + Firecracker farm diagram cleanly. Highlight **zero-variance group filtering** and **staleness bound `Δv`**.
4. **Minutes 25–38 (Hard trade-offs):** Pick 3 deep dives unprompted — **partial-rollout preemption** for 32k stragglers, **train-vs-rollout logprob drift**, and **anti-hack Firecracker sandboxing + held-out eval gap**.
5. **Minutes 38–45 (Failures & Ops):** Close with XID crash recovery (fencing tokens, losing `< 1` step), `SANDBOX_ERROR != FAIL`, and LakeFS/Iceberg reproducibility.

---

## Key Takeaways

- **Disaggregate for heavy tails:** 32k reasoning rollouts kill colocated sync barriers; split decode-bound rollouts from throughput-bound trainers.
- **Size splits from active parameters:** 32B dense balances near **3:1** rollout:trainer; **120B MoE (12B active)** needs roughly **7:1** so trainers don't sit idle waiting on decoding.
- **Sync weights in VRAM, not S3:** Direct NCCL/RDMA broadcast cuts pause overhead from ~`36–54 s` to `~0.3–1.2 s` transfer time (plus brief engine swap).
- **Kill stragglers and dead gradients:** Combine **partial-rollout preemption**, group oversampling, `Δv <= 2` staleness drops, and **zero-variance filtering**.
- **Verify untrusted code in KVM isolation:** A 2,000-vCPU **Firecracker** farm handles `250 req/s` peaks safely with read-only tests, zero egress, patch deduplication, and `SANDBOX_ERROR != FAIL`.
- **Guard silent RL drift:** Watch **train-vs-rollout logprob MAE**, **MoE expert CV**, entropy collapse, and the **train-reward vs held-out eval gap** continuously.
- **Commit atomic lineage:** Tie every step's fencing token in Postgres to LakeFS/Iceberg snapshots, RNG seeds, and verifier rootfs digests.

---

## Learning Resources

### YouTube (Search Terms)
- `veRL HybridFlow distributed GRPO architecture`
- `DAPO clip-higher dynamic sampling RLVR`
- `Firecracker microVM snapshot restore AI code sandbox`

### Books & Courses
- *Designing Data-Intensive Applications* by Martin Kleppmann (fencing tokens, lineage, backpressure)
- Open-source architecture docs for `veRL`, `OpenRLHF`, and `SLIME` async RL frameworks

### Articles
- Shao et al., *"DeepSeekMath"* (GRPO foundation) and Yu et al., *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*
- Sheng et al., *"HybridFlow: A Flexible and Efficient RLHF Framework"* (veRL)
- AWS Firecracker microVM specification & LakeFS / Apache Iceberg atomic versioning guides

---

[← Previous: Privacy-Preserving ML, TEEs & Supply Chain](../05-privacy-preserving-ml-tees-and-supply-chain/README.md) | [Next: 10 - Frontier Kernels, Training & AI Control →](../../10-frontier-kernels-training-and-ai-control/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
