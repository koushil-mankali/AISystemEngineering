# Pre-Training Cluster Ops & Fault Tolerance

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [04 - Distributed Training & 5D Parallelism](../04-distributed-training-and-5d-parallelism/README.md), [04-01 - GPU Cluster Orchestration & Scheduling](../../04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md)

---

## What You'll Learn

- By the end you can calculate **cluster MTBF, optimal checkpoint interval (Young-Daly), and steady-state goodput** from 1,000 to 100,000 GPUs.
- By the end you can design an **automated node-health, drain, and hot-spare recovery loop** for XID, ECC, thermal, and NVLink failures.
- By the end you can architect **tiered asynchronous and in-memory checkpointing** that cuts training stalls from minutes to seconds and handles shard resharding.
- By the end you can diagnose **stragglers, grey failures, Silent Data Corruption (SDC), and loss spikes** without blindly restarting the fleet.
- By the end you can compare **AdamW vs Muon** optimizer memory, Newton-Schulz compute overhead, and **FP8/BF16 master-weight stability** trade-offs.

---

## Introduction

Running a single web server for a year without a reboot feels normal. Running 16,000 airliners simultaneously means several engines are always in maintenance right now — reliability stops being an exception-handling branch and becomes the steady-state control loop.

Pre-training at 10,000 to 100,000 GPUs follows the exact same math. Every GPU sits in a tight synchronous barrier (NCCL all-reduce, all-gather, or pipeline send/recv), so **one flaky transceiver or overheating HBM stack stalls the entire job**. **Pre-training cluster ops and fault tolerance** is the discipline of maximizing **goodput** — the fraction of wall-clock cluster time that actually advances the model's loss — when hardware fails continuously.

---

## The Problem It Solves

In standard microservices, Kubernetes restarts one crashed pod while 99.9% of traffic continues. In 5D-parallel pre-training, a single rank disappearing crashes the global communicator and discards every step since the last checkpoint.

Teams scaling from 64 GPUs to thousands make predictable mistakes:

- **Optimizing MFU while ignoring goodput.** A 48% MFU kernel running on a cluster that wastes 35% of wall time restarting delivers only 31% effective throughput.
- **Synchronous disk checkpointing.** Pausing 32,000 GPUs for three minutes to flush terabytes of optimizer state to object storage kills throughput faster than failures do.
- **Treating every fault as a clean crash.** Grey failures (throttled clocks, packet-retransmit links) and Silent Data Corruption (bit-flips that leave processes healthy) poison runs quietly for hours.
- **Manual on-call triage.** Waiting 20 minutes for a human to cordon a bad host wastes hundreds of GPU-hours per incident.

---

## Core Concepts

### Failure Math and Goodput at Scale

Assuming independent failures with effective single-GPU mean time between failures $M_1$, a synchronous job across $N$ GPUs has cluster MTBF $M_N = M_1 / N$. Meta's published Llama 3 405B snapshot recorded **419 unexpected interruptions** (plus 47 planned) over **54 days** on **16,384 H100 GPUs** — roughly one unplanned halt every **3.1 hours**, with around 78% traced to confirmed or suspected hardware faults (GPU, NVLink, and HBM3 issues dominating).

Note that this effective $M_1$ (~2,112 GPU-days) bundles silicon, HBM, NVLink, InfiniBand/RoCE optics, host DRAM, and power shelves — not bare GPU silicon alone.

```mermaid
flowchart LR
    W["Total Wall Time (100%)"] --> U["Useful Training Steps (Goodput)"]
    W --> C["Checkpoint Stall Overhead"]
    W --> R["Rollback Rework (T / 2 avg)"]
    W --> D["Failure Detect, Drain & Restart"]
    D --> H["Hot-Spare Swap (minutes)"]
    D --> P["Cold Scheduler Re-queue (tens of min)"]
```

![Diagram 1](./images/diagram-1.svg)


To maximize goodput with checkpoint stall $C$ and cluster MTBF $M$, the **Young-Daly formula** sets the optimal compute interval between checkpoints:

$$T^* = \sqrt{2 \cdot C \cdot M}$$

Cutting checkpoint stall $C$ from 180 s to 3 s shrinks both the stall cost *and* the lost rework window $T^*/2$ by roughly $\sqrt{60}\times$. **Fast restart ($R$) and fast checkpointing ($C$) compound.**

### Health Checks, Automated Drain, and Hot Spares

Your scheduler must run continuous **pre-flight and runtime health daemons** (e.g., NVIDIA DCGM, kernel journald XID scrapers, PCIe/NVLink link-flap counters). Fatal GPU **XID errors** (uncorrectable ECC/double-bit errors, fallen-off-the-bus, fatal NVLink faults) trigger immediate cordon and automated drain rather than waiting for NCCL timeouts.

Instead of letting a failed node leave the job waiting for provisioning, production clusters hold a **1–5% hot-spare node pool** pre-warmed with container images and RDMA checks. Elastic orchestrators (**TorchElastic** / `torchrun`, **TorchFT**, or custom Kubernetes/Slurm gang managers) swap healthy spares in, rebuild the communicator, and resume.

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy --> Suspect: "XID warning / NCCL skew / ECC spike"
    Suspect --> Healthy: "Transient cleared"
    Suspect --> CordonDrain: "Fatal XID / uncorrectable ECC / thermal trip"
    CordonDrain --> HotSpareSwap: "Scheduler leases warm node"
    HotSpareSwap --> PreFlightCheck: "DCGM + NCCL ring smoke test"
    PreFlightCheck --> ResumeFromCkpt: "Pass (rejoin elastic group)"
    PreFlightCheck --> Quarantine: "Fail (send node to repair RMA)"
    ResumeFromCkpt --> Healthy
```

![Diagram 2](./images/diagram-2.svg)


### Tiered Asynchronous and In-Memory Checkpointing

At 70B–400B+ parameters with full optimizer state (roughly 12–16 bytes per parameter), a single checkpoint spans **1–6+ TB**. Writing that synchronously to S3 or a shared POSIX parallel filesystem stalls every GPU on network tail latency.

Modern checkpointing decouples **GPU stall time** from **durability time**:

1. **HBM to Pinned CPU DRAM (seconds).** A fast `cudaMemcpyAsync` snapshot captures optimizer shards while the GPU immediately steps into the next forward pass (using double-buffered CPU RAM or copy-on-write pinning).
2. **CPU DRAM to Peer Memory / Local NVMe (tens of seconds).** In-memory peer replication (copying each rank's shard to one or two neighbor nodes' host RAM) survives any single-host failure with zero object-storage bottleneck.
3. **Background Flush to Object Storage (minutes, off critical path).** Periodic durable writes upload sharded tensors to S3/GCS so multi-rack power events cannot wipe progress.
4. **Distributed Shard Resharding.** Using shard-aware formats (e.g., **PyTorch DCP**, **Orbax**, or tensor-indexed manifests), resuming on a *different* DP/TP/PP topology after losing nodes reads only the byte slices each new rank owns instead of rewriting a monolithic blob.

```mermaid
flowchart LR
    GPU["GPU HBM (Active Weights + Opt)"] -->|"1-3s copy stall (async stream)"| CPU["Pinned CPU DRAM Double Buffer"]
    CPU -->|"10-30s NVLink/IB peer copy"| PEER["Peer Node RAM / Local NVMe"]
    PEER -->|"Async background upload (off path)"| S3["Object Storage (S3 / GCS / Lustre)"]
    S3 -->|"Topology-agnostic slice read"| RES["Resharded Recovery Job"]
```

![Diagram 3](./images/diagram-3.svg)


### Stragglers and Grey-Failure Detection

A crashed node is easy: the socket drops. A **grey failure** — a GPU downclocked by thermal throttling, a single dirty optical fiber causing RDMA retransmits, or a noisy CPU thread starving kernel launches — keeps returning heartbeats while dragging every synchronized rank down by 15–50%.

You catch stragglers by instrumenting **per-rank step barriers and NCCL kernel durations**. Compare each rank's forward+backward compute time (before the collective) and collective wait time against the cluster median; a rank that finishes compute late while everyone else sits inside `AllReduce` wait is the culprit.

### Silent Data Corruption (SDC)

At tens of thousands of GPUs, **Silent Data Corruption** stops being theoretical. A defective Tensor Core or cosmic-ray bit-flip in un-protected SRAM/registers produces a finite but wrong matrix multiply — no XID, no ECC alert, no crash, just subtly degraded gradients or exploding loss thousands of steps later.

Production teams detect SDC with **lightweight periodic determinism checks**:

- Re-run a small cached micro-batch deterministically across paired ranks (or shadow-compute checksums on idle bubbles) and compare output norms/hashes.
- Track **per-data-parallel-rank gradient norms** before all-reduce; a single DP replica diverging sharply from peer replicas signals bad hardware or corrupted input shards.
- Maintain a **golden canary step** on suspected nodes before returning them from quarantine to the hot-spare pool.

### Loss Spikes and Gradient Explosions

Even on healthy silicon, massive runs hit sudden **loss spikes** caused by bad packed documents (e.g., corrupted markup, long repetition loops), numeric overflow in attention logits, or aggressive learning rates interacting with batch composition.

Think of it like a **dead-letter queue** in Kafka: do not blindly crash the cluster. Detect `loss > k * rolling_ema` or `grad_norm > spike_threshold`, log the exact dataloader shard/offset, and either **skip the offending micro-batch** (if isolated), **roll back N steps** to a pre-spike checkpoint and skip/replace that batch, or **tighten gradient clipping / Z-loss** before resuming.

### Optimizer Memory and FP8 Stability: AdamW vs Muon

Standard mixed-precision **AdamW** keeps BF16 weights (2 B), BF16 gradients (2 B), FP32 master weights (4 B), FP32 first moment `m` (4 B), and FP32 second moment `v` (4 B) — **16 bytes per parameter** before activations.

**Muon** (MomentUm Orthogonalized by Newton-Schulz), adopted in modern frontier recipes such as Moonshot's Moonlight/Kimi family for 2D hidden linear matrices, replaces AdamW's per-element second moment `v` with a **5-step quintic Newton-Schulz orthogonalization** on the momentum matrix `M`. Embeddings, `lm_head`, and 1D norm/bias tensors stay on AdamW. Because Muon drops `v`, optimizer state shrinks meaningfully on the ~96% of parameters living inside 2D linear layers, while adding modest extra matmul FLOPs inside the optimizer step (often amortized via TP/ZeRO sharding and carefully matched update RMS scaling + weight decay).

For **FP8 training stability** (E4M3 forward/weights, E5M2 gradients, or microscaling block-wise formats like MXFP8/FP8 block scaling), the rule mirrors database WAL integrity: **compute fast in low precision, accumulate and store state safely in high precision**. Keep master weights (or stochastic-rounded BF16 carefully validated for your LR), optimizer moments, and critical reductions like LayerNorm/RMSNorm, attention softmax, and MoE router gates in BF16/FP32. Underflow in tiny weight updates (`w + lr * grad` rounding to zero in BF16/FP8) is the number-one silent convergence bug when engineers drop FP32 master weights too aggressively.

---

## How It Works (Step by Step)

Walk through a live failure, straggler check, and recovery cycle on a 32,768-GPU run:

1. **Continuous step execution.** Ranks emit lightweight heartbeats, per-stage CUDA timing summaries, and local pre-all-reduce gradient norms to a sidecar telemetry agent (zero synchronous blocking on the training loop).
2. **Anomaly detection.** Either a fatal XID/ECC event hits a node, NCCL hits a timeout, a rank flags persistent compute skew (>10% slower than median across K steps), or a periodic SDC canary mismatches.
3. **Fence and abort cleanly.** The orchestrator increments a **fencing epoch ID** (identical in spirit to a Raft/Postgres leader epoch) so zombie processes from the dead attempt cannot overwrite newer checkpoint metadata.
4. **Cordon, swap, and rollback.** The bad host is tainted and sent to diagnostic quarantine; a warm spare joins the gang; the job restarts from the latest valid peer-RAM or S3 checkpoint (losing at most $T^*/2$ work on average).
5. **Deterministic replay gate.** For a loss spike without hardware fault, the orchestrator rolls back 1–2 checkpoints, quarantines the suspect dataloader batch IDs, logs them for offline inspection, and resumes.

```mermaid
sequenceDiagram
    participant R as "Healthy Ranks (DP/TP/PP)"
    participant B as "Faulty Rank (Grey/SDC)"
    participant O as "Cluster Orchestrator"
    participant S as "Hot-Spare Pool"
    participant C as "Peer-RAM / S3 Ckpt"

    R->>O: "Step N grad_norm + NCCL wait telemetry"
    B->>O: "Step N grad_norm outlier / compute skew"
    O->>O: "Increment fencing epoch E -> E+1"
    O-->>B: "Kill & cordon (queue DCGM / SDC canary)"
    O->>S: "Lease warm node with epoch E+1"
    S->>C: "Read sharded slices for assigned ranks"
    R->>C: "Restore latest consistent ckpt N-k"
    S-->>R: "Form new NCCL communicator & resume"
```

![Diagram 4](./images/diagram-4.svg)


---

## Hands-On Example

This self-contained Node.js script (Node 22+) computes cluster MTBF, Young-Daly optimal checkpoint intervals, exact renewal-theory goodput (comparing synchronous disk checkpoints vs async in-memory snapshots with hot spares), and AdamW vs Muon static memory for an illustrative 70B dense Transformer. Note: single-GPU failure rate is calibrated from Meta's published Llama 3 405B 54-day snapshot; real fleet rates vary by hardware generation, cooling, and interconnect.

```javascript
// mtbf-goodput-and-muon.mjs — Run directly with: node mtbf-goodput-and-muon.mjs
const SEC_PER_HOUR = 3600;
const SEC_PER_DAY = 86400;

function clusterStats(gpus, singleGpuMtbfHours, ckptStallSec, restartSec) {
  const mtbfSec = (singleGpuMtbfHours / gpus) * SEC_PER_HOUR;
  const optIntervalSec = Math.sqrt(2 * ckptStallSec * mtbfSec); // Young-Daly T*
  // Exact renewal model for failure rate 1/M, cycle = T + C, restart downtime R
  const rate = 1 / mtbfSec;
  const cycle = optIntervalSec + ckptStallSec;
  const pSuccess = Math.exp(-rate * cycle);
  const expFailTime =
    pSuccess < 1 - 1e-12
      ? mtbfSec - cycle / (Math.exp(rate * cycle) - 1)
      : cycle / 2;
  const expectedTimePerT =
    (cycle * pSuccess + (expFailTime + restartSec) * (1 - pSuccess)) / pSuccess;
  return {
    gpus,
    mtbfHours: mtbfSec / SEC_PER_HOUR,
    failuresPerDay: SEC_PER_DAY / mtbfSec,
    optIntervalMin: optIntervalSec / 60,
    goodputPct: (optIntervalSec / expectedTimePerT) * 100,
  };
}

const llama3ClusterMtbfH = (54 * 24) / 419; // ~3.09 h on 16,384 H100s
const impliedSingleGpuMtbfH = llama3ClusterMtbfH * 16384;
console.log(
  `Llama 3 scale check: 419 interruptions / 54d / 16384 GPUs => cluster MTBF = ` +
  `${llama3ClusterMtbfH.toFixed(2)} h (effective single-GPU MTBF = ${(impliedSingleGpuMtbfH / 24).toFixed(1)} days)`
);
console.log("\n=== Sync Disk Ckpt (180s stall, 900s restart) vs Async In-Mem Ckpt (3s stall, 120s hot-spare restart) ===");
console.log("GPUs   | MTBF(h) | Fails/d | Sync T*(min) | Sync Goodput | Async T*(min) | Async Goodput");
for (const gpus of [1024, 8192, 16384, 32768, 65536, 100000]) {
  const s = clusterStats(gpus, impliedSingleGpuMtbfH, 180, 900);
  const a = clusterStats(gpus, impliedSingleGpuMtbfH, 3, 120);
  console.log(
    `${String(gpus).padEnd(6)} | ${s.mtbfHours.toFixed(2).padStart(7)} | ${s.failuresPerDay.toFixed(1).padStart(7)} | ` +
    `${s.optIntervalMin.toFixed(1).padStart(12)} | ${s.goodputPct.toFixed(1).padStart(11)}% | ` +
    `${a.optIntervalMin.toFixed(1).padStart(13)} | ${a.goodputPct.toFixed(1).padStart(12)}%`
  );
}

// Illustrative 70B dense Transformer static memory (96% 2D linear matrices, 4% embed/norm)
const paramsB = 70, frac2D = 0.96;
const adamwB = 2 + 2 + 4 + 4 + 4; // BF16 w, BF16 g, FP32 master, m, v = 16 B
const muonFp32MB = 2 + 2 + 4 + 4; // FP32 master + FP32 M (no v) = 12 B
const muonBf16MB = 2 + 2 + 4 + 2; // FP32 master + BF16 M (no v) = 10 B
const adamwGB = paramsB * adamwB;
const muonFp32GB = paramsB * (frac2D * muonFp32MB + (1 - frac2D) * adamwB);
const muonBf16GB = paramsB * (frac2D * muonBf16MB + (1 - frac2D) * adamwB);
console.log("\n=== Illustrative 70B Model Static Memory (Weights + Grads + Master + Optimizer States, decimal GB) ===");
console.log(`AdamW (FP32 master/m/v):              ${adamwGB.toFixed(0)} GB (16.0 B/param)`);
console.log(`Muon (96% 2D FP32 master + FP32 M):   ${muonFp32GB.toFixed(1)} GB (${(muonFp32GB / paramsB).toFixed(2)} B/param, saves ${(adamwGB - muonFp32GB).toFixed(1)} GB)`);
console.log(`Muon (96% 2D FP32 master + BF16 M):   ${muonBf16GB.toFixed(1)} GB (${(muonBf16GB / paramsB).toFixed(2)} B/param, saves ${(adamwGB - muonBf16GB).toFixed(1)} GB)`);
```

Actual output produced by `node`:

```text
Llama 3 scale check: 419 interruptions / 54d / 16384 GPUs => cluster MTBF = 3.09 h (effective single-GPU MTBF = 2111.5 days)

=== Sync Disk Ckpt (180s stall, 900s restart) vs Async In-Mem Ckpt (3s stall, 120s hot-spare restart) ===
GPUs   | MTBF(h) | Fails/d | Sync T*(min) | Sync Goodput | Async T*(min) | Async Goodput
1024   |   49.49 |     0.5 |        133.5 |        95.1% |          17.2 |         99.4%
8192   |    6.19 |     3.9 |         47.2 |        84.4% |           6.1 |         97.8%
16384  |    3.09 |     7.8 |         33.4 |        76.8% |           4.3 |         96.7%
32768  |    1.55 |    15.5 |         23.6 |        66.0% |           3.0 |         94.7%
65536  |    0.77 |    31.0 |         16.7 |        51.4% |           2.2 |         91.5%
100000 |    0.51 |    47.4 |         13.5 |        41.3% |           1.7 |         88.5%

=== Illustrative 70B Model Static Memory (Weights + Grads + Master + Optimizer States, decimal GB) ===
AdamW (FP32 master/m/v):              1120 GB (16.0 B/param)
Muon (96% 2D FP32 master + FP32 M):   851.2 GB (12.16 B/param, saves 268.8 GB)
Muon (96% 2D FP32 master + BF16 M):   716.8 GB (10.24 B/param, saves 403.2 GB)
```

- At 100,000 GPUs (assuming constant per-GPU failure rate), **sync disk checkpointing collapses goodput to 41.3%** — you burn nearly 60% of your cluster budget saving and rebooting.
- Switching to **async in-memory snapshots + 2-minute hot-spare restarts** pushes goodput back to **88.5%**. In practice, clamp $T^* = \max(T^*, \text{background\_flush\_time})$ so snapshots never pile up faster than your CPU RAM drains.
- Muon saves **269–403 GB of static state** on a 70B model (before activations), freeing HBM for larger micro-batches or fewer shards.

For reference, here is Muon's Newton-Schulz orthogonalization loop (**illustrative Python 3.12+ / PyTorch pseudocode — untested without GPU**):

```python
# Illustrative pseudocode (PyTorch 2.x on GPU, untested): Muon Newton-Schulz orthogonalization
def zeropower_via_newtonschulz5(G, steps=5):
    # Quintic coefficients tuned for fast convergence of singular values toward ~1 in BF16
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)  # Ensure spectral norm <= 1 before iteration
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X  # Caller scales update RMS to match AdamW LR + applies decoupled weight decay
```

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **PyTorch DCP / TorchFT** | Checkpointing & fault tolerance | Topology-agnostic async sharded checkpoints and per-replica fault-tolerant recovery loops |
| **Google Orbax** | Async checkpointing | Decouples device-to-host snapshot from asynchronous cloud object-storage commit (JAX/MaxText) |
| **ByteDance MegaScale** | Large-scale cluster ops | Automated straggler diagnostics, intra-job profiling, and rapid recovery reported over 10k+ GPUs |
| **NVIDIA DCGM / NVSentinel** | Node health & XID triage | Continuous ECC, thermal, NVLink, and XID monitoring feeding Kubernetes taint/drain controllers |
| **Moonshot Moonlight / Muon** | Optimizer scaling | Scales Muon (with matched RMS + weight decay) alongside AdamW for 2D weight updates |
| **DeepSeek-V3 FP8 recipes** | Low-precision stability | Tile/block-wise FP8 scaling with high-precision accumulation to avoid tensor-core underflow |

**Important nuance:** Published goodput figures (>90–95% on 16k+ GPUs) do not mean hardware stopped failing. They mean the **automated control plane** absorbed multiple crashes per day without human intervention. Worse, hot spares themselves carry an idle cost (typically 1–5% fleet overhead): reserving 3% spares to raise goodput from 75% to 95% is a massive net win, while reserving 20% idle spares wastes more budget than it saves.

### Practical meaning for Node.js backend engineers

You do not write CUDA kernels to own pre-training reliability — you build the **control plane**. Think of node draining, fencing epochs, and hot-spare leasing as a classic distributed coordinator (identical to a Kubernetes operator or Postgres failover manager):

```typescript
// control-plane-fence.ts — Node.js 22+ illustrative node-health & fencing coordinator
type NodeState = "healthy" | "suspect" | "quarantined";
interface HealthEvent { nodeId: string; xid?: number; uncorrectableEcc: number; stepSkewPct: number; }

class ClusterFencer {
  private epoch = 0;
  private states = new Map<string, NodeState>();
  private hotSpares = ["node-spare-01", "node-spare-02"];

  onEvent(ev: HealthEvent): { action: string; epoch: number; replacement?: string } {
    const fatalXid = ev.xid !== undefined && [48, 79, 94, 95].includes(ev.xid); // Example fatal XIDs
    if (fatalXid || ev.uncorrectableEcc > 0) {
      this.states.set(ev.nodeId, "quarantined");
      this.epoch += 1; // Fence out zombie writes to checkpoint manifest
      const replacement = this.hotSpares.shift();
      return { action: replacement ? "DRAIN_AND_SWAP" : "DRAIN_AND_WAIT", epoch: this.epoch, replacement };
    }
    if (ev.stepSkewPct > 12) {
      this.states.set(ev.nodeId, "suspect");
      return { action: "SCHEDULE_STRAGGLER_CANARY", epoch: this.epoch };
    }
    this.states.set(ev.nodeId, "healthy");
    return { action: "NOOP", epoch: this.epoch };
  }
}
```

- **Fencing epochs** mirror Raft/lease tokens: checkpoint committers reject metadata writes carrying an older epoch.
- **Fatal vs suspect separation** prevents flapping healthy jobs on transient network jitter.
- **Hot-spare pool tracking** uses simple atomic queue semantics (Redis `LPOP` or Postgres `SKIP LOCKED` in production) so two concurrent alerts never lease the same spare.

---

## Trade-offs and When NOT to Use It

| Mechanism | Benefit | Cost / Limit | Use When |
|---|---|---|---|
| **In-memory peer checkpointing** | 1–3 s GPU stall, survives single-host crashes | Consumes host DRAM; lost on simultaneous rack/power outage | Fleet > 512 GPUs with MTBF < 1 day |
| **Elastic shrinking (run on N-k)** | Zero idle hot-spare cost | Requires dynamic batch/grad-accum resharding; lowers peak MFU | Short/medium jobs where spares are scarce |
| **Full SDC shadow recompute** | Near-100% fault detection | Doubles FLOPs if run on every step | Never full-time; sample periodically on suspect nodes |
| **Muon over AdamW** | Less optimizer memory, strong step efficiency | Extra NS matmuls; requires tuned LR/WD matching + hybrid AdamW | Large 2D-dominated pre-training after pilot validation |

**When NOT to over-build:** If you are fine-tuning on 8–64 GPUs for 6 hours, your cluster MTBF is measured in weeks. Standard synchronous `torch.distributed.checkpoint` every 30 minutes to S3 plus Kubernetes auto-restart is far cheaper to maintain than building peer-RAM rings and hot-spare controllers.

---

## Failure Modes and Debugging

- **Symptom: Goodput drops even though zero crashes appear in alerts.** *Cause:* Grey failure (throttled GPU clock or RDMA PFC pause storm) creating a hidden straggler. *Fix:* Compare per-rank `compute_ms` vs `nccl_wait_ms`; the rank with high `compute_ms` and low `nccl_wait_ms` is stalling the rest.
- **Symptom: Checkpoint writes succeed, but restart fails with corrupted tensor shapes.** *Cause:* Split-brain write from a zombie rank finishing after timeout. *Fix:* Require monotonic fencing epoch IDs on atomic manifest commit (rename-on-complete or S3 conditional put `If-None-Match`).
- **Symptom: Loss diverges smoothly after switching from BF16 to FP8.** *Cause:* Missing FP32 master weights, stale dynamic scaling factor, or low-precision MoE router/norm ops. *Fix:* Audit update magnitude `||lr * delta|| / ||w||` per layer; restore FP32 master weights and per-block scaling.
- **Symptom: Sudden 10x loss spike with clean DCGM/XID logs.** *Cause:* Corrupted data shard or pathological packed sequence. *Fix:* Roll back to last healthy checkpoint, replay offending step on a shadow replica to isolate the exact batch ID, and quarantine it.

---

## Common Misconceptions

- **"A single GPU's 5-year MTBF means my 10,000-GPU job runs for years without crashing."**
  Correction: Fleet MTBF divides by node/GPU count *and* includes optics, NICs, power shelves, DRAM, and software hangs. At 16k+ GPUs, interruptions happen every few hours.
- **"Checkpointing more frequently always wastes time."**
  Correction: Below $T^* = \sqrt{2CM}$, checkpoint stalls dominate. Above $T^*$, lost rework dominates. With async snapshots ($C \approx 3\text{ s}$), checkpointing every few minutes maximizes goodput.
- **"ECC memory eliminates Silent Data Corruption."**
  Correction: ECC protects DRAM and parts of caches, not every SRAM path, Tensor Core ALU, or unguarded interconnect flip. Compute-level parity checks and peer gradient-norm comparisons are still mandatory.
- **"Muon eliminates AdamW completely from the training loop."**
  Correction: Muon operates on 2D hidden matrices; embeddings, `lm_head`, and 1D LayerNorm/bias vectors remain on AdamW in standard recipes.

---

## Choosing Sync Disk vs Async Tiered Checkpointing

1. **What is your cluster MTBF ($M_N$)?**
   - Above ~48 hours (< 1,000 GPUs): simple async-to-S3 every 20–60 minutes is usually sufficient.
   - Below ~12 hours (> 4,000 GPUs): add pinned CPU DRAM + peer-memory snapshots to push stall $C$ below 5 seconds.
2. **Do you have 1–5% budget headroom for hot spares?**
   - Yes (frontier runs where idle gang wait dominates cost): keep pre-warmed spares ready for sub-2-minute replacement.
   - No (shared research clusters with tight quotas): use elastic resharding to continue on remaining healthy nodes until replacements return.

---

## Interview Tips

Interviewers ask: *"You are running a 32,768-GPU pre-training run and interruptions hit every 90 minutes. Walk me through keeping effective throughput above 90%."*

Structure your answer around the **Young-Daly equation**:

1. **Quantify the baseline first.** Write down $M_N = M_1 / N$, $T^* = \sqrt{2CM}$, and separate **stall time ($C$)**, **rework ($T/2$)**, and **restart time ($R$)**. Never jump straight to "use S3 faster."
2. **Attack $C$ and $R$ separately.** Peer-RAM async snapshots kill $C$ (minutes → seconds); automated XID drain + pre-warmed hot spares + fencing epochs kill $R$ (20 min → 2 min).
3. **Cover non-crash faults.** Mention straggler timing skew, SDC canary checks, and loss-spike batch quarantine — interviewers reward candidates who know the difference between fail-stop crashes and grey/silent corruption.

---

## Exercises

1. **(Easy)** A 4,096-GPU cluster has effective single-GPU MTBF of 2,000 days. Compute cluster MTBF in hours and expected interruptions per day.
   <details><summary>Answer</summary>
   $M_1 = 2{,}000 \times 24 = 48{,}000$ GPU-hours. $M_{4096} = 48{,}000 / 4{,}096 \approx 11.72$ hours. Interruptions per day $= 24 / 11.72 \approx 2.05$ per day.
   </details>

2. **(Medium)** Using $M = 11.72$ hours ($42{,}192$ s), compute the Young-Daly optimal checkpoint interval $T^*$ when stall $C = 120$ s versus $C = 4$ s.
   <details><summary>Answer</summary>
   At $C = 120$ s: $T^* = \sqrt{2 \times 120 \times 42{,}192} \approx 3{,}182$ s ($\approx 53.0$ min). At $C = 4$ s: $T^* = \sqrt{2 \times 4 \times 42{,}192} \approx 581$ s ($\approx 9.7$ min). Reducing stall by $30\times$ shrinks $T^*$ by $\sqrt{30} \approx 5.48\times$.
   </details>

3. **(Medium)** Why can an FP8 forward/backward pass with BF16 weights (and no FP32 master copy) stall convergence late in training when the learning rate decays?
   <details><summary>Answer</summary>
   BF16 has only 7 mantissa bits (relative step $\approx 2^{-7} \approx 0.0078$). Late in cosine decay, the update $|\eta \cdot \Delta w|$ falls below half an ULP of $|w|$, so `w - eta * delta` rounds straight back to `w` (stagnation/underflow). FP32 master weights (23 mantissa bits) or validated stochastic rounding prevent silent stalled updates.
   </details>

4. **(Hard)** Design a fencing protocol so two recovery jobs cannot corrupt the latest checkpoint directory if an old orchestrator resumes after a GC pause or network partition.
   <details><summary>Answer</summary>
   Store an atomic `current_epoch` integer in a strongly consistent metadata store (etcd/Postgres/conditional S3 object). Every new attempt acquires `epoch + 1` via compare-and-swap (CAS). Checkpoint payloads write to immutable epoch-prefixed paths (`s3://bucket/run/epoch-42/step-10000/`). The `LATEST` pointer only advances via CAS when `incoming_epoch == current_epoch` and all shard ranks commit completion manifests. Stale attempts fail CAS and self-terminate cleanly.
   </details>

---

## Key Takeaways

- **Failure is steady state at scale:** Divide effective single-GPU MTBF by GPU count; 16k+ GPUs fail multiple times per day.
- **Goodput beats MFU:** Measure useful compute / total wall time, accounting for stalls, rollback rework, and restarts.
- **Young-Daly governs checkpointing:** $T^* = \sqrt{2CM}$; cut stall time $C$ with double-buffered CPU DRAM and peer-RAM async snapshots, and cut restart time $R$ with hot spares.
- **Separate fail-stop from grey/silent faults:** Track per-rank NCCL wait skew for stragglers, run periodic parity/canary checks for SDC, and quarantine bad batches on loss spikes.
- **Use fencing epochs everywhere:** Prevent zombie ranks from corrupting distributed checkpoint manifests after network partitions.
- **Keep precision where updates accumulate:** Muon removes the second-moment buffer on 2D matrices to save substantial memory, while FP8 speed still depends on high-precision master weights and reductions.

---

## Learning Resources

### YouTube (Search Terms)
- "Meta Llama 3 infrastructure reliability 16384 H100"
- "ByteDance MegaScale 10000 GPUs fault tolerance"
- "PyTorch Distributed Checkpoint DCP async checkpointing"
- "Muon optimizer Newton-Schulz explained"

### Books & Courses
- *Designing Data-Intensive Applications* — Martin Kleppmann (fencing tokens, grey failures, consensus metadata)
- *The Llama 3 Herd of Models* (Section 3.3 Infrastructure & Reliability)

### Articles
- "Muon: An optimizer for hidden layers in neural networks" (Keller Jordan blog)
- "Moonlight: Muon is Scalable for LLM Training" (Moonshot AI technical report)
- "A Higher Order Estimate of the Optimum Checkpoint Interval for Restart Dumps" (John Daly, 2006)
- "DeepSeek-V3 Technical Report" (FP8 mixed-precision training framework)

---

[← Previous: Distributed Training & 5D Parallelism](../04-distributed-training-and-5d-parallelism/README.md) | [Next: Continued Pre-Training, Merging & Pruning →](../06-continued-pretraining-model-merging-and-pruning/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
