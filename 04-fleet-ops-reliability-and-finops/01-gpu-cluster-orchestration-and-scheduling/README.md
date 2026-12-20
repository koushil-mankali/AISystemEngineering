# GPU Cluster Orchestration & Scheduling

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01-01 - Disaggregated Prefill-Decode Architecture](../../01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md), [Scaling and Background Jobs](../../../AIEngineering/07-production/05-scaling-and-background-jobs/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Explain why standard Kubernetes `Deployment` scheduling deadlocks and degrades multi-GPU AI workloads.
- Choose between **Kubernetes + Kueue**, **Volcano**, **Ray**, and **Slurm** for training, inference, and RL clusters.
- Enforce **gang scheduling** and **NVLink/spine-leaf topology-aware placement** so tensor-parallel ranks stay inside high-bandwidth domains.
- Select the right GPU sharing mechanism (**MIG**, **MPS**, or **time-slicing**) based on fault-isolation and VRAM-isolation requirements.
- Design mixed training + inference bin-packing with priority-based preemption and minimal eviction blast radius.

---

## Introduction

Imagine booking a 12-person wedding dinner at a restaurant whose reservation system only seats one guest at a time wherever a chair opens up. Three guests sit at the bar, four squeeze near the kitchen, and five wait outside until midnight because no single table can fit the remaining group. Worse, the guests already seated refuse to give up their chairs because they are waiting for the other nine to toast before ordering.

That is what happens when you hand multi-GPU AI workloads to a default web-app orchestrator. In AI infrastructure, coordinating GPUs, network fabrics, queues, and preemption as indivisible units is called **GPU cluster orchestration and scheduling**.

---

## The Problem It Solves

As a backend engineer, you are used to treating stateless Node.js pods as interchangeable cattle: if 4 replicas fit on 4 random nodes, traffic flows fine. Multi-GPU serving and distributed training break every assumption behind default `kube-scheduler` bin-packing:

- **Partial-allocation deadlocks:** Two 8-GPU jobs each grab 4 GPUs on a 12-GPU pool; neither can start its NCCL collective (`all-reduce`), so both sit idle burning thousands of dollars per hour while blocking smaller jobs.
- **Silent topology splits:** Placing two tensor-parallel (`TP=2`) ranks across two racks forces every transformer layer's `all-reduce` over leaf-spine Ethernet/InfiniBand instead of NVLink, multiplying step latency by 5–20x (varies by fabric and GPU generation).
- **Queue blindness:** Kubernetes treats pending pods as an unordered pile with flat namespace quotas. Without job-level queues, a runaway experiment starves production serving or breaks team budgets.
- **All-or-nothing GPU waste:** A 4B-parameter embedding service uses 12% of an 80 GB H100/H200-class GPU, yet Kubernetes allocates the whole card by default unless you configure sharing carefully.
- **Bad preemption victims:** Evicting one pod of an 8-node training job forces all 8 nodes to roll back to the last checkpoint, wasting far more GPU-hours than evicting a single-card notebook.

---

## Core Concepts

### Gang Scheduling and All-or-Nothing Admission

**Gang scheduling** guarantees that all `N` pods (workers/ranks) of a distributed job start together, or none of them consume GPUs. Unlike a web `Deployment` that happily serves 50% traffic with 2 of 4 pods ready, a `TP=4` inference replica or `FSDP` training job cannot compute a single token until every rank joins the process group.

In Kubernetes, **Volcano** implements this via a `PodGroup` (`minMember: N`), **Kueue** implements it at the queue-admission layer (gating whole `Job` / `JobSet` objects via `ClusterQueue` quotas before pods even hit `kube-scheduler`), and **Ray** uses **Placement Groups** (`STRICT_PACK` / `SPREAD`) for actor gangs. Think of it as **two-phase commit for compute slots** — reserve everything or hold nothing.

```mermaid
flowchart TD
    Q["Job Queue (Kueue / Slurm / Volcano)"] --> G{"All N GPUs in target topology free?"}
    G -- "Yes" --> B["Atomically bind all N pods"]
    G -- "No" --> P{"Lower-priority job preemptible?"}
    P -- "Yes" --> E["Checkpoint and evict whole victim gang"]
    E --> B
    P -- "No" --> W["Stay queued (zero GPUs held)"]
```

![Diagram 1](./images/diagram-1.svg)


### Topology-Aware Placement

Modern AI nodes are nested communication hierarchies, not flat pools. Inside a single 8-GPU server, GPUs talk over **NVLink / NVSwitch** (hundreds of GB/s bidirectional per GPU, sub-microsecond hops). Across servers in the same rack, GPUs share a **top-of-rack (ToR) switch** over InfiniBand or RoCEv2 Ethernet. Across racks, traffic traverses **spine switches** where oversubscription and tail latency spike.

**Topology-aware placement** assigns tight communication groups to tight network domains:

- **Tensor Parallelism (TP):** Pin strictly inside **one NVLink domain** (single node or multi-node NVLink rack such as GB200 NVL72).
- **Pipeline / Expert Parallelism (PP / EP):** Keep inside one **leaf/rack domain** or high-radix rail-optimized InfiniBand fabric.
- **Data Parallelism (DP):** Most tolerant of spine hops, though keeping ranks in the same spine pod improves gradient `all-reduce` determinism.

```mermaid
flowchart LR
    subgraph Spine["Spine Layer (Oversubscribed / Higher Latency)"]
        S1["Spine Switch 1"]
    end
    subgraph RackA["Rack A (ToR Leaf A - IB / RoCE)"]
        N1["Node 1: 8 GPUs (NVLink Domain)"]
        N2["Node 2: 8 GPUs (NVLink Domain)"]
    end
    subgraph RackB["Rack B (ToR Leaf B - IB / RoCE)"]
        N3["Node 3: 8 GPUs (NVLink Domain)"]
    end
    S1 --- RackA
    S1 --- RackB
    N1 --- N2
```

![Diagram 2](./images/diagram-2.svg)


Notice the rule of thumb for **Kubernetes + Kueue Topology-Aware Scheduling (TAS)** or **Slurm `--switches`**: never let `kube-scheduler` optimize only for free GPU count; encode `topology.kubernetes.io/zone`, rack/leaf labels, and NVLink domain IDs so placement respects bandwidth cliffs.

### The Four Orchestrators: Kueue, Volcano, Ray, Slurm

No single scheduler dominates every AI workload. Match the control plane to job churn, heterogeneity, and multi-tenancy:

| Orchestrator | Sweet Spot | Admission & Gang Unit | Key Superpower | Weak Spot |
|---|---|---|---|---|
| **K8s + Kueue** | Multi-team platform running serving, fine-tuning, batch on shared K8s | `Workload` (`Job`, `JobSet`, `RayJob`) via `LocalQueue` / `ClusterQueue` | **Cohort borrowing**, fair sharing, hierarchical quotas, TAS | Delegates pod-level placement to `kube-scheduler` / Volcano |
| **Volcano** | Batch/HPC & distributed training already committed to Kubernetes | `PodGroup` (`minMember`) + queues | Mature gang scheduling, bin-pack/DRF plugins, task-level priority | Extra scheduler CRDs and upgrade coupling to K8s versions |
| **Ray** | Heterogeneous CPU+GPU pipelines, agentic RL (PPO/GRPO), dynamic serving | `PlacementGroup` + logical actor/task DAGs | Sub-second task dispatch, fractional GPU labels, mixed CPU/GPU autoscaling | Less mature hard multi-tenant isolation & quota borrowing than Kueue/Slurm |
| **Slurm** | Dedicated pre-training / research superclusters (bare metal IB) | Exclusive node allocations via `sbatch` / `srun` | Battle-tested backfill, switch-topology awareness, minimal OS overhead | Weak fit for HTTP microservices, ingress, and rolling API deploys |

A very common December 2026 production architecture layers them: **Slurm** owns dedicated bare-metal pre-training islands, **K8s + Kueue** governs the shared company fleet with multi-team quotas and Cohort borrowing, and **Ray** (`KubeRay`) runs inside Kueue-admitted slices for dynamic RL rollouts or model-composition serving pipelines.

### GPU Sharing: MIG vs MPS vs Time-Slicing

Buying an 80–141 GB GPU to serve a tiny classifier or dev notebook wastes money unless you share the card. NVIDIA provides three sharing layers with very different isolation guarantees — treat them like the difference between **VMs, threads in one process, and preemptive OS multitasking**:

| Mechanism | Compute Partition | VRAM Isolation | Fault Isolation | Latency Jitter | Best Fit |
|---|---|---|---|---|---|
| **MIG** (Multi-Instance GPU) | Dedicated SMs & L2 slice per instance | **Hard** (hardware enforced) | **Hard** (Xid crash stays inside slice) | Very low | Multi-tenant production inference for small models |
| **MPS** (Multi-Process Service) | Concurrent CUDA kernels share SMs | **Soft** (process can OOM peers unless capped) | **Shared** (one bad fault can tear down server) | Medium (no strict QoS) | Trusted single-tenant co-location (e.g. embedding + reranker) |
| **Time-Slicing** | Serial context-switching of kernels | **None** (shared flat HBM pool) | **Shared** (one OOM kills neighbor) | High (context switch spikes) | Dev/staging notebooks, bursty low-SLA batch |

Warning for architects: **MIG cannot be re-partitioned dynamically while workloads hold slices** on the same GPU without draining that slice profile first (dynamic MIG requires draining/reconfiguring profiles). Also note MIG is only supported on datacenter architectures (A100/H100/H200/B200-class — exact slice counts vary by SKU, e.g. up to 7 slices on A100/H100).

```mermaid
flowchart TD
    G["Physical GPU (80+ GB HBM)"]
    G --> MIG["MIG: Hardware Slices (Isolated SMs + VRAM + Faults)"]
    G --> MPS["MPS: Concurrent Kernels (Shared Fault Domain)"]
    G --> TS["Time-Slicing: Serial Context Switch (No VRAM Guard)"]
```

![Diagram 3](./images/diagram-3.svg)


### Mixed Training + Inference Bin-Packing and Preemption

Production fleets bleed cash when inference sits at 30% utilization overnight while training waits in a separate silo. Blending them works when you apply **Kueue Cohorts** or **Volcano priority queues**:

1. **Serving (High Priority, Non-Preemptible):** Guaranteed quota in `Cohort` plus borrowing headroom during daytime spikes.
2. **Fine-Tuning / Eval (Medium Priority, Checkpoint-Preemptible):** Runs on idle daytime/nighttime GPUs; catches `SIGTERM` with a grace window (`terminationGracePeriodSeconds`) to flush state to object storage.
3. **Research / Dev / Batch Backfill (Low Priority, Reclaimable):** Instantly reclaimed whenever serving scales out or a higher-priority Cohort member demands its nominal quota.

Remember the **fragmentation tax**: packing small 1-GPU dev jobs across four different 8-GPU nodes leaves 7 free GPUs per node — plenty in total (28 free!), zero nodes capable of fitting an 8-GPU `TP=8` job. Always enable **best-fit bin-packing** (fill the fullest eligible node first) for small jobs so empty 8-GPU islands stay contiguous for large gangs.

---

## How It Works (Step by Step)

Trace how a multi-GPU serving replica (`TP=4`, high priority) gets admitted on a mixed K8s + Kueue + Volcano cluster:

1. **Submission:** CI/platform controller submits a `Job` or `LeaderWorkerSet` tagged `kueue.x-k8s.io/queue-name: prod-serving`.
2. **Admission Gating (`LocalQueue` → `ClusterQueue`):** Kueue checks nominal quota and Cohort borrowable quota. Because the job sits suspended (`spec.suspend: true`), zero pods exist in etcd pressure or hold partial GPUs.
3. **Fair-Share & Preemption Check:** If the Cohort lacks 4 GPUs, Kueue selects the lowest-priority **reclaimable workload** inside borrowing queues, marks it for eviction, and waits for its pods to terminate (or flush checkpoint).
4. **Gang Creation:** Once admitted, Kueue unsuspends the job and creates all 4 rank pods under a Volcano `PodGroup` (or K8s scheduling-gates / TAS assignment).
5. **Topology Filtering & Bin-Pack Scoring:** Scheduler filters nodes where **4 free GPUs share one NVLink domain** (`topology-domain`), then scores candidates to pack tightly (avoiding splitting an empty 8-GPU node unnecessarily).
6. **Atomic Binding & NCCL Rendezvous:** All 4 pods bind together, start containers, discover peer ranks, and initialize the NVLink communicator without deadlock.

```mermaid
sequenceDiagram
    participant Dev as Platform API
    participant K as Kueue Controller
    participant C as Low-Prio Training Job
    participant S as Gang/Topo Scheduler
    participant N as 8-GPU NVLink Node
    Dev->>K: Submit TP=4 Serve Job (suspended)
    K->>K: Check ClusterQueue + Cohort quota
    K->>C: Trigger preemption (SIGTERM + grace)
    C-->>K: Checkpoint saved, GPUs released
    K->>S: Unsuspend gang (4 ranks, same NVLink)
    S->>N: Atomic bind all 4 ranks onto 1 node
    N-->>Dev: Ranks ready, NCCL online
```

![Diagram 4](./images/diagram-4.svg)


---

## Hands-On Example

Let's run a self-contained Node.js 22+ simulator (`ch01-gang-scheduler.mjs`) comparing a **naive per-pod scheduler** against a **topology-aware gang scheduler with priority preemption** across 2 racks (4 nodes, 8 GPUs each, each node representing one NVLink domain).

```js
// ch01-gang-scheduler.mjs — Naive per-pod vs gang + topology + preemption.
const makeNodes = () => [
  { id: "r1-n1", rack: "rack-a", running: [{ id: "batch-1", prio: 10, gpus: 4 }, { id: "batch-2", prio: 10, gpus: 2 }] },
  { id: "r1-n2", rack: "rack-a", running: [{ id: "batch-3", prio: 10, gpus: 4 }, { id: "dev-nb", prio: 5, gpus: 2 }] },
  { id: "r2-n1", rack: "rack-b", running: [{ id: "serve-a", prio: 90, gpus: 6 }] },
  { id: "r2-n2", rack: "rack-b", running: [{ id: "serve-b", prio: 90, gpus: 6 }] },
];
const recalc = (nodes) => nodes.map((n) => ({ ...n, free: 8 - n.running.reduce((s, j) => s + j.gpus, 0) }));

function scheduleNaive(nodes, job) {
  let rem = job.gpus;
  const plan = [];
  for (const n of nodes) {
    const take = Math.min(rem, n.free);
    if (take > 0) { plan.push(`${n.id}(${n.rack}):${take}`); n.free -= take; rem -= take; }
  }
  if (rem > 0) return `DEADLOCK/PARTIAL: holds ${job.gpus - rem}/${job.gpus} GPUs [${plan.join(", ")}]`;
  const racks = new Set(plan.map((p) => p.split("(")[1].split(")")[0]));
  return `PLACED [${plan.join(", ")}] crossNode=${plan.length > 1} crossRack=${racks.size > 1}`;
}

function scheduleGangTopo(nodes, job) {
  const fit = nodes.filter((n) => n.free >= job.gpus).sort((a, b) => a.free - b.free);
  if (fit[0]) {
    fit[0].running.push(job);
    return `PLACED_LOCAL node=${fit[0].id} (freeLeft=${fit[0].free - job.gpus})`;
  }
  const candidates = nodes.map((n) => {
    const victims = [...n.running].filter((j) => j.prio < job.prio).sort((a, b) => a.prio - b.prio);
    let freed = n.free;
    const evicted = [];
    for (const v of victims) {
      if (freed >= job.gpus) break;
      freed += v.gpus;
      evicted.push(v);
    }
    return { node: n, freed, evicted, cost: evicted.reduce((s, v) => s + v.prio * v.gpus, 0) };
  }).filter((c) => c.freed >= job.gpus).sort((a, b) => a.cost - b.cost || a.evicted.length - b.evicted.length);

  if (!candidates[0]) return `QUEUED: no single NVLink node can free ${job.gpus} GPUs`;
  const best = candidates[0];
  const ids = new Set(best.evicted.map((v) => v.id));
  best.node.running = best.node.running.filter((j) => !ids.has(j.id));
  best.node.running.push(job);
  return `PREEMPT_AND_PLACE node=${best.node.id} evicted=[${best.evicted.map((v) => v.id).join(",")}]`;
}

const jobs = [
  { id: "serve-tp4", prio: 100, gpus: 4 },
  { id: "train-tp8", prio: 50, gpus: 8 },
];

console.log("=== Naive Per-Pod Scheduler ===");
const naiveNodes = recalc(makeNodes());
for (const j of jobs) console.log(j.id, "->", scheduleNaive(naiveNodes, j));

console.log("\n=== Gang + Topology + Priority Preemption ===");
let gangNodes = recalc(makeNodes());
for (const j of jobs) {
  console.log(j.id, "->", scheduleGangTopo(gangNodes, j));
  gangNodes = recalc(gangNodes);
}
console.log("Final free GPUs/node:", gangNodes.map((n) => `${n.id}:${n.free}`).join(" "));
```

Verified output (`node ch01-gang-scheduler.mjs`):

```text
=== Naive Per-Pod Scheduler ===
serve-tp4 -> PLACED [r1-n1(rack-a):2, r1-n2(rack-a):2] crossNode=true crossRack=false
train-tp8 -> DEADLOCK/PARTIAL: holds 4/8 GPUs [r2-n1(rack-b):2, r2-n2(rack-b):2]

=== Gang + Topology + Priority Preemption ===
serve-tp4 -> PREEMPT_AND_PLACE node=r1-n2 evicted=[dev-nb]
train-tp8 -> PREEMPT_AND_PLACE node=r1-n1 evicted=[batch-1,batch-2]
Final free GPUs/node: r1-n1:0 r1-n2:0 r2-n1:2 r2-n2:2
```

What this demonstrates:

- The naive scheduler splits `serve-tp4` across two nodes (destroying NVLink latency for every token) and leaves `train-tp8` holding 4 deadlocked GPUs across `rack-b`.
- Best-fit + preemption picks `dev-nb` (priority 5, 2 GPUs) on `r1-n2` instead of disturbing `serve-a` or `batch-1`, keeping `serve-tp4` fully inside one NVLink domain.
- `train-tp8` then evicts `[batch-1, batch-2]` on `r1-n1` because their combined eviction cost (`10*4 + 10*2 = 60`) beats touching higher-priority serving nodes (`r2-n1` and `r2-n2` cannot even qualify because `serve-a/b` exceed priority 50).

---

## Real-World Examples / In Practice

| Name | Category | Why Teams Pick It |
|---|---|---|
| **Kueue** (`ClusterQueue` + `Cohort`) | K8s job queueing | Multi-team borrowing, preemption policies, Topology-Aware Scheduling on EKS/GKE/AKS |
| **Volcano** (`PodGroup`) | K8s batch scheduler | Mature gang scheduling and bin-packing plugins for PyTorchJob / MPIJob |
| **KubeRay + Ray Placement Groups** | Distributed actor layer | Fast dynamic scheduling for heterogeneous CPU+GPU serving and RLHF/GRPO pipelines |
| **Slurm** (`sbatch` / `srun` / backfill) | HPC cluster manager | Bare-metal InfiniBand training clusters needing near-zero scheduler overhead |
| **NVIDIA GPU Operator + DRA** | Device plugin / allocation | Dynamic Resource Allocation (DRA) replaces brittle extended-resource integer counts for MIG/topology |

**Important nuance:** In production, **preemption without graceful checkpointing wastes more compute than it saves**. Always wire `Kueue` / `Volcano` eviction hooks to a checkpoint flush handler and track **wasted GPU-hours from evicted jobs** (goodput), not just raw GPU allocation percentage.

### Practical meaning for Node.js backend engineers

Here is an illustrative (untested config) Kubernetes `ClusterQueue` + Volcano `PodGroup` skeleton showing how Cohort borrowing and gang scheduling appear in declarative YAML that your platform APIs emit:

```yaml
# Untested illustrative config — adapt apiVersions to your Kueue/Volcano release.
apiVersion: kueue.x-k8s.io/v1beta1
kind: ClusterQueue
metadata:
  name: team-llm-prod
spec:
  cohort: shared-h100-fleet
  preemption:
    reclaimWithinCohort: LowerPriority
    withinClusterQueue: LowerPriority
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu"]
      flavors:
        - name: h100-80g-nvlink
          resources:
            - name: "nvidia.com/gpu"
              nominalQuota: 32
              borrowingLimit: 16
---
apiVersion: scheduling.volcano.sh/v1beta1
kind: PodGroup
metadata:
  name: vllm-tp4-gang
spec:
  minMember: 4
  queue: prod-serving
  priorityClassName: serving-critical
```

- Think of `nominalQuota` + `borrowingLimit` as **database connection-pool min/max per tenant** inside a shared PgBouncer cluster.
- `reclaimWithinCohort: LowerPriority` lets a borrowing training team run freely at 3 AM while guaranteeing production serving takes GPUs back immediately at 9 AM.
- `minMember: 4` guarantees either all 4 TP ranks start together or zero pods occupy a single card.
- In Kubernetes, your Node.js control-plane API simply writes `Job` / `LeaderWorkerSet` CRs with `queue-name` labels — never write raw pod-placement loops yourself.

---

## Trade-offs and When NOT to Use It

| Decision | Benefit | Cost / Trade-off | When NOT to Use |
|---|---|---|---|
| **Gang scheduling everywhere** | Prevents deadlocks and partial NCCL hangs | Head-of-line blocking for huge gangs unless backfill/preemption is tuned | Single-GPU stateless embedding workers |
| **MIG hard partitioning** | Hardware VRAM + fault isolation for small models | Fixed profile shapes; draining needed to resize slices | Large LLMs needing full HBM or variable-sized batch spikes |
| **MPS co-location** | Higher utilization than static MIG for trusted models | Shared fault domain; one CUDA bug can kill peers | Strict multi-tenant isolation boundaries |
| **Time-slicing** | Zero setup, arbitrary oversubscription ratio | No VRAM guard; tail latency spikes violently | Any SLA-bound production inference |
| **Shared mixed cluster** | Dramatically higher 24h utilization | Complex preemption, noisy storage/network, harder capacity planning | Regulated single-purpose prod pool with tiny budget savings |

---

## Failure Modes and Debugging

- **Symptom: Cluster reports 24 free GPUs, yet a `TP=8` job stays `Pending` indefinitely.**
  - *Cause:* Checkerboard fragmentation (e.g. 3 free GPUs on each of 8 nodes) or wrong `nodeSelector` topology label.
  - *Fix:* Run `kubectl describe podgroup` / Kueue admission checks; inspect per-node free GPU histograms; switch small jobs to best-fit bin-packing and enable periodic defragmentation/consolidation (descheduler or batch eviction).
- **Symptom: `TP=4` inference latency suddenly jumps 6x after a node reboot.**
  - *Cause:* Scheduler placed 1 rank on a different node/rack or an NVLink lane degraded to PCIe fallback.
  - *Fix:* Run `nvidia-smi topo -m` inside the pod; alert if `NCCL_DEBUG=INFO` shows `NET/Socket` instead of `NVLink` or `NET/IB` for intra-node collectives.
- **Symptom: Co-located MPS pod vanishes with `CUDA error: out of memory` when a neighbor spikes.**
  - *Cause:* MPS lacks hardware VRAM enforcement.
  - *Fix:* Set per-process pinned memory limits or migrate production multi-tenant models to MIG or dedicated cards.
- **Symptom: Preemption thrashing (batch job gets killed every 10 minutes before reaching checkpoint interval).**
  - *Cause:* Missing cooldown/back-off or eviction priority gap too narrow.
  - *Fix:* Add a minimum runtime grace or backfill threshold before admitting jobs whose expected time-to-checkpoint exceeds available headroom.

---

## Common Misconceptions

- **"Kubernetes already schedules GPUs natively, so we only need `resources.limits: nvidia.com/gpu: 4`."**
  That handles integer card counting per single pod, nothing more. It does not guarantee gang admission across multiple pods, NVLink/rack affinity, fair-share team borrowing, or multi-pod victim eviction.
- **"GPU utilization at 95% means our cluster is well-scheduled."**
  Raw `nvidia-smi` utilization counts any kernel occupying an SM — including spins waiting on straggling `all-reduce` peers or fragmented cross-rack hops. Measure **Model FLOPs Utilization (MFU)** / **tokens-per-GPU-second** (goodput), not clock occupancy.
- **"Time-slicing turns one 80 GB GPU into four 20 GB GPUs."**
  False. Time-slicing only shares compute cycles sequentially; every container still sees the same flat 80 GB pool and can OOM all neighbors instantly. Only **MIG** enforces hardware VRAM partitions.
- **"Slurm is dead now that Kubernetes won containers."**
  Not in December 2026. Most large bare-metal pre-training islands still run Slurm (or Slurm-on-K8s bridges) because its backfill scheduler and switch-aware allocations handle thousands of tightly coupled nodes with lower control-plane churn.

---

## Choosing an Orchestrator for Your Situation

1. **What is the primary workload shape?**
   - Long-lived HTTP LLM APIs mixed with internal team fine-tuning/batch → **Kubernetes + Kueue** (plus Volcano if you need heavy pod-level gang plugins).
   - Dedicated bare-metal multi-hundred-node pre-training runs → **Slurm**.
2. **Do you need dynamic CPU+GPU actor graphs (e.g., RL rollouts calling sandboxes + reward models)?**
   - Yes → Layer **Ray** (`KubeRay`) inside Kueue-admitted slices so Ray handles sub-second actor scheduling while Kueue handles org quotas.
   - No, static serving replicas or PyTorch DDP jobs → Stay directly on **K8s + Kueue / LeaderWorkerSet**.
3. **Should small models share a GPU via MIG, MPS, or time-slicing?**
   - Untrusted tenants or strict P99 latency SLA → **MIG**.
   - Single-tenant trusted pipeline (embedding + reranker) chasing peak throughput → **MPS** with strict memory caps.
   - Non-SLA dev/staging notebooks → **Time-slicing**.

---

## Interview Tips

When asked *"How would you design a shared GPU cluster for training and inference across 5 product teams?"*, anchor your answer on four pillars:

1. **Admission layer before placement:** Separate quota/fair-share/borrowing (**Kueue `ClusterQueue` + `Cohort`**) from low-level pod placement (**gang `PodGroup` + NVLink/rack topology**).
2. **Defragmentation & bin-packing:** Explain why 24 free GPUs across 8 nodes cannot launch an 8-GPU job — mention best-fit packing and priority eviction cost.
3. **Hardware isolation story:** Contrast **MIG** (hard SM+VRAM+fault isolation) vs **MPS** (shared fault domain) vs **time-slicing** (no memory isolation).
4. **Goodput metric:** Note that preemption without checkpointing kills effective throughput, so tie scheduling SLAs to **job wait time, preemption-wasted GPU-hours, and P99 TTFT/ITL** rather than bare card utilization.

---

## Exercises

1. *(Easy)* A cluster has 4 nodes with 8 GPUs each. Node free counts are `[2, 2, 2, 2]`. How many 4-GPU `TP=4` serving replicas requiring NVLink locality can start? Explain why.
   <details><summary>Answer</summary>Zero. Although 8 GPUs are free globally, no single node (NVLink domain) has 4 contiguous free GPUs. You must preempt/consolidate at least 2 GPUs on one node before admitting the replica.</details>

2. *(Medium)* You co-locate a customer-facing reranker and an experimental PDF extractor on one H100 using MPS. The extractor segfaults a CUDA kernel. What happens to the reranker, and what change prevents it?
   <details><summary>Answer</summary>Because MPS shares one CUDA server/fault domain, a fatal GPU fault (e.g., illegal memory access / Xid) can tear down both processes. Switch to **MIG** slices (hardware SM, memory, and fault isolation) or separate physical GPUs.</details>

3. *(Medium)* Why does Kueue set `spec.suspend: true` on queued jobs instead of letting them create pending pods directly in Kubernetes?
   <details><summary>Answer</summary>Pending pods consume etcd/apiserver/scheduler watch churn, risk partial-gang deadlocks if the scheduler binds some ranks early, and prevent centralized Cohort fair-share borrowing and clean preemption ordering before resources are touched.</details>

4. *(Hard)* Extend `ch01-gang-scheduler.mjs` mentally to schedule a **2-node `TP=8, DP=2` (16-GPU) job** inside a multi-rack cluster. What extra topology scoring rule must you add beyond single-node best-fit?
   <details><summary>Answer</summary>Require **two 8-GPU nodes sharing the same ToR/leaf rack switch** first (minimizing spine hops for DP/PP collectives) before falling back to cross-rack placement. Score candidate racks by `(spineHops, evictedPriorityWeightedGpuCount, residualFragmentedNodes)` and bind all 16 GPUs atomically.</details>

---

## Key Takeaways

- **Default `kube-scheduler` breaks on multi-GPU gangs:** It lacks all-or-nothing admission, NVLink awareness, and Cohort borrowing, causing deadlocks and silent cross-rack slowdowns.
- **Gang scheduling is two-phase commit for GPUs:** Either every rank binds in the required topology domain, or zero cards are consumed.
- **Keep TP inside NVLink, PP/EP inside a rack:** Crossing a network-bandwidth cliff turns sub-millisecond collectives into tail-latency disasters.
- **Layer your orchestrators pragmatically:** Use Kueue/Volcano for org quotas and batch gangs on K8s, Ray for dynamic CPU+GPU actor DAGs, and Slurm for dedicated bare-metal training islands.
- **Pick GPU sharing by fault domain:** MIG isolates SMs, VRAM, and faults in hardware; MPS shares faults for throughput; time-slicing gives zero memory safety.
- **Optimize goodput, not bare utilization:** Best-fit bin-packing, checkpoint-aware preemption, and tracking wasted GPU-hours keep mixed clusters honest.

---

## Learning Resources

### YouTube (Search Terms)
- "Kubernetes Kueue gang scheduling Cohort borrowing deep dive"
- "Volcano vs Kueue vs Ray GPU orchestration"
- "NVIDIA MIG vs MPS vs time-slicing architecture"
- "Slurm topology-aware scheduling InfiniBand AI clusters"

### Books & Courses
- *Kubernetes Up & Running* (Scheduling, Taints, Affinity fundamentals)
- *Designing Data-Intensive Applications* (Distributed consensus intuition for gang admission)
- Linux Foundation / CNCF free courses on Kubernetes Scheduling & Batch Workloads (Kueue)

### Articles
- Kueue official documentation: Concepts (ClusterQueue, Cohort, Preemption, Topology-Aware Scheduling)
- NVIDIA Multi-Instance GPU (MIG) & Multi-Process Service (MPS) User Guides
- Ray documentation: Placement Groups & KubeRay architecture

---

[Next: Autoscaling, Cold Starts & Multi-Region Fleets →](../02-autoscaling-cold-starts-and-multi-region-fleets/README.md) | [Back to 04 - Fleet Ops, Reliability & FinOps Index](../README.md)
