# Distributed Training & 5D Parallelism

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 2 hrs | **Difficulty:** Advanced
> **Prerequisites:** [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md), [00-04 - Architecture Impact of Attention & MoE](../../00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md), [08-01 - Accelerators & AI Silicon Architecture](../../08-silicon-numerics-and-data-foundations/01-accelerators-and-ai-silicon-architecture/README.md)

---

## What You'll Learn

By the end you can:

- Compute the **16-bytes-per-parameter** static memory footprint of mixed-precision AdamW training and explain how ZeRO-1/2/3 and FSDP/FSDP2 shard it.
- Choose between **Tensor Parallelism (TP)**, **Sequence Parallelism (SP)**, **Pipeline Parallelism (PP: 1F1B vs Zero-Bubble)**, **Context Parallelism (CP: Ring Attention vs Ulysses)**, and **Expert Parallelism (EP)**.
- Map a **5D parallelism** grid onto physical datacenter topology (intra-node NVLink vs inter-node InfiniBand/RoCEv2).
- Diagnose communication bottlenecks, pipeline bubbles, and activation-memory OOMs during large-scale training runs.

---

## Introduction

A single 80 GB GPU cannot hold a 70B-parameter model in training any more than a single Postgres node can hold a petabyte warehouse. Splitting the job across thousands of GPUs is easy to say and hard to wire: some splits need nanosecond-fast local NVLink because they synchronize twice per transformer layer, while other splits tolerate cross-rack Ethernet or InfiniBand because they only pass activations once every dozen layers.

**5D Parallelism** is the art of slicing a neural network simultaneously along five independent axes — **Data (DP/FSDP)**, **Tensor (TP)**, **Pipeline (PP)**, **Context (CP)**, and **Expert (EP)** — so every byte of model state and activation memory fits in HBM while collective communication hides behind Tensor Core math.

---

## The Problem It Solves

In mixed-precision BF16 training with FP32 AdamW, each parameter needs **16 bytes of static state** before counting a single activation tensor:

| Tensor | Precision | Bytes / Param |
|---|---|---:|
| Model weights | BF16 | 2 |
| Gradients | BF16 | 2 |
| FP32 master weights | FP32 | 4 |
| AdamW first moment (`m`) | FP32 | 4 |
| AdamW second moment (`v`) | FP32 | 4 |
| **Total static state** | — | **16** |

For a 70B model, `70e9 * 16 = 1.12 TB` of static state alone — plus tens of gigabytes of activations per GPU. Without coordinated sharding across all five dimensions, clusters either OOM immediately or spend 60% of wall-clock time stalled on network collectives.

---

## Core Concepts

### Data Parallelism & ZeRO / FSDP / FSDP2

- **DDP:** Every GPU holds a full `16 * P` copy and runs `AllReduce` on gradients after backward. Simple, fast, fails as soon as `16 * P` + activations exceeds one GPU.
- **ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP):** Progressively shard optimizer states (ZeRO-1: `4 + 12/N`), gradients (ZeRO-2: `2 + 14/N`), and weights (ZeRO-3 / FSDP: `16/N` bytes/param). FSDP gathers full weights via `AllGather` right before each layer's forward/backward and scatters gradients via `ReduceScatter` right after, overlapping communication with compute.
- **FSDP2:** Uses per-parameter `DTensor` sharding instead of flat parameter flattening, avoiding extra copy buffers and simplifying composable 2D/3D/5D meshes in PyTorch.

### Tensor Parallelism (TP) & Sequence Parallelism (SP)

**Tensor Parallelism (Megatron-style)** splits each MLP and Attention weight matrix across GPUs (column-parallel followed by row-parallel), requiring **two `AllReduce` collectives per layer** in forward and two in backward. Because every layer blocks on those collectives, TP must stay inside a high-bandwidth **intra-node NVLink/NVSwitch domain** (typically `TP <= 8`).

**Sequence Parallelism (SP)** shards LayerNorm/RMSNorm and Dropout activations along the sequence dimension across the same TP group, replacing each `AllReduce` with `AllGather` (before matmul) + `ReduceScatter` (after matmul) — same total communication bytes, `TP`x less activation memory!

### Pipeline Parallelism (PP): 1F1B & Zero-Bubble

**Pipeline Parallelism** places contiguous layer blocks on different nodes (`PP` stages) and passes activations point-to-point across InfiniBand. Because stage 0 must wait for stage `PP-1` to finish forward and backward, naive GPipe leaves idle **pipeline bubbles**.

- **1F1B (One-Forward-One-Backward):** Starts backward microbatches as soon as the first microbatch finishes the last stage, capping peak activation memory to `O(PP)` microbatches instead of `O(M)`.
- **Interleaved 1F1B:** Gives each GPU `v` non-contiguous layer chunks, shrinking the bubble by `v`x at the cost of `v`x more point-to-point communication.
- **Zero-Bubble PP (ZB-H1/H2):** Splits each backward pass into **activation gradient (`B_input`)** and **weight gradient (`B_weight`)**. Because `B_weight` has no dependency on earlier pipeline stages, the scheduler slides `B_weight` work into idle bubble slots, driving pipeline bubbles near zero when `m >= 2 * PP`.

```mermaid
flowchart LR
    subgraph "1F1B Schedule (4 stages)"
        S0["Stage 0: F1 F2 F3 F4 ... B1 B2 B3 B4"]
        S1["Stage 1:   F1 F2 F3 F4 B1 B2 B3 B4"]
        S2["Stage 2:     F1 F2 F3 B1 F4 B2 B3 B4"]
        S3["Stage 3:       F1 B1 F2 B2 F3 B3 F4 B4"]
    end
```

![Diagram 1](./images/diagram-1.svg)


### Context Parallelism (CP): Ring Attention vs Ulysses

When sequence lengths hit 128K–1M+ tokens, activations for one sequence overflow a single node. **Context Parallelism** shards the sequence across `CP` GPUs:

- **Ring Attention:** Each GPU holds `1/CP` of `Q, K, V`. GPUs pass `K, V` blocks around a ring while computing FlashAttention on the local `Q` chunk, hiding P2P ring traffic behind attention FLOPs. Works cleanly with GQA/MQA/MLA.
- **DeepSpeed Ulysses:** Runs an `All-to-All` to switch from sequence-sharded to **head-sharded**, runs local FlashAttention on full sequences for `H/CP` heads, then runs `All-to-All` back. Very low latency on NVLink, but limited by `CP <= num_kv_heads` (awkward for GQA with 8 KV heads).

### Expert Parallelism (EP)

For **Mixture-of-Experts (MoE)** models, **Expert Parallelism** places distinct routed experts on different GPUs and routes tokens via **`All-to-All` dispatch and combine**. EP scales parameter capacity without multiplying FLOPs per token, provided router load balancing keeps every EP rank busy.

```mermaid
flowchart TD
    G["5D Mesh on Physical Topology"] --> INTRA["Intra-Node NVLink (8 GPUs)"]
    G --> INTER["Inter-Node InfiniBand / RoCEv2"]
    INTRA --> TP["TP + SP (layers split across 8 GPUs)"]
    INTER --> PP["PP (stages across racks, P2P)"]
    INTER --> CP["CP (Ring Attention / Ulysses)"]
    INTER --> EP["EP (MoE experts, All-to-All)"]
    INTER --> DP["DP / FSDP (replicas, ReduceScatter / AllGather)"]
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

1. **Assign intra-node NVLink first.** Set `TP = 8` (with SP) inside each 8-GPU server so latency-sensitive `AllGather`/`ReduceScatter` never hits the NIC.
2. **Place EP & CP.** If training an MoE or >64K context model, allocate `EP` and `CP` across fast NVSwitch/RDMA islands where `All-to-All` and ring P2P stay balanced.
3. **Add PP if needed.** Use `PP` only when model weights + activations still exceed `TP * FSDP` budgets, or to shrink FSDP `AllGather` group sizes; schedule with Interleaved 1F1B or Zero-Bubble.
4. **Fill remaining GPUs with DP / FSDP.** Multiply `DP` outward to reach target global batch size, overlapping gradient `ReduceScatter` with backward compute.
5. **Apply activation checkpointing selectively.** Recompute cheap norms/activations or full layers only to the point where activations fit HBM without blowing FLOP budgets by >25–30%.

```mermaid
sequenceDiagram
    participant F as "FSDP Rank"
    participant T as "TP/SP Group (NVLink)"
    participant P as "PP Next Stage (IB)"
    F->>T: "AllGather layer weights"
    T->>T: "SP AllGather -> Matmul -> ReduceScatter"
    T->>P: "Send stage activation microbatch"
    P-->>T: "Return B_input grad (B_weight scheduled in bubble)"
    T->>F: "ReduceScatter weight grads across DP"
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable Python script computes **static per-GPU training memory** under ZeRO-1 vs FSDP/ZeRO-3 and **pipeline bubble percentages** across microbatch counts on an illustrative 512-GPU 70B cluster.

```python
# parallelism_5d.py - 5D Parallelism Memory & Pipeline Bubble Calculator
params = 70e9
dp, tp, pp, cp = 8, 8, 4, 2  # 512 GPUs total
total_gpus = dp * tp * pp * cp

sharded_dp = dp * cp
w_g_per_rank = (2 + 2) * params / (tp * pp)           # BF16 weights + BF16 grads
opt_per_rank = 12 * params / (tp * pp * sharded_dp)   # FP32 master + m + v
fsdp_total = (16 * params) / (tp * pp * sharded_dp)

print(f"Cluster: {total_gpus} GPUs (DP={dp}, TP={tp}, PP={pp}, CP={cp})")
print(f"ZeRO-1 static mem/GPU: {(w_g_per_rank + opt_per_rank)/1e9:.2f} GB")
print(f"FSDP/ZeRO-3 static mem/GPU: {fsdp_total/1e9:.2f} GB")

for m in [8, 16, 32, 64]:
    b_1f1b = (pp - 1) / (m + pp - 1)
    b_inter = (pp - 1) / (4 * m + pp - 1)
    print(f"microbatches m={m:2d} -> 1F1B bubble={b_1f1b*100:5.1f}% | Interleaved(v=4)={b_inter*100:4.1f}% | Zero-Bubble(approx)=~0-2%")
```

Real output (`python3`, Python 3.9.6):

```text
Cluster: 512 GPUs (DP=8, TP=8, PP=4, CP=2)
ZeRO-1 static mem/GPU: 10.39 GB
FSDP/ZeRO-3 static mem/GPU: 2.19 GB
microbatches m= 8 -> 1F1B bubble= 27.3% | Interleaved(v=4)= 8.6% | Zero-Bubble(approx)=~0-2%
microbatches m=16 -> 1F1B bubble= 15.8% | Interleaved(v=4)= 4.5% | Zero-Bubble(approx)=~0-2%
microbatches m=32 -> 1F1B bubble=  8.6% | Interleaved(v=4)= 2.3% | Zero-Bubble(approx)=~0-2%
microbatches m=64 -> 1F1B bubble=  4.5% | Interleaved(v=4)= 1.2% | Zero-Bubble(approx)=~0-2%
```

- **FSDP/ZeRO-3 shrinks static state from 10.39 GB to 2.19 GB/GPU**, leaving almost all of an 80 GB HBM card free for long-context activations.
- **Microbatches drive PP efficiency:** With `m=8` on `PP=4`, standard 1F1B wastes **27.3%** of GPU time in bubbles; scaling `m=32` or using interleaved/zero-bubble scheduling recovers most of that lost throughput.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| Megatron-Core | 5D training framework | Gold standard for TP + SP + PP + CP + EP composition |
| PyTorch FSDP2 (`DTensor`) | Native DP/sharding | Per-parameter sharding without flat-tensor copy overhead |
| DeepSpeed ZeRO / Ulysses | Sharding & CP | ZeRO-1/2/3/Offload and low-latency head-split Context Parallelism |
| TorchTitan | Reference 4D/5D stack | Clean PyTorch-native recipe for Llama-class pre-training |

**Important nuance:** More parallelism dimensions do not automatically make training faster. Every extra axis adds communication collectives or pipeline synchronization; the best cluster config is always the **smallest number of dimensions that keeps activations in HBM and keeps MFU high**.

### Practical meaning for Node.js backend engineers

You won't write Megatron NCCL collectives day to day, but you **will** configure or trigger training jobs via Kubernetes/Ray/Slurm APIs and debug why a 64-GPU fine-tuning job is slow or OOMing:

```typescript
// Illustrative Node.js/TS training-mesh validator before submitting a K8s/Ray job
type MeshSpec = { gpusPerNode: number; nodes: number; tp: number; pp: number; cp: number; dp: number };

function validateMesh(m: MeshSpec): string[] {
  const issues: string[] = [];
  if (m.tp * m.pp * m.cp * m.dp !== m.gpusPerNode * m.nodes) issues.push("Mesh product != total GPUs");
  if (m.tp > m.gpusPerNode) issues.push("TP crosses node boundary onto slow NIC");
  if (m.dp < 1 || m.tp < 1) issues.push("Invalid parallel degree");
  return issues;
}
```

- **Never let TP cross a node boundary** on standard Ethernet/IB nodes without NVSwitch — performance collapses immediately.
- **Check global batch size arithmetic (`dp * micro_batch * grad_accum`).** Changing `pp` or `dp` without updating `grad_accum` silently alters optimization dynamics.
- **Watch activation memory, not just weights.** Longer sequences (`128K`) force `CP` or activation checkpointing even when weights fit easily.

---

## Trade-offs and When NOT to Use It

| Parallelism | Saves | Costs | Avoid When |
|---|---|---|---|
| TP + SP | Weight + activation memory | Two collectives/layer; needs NVLink | Crossing nodes without NVSwitch |
| FSDP / ZeRO-3 | Static state (`16/N` bytes) | `AllGather`/`ReduceScatter` per layer | Model fits with ZeRO-1/2 (extra comms) |
| PP (1F1B / ZB) | Splits layers across nodes | Pipeline bubbles + P2P sync | Single-node or small `m` batches |
| CP (Ring / Ulysses) | Long-context activations | Ring P2P or `All-to-All` overhead | Sequences <= 8K–16K fit in TP+SP |
| EP | MoE expert VRAM | `All-to-All` skew on hot experts | Dense models or tiny expert counts |

---

## Failure Modes and Debugging

| Symptom | Likely Cause | Diagnose & Fix |
|---|---|---|
| MFU collapses below 25% with small TP=16 | TP spilled across inter-node NIC | Cap TP to `gpusPerNode` (8) and use PP or FSDP across nodes |
| Stage 0 OOMs while Stage 3 sits half-empty | First stage holds embedding + extra inflight microbatches | Balance layer count unevenly or reduce `PP` microbatch inflight count |
| Ulysses CP crashes with head-count error | `CP > num_kv_heads` on GQA model | Switch to Ring Attention CP or replicate KV heads |
| MoE EP steps stall on one rank | Expert routing collapse / hot expert | Check auxiliary-loss-free bias updates and token drop/capacity settings |

---

## Common Misconceptions

**"FSDP2/ZeRO-3 eliminates the need for Tensor Parallelism."**
FSDP shards weights and optimizer state, **not** per-layer activations. A huge model or long sequence still needs TP+SP or CP so activations fit inside one GPU's HBM.

**"Pipeline Parallelism has zero overhead with 1F1B."**
1F1B reduces *memory* from `O(M)` to `O(PP)`, not the bubble! Only increasing microbatches `m`, interleaving, or Zero-Bubble scheduling shrinks the bubble itself.

**"Ulysses is always better than Ring Attention."**
Ulysses has lower latency inside fast All-to-All fabrics, but it cannot scale `CP` past the number of KV heads without duplicating KV heads — Ring Attention scales arbitrarily in sequence length.

---

## Interview Tips

- Start any distributed training answer with the **16-bytes-per-parameter** breakdown (`2` weights + `2` grads + `12` FP32 AdamW).
- Draw the **hardware-to-parallelism mapping** immediately: NVLink inside node = `TP+SP`; InfiniBand across nodes = `PP`, `CP`, `EP`, `DP/FSDP`.
- Mention **Zero-Bubble PP** (`B_input` vs `B_weight` split) and **Ring Attention vs Ulysses** to signal up-to-date 2025–2026 systems fluency.

---

## Exercises

1. **(Easy)** Compute the static BF16 + FP32 AdamW memory for a 14B dense model before sharding.
<details><summary>Answer</summary>

`14e9 * 16 bytes = 224 GB` (`28 GB` weights, `28 GB` grads, `168 GB` FP32 AdamW master/m/v).
</details>

2. **(Medium)** On an 8-GPU NVLink node, why is `TP=8, PP=1` almost always preferred over `TP=4, PP=2` for a 70B model?
<details><summary>Answer</summary>

Inside an 8-GPU NVLink node, NVLink bandwidth supports TP's per-layer `AllReduce`/`AllGather+ReduceScatter` with minimal overhead and zero pipeline bubbles; `PP=2` introduces pipeline bubbles and stage imbalance without gaining inter-node memory capacity.
</details>

3. **(Medium)** A GQA model has `8` KV heads and `64` Q heads. Can you run `CP=16` with DeepSpeed Ulysses without modification? What are your two options?
<details><summary>Answer</summary>

No — Ulysses splits across heads, so `CP=16` exceeds `8` KV heads. Option 1: use **Ring Attention** (shards sequence, independent of KV head count). Option 2: replicate KV heads 2x across the `All-to-All` group (at extra bandwidth cost).
</details>

4. **(Hard)** You are configuring a 256-GPU cluster (32 nodes × 8 H100s) for a 128K-context 70B GQA model. Propose a 4D/5D mesh (`TP`, `CP`, `PP`, `DP`) and explain each number.
<details><summary>Answer</summary>

`TP=8` (with SP) inside each 8-GPU NVLink node; `CP=4` (Ring Attention across 4 nodes so each node handles 32K tokens of activations without KV-head limits); `PP=2` or `PP=4` depending on FSDP communication tolerance — e.g. `PP=2` (`64` GPUs per replica) gives `DP=4` with FSDP2 sharding optimizer/weights across `DP*CP=16`, keeping `TP` inside NVLink and `128K` activations well within HBM.
</details>

---

## Key Takeaways

- **Static mixed-precision AdamW costs ~16 bytes/parameter**; ZeRO-1/2/3 and FSDP2 shard that state across DP ranks.
- **Map parallelism to hardware:** `TP+SP` stays inside intra-node NVLink; `PP`, `CP`, `EP`, and `DP` scale across nodes.
- **Zero-Bubble PP** splits backward into `B_input` and `B_weight` to fill idle pipeline slots.
- **Ring Attention vs Ulysses** trades P2P ring overlap (head-count agnostic) against fast `All-to-All` head splitting (`CP <= num_kv_heads`).
- **Always validate `TP * PP * CP * DP == total_GPUs`** and check activation memory alongside weight memory.

---

## Learning Resources

### YouTube (Search Terms)
- "Megatron LM 3D parallelism tensor sequence pipeline explained"
- "PyTorch FSDP2 DTensor distributed training"
- "Ring Attention Context Parallelism explained"
- "Zero Bubble Pipeline Parallelism explained"

### Books & Courses
- Hugging Face *Ultra-Scale Playbook* (5D parallelism and cluster scaling guide)
- PyTorch Distributed documentation (`FSDP2`, `DeviceMesh`, `DTensor`)

### Articles
- "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models" (Rajbhandari et al.)
- "Ring Attention with Blockwise Transformers for Near-Infinite Context" (Liu et al.)
- "Zero Bubble Pipeline Parallelism" (Qi et al.)

---

[← Previous: Diffusion, Flow Matching & Diffusion LLMs](../03-diffusion-flow-matching-and-diffusion-llms/README.md) | [Next: Pre-Training Cluster Ops & Fault Tolerance →](../05-pretraining-cluster-ops-and-fault-tolerance/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
