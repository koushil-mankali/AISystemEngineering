# Distributed Alignment & Preference Pipelines

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01-01 - Disaggregated Prefill-Decode Architecture](../../01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md), [How LLMs Are Trained](../../../AIEngineering/01-ml-foundations/11-how-llms-are-trained/README.md), [LoRA and QLoRA](../../../AIEngineering/06-model-customisation/04-lora-and-qlora/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Size and place all **four models in distributed PPO** (actor, critic, reference, reward) across colocated, disaggregated, and offloaded GPU topologies.
- Eliminate the **reference-model VRAM tax** via offline log-probability precomputation, iterative online DPO rounds, or reference-free objectives (SimPO, ORPO).
- Select between **PPO, Online DPO, Offline DPO, IPO, KTO, ORPO, and SimPO** based on feedback schema, VRAM budget, and distribution-shift tolerance.
- Design **multi-objective reward ensembles** and wire **online reward-hacking telemetry** (KL divergence, likelihood displacement, length drift, entropy collapse, gradient norm) to automatic circuit breakers.

---

## Introduction

Picture a busy restaurant kitchen trying to invent a new signature dish. You need a line cook actually cooking plates (and memorizing mistakes), a food critic scoring every plate, a sous-chef predicting whether a half-finished plate will turn out well, and an archive copy of last month's menu so the cook does not suddenly start serving raw cabbage just to impress a quirky critic. Putting all four people at one tiny stove gridlocks everyone; putting them in separate buildings forces runners to haul hot plates across traffic.

That exact kitchen-layout problem is **distributed alignment**. While basic RLHF and DPO definitions live in [How LLMs Are Trained](../../../AIEngineering/01-ml-foundations/11-how-llms-are-trained/README.md), production Staff architects hit a different wall: **orchestrating multiple massive neural networks simultaneously** across HBM, NVLink, and host RAM without drowning in idle bubbles or silent reward hacking.

---

## The Problem It Solves

Alignment looks deceptively small on a whiteboard: one policy loss, one KL penalty, one reward score. In production at 8B–70B+ scale, treating alignment like supervised fine-tuning (SFT) collapses immediately.

- **4x memory explosion:** Full PPO requires two trainable models with AdamW optimizer states plus two frozen inference models — easily exceeding 2.5 TB of HBM for a single 70B base model.
- **Weight-sync bottlenecks:** Generating on-policy completions requires inference engines (vLLM/SGLang), while updating gradients requires training sharding (FSDP/Megatron). Syncing updated weights across pools stalls GPUs if scheduled naively.
- **Distribution shift in offline tuning:** Training offline DPO on stale completions collected months ago optimizes rankings over phrases your current policy rarely emits.
- **Silent reward hacking:** A policy can push scalar reward up while degrading real quality — exploding response length, collapsing output entropy, or exploiting a quirk in the reward model.

---

## Core Concepts

### PPO's 4-Model Memory Footprint and Placement Topologies

Unlike SFT (one model), classic PPO coordinates **four distinct models** in every training step:

| Model | Mutable? | Precision & State (Typical Full Fine-Tuning) | Role in Step |
|---|---|---|---|
| **Actor (Policy)** | Yes | Weights + grads + FP32 master + AdamW m/v (~16 B/param) | Generates rollouts and takes policy-gradient updates |
| **Critic (Value)** | Yes | Weights + grads + FP32 master + AdamW m/v (~16 B/param) | Predicts token-level expected return for advantage estimation |
| **Reference** | No | BF16/FP8 frozen weights (~1–2 B/param) | Anchors per-token KL penalty so policy stays sane |
| **Reward (RM)** | No | BF16/FP8 frozen weights (~1–2 B/param; often smaller) | Scores completed responses against learned preferences |

Three GPU placement topologies dominate production systems — analogous to monolith vs microservices vs swap-heavy serverless containers:

```mermaid
flowchart LR
  subgraph Colocated["Colocated Hybrid (Time-Sliced)"]
    C1["Same GPU Pool: Actor + Critic + Ref + RM"]
    C2["Offload idle states to CPU RAM"]
    C1 --> C2
  end
  subgraph Disagg["Disaggregated (Spatial Split)"]
    D1["Pool A: Actor + Ref"]
    D2["Pool B: Critic + RM"]
    D1 -->|"Activations / rewards"| D2
  end
  subgraph RolloutSplit["Inference-Trainer Split"]
    R1["vLLM/SGLang Rollout Pool"]
    R2["FSDP/Megatron Trainer Pool"]
    R1 -->|"Trajectories"| R2
    R2 -->|"NCCL weight broadcast"| R1
  end
```

![Diagram 1](./images/diagram-1.svg)


- **Colocated (time-sliced / sleep-wake):** All roles share the same GPUs. During rollout, optimizer states and critic weights offload to CPU RAM (or sleep via allocator hooks) so inference gets KV-cache room. Zero cross-pool network wait, high **PCIe offload/wake-up latency**.
- **Disaggregated (spatial split):** Dedicated pools run concurrently (extending [01-01 - Disaggregated Prefill-Decode Architecture](../../01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md) to post-training). Avoids PCIe swaps, yet introduces **pipeline bubbles and NCCL weight broadcasts** between actor trainer and rollout replicas.
- **Role-fused hybrid:** Commonly colocates **Actor + Reference** (sharing prompts/forward passes) while serving smaller **RM** models separately behind an async RPC pool, analogous to a Node.js API calling a stateless microservice.

### Iterative Online DPO vs Offline DPO

**Offline DPO** optimizes a static dataset `(prompt, chosen, rejected)` once. Because the reference model is frozen, you do **not** need the reference model resident in GPU VRAM during training — run one forward pass upfront, write `ref_chosen_logp` and `ref_rejected_logp` to Parquet/object storage, and **drop the reference GPU memory to zero** during backpropagation.

The catch is **off-policy distribution shift**. As the actor drifts from the SFT model that originally sampled the dataset, the static negative completions become unrepresentative of the errors the current actor actually makes.

**Iterative Online DPO** bridges offline DPO and PPO in rounds (often 2–5 iterations):
1. Sample K fresh completions per prompt from the **current policy checkpoint** via vLLM/SGLang.
2. Score and rank them using a reward model, rubric judge, or verifier to build fresh `(chosen, rejected)` pairs.
3. Precompute reference log-probs once for the batch (or run ref inline if VRAM allows), then run a short DPO epoch.

Think of offline DPO as batch ETL nightly against last quarter's warehouse dump, whereas iterative online DPO is micro-batch streaming: **you pay fresh rollout compute to stay on-policy**, without allocating a second trainable Critic model.

### Systems Trade-offs: IPO, KTO, ORPO, and SimPO

Alignment variants are not just math tweaks — they change your **data pipeline schema, GPU memory, and failure modes**:

| Method | Data Schema | Needs Ref Model? | VRAM Profile | Primary Systems / Training Trade-off |
|---|---|---|---|---|
| **PPO** | Prompts + scalar RM | Yes (+ Critic) | Highest (4 models) | Best online adaptability; hardest orchestration and stability |
| **Offline DPO** | Paired `(x, y_w, y_l)` | Precomputable | Actor only (if cached) | Simple SFT-like job; vulnerable to distribution shift and likelihood displacement |
| **Iterative DPO** | Fresh ranked pairs/round | Precomputable/round | Actor + rollout burst | Strong quality without Critic; needs rollout/RM loop orchestration |
| **IPO** | Paired `(x, y_w, y_l)` | Precomputable | Same as DPO | Replaces unbounded log-odds with squared margin; curbs overfitting when preferences are noisy |
| **KTO** | **Unpaired `(x, y, binary)`** | Yes (can precompute) | Actor only (if cached) | Directly ingests production **thumbs up/down** logs; requires stable KL baseline estimate per batch |
| **ORPO** | Paired `(x, y_w, y_l)` | **No (ref-free)** | Actor only (1 model) | Fuses SFT + odds-ratio penalty into one stage; saves SFT->DPO transition cost |
| **SimPO** | Paired `(x, y_w, y_l)` | **No (ref-free)** | Actor only (1 model) | Uses length-normalized average log-prob + target margin; **no ref precompute pass**, more sensitive to hyperparameters |

For backend engineers, **KTO** is uniquely pragmatic: real web apps rarely produce clean pairwise comparisons on the same prompt, but they overflow with unpaired `thumbs_up` / `thumbs_down` events in Postgres or Kafka.

### Multi-Objective Reward Ensembles and Reward-Hacking Telemetry

Single scalar reward models invite **Goodhart's Law**: maximize the proxy until the product breaks. Production pipelines compose **weighted multi-objective ensembles**:

- **Helpfulness / task accuracy RM** (or programmatic verifier score).
- **Safety / policy classifier** (often a hard gate returning a large negative floor if violated rather than a soft weight).
- **Verbosity / formatting penalty** (penalizing padded fluff, repeated disclaimers, or broken JSON schemas).

Even with ensembles, you must stream **online reward-hacking telemetry** per optimizer step:

- **Non-negative KL estimate (Schulman `k3`):** `exp(logp_ref - logp_pi) - 1 - (logp_ref - logp_pi)`. Sudden upward bends signal the policy is leaving its safe linguistic neighborhood.
- **Length drift:** Mean and p95 completion tokens vs step-0 baseline. Unchecked RMs correlate length with helpfulness.
- **Format collapse / repetition ratio:** JSON-parse success rate and distinct n-gram ratio; drops reveal reward-exploiting boilerplate templates.
- **Token entropy collapse:** Mean predictive entropy falling near zero means the actor became brittle and overconfident.
- **Likelihood displacement (DPO-specific):** Implicit margin `r_w - r_l` rises even while **both** `logp(chosen)` and `logp(rejected)` plummet! Always chart `chosen_logp` and `rejected_logp` separately, never just margin accuracy.
- **Gradient norm spikes:** Pre-clip L2 norm surging indicates reward outliers, bad batch padding, or NaN risk in FP16/BF16 heads.

```mermaid
flowchart TD
  S["Optimizer Step Telemetry"] --> KL["k3 KL vs Baseline"]
  S --> LEN["Mean / p95 Token Length"]
  S --> ENT["Token Entropy & N-gram Diversity"]
  S --> LD["Chosen vs Rejected Log-Prob"]
  KL --> G{"Threshold Breached?"}
  LEN --> G
  ENT --> G
  LD --> G
  G -->|"No"| OK["Commit Step & Sync Weights"]
  G -->|"Yes"| CB["Circuit Breaker: Halt Rollout, Roll Back Checkpoint, Page On-Call"]
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

Here is one distributed **iteration of colocated/hybrid online alignment** (sync barrier pattern used by frameworks like OpenRLHF/veRL variants):

1. **Prompt shard fetch:** The coordinator pulls a global batch of prompts (e.g., 512–2,048) from the dataset loader and shards them across rollout replicas, like consumers reading partitions in Kafka.
2. **Inference wake-up & generation:** Rollout engines (vLLM/SGLang) wake up with the latest actor weights and emit responses with per-token `old_logp` recorded during decoding.
3. **Scoring & reference pass:** Responses fan out asynchronously to the reward ensemble (RM GPUs + rule/format scorers). Simultaneously, the frozen Reference model computes `ref_logp` in forward-only mode.
4. **Advantage & KL computation:** The controller applies KL penalty (`r_total = r_ens - beta * kl`), normalizes advantages (GAE with the Critic for PPO), and flags corrupted/NaN rows.
5. **Trainer wake-up & gradient step:** Trainer shards (FSDP/ZeRO-3) load actor/critic optimizer states, run mini-batch updates with clipped objectives, and log `k3_kl`, `entropy`, `length`, and `grad_norm`.
6. **Weight broadcast & fence bump:** Updated actor weights flatten and broadcast over **NCCL** (all-gather/broadcast or tensor-bucketed streaming) to rollout engines, bumping a monotonic `policy_version` fencing token so late responses from older checkpoints are rejected.

```mermaid
sequenceDiagram
  participant C as Coordinator
  participant R as Rollout Pool (vLLM/SGLang)
  participant RM as Reward Ensemble + Ref
  participant T as Trainer Pool (FSDP/Megatron)

  C->>R: Dispatch prompt batch (version v)
  R-->>C: Completions + old_logp (version v)
  C->>RM: Async score + ref_logp forward
  RM-->>C: r_help, r_safe, r_len, ref_logp
  C->>T: Send batch + KL-adjusted rewards
  T->>T: Actor + Critic update (clip, grad norm)
  T-->>C: Telemetry (k3_kl, H, len, margin)
  T->>R: NCCL weight broadcast (version v+1)
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This self-contained Python 3.9+ simulator computes **illustrative VRAM placement requirements** across 8B and 70B alignment topologies (80 GB H100-class GPUs, assuming ~72 GB usable after CUDA/NCCL buffers) and runs a **synthetic alignment telemetry check** catching Schulman `k3` KL spike, DPO likelihood displacement, length drift, and entropy collapse.

```python
# Runnable on Python 3.9+ — illustrative VRAM sizing & reward-hack telemetry check
import math

def model_vram_gb(params_b, role, seq_len=4096, micro_batch=1):
    """Illustrative BF16/FP32 mixed-precision estimate in decimal GB (1e9 bytes).
    Full AdamW: 2B weights + 2B grads + 4B FP32 master + 4B m + 4B v = 16 B/param.
    Activation overhead is a coarse placeholder (varies by GQA, TP, checkpointing).
    """
    if role == "trainable_full":
        return params_b * 16.0 + params_b * 0.25 * micro_batch * (seq_len / 4096)
    if role == "trainable_lora_r32":
        trainable = params_b * 0.01  # ~1% heuristic; varies by target modules
        return params_b * 2.0 + trainable * 16.0 + params_b * 0.15 * micro_batch * (seq_len / 4096)
    if role == "frozen_infer":
        return params_b * 2.0 + params_b * 0.06 * micro_batch * (seq_len / 4096)
    raise ValueError(role)

def gpus_for(gb, usable_gb=72.0):
    return math.ceil(gb / usable_gb)

for params in (8, 70):
    print(f"=== {params}B Base Model (80 GB H100-class, ~72 GB usable/GPU) ===")
    actor = model_vram_gb(params, "trainable_full")
    critic = model_vram_gb(params, "trainable_full")
    ref = model_vram_gb(params, "frozen_infer")
    rm = model_vram_gb(params, "frozen_infer")
    rm_8b = model_vram_gb(8, "frozen_infer")
    lora = model_vram_gb(params, "trainable_lora_r32")

    rows = [
        ("PPO Full (colocated, same-size RM)", actor + critic + ref + rm, 1),
        ("PPO Full (colocated, 8B RM)", actor + critic + ref + rm_8b, 1),
        ("PPO Full (split: Actor+Ref | Critic+RM)", max(actor + ref, critic + rm), 2),
        ("Online DPO Full (Actor + active Ref)", actor + ref, 1),
        ("Offline DPO Full (precomputed ref logp)", actor, 1),
        ("SimPO / ORPO Full (reference-free)", actor, 1),
        ("Offline DPO LoRA r=32 (precomputed ref)", lora, 1),
    ]
    for name, gb, pools in rows:
        per_pool = gpus_for(gb)
        total = per_pool * pools
        label = f"{per_pool:2d}/pool ({total:2d} total)" if pools == 2 else f"{total:2d} GPUs"
        print(f"  {name:<42} {gb:7.1f} GB  -> {label}")

def k3_kl(logp_pi, logp_ref):
    return sum(math.exp(lr - lp) - 1.0 - (lr - lp) for lp, lr in zip(logp_pi, logp_ref)) / len(logp_pi)

def dpo_implicit_margin(beta, lp_w, lr_w, lp_l, lr_l):
    r_w = beta * (lp_w - lr_w)
    r_l = beta * (lp_l - lr_l)
    return r_w, r_l, r_w - r_l

print("\n=== Synthetic Alignment Step Telemetry (beta=0.1) ===")
steps = [
    ("step_0100", [-1.20, -0.85, -1.50, -0.95], [-1.18, -0.88, -1.46, -0.94], (-120.0, -118.0, -142.0, -140.0), 312, 1.42),
    ("step_0400", [-1.10, -0.70, -1.25, -0.80], [-1.18, -0.88, -1.46, -0.94], (-114.0, -118.0, -155.0, -140.0), 356, 1.18),
    ("step_0800", [-0.55, -0.25, -0.60, -0.35], [-1.18, -0.88, -1.46, -0.94], (-168.0, -118.0, -240.0, -140.0), 780, 0.34),
]
for step, lp, lr, dpo_tuple, avg_len, ent in steps:
    kl = k3_kl(lp, lr)
    rw, rl, margin = dpo_implicit_margin(0.1, *dpo_tuple)
    alerts = []
    if kl > 0.15:
        alerts.append("KL_SPIKE")
    if rw < -2.0 and margin > 4.0:
        alerts.append("BOTH_LOGP_DROP")
    if avg_len > 600:
        alerts.append("LEN_DRIFT")
    if ent < 0.5:
        alerts.append("ENTROPY_COLLAPSE")
    status = "OK" if not alerts else "ALERT:" + ",".join(alerts)
    print(f"  {step} | k3_kl={kl:.4f} | r_w={rw:+.2f} r_l={rl:+.2f} margin={margin:+.2f} | len={avg_len} | H={ent:.2f} | {status}")
```

Verified output from running the script locally:

```text
=== 8B Base Model (80 GB H100-class, ~72 GB usable/GPU) ===
  PPO Full (colocated, same-size RM)           293.0 GB  ->  5 GPUs
  PPO Full (colocated, 8B RM)                  293.0 GB  ->  5 GPUs
  PPO Full (split: Actor+Ref | Critic+RM)      146.5 GB  ->  3/pool ( 6 total)
  Online DPO Full (Actor + active Ref)         146.5 GB  ->  3 GPUs
  Offline DPO Full (precomputed ref logp)      130.0 GB  ->  2 GPUs
  SimPO / ORPO Full (reference-free)           130.0 GB  ->  2 GPUs
  Offline DPO LoRA r=32 (precomputed ref)       18.5 GB  ->  1 GPUs
=== 70B Base Model (80 GB H100-class, ~72 GB usable/GPU) ===
  PPO Full (colocated, same-size RM)          2563.4 GB  -> 36 GPUs
  PPO Full (colocated, 8B RM)                 2435.7 GB  -> 34 GPUs
  PPO Full (split: Actor+Ref | Critic+RM)     1281.7 GB  -> 18/pool (36 total)
  Online DPO Full (Actor + active Ref)        1281.7 GB  -> 18 GPUs
  Offline DPO Full (precomputed ref logp)     1137.5 GB  -> 16 GPUs
  SimPO / ORPO Full (reference-free)          1137.5 GB  -> 16 GPUs
  Offline DPO LoRA r=32 (precomputed ref)      161.7 GB  ->  3 GPUs

=== Synthetic Alignment Step Telemetry (beta=0.1) ===
  step_0100 | k3_kl=0.0004 | r_w=-0.20 r_l=-0.20 margin=+0.00 | len=312 | H=1.42 | OK
  step_0400 | k3_kl=0.0121 | r_w=+0.40 r_l=-1.50 margin=+1.90 | len=356 | H=1.18 | OK
  step_0800 | k3_kl=0.1882 | r_w=-5.00 r_l=-10.00 margin=+5.00 | len=780 | H=0.34 | ALERT:KL_SPIKE,BOTH_LOGP_DROP,LEN_DRIFT,ENTROPY_COLLAPSE
```

- **Precomputing reference log-probs** saves 144 GB (2 GPUs) on 70B full DPO — modest next to AdamW states, yet decisive on single-node 8B runs where dropping ref avoids tensor parallelism.
- Combining **LoRA r=32** (see [LoRA and QLoRA](../../../AIEngineering/06-model-customisation/04-lora-and-qlora/README.md)) with precomputed ref log-probs collapses 70B DPO from **16 GPUs down to 3** (and 8B to 1 GPU).
- At `step_0800`, DPO margin looks "better" (`+5.00`) while `r_w` crashed to `-5.00`: watching reward accuracy alone misses **likelihood displacement** completely.

---

## Real-World Examples / In Practice

| System / Framework | Category | Why Teams Use It |
|---|---|---|
| **veRL** | Distributed RL Engine | Hybrid-controller programming model supporting colocated & split vLLM/SGLang + FSDP/Megatron |
| **OpenRLHF** | Ray + vLLM RLHF Stack | Clean disaggregated actor/critic/ref/RM placement with NCCL weight sync over Ray |
| **TRL** | Hugging Face Library | Fast iteration on DPO, IPO, KTO, ORPO, SimPO, and reference-logprob caching |
| **NVIDIA NeMo-Aligner** | Enterprise Alignment | Multi-node Megatron-Core TP/PP alignment with FP8 inference/training integration |
| **DeepSpeed-Chat / ZeRO-Offload** | Memory Offloading | Host-RAM offload to squeeze larger PPO models onto smaller GPU counts (slower PCIe cycle) |

**Important nuance:** Hardware counts vary sharply with **GPU SKU (H100 80 GB vs H200 141 GB vs B200 192 GB), FP8 optimizer choices, sequence length (4k vs 32k+), and LoRA vs full weights**. Treat memory calculators as pre-flight estimates; always run a 10-step synthetic profiling run with peak `max_memory_allocated()` before booking multi-day clusters.

### Practical Meaning for Node.js Backend Engineers

You rarely write CUDA kernels, but you **do** own the preference-ingestion pipeline (Kafka/Postgres feedback -> KTO/DPO parquet exports), job orchestrator, and safety circuit breaker sitting next to the trainer. This TypeScript guard mirrors a circuit breaker in front of payment gateways — it halts checkpoint promotion and pages on-call the moment reward-hack signals trip:

```typescript
// Node.js 22+ TypeScript control-plane guard (untested integration snippet; uses pure types)
export interface StepTelemetry {
  step: number;
  policyVersion: number;
  k3Kl: number;
  chosenLogpDelta: number; // mean(logp_pi - logp_ref) for chosen
  rejectedLogpDelta: number;
  avgRespTokens: number;
  baselineTokens: number;
  tokenEntropy: number;
  gradNorm: number;
}

export function evaluateAlignmentGuard(t: StepTelemetry): { ok: boolean; reasons: string[] } {
  const reasons: string[] = [];
  if (!Number.isFinite(t.k3Kl) || t.k3Kl > 0.15) reasons.push(`kl_spike:${t.k3Kl}`);
  if (t.chosenLogpDelta < -0.5 && t.chosenLogpDelta - t.rejectedLogpDelta > 2.0) {
    reasons.push("dpo_likelihood_displacement");
  }
  if (t.avgRespTokens > t.baselineTokens * 1.8) reasons.push(`length_drift:${t.avgRespTokens}`);
  if (t.tokenEntropy < 0.35) reasons.push(`entropy_collapse:${t.tokenEntropy}`);
  if (!Number.isFinite(t.gradNorm) || t.gradNorm > 10.0) reasons.push(`grad_anomaly:${t.gradNorm}`);
  return { ok: reasons.length === 0, reasons };
}
```

- **Decouple event collection from training:** Stream user thumbs up/down, regenerate events, and edit diffs into Kafka/object storage with prompt hashes and `model_version` so KTO or iterative DPO jobs read immutable snapshots.
- **Guard checkpoint promotion like a canary:** Reject weight promotion to serving clusters if `evaluateAlignmentGuard` flags any rolling-window breach — never trust terminal `reward_mean` alone.
- **Version every rollout with a fencing token:** Just like distributed leader locks in Postgres/etcd, attach `policy_version` to every RM/rollout message so stale completions never poison the next gradient step.

---

## Trade-offs and When NOT to Use It

| Approach | Strength | Weakness | Skip It When |
|---|---|---|---|
| **Full-parameter PPO** | Adapts online to hardest prompts | 4-model VRAM cost, fragile tuning, slow ops | You lack strong RMs/verifiers or only have <10k static pairs |
| **Offline DPO (cached ref)** | Cheap, stable, SFT-like infra | Off-policy drift, likelihood displacement | Your policy must improve far beyond the SFT data distribution |
| **KTO** | Consumes unpaired thumbs up/down | Needs balanced desirable/undesirable signal | You already have dense rubric-ranked pairs or verifiable tests |
| **SimPO / ORPO** | Zero reference pass, minimal VRAM | Hyperparameter sensitive, length bias risk | Safety-critical domains needing explicit KL anchor to an audited SFT checkpoint |

**Decision rule:** Start with the **simplest alignment method that matches your data shape** (SFT -> Offline DPO/KTO -> Iterative DPO -> PPO/GRPO). Never stand up a 4-model PPO cluster before validating that your reward model correlates with human review on a held-out golden set.

---

## Failure Modes and Debugging

| Symptom | Root Cause | Diagnosis | Fix |
|---|---|---|---|
| **OOM during rollout wake-up** | Training grads/optimizer fragmentation lingered in CUDA cache | Compare `torch.cuda.memory_allocated()` vs `reserved()` during phase transition | Enable allocator sleep/empty_cache hooks; lower vLLM `gpu_memory_utilization` |
| **Responses double in length, users complain** | Verbosity bias inside RM | Chart `avgRespTokens` alongside `reward_mean` | Add length penalty or switch to length-normalized margins / concise preference pairs |
| **DPO margin 99% accurate, generations turn gibberish** | Likelihood displacement (`chosen` and `rejected` log-probs both fall) | Plot `chosen_logp` and `rejected_logp` separately | Lower learning rate, add small NLL/SFT regularization term (e.g., RPO/CPO mix), or switch to IPO |
| **Weight sync stalls for minutes/step** | Unbucketed tensor-by-tensor Python IPC or congested Ethernet | Profile NCCL broadcast duration vs trainer step time | Bucket flat tensors over NVLink/InfiniBand; use LoRA delta broadcasts if using adapters |
| **KL spikes negative then NaNs** | Unclamped `logp_ref - logp_pi` overflow in `exp()` or wrong padding mask | Inspect raw `k1`/`k3` KL estimators and attention mask | Use `k3` clamped estimator in FP32; audit left vs right padding alignment |

---

## Common Misconceptions

**"Offline DPO completely replaces RLHF in production."**
Offline DPO is a fantastic starting baseline, not a universal replacement. On tasks requiring multi-step reasoning, tool use, or moving far past the SFT model's initial distribution, **on-policy sampling** (iterative DPO, PPO, or GRPO) consistently dominates static offline logs.

**"SimPO and ORPO are always strictly better because they drop the reference model."**
Dropping the reference model saves forward compute and ~2 B/param of VRAM, which matters most on small clusters. The trade-off is losing an **explicit KL leash**: without the anchor, tuning `beta`/margin too aggressively causes silent style drift faster than DPO.

**"If reward model score climbs steadily, alignment is working."**
Reward models are imperfect neural proxies. A climbing reward curve paired with rising KL, inflating token counts, or falling entropy is almost always **reward hacking**, not genuine quality improvement.

**"Splitting 4 PPO models onto separate GPU pools reduces total GPU count."**
Spatial disaggregation reduces **VRAM per GPU**, not total cluster memory. In our 70B calculation, colocated full PPO used 36 GPUs and disaggregated `Actor+Ref | Critic+RM` also used 36 GPUs (18 per pool) — you trade PCIe offload pauses for cross-pool network sync and pipeline bubbles.

---

## Choosing PPO vs Iterative DPO vs Offline DPO/KTO/SimPO

1. **What feedback data exists right now?**
   - Static pairwise logs or unpaired production thumbs up/down -> **Offline DPO / IPO** (paired) or **KTO** (unpaired).
   - Live reward model, LLM judge, or deterministic code/math verifier -> **Iterative DPO** or **PPO / GRPO** (covered next chapter).
2. **How tight is your GPU memory budget?**
   - Single node or tight HBM -> **Offline DPO with precomputed `ref_logp` + LoRA**, or **SimPO/ORPO**.
   - Multi-node H100/H200/B200 cluster with high-speed fabric -> **Hybrid colocated/disaggregated online alignment**.
3. **Is your policy drifting far from SFT?**
   - Minor tone/style steering -> **Offline DPO/KTO** keeps safety rails tight with low operational risk.
   - Major capability jump (coding, math, agent loops) -> **Online RL** with explicit KL telemetry and circuit breakers.

---

## Interview Tips

- **Lead with the 4-model memory math:** Immediately break down Actor (16 B/param), Critic (16 B/param), Ref (2 B/param), and RM (2 B/param) before comparing frameworks. Interviewers listen for back-of-the-envelope VRAM instincts.
- **Name the exact bottleneck shift:** Explain that moving from colocated to disaggregated swaps **CPU offload latency** for **NCCL weight broadcast + pipeline bubble overhead**.
- **Bring up likelihood displacement and `k3` KL:** Senior candidates don't just say "monitor loss" — they monitor `chosen_logp`, `rejected_logp`, `k3_kl`, length drift, entropy, and grad norms.
- **Connect feedback schema to objective:** Mention **KTO** the moment an interviewer says "we only have thumbs up/down buttons in our app."

---

## Exercises

1. **(Easy)** Compute the approximate BF16 + FP32 AdamW memory for a **32B** actor, 32B critic, 32B reference, and **8B** reward model (ignore activations). How many 80 GB GPUs (~72 GB usable) are needed colocated?
   <details><summary>Answer</summary>
   Actor: 32 * 16 = 512 GB. Critic: 32 * 16 = 512 GB. Ref: 32 * 2 = 64 GB. RM (8B): 8 * 2 = 16 GB. Total = 1,104 GB. Divide by 72 GB usable per GPU -> ceil(1104 / 72) = **16 GPUs** (before activation/KV overhead, which pushes you to ~18–24 GPUs in practice).
   </details>

2. **(Medium)** Your team runs offline DPO on 100k preference pairs stored in Postgres/S3. Your 70B actor barely fits on 16 GPUs. How do you avoid adding GPUs for the reference model, and what caveat appears if you later switch to iterative online DPO?
   <details><summary>Answer</summary>
   Run one frozen forward-only pass with the SFT reference checkpoint upfront, persist scalar `ref_chosen_logp` and `ref_rejected_logp` per row, then tear down the reference model before training. In iterative online DPO, **newly sampled completions** need fresh reference log-probs each round — requiring either a brief reference batch pass between rounds or keeping the ref model on a dedicated/colocated shard.
   </details>

3. **(Medium)** In production DPO logs, reward accuracy reaches 98%, margin hits `+4.8`, `chosen_logp` drops from `-1.1` to `-3.9`, and user CSAT falls. Name the phenomenon and two concrete mitigations.
   <details><summary>Answer</summary>
   **Likelihood displacement** (both chosen and rejected probabilities decrease, just at different speeds, shifting probability mass onto undesirable out-of-distribution tokens). Mitigations: (1) add a weighted **SFT/NLL loss on chosen responses** (e.g., RPO/CPO-style anchor), (2) reduce learning rate / tighten `beta`, or (3) switch to **IPO** to bound the margin pressure.
   </details>

4. **(Hard)** Design a **distributed KTO ingestion-to-training pipeline** using Node.js/TypeScript, Kafka, Postgres/S3, and a GPU trainer pool for a customer-support chatbot receiving 2M unpaired thumbs up/down events/day. Specify schema fields, deduplication/staleness guards, and rollout gating.
   <details><summary>Answer</summary>
   Log immutable events `(event_id, trace_id, prompt_hash, response_tokens_hash, model_version, label_bool, created_at, pii_scrubbed)` via Node.js producer to Kafka -> compacted/Parquet sink on S3. Deduplicate on `(trace_id, label_source)` keeping the latest user correction, stratify-sample to balance positive/negative ratios and prevent topic skew, **filter out old `model_version` traffic** past a staleness window (to avoid off-policy bias), precompute `ref_logp` per batch against the pinned SFT version, run KTO with online `k3` KL/length/entropy guardrails, and promote via shadow/canary evals gated on human-audited safety + helpfulness suites.
   </details>

---

## Key Takeaways

- **PPO costs 4 models in memory:** Actor and Critic each carry ~16 B/param in full mixed-precision AdamW, dwarfing frozen Ref and RM weights.
- **Colocated vs disaggregated swaps bottlenecks:** Colocation pays PCIe offload/wake-up cycles; spatial splitting pays NCCL weight broadcasts and pool idle bubbles.
- **Precompute reference log-probs** whenever pairs are static to eliminate reference VRAM during training — and move to **iterative online DPO** once off-policy drift stalls quality.
- **Match objective to feedback shape:** Use **KTO** for unpaired thumbs up/down, **IPO** for noisy labels, and **SimPO/ORPO** when VRAM or single-stage simplicity outweighs explicit KL anchoring.
- **Never trust scalar reward alone:** Track `k3` KL, separate `chosen_logp`/`rejected_logp`, response length drift, token entropy, format parse rate, and gradient norm behind automated circuit breakers.
- **Fence every trajectory with `policy_version`** so async reward or rollout workers never leak stale experiences into the next optimizer step.

---

## Learning Resources

### YouTube (Search Terms)
- "RLHF distributed training veRL hybrid engine"
- "OpenRLHF Ray vLLM PPO architecture"
- "DPO likelihood displacement and SimPO explained"

### Books & Courses
- *Reinforcement Learning from Human Feedback* — Nathan Lambert (open online book, strong PPO/DPO/KTO systems coverage)
- DeepLearning.AI short courses on post-training and preference tuning

### Articles
- "Direct Preference Optimization" (Rafailov et al.) and "KTO: Model Alignment as Prospect Theoretic Optimization" (Ethayarajh et al.)
- "SimPO: Simple Preference Optimization with a Reference-Free Reward" (Meng et al.)
- "HybridFlow (veRL): A Flexible and Efficient RLHF Framework" (Sheng et al.)
- "Approximating KL Divergence" (John Schulman's blog note on `k1`, `k2`, `k3` estimators)

---

[Next: Reasoning Post-Training: GRPO & RLVR Systems →](../02-reasoning-post-training-grpo-and-rlvr-systems/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
