# Reasoning Post-Training: GRPO & RLVR Systems

> **Track:** P1 — Staff Depth | **Estimated Time:** 2 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Distributed Alignment & Preference Pipelines](../01-distributed-alignment-and-preference-pipelines/README.md), [05-02 - Durable Execution & Sandbox Isolation Internals](../../05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md), [00-04 - Architecture Impact of Attention & MoE](../../00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Explain how **GRPO drops PPO's critic network** and why **Dr.GRPO, DAPO, and RLOO** fix zero-variance waste, length bias, and entropy collapse.
- Architect a **sandboxed RLVR verifier farm** spanning unit tests, symbolic math parsers, and formal theorem provers (**Lean, Z3**) hardened against reward hacking.
- Design **disaggregated rollout-vs-trainer loops** (vLLM/SGLang + FSDP/Megatron) with **sync vs async staleness bounds** and NCCL / delta weight synchronization.
- Diagnose **long-tail 32k rollout stragglers**, **MoE micro-step imbalance**, and **train-vs-inference numerical/router mismatch**.

---

## Introduction

Grading a creative essay requires a hired critic who has read thousands of essays and still makes subjective calls. Grading a unit-test suite or a compiled math proof works like a CI pipeline: **either the compiler passes or it fails — no subjective critic needed.** If you run 16 candidate patches in parallel against the same test harness, you immediately know which patches beat the average of their peers.

That CI-style shift is **GRPO (Group Relative Policy Optimization)** paired with **RLVR (Reinforcement Learning with Verifiable Rewards)**. By replacing learned reward and critic networks with group-normalized outcomes from deterministic verifiers, reasoning post-training trades a massive Critic VRAM bill for a **hard distributed-systems problem**: coordinating heavy-tailed rollouts, untrusted CPU verifier farms, and fast weight sync without poisoning gradients.

---

## The Problem It Solves

Classic PPO pipelines from Chapter 01 break down when applied to long chain-of-thought reasoning (4k–32k+ output tokens):

- **Critic memory & variance:** A 70B+ critic consumes ~1.1 TB of HBM and struggles to assign accurate token-level credit across 20,000-token reasoning traces ending in one binary pass/fail bit.
- **Reward model hacking on logic:** Neural RMs are easily fooled by confident, plausible-sounding bogus math proofs. Verifiable rewards (tests, Lean, Z3) anchor truth externally.
- **Brutal batch stragglers:** Generating 16 rollouts per prompt produces massive length skew. One 32k looping trace holds hundreds of GPUs hostage waiting for a synchronous batch barrier.
- **Zero-variance group waste:** Prompts that are too easy (16/16 pass) or too hard (0/16 pass) produce zero advantage — burning rollout compute and verifier cores for zero gradient signal.

---

## Core Concepts

### GRPO and Its Key Variants: Dr.GRPO, DAPO, RLOO

**GRPO** eliminates PPO's trainable Critic model completely — immediately cutting trainable HBM nearly in half (~50% VRAM savings on the trainable actor+critic pair). For each prompt `x`, the rollout pool samples a group of `G` responses `{y_1, ..., y_G}` (commonly `G = 8–64`), scores them `{r_1, ..., r_G}`, and computes **group-normalized advantage**: `A_i = (r_i - mean(r)) / (std(r) + eps)`.

Every token in response `y_i` inherits `A_i`. That simplicity introduces subtle systems biases that newer recipes explicitly patch:

| Variant | Core Change Over Vanilla GRPO | Problem Fixed | Trade-off / Systems Impact |
|---|---|---|---|
| **GRPO** | No critic; group `(r - mean) / std`; per-response `1 / \|o_i\|` norm | Halves trainable model VRAM vs PPO | Zero-variance groups waste steps; **length bias & difficulty std bias** |
| **Dr.GRPO** | Drops `std` division (`r - mean`); divides loss by fixed constant `C` (not `\|o_i\|`) | Stops rewarding rambling wrong answers & over-weighting near-degenerate groups | Loss scale shifts slightly; tune LR once per `max_len` constant |
| **DAPO** | **Dynamic sampling**, clip-higher (`eps_high > eps_low`), token-level loss, overlong reward shaping | Refills all-pass/all-fail groups; stops entropy collapse; penalizes truncation smoothly | Needs extra rollout buffer/filtering so every trainer step gets full active groups |
| **RLOO** | Leave-one-out baseline: `r_i - sum_{j!=i} r_j / (G - 1)` | Unbiased REINFORCE baseline without `std` scaling artifacts | Sensitive to extreme outlier rewards; works best with clean binary/bounded scores |

**Why dynamic sampling matters:** If 40% of your batch lands in `all-0` or `all-1` groups, vanilla GRPO trains on 40% blank gradients. DAPO oversamples into a staging queue and drops zero-variance groups until the trainer receives a full effective batch of informative prompts.

### RLVR Verifier Farms: Untrusted Code, Math, and Formal Provers

In RLVR, the "reward model" is a **horizontally scaled CPU/sandbox cluster** — structurally identical to a multi-tenant serverless CI runner (building on [05-02 - Durable Execution & Sandbox Isolation Internals](../../05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md)):

| Verifier Type | Execution Runtime | Typical Latency (Varies) | Classic Reward-Hacking Vector |
|---|---|---|---|
| **Code unit tests** | Firecracker microVM / gVisor / nsjail | 50 ms – 15 s | Editing test files, monkey-patching `pytest`/`assert`, reading fixtures, fork bombs |
| **Symbolic math** | Isolated Python (`sympy`/AST parser) | 5 ms – 500 ms | Timeout bombs (`9**9**9`), regex edge-case formatting, multiple boxed answers |
| **Formal theorem provers** | **Lean 4 / Z3 / Coq** workers | 100 ms – 30 s+ | Inserting `sorry` / `axiom` cheats, redefining target theorem, blowing tactic timeouts |

Anti-reward-hacking controls must be enforced **outside the model's reach**:

- **Hidden held-out fixtures:** Mount test suites read-only from the host **after** model code stops writing; never leave ground-truth tests inside the writable workspace.
- **Hard resource & network isolation:** Zero outbound egress (`--net=none`), seccomp syscall filters, strict cgroup v2 memory/PID limits, and wall-clock timeouts returning explicit `TIMEOUT` reward (`<= 0`).
- **AST / tactic whitelisting:** Reject Lean proofs containing `sorry`, `admit`, or custom axioms; parse exact final `\boxed{}` expression once rather than substring-matching any candidate.

### Rollout-vs-Trainer Disaggregation and Weight Sync

Because generation is **memory-bandwidth bound** and gradient updates are **compute bound**, production RLVR splits the cluster into dedicated **vLLM/SGLang rollout pools** and **FSDP/Megatron trainer pools**:

```mermaid
flowchart LR
  P["Prompt Queue (Dynamic Sampling)"] --> R["Rollout Pool (vLLM / SGLang)"]
  R -->|"Candidate traces + logprobs"| V["RLVR Verifier Farm (microVMs / Lean / Z3)"]
  V -->|"Verified rewards + timeouts"| F{"Group Variance > 0?"}
  F -->|"No (drop)"| P
  F -->|"Yes (buffer)"| T["Trainer Pool (FSDP / Megatron)"]
  T -->|"NCCL broadcast / checkpoint delta"| R
```

![Diagram 1](./images/diagram-1.svg)


Two scheduling modes govern staleness:

- **Synchronous (on-policy):** Rollout stops, trainer steps, weights broadcast, rollout resumes. Cleanest math (`max_lag = 0`), **worst GPU utilization** because trainer sits idle during rollouts and rollouts sit idle during training.
- **Asynchronous (off-policy bounded):** Rollouts continuously generate from version `v` while the trainer updates to `v+1` (or `v+k`). Much higher GPU utilization — requires a **strict `max_lag` bound** (e.g., 1–2 steps) plus importance-sampling clipping / `policy_version` fencing so stale traces do not destabilize gradients.

**Weight sync bottleneck:** At 70B BF16 (~140 GB), writing checkpoints to S3/NFS kills throughput. Production stacks push **flattened FP8/BF16 weight buckets directly over NCCL / RDMA** from trainer shards into inference engine tensor-parallel ranks (or stream small LoRA deltas when adapter-training).

### Long-Tail Stragglers, MoE Load Balancing, and Train-Inference Mismatch

Three nasty systems bugs appear only at real reasoning scale:

1. **Long-tail 32k rollout stragglers:** Thinking trace lengths follow a heavy-tailed distribution. One degenerate loop hitting 32,768 tokens stalls an entire synchronous barrier. Fixes: **overlong reward shaping** (soft penalty zone between e.g. 6k–8k before hard cap), **partial-rollout preemption** (pause long traces at step boundary, save KV/token prefix, resume in step `v+1` under async RL), and oversampled first-K completion.
2. **MoE micro-step load balancing:** Reasoning lengths skew wildly per rank. Combining variable-length packing with sparse experts (see [00-04 - Architecture Impact of Attention & MoE](../../00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md)) causes certain experts to overflow capacity or stall All-to-All collectives on one micro-batch. Sequence packing + dynamic token budgets per micro-step balance FLOPs across DP ranks.
3. **Train-vs-inference numerical mismatch:** Rollout runs fused FP8/BF16 decoding kernels in vLLM/SGLang while trainer runs recomputed forward passes in FSDP/Megatron. Even tiny rounding drift shifts **exact MoE router top-K choices** and per-token `logp`, breaking PPO/GRPO importance ratios (`pi_new / pi_old`)! Fixes: **FP32 log-prob heads**, **router replay** (recording expert IDs chosen during rollout and replaying them during trainer forward passes), or truncated importance-sampling corrections (TIS) comparing rollout vs trainer log-probs explicitly.

---

## How It Works (Step by Step)

Here is one step of a **bounded-async disaggregated RLVR pipeline** (like modern veRL / async GRPO architectures):

1. **Continuous prompt fan-out:** The coordinator pops prompts and schedules `G` parallel completions per prompt across the rollout pool, leveraging prefix caching (all `G` rollouts share one prompt KV prefix!).
2. **Asynchronous verification:** As each individual trace emits EOS or hits the token cap, it streams straight to the CPU verifier farm over a bounded queue — no waiting for siblings to finish first.
3. **Dynamic group assembly:** Once all `G` verdicts for prompt `p` arrive, the assembler drops zero-variance groups (`all_pass` or `all_fail`), flags `TIMEOUT` / overlong penalties, and pushes valid groups to the trainer staging buffer.
4. **Fenced mini-batch training:** The trainer pulls a fixed token budget (not fixed trace count!) to balance HBM and MoE FLOPs, verifies `policy_version >= current - max_lag`, replays MoE router indices if enabled, and applies clipped Dr.GRPO/DAPO updates.
5. **Non-blocking weight sync:** Updated weight buckets stream via NCCL to rollout workers in a coordinated pause-swap window (often seconds or less on InfiniBand/NVLink), bumping `policy_version` and invalidating overly stale in-flight traces.

```mermaid
sequenceDiagram
  participant C as RL Coordinator
  participant R as vLLM/SGLang Rollout (v)
  participant V as Verifier Farm (Sandboxes)
  participant T as FSDP/Megatron Trainer

  C->>R: Submit prompt p (G=16 shared prefix)
  R-->>V: Stream completed traces + token_ids + logp_v
  V-->>C: Verdicts (pass/fail/timeout, sandbox audited)
  Note over C: Drop zero-variance groups, apply overlong penalty
  C->>T: Balanced token-budget batch (lag <= max_lag)
  T->>T: Recompute logp (router replay) + DAPO/Dr.GRPO step
  T->>R: NCCL bucketed weight swap (v -> v+1)
```

![Diagram 2](./images/diagram-2.svg)


---

## Hands-On Example

This Python 3.9+ simulator demonstrates two production truths: (1) how **GRPO, Dr.GRPO, and RLOO** behave differently on hard, mixed, and zero-variance groups plus **length bias** on wrong answers, and (2) how **one 32k straggler** destroys synchronous rollout slot utilization (worst-case static slot reservation without cross-step refilling).

```python
# Runnable on Python 3.9+ — GRPO/Dr.GRPO/RLOO math + rollout straggler bubble simulation
import math
import random

def grpo_adv(rewards, eps=1e-6):
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards], True
    return [(r - mean) / (std + eps) for r in rewards], False

def dr_grpo_adv(rewards):
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards], all(r == rewards[0] for r in rewards)

def rloo_adv(rewards):
    k = len(rewards)
    total = sum(rewards)
    return [r - (total - r) / (k - 1) for r in rewards], all(r == rewards[0] for r in rewards)

print("=== Advantage Comparison on Illustrative Groups (G=4) ===")
groups = {
    "mixed_2_pass":   [1.0, 1.0, 0.0, 0.0],
    "hard_1_pass":    [1.0, 0.0, 0.0, 0.0],
    "trivial_4_pass": [1.0, 1.0, 1.0, 1.0],
}
for name, rewards in groups.items():
    g, g_waste = grpo_adv(rewards)
    d, d_waste = dr_grpo_adv(rewards)
    r, r_waste = rloo_adv(rewards)
    print(f"  {name:<15} r={rewards}")
    print(f"    GRPO   : {[round(x, 3) for x in g]} (zero_var={g_waste})")
    print(f"    Dr.GRPO: {[round(x, 3) for x in d]} (zero_var={d_waste})")
    print(f"    RLOO   : {[round(x, 3) for x in r]} (zero_var={r_waste})")

print("\n=== Length Bias on Negative Advantage (A = -1.0) ===")
for seq_len in (200, 2000, 16000):
    print(f"  wrong len={seq_len:5d} tok | GRPO token penalty={-1.0/seq_len:.6f} | Dr.GRPO (C=4096)={-1.0/4096.0:.6f}")

random.seed(42)
decode_tok_s_per_slot = 60.0  # illustrative single-stream decode rate
prompts, group_size, cap_tokens, soft_cap = 64, 16, 32768, 8192

def sample_len():
    if random.random() < 0.04:
        return min(cap_tokens, int(random.uniform(12000, 32768)))
    return max(128, min(cap_tokens, int(random.lognormvariate(math.log(1200), 0.7))))

lengths = [sample_len() for _ in range(prompts * group_size)]
total_tokens, max_len = sum(lengths), max(lengths)
p50 = sorted(lengths)[len(lengths) // 2]
p99 = sorted(lengths)[int(len(lengths) * 0.99)]

sync_wall_s = max_len / decode_tok_s_per_slot
sync_util = total_tokens / (len(lengths) * max_len)
capped_lengths = [min(x, soft_cap) for x in lengths]
capped_wall_s = max(capped_lengths) / decode_tok_s_per_slot
capped_util = sum(capped_lengths) / (len(lengths) * max(capped_lengths))

print("\n=== Rollout Straggler Simulation (64 prompts x G=16 = 1024 traces, synthetic) ===")
print(f"  trace len: p50={p50} tok, p99={p99} tok, max={max_len} tok, total={total_tokens:,} tok")
print(f"  Sync barrier (cap=32k) : wall={sync_wall_s:6.1f}s | slot util={sync_util*100:5.1f}% | idle bubble={(1-sync_util)*100:5.1f}%")
print(f"  Sync + hard cap (8k)   : wall={capped_wall_s:6.1f}s | slot util={capped_util*100:5.1f}% | idle bubble={(1-capped_util)*100:5.1f}%")
print("  Async pool (approx)    : no barrier (off-policy staleness controlled via max_lag)")
print(f"  Effective speedup of 8k cap vs 32k sync barrier: {sync_wall_s / capped_wall_s:.2f}x wall-clock")
```

Verified output from running locally:

```text
=== Advantage Comparison on Illustrative Groups (G=4) ===
  mixed_2_pass    r=[1.0, 1.0, 0.0, 0.0]
    GRPO   : [1.0, 1.0, -1.0, -1.0] (zero_var=False)
    Dr.GRPO: [0.5, 0.5, -0.5, -0.5] (zero_var=False)
    RLOO   : [0.667, 0.667, -0.667, -0.667] (zero_var=False)
  hard_1_pass     r=[1.0, 0.0, 0.0, 0.0]
    GRPO   : [1.732, -0.577, -0.577, -0.577] (zero_var=False)
    Dr.GRPO: [0.75, -0.25, -0.25, -0.25] (zero_var=False)
    RLOO   : [1.0, -0.333, -0.333, -0.333] (zero_var=False)
  trivial_4_pass  r=[1.0, 1.0, 1.0, 1.0]
    GRPO   : [0.0, 0.0, 0.0, 0.0] (zero_var=True)
    Dr.GRPO: [0.0, 0.0, 0.0, 0.0] (zero_var=True)
    RLOO   : [0.0, 0.0, 0.0, 0.0] (zero_var=True)

=== Length Bias on Negative Advantage (A = -1.0) ===
  wrong len=  200 tok | GRPO token penalty=-0.005000 | Dr.GRPO (C=4096)=-0.000244
  wrong len= 2000 tok | GRPO token penalty=-0.000500 | Dr.GRPO (C=4096)=-0.000244
  wrong len=16000 tok | GRPO token penalty=-0.000063 | Dr.GRPO (C=4096)=-0.000244

=== Rollout Straggler Simulation (64 prompts x G=16 = 1024 traces, synthetic) ===
  trace len: p50=1301 tok, p99=26705 tok, max=31896 tok, total=2,386,435 tok
  Sync barrier (cap=32k) : wall= 531.6s | slot util=  7.3% | idle bubble= 92.7%
  Sync + hard cap (8k)   : wall= 136.5s | slot util= 22.0% | idle bubble= 78.0%
  Async pool (approx)    : no barrier (off-policy staleness controlled via max_lag)
  Effective speedup of 8k cap vs 32k sync barrier: 3.89x wall-clock
```

- **Length bias jumps off the screen:** Vanilla GRPO penalizes a 16,000-token wrong answer **80x less per token** (`-0.000063`) than a concise 200-token wrong answer (`-0.005000`) — literally incentivizing the model to ramble whenever uncertain!
- **Straggler barrier collapse:** Even with median length at 1,301 tokens, a 4% tail up to 31,896 tokens leaves **92.7% of static sync slots idle**. An 8k cap recovers **3.89x wall-clock**, yet 78% bubble remains — proving why async continuous refilling and partial-rollout preemption exist.

---

## Real-World Examples / In Practice

| Stack / Component | Category | Role in Reasoning RL |
|---|---|---|
| **veRL (with DAPO / Dr.GRPO recipes)** | RL Framework | Async/sync vLLM + SGLang rollout pools coupled to FSDP/Megatron trainers via NCCL sync |
| **AReaL / OpenRLHF async** | Async RL System | Fully decoupled rollout and training workers with staleness bounds (`max_lag`) |
| **DeepSeek-R1-style RLVR** | Training Recipe | Large-scale GRPO over verifiable math/code/logic tasks using rule-based rewards |
| **Firecracker / gVisor + Lean 4 / Z3** | Verifier Farm | Ephemeral zero-network sandboxes enforcing strict CPU/RAM/wall-clock limits |
| **SGLang RadixAttention / vLLM prefix cache** | Rollout Engine | Shares the prompt KV blocks across all `G=8–64` sibling rollouts automatically |

**Important nuance:** Exact speedups from async RLVR and MoE router replay vary sharply by **active parameter count, model density vs MoE sparsity, verifier CPU latency, and RDMA/NVLink bandwidth**. Never generalize a dense 8B benchmark directly to a sparse 600B-class MoE cluster.

### Practical Meaning for Node.js Backend Engineers

The GPU trainer gets the headlines, yet half of RLVR uptime lives in **your TypeScript/Node.js verifier dispatcher and queue orchestrator** — structurally identical to managing BullMQ workers running untrusted customer plugins:

```typescript
// Node.js 22+ TypeScript verifier-farm dispatch guard (untested integration snippet)
export interface VerifierTask {
  traceId: string;
  policyVersion: number;
  kind: "code_test" | "math_sympy" | "lean4_proof";
  payload: string;
  timeoutMs: number;
}

export interface VerifierResult {
  traceId: string;
  reward: number;
  status: "pass" | "fail" | "timeout" | "cheat_detected" | "stale_dropped";
}

export async function dispatchVerified(
  task: VerifierTask,
  currentVersion: number,
  maxLag: number,
  runInMicroVm: (t: VerifierTask, signal: AbortSignal) => Promise<{ exitCode: number; cheatFlag: boolean }>
): Promise<VerifierResult> {
  if (currentVersion - task.policyVersion > maxLag) {
    return { traceId: task.traceId, reward: 0, status: "stale_dropped" };
  }
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), task.timeoutMs);
  try {
    const out = await runInMicroVm(task, ac.signal);
    if (out.cheatFlag) return { traceId: task.traceId, reward: -1, status: "cheat_detected" };
    return { traceId: task.traceId, reward: out.exitCode === 0 ? 1 : 0, status: out.exitCode === 0 ? "pass" : "fail" };
  } catch {
    return { traceId: task.traceId, reward: 0, status: "timeout" };
  } finally {
    clearTimeout(timer);
  }
}
```

- **Drop stale work before booting a VM:** Checking `currentVersion - task.policyVersion > maxLag` before allocating a Firecracker slot prevents verifier backlogs from burning CPU on discarded rollouts.
- **Treat timeouts and cheats differently from clean fails:** Emit structured statuses (`timeout`, `cheat_detected`) so telemetry catches reward-hack spikes immediately (e.g., sudden jump in `sorry` occurrences in Lean or network-blocked syscalls).
- **Scale CPU verifier autoscaling on queue depth, not GPU count:** Code/Lean tasks exhibit 100x latency variance; isolate fast math workers from slow compiler/prover pools like separate RabbitMQ/BullMQ queues so slow proofs never starve fast math traces.

---

## Trade-offs and When NOT to Use It

| Decision | Benefit | Cost | Avoid When |
|---|---|---|---|
| **GRPO over PPO** | Eliminates Critic (~50% trainable VRAM cut) | Higher variance on tiny groups (`G < 8`); zero-var waste | You only have noisy sparse feedback on subjective creative tasks |
| **RLVR over learned RM** | Resistant to neural RM sycophancy & style hacks | Limited to domains with programmatic or formal verifiers | Evaluating empathy, brand voice, or open-ended summarization |
| **Async rollout pool** | Crushes straggler idle bubbles | Off-policy drift (`lag`), harder reproducibility, OOM queue buildup | Small single-node runs where sync cycles finish fast and cleanliness beats throughput |

**Decision rule:** Use RLVR only where you can write a **cheat-resistant, fast, deterministic grader**. If grading takes 5 minutes per sample or relies on vibes, use iterative DPO or rubric-based RMs instead.

---

## Failure Modes and Debugging

| Symptom | Root Cause | Diagnosis | Fix |
|---|---|---|---|
| **Reward jumps to 1.0 overnight on code tasks** | Sandbox hack (e.g., model overwrites tests or injects `exit(0)`) | Audit 20 random passing traces manually; inspect syscall/file diffs | Mount hidden tests post-exec read-only; isolate network; check AST |
| **Entropy drops fast, accuracy stalls** | Aggressive clipping or `all-easy` training curriculum | Plot token entropy + fraction of zero-variance groups | Enable **DAPO clip-higher** (`eps_high` raised) and dynamic sampling |
| **Gradient explosions / KL spikes in MoE RL** | Train-vs-inference log-prob / router top-K mismatch | Measure `mean(abs(rollout_logp - trainer_logp))` on identical tokens | Compute log-probs in FP32; enable **router replay** or truncated IS |
| **Batch latency swings 5x between steps** | Single 32k looping trace or hung Lean/pytest sandbox | Chart p50/p99/max generation length and verifier duration | Add overlong soft shaping, hard timeout + killpg, partial rollouts |

---

## Common Misconceptions

**"Because GRPO has no Critic, it needs almost no compute."**
GRPO saves *Critic VRAM*, not total FLOPs. Sampling `G = 16–64` long reasoning traces per prompt (plus running sandboxed compilers/provers on each) typically makes **rollout + verification** dominate wall-clock cost far beyond the backward pass.

**"Unit-test verifiers cannot be reward-hacked."**
Models are astonishingly creative optimizers. If a sandbox shares write permissions with test harnesses, exposes network access, or rewards partial syntax checks, RLVR will discover `sys.exit(0)`, mocked assertions, or Lean `sorry` cheats within hours.

**"Asynchronous RL is free throughput with zero math changes."**
Generating rollouts from stale checkpoint `v` while training `v+5` makes the batch **off-policy**. Without tight `max_lag` fences and importance-sampling / clipping guards, stale trajectories oscillate or collapse training stability.

**"Longer reasoning traces always produce better RL gradients."**
Under vanilla GRPO's `1/|o_i|` normalization, overly long wrong traces get *diluted* negative signal per token, teaching rambling loops. Use **Dr.GRPO/DAPO token-level normalization** plus overlong reward shaping.

---

## Choosing Sync GRPO vs Async DAPO/Dr.GRPO

1. **What is your max thinking length variance (`max / p50`)?**
   - Low skew (short JSON/SQL `<2k` tokens, `max/p50 < 3`) -> **Synchronous GRPO / Dr.GRPO** (simpler debugging, exact on-policy).
   - High skew (math/code/Lean `1k–32k+`, `max/p50 > 8`) -> **Async bounded-lag DAPO** with partial rollouts and overlong shaping.
2. **Are you training a Dense model or a sparse MoE?**
   - Dense -> Standard BF16/FP32 log-prob check usually suffices.
   - Sparse MoE -> Plan for **token-budgeted micro-steps**, All-to-All balance monitoring, and **router replay / train-inference log-prob checks** from day one.

---

## Interview Tips

- **Trace the exact bottleneck:** Start with "GRPO drops the Critic to cut trainable VRAM, shifting the bottleneck to `G`-way rollout stragglers, verifier sandboxing, and train-inference log-prob mismatch."
- **Contrast zero-variance waste and length bias:** Explaining why `Dr.GRPO` drops `std` division and `1/|o_i|` normalization — and why `DAPO` uses dynamic sampling and clip-higher — immediately signals hands-on post-training depth.
- **Show security-minded RLVR instincts:** Never skip hidden test mounts, `--net=none`, PID/RAM cgroups, and Lean `sorry`/axiom stripping when describing verifier farms.
- **Mention MoE log-prob mismatch unprompted:** Knowing that vLLM/SGLang kernel differences flip sparse MoE routing decisions separates Staff architects from paper readers.

---

## Exercises

1. **(Easy)** Calculate vanilla GRPO advantages and Dr.GRPO advantages (`r - mean`) for a group of `G=4` rewards `[0, 0, 0, 1]` and `[0, 0, 0, 0]`. Why might a trainer step full of `[0, 0, 0, 1]` groups spike gradient variance under vanilla GRPO?
   <details><summary>Answer</summary>
   For `[0, 0, 0, 1]`, mean = `0.25`, pop std = `sqrt(0.1875) ≈ 0.433`. Vanilla GRPO gives `[-0.577, -0.577, -0.577, +1.732]`; Dr.GRPO gives `[-0.25, -0.25, -0.25, +0.75]`. Dividing by small `std` amplifies rare 1-in-G (or 1-in-64!) successes dramatically, weighting outlier lucky guesses heavier than balanced groups. For `[0, 0, 0, 0]`, both yield `[0, 0, 0, 0]` (zero-variance waste).
   </details>

2. **(Medium)** Your rollout pool hits 9% utilization because 3% of math traces loop to 32k tokens while median is 1.5k. List **three** orthogonal architectural mitigations spanning algorithm, scheduler, and serving engine.
   <details><summary>Answer</summary>
   (1) **Algorithm:** Add **overlong reward shaping** (gradual penalty zone + hard cap) and Dr.GRPO token normalization so loops stop getting reinforced. (2) **Scheduler:** Switch to **async bounded-lag rollouts** with dynamic sampling and **partial-rollout preemption** (checkpoint unfinished traces at step boundary). (3) **Serving engine:** Enable prefix caching (sharing prompt KV across `G` siblings) and repetition-loop detection / early EOS guardrails.
   </details>

3. **(Medium)** You notice a Lean 4 RLVR run jumping from 18% to 74% proof pass rate overnight, while held-out human-audited verification remains 20%. Name three verifier bugs to inspect first.
   <details><summary>Answer</summary>
   (1) Model emitting `sorry`, `admit`, or `axiom` declarations that type-check if you forgot AST/environment axiom auditing (`#print axioms`). (2) Model altering the **theorem statement signature** instead of filling only the proof body. (3) Checker script parsing exit code `0` on warnings or returning success when Lean hits a malformed-input fallback.
   </details>

4. **(Hard)** You run a sparse MoE model on an async RLVR cluster (`vLLM` rollouts in FP8, `Megatron` trainer in BF16). After 200 steps, `mean(abs(rollout_logp - trainer_logp))` jumps from `0.008` to `0.19` and rewards collapse. Diagnose why and design a remediation plan.
   <details><summary>Answer</summary>
   FP8/BF16 kernel differences plus non-deterministic Top-K reduction order cause **different MoE experts to activate** during trainer recomputation vs rollout decoding (`train-inference mismatch`). Even with identical weights, the importance ratio `pi_train / pi_rollout` explodes. Remediation: (1) log exact **router expert IDs** during rollout and apply **router replay** during trainer forward pass; (2) compute output `log_softmax` in FP32; (3) add a **truncated importance sampling (TIS)** ratio clamp or fall back to BF16 rollout if FP8 mismatch exceeds tolerance; (4) verify weight-sync checksum and `policy_version` fencing on every batch.
   </details>

---

## Key Takeaways

- **GRPO removes the Critic network**, halving trainable HBM vs PPO, while shifting system bottlenecks to **`G`-way rollouts, verifier farms, and weight sync**.
- **Patch vanilla GRPO's biases:** Use **Dr.GRPO** (no `std` division or `1/|o_i|` length bias), **DAPO** (dynamic sampling, clip-higher, overlong shaping), or **RLOO** based on reward stability.
- **RLVR verifier farms are untrusted CI grids:** Isolate unit tests, math parsers, and **Lean/Z3 provers** with read-only hidden fixtures, `--net=none`, cgroup caps, timeouts, and axiom/AST cheat checks.
- **Disaggregate rollout vs trainer pools** with **NCCL bucketed weight swaps** and strict `policy_version` `max_lag` fences for async throughput.
- **Defeat long-tail 32k stragglers** via overlong shaping, continuous/async pools, and partial-rollout preemption — never let 3% of traces stall 90%+ of GPUs.
- **Audit train-vs-inference mismatch** continuously (especially in sparse MoE): monitor `|rollout_logp - trainer_logp|` and use FP32 log-prob heads or router replay.

---

## Learning Resources

### YouTube (Search Terms)
- "DeepSeekMath GRPO explained vs PPO"
- "DAPO Dr.GRPO dynamic sampling length bias"
- "veRL async rollout trainer disaggregation MoE router replay"

### Books & Courses
- *Reinforcement Learning from Human Feedback* — Nathan Lambert (GRPO & RLVR chapters)
- Hugging Face *Reasoning Course* (hands-on GRPO / RLVR workflows)

### Articles
- "DeepSeekMath: Pushing the Limits of Mathematical Reasoning" (Shao et al., GRPO origin)
- "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
- "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr.GRPO)
- "DAPO: An Open-Source LLM Reinforcement Learning System at Scale"

---

[← Previous: Distributed Alignment & Preference Pipelines](../01-distributed-alignment-and-preference-pipelines/README.md) | [Next: Test-Time Compute & Search Serving →](../03-test-time-compute-and-search-serving/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
