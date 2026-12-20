# Speculative Decoding & Parallel Drafting

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Disaggregated Prefill-Decode Architecture](../01-disaggregated-prefill-decode-architecture/README.md), [00-01 - Memory Hierarchy, Roofline & Interconnects](../../00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Derive and verify the **exact lossless rejection-sampling rule** proving speculative decoding matches the target model's probability distribution identically.
- Calculate expected tokens per step using `E[tokens] = (1 - alpha^(k+1)) / (1 - alpha)` and net latency speedup factoring in draft overhead.
- Compare **draft-target**, **prompt-lookup / n-gram**, **tree speculation**, **lookahead decoding**, **Medusa**, **EAGLE / EAGLE-3**, and **native Multi-Token Prediction (MTP)**.
- Compute the **critical batch-size break-even** showing why speculation slashes low-batch latency yet *degrades* throughput once a D-pool hits its compute ceiling.

---

## Introduction

Think of a senior copy editor reviewing a junior reporter's draft paragraph versus dictating the article one syllable at a time. Reading five proposed words in parallel takes the editor almost the same time as choosing one word alone — if the first four words are right and word five is awkward, the editor crosses out word five, writes the right replacement, and advances four words in a single pass.

Autoregressive LLM decoding is normally stuck dictating one token per full HBM read of the entire model's weights. **Speculative decoding** uses a cheap proposer to guess `k` future tokens, then runs the expensive target model **once in parallel** across all `k + 1` positions to verify every guess simultaneously.

As a backend engineer, you already know this pattern: it is **CPU branch prediction** and **optimistic concurrency control** applied to token generation — speculate cheaply, verify atomically, roll back only from the first mismatch.

---

## The Problem It Solves

During low-batch interactive decoding, your GPU reads 70B+ parameters from HBM just to output *one* token per request, leaving 95%+ of Tensor Core FLOPs completely idle.

- **Serial latency wall:** Inter-token latency cannot drop below `weight_bytes / hbm_bandwidth` (e.g., ~16–20 ms/token on a 4-GPU 70B BF16 node) no matter how short the answer is.
- **Wasted verification headroom:** Checking `k = 5` candidate tokens in parallel uses the exact same weight read as generating 1 token — giving you ~5× free compute headroom until the batch hits the roofline ridge point.
- **Approximate speedups fail trust:** Naive "always use a smaller model" degrades reasoning and coding accuracy; lossless speculative decoding gives you the **exact target distribution** with 2×–4× lower latency per user.

---

## Core Concepts

### Lossless Acceptance / Rejection Sampling Math

Given a target distribution `p(x)` and a draft distribution `q(x)`, speculative decoding guarantees output samples follow `p(x)` **exactly** (zero quality loss — even at temperature > 0!):

1. Sample draft token `x ~ q(x)`.
2. **Accept** `x` with probability `min(1, p(x) / q(x))`.
3. If **rejected**, discard `x` and all later drafted tokens, and resample the replacement `y` from the normalized **residual distribution**:

`r(y) = normalize(max(0, p(y) - q(y)))`

Why is this mathematically exact? Check total probability of emitting any token `z`:
- `P(accept z) = q(z) * min(1, p(z) / q(z)) = min(p(z), q(z))`.
- Total rejection probability is `1 - sum_t min(p(t), q(t)) = sum_t max(0, p(t) - q(t))` (the exact normalizing constant of `r`).
- Therefore `P(emit z) = min(p(z), q(z)) + max(0, p(z) - q(z)) = p(z)`.

And whenever *all* `k` drafted tokens are accepted, the target pass also yields token `k + 1` for free from the final logits!

### Expected Tokens per Step

If each drafted position is accepted independently with average acceptance rate `alpha`, the expected number of tokens emitted per target verification pass is a truncated geometric series:

`E[tokens] = (1 - alpha^(k+1)) / (1 - alpha)`

With draft cost ratio `c = t_draft / t_target`, low-batch speedup (while verification fits inside the bandwidth-bound plateau) is:

`Speedup ≈ E[tokens] / (k * c + 1)`

Notice the **diminishing returns**: at `alpha = 0.70`, raising `k` from `4` to `8` lifts `E[tokens]` from `2.77` to `3.20`, while doubling draft cost — so net speedup actually *peaks around k=6 and drops* at `k=8`.

### Taxonomy of Drafting Strategies

Modern engines move well beyond pairing two separate full models:

| Method | How Drafts Are Produced | Memory / Ops Cost | Typical Strength | Main Limitation |
|---|---|---|---|---|
| **Draft-Target Model** | Separate small model (same tokenizer!) | Second model VRAM + extra KV cache | Easy plug-in; high `alpha` inside same family | Needs matching tokenizer & tuned draft checkpoint |
| **Prompt-Lookup / N-gram** | Matches recent suffix against prompt/output n-grams | **Zero VRAM, zero ML compute** | Huge wins on **RAG copying, code edits, diff patching** | Weak on creative writing / novel reasoning |
| **Lookahead Decoding** | Jacobi-iteration n-grams inside target model itself | Zero extra model | No training needed; parallel n-gram branches | Extra FLOPs per step; modest `alpha` vs EAGLE |
| **Medusa Heads** | `k` parallel MLP heads on top of last hidden state | Small head weights | Simple single-model serving | Heads predict independently (ignore cross-token deps) |
| **EAGLE / EAGLE-3** | Lightweight autoregressive draft head taking **target hidden features** | Tiny (~1%–3% target size) | Top-tier acceptance rates; fused feature context | Needs trained draft head per target model |
| **Native MTP** (e.g., DeepSeek-V3 style) | Multi-Token Prediction heads trained *jointly* with base model | Built into checkpoint | Highest alignment, zero separate training pipeline | Only available on architectures pre-trained with MTP |

### Tree-Structured Speculation

Instead of verifying one linear chain `[t1, t2, t3, t4]`, **tree speculation** (used in Medusa, EAGLE, and SpecInfer) verifies a branching tree of top-`m` candidate paths simultaneously using a **custom causal tree attention mask** inside *one* target forward pass.

If draft token 1 has two plausible branches (`"return"` and `"const"`), verifying both in one tree recovers the winning branch immediately instead of wasting an entire verification round-trip. Tree depth + width must stay small (e.g., 16–64 draft nodes) so verification doesn't spill past the compute ridge point.

### The Critical Batch-Size Break-Even

Here is the #1 mistake teams make in production: enabling speculative decoding **globally on a saturated D-pool**.

Checking `k + 1` tokens per request multiplies verification FLOPs by `k + 1`. At `B = 1`, HBM weight reads dominate so those extra FLOPs are free. At `B = 128`, Tensor Cores hit the **compute roofline** (`B * (k + 1) > B_ridge`): every extra token verified steals compute cycles from *other* users in the batch, causing **cluster throughput (tok/s) to collapse below plain decoding**.

```mermaid
xychart-beta
  title "Speculative Throughput Multiplier vs Active Batch Size (Illustrative)"
  x-axis [1, 8, 16, 32, 64, 96, 128, 160]
  y-axis "Throughput Ratio vs Plain" 0.0 --> 3.2
  line "Speculative (alpha=0.80, k=4)" [2.80, 2.80, 2.80, 2.80, 1.53, 1.05, 0.80, 0.65]
  line "Plain Break-Even (1.0x)" [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

![Diagram 1](./images/diagram-1.svg)


*(Plotted from the exact simulation output in Hands-On below with illustrative `B_ridge = 160`, `c = 0.05`.)*

---

## How It Works (Step by Step)

1. **Draft `k` tokens (or a candidate tree):** Starting from accepted prefix `x_1..t`, the drafter (EAGLE head, MTP layer, draft model, or n-gram matcher) proposes `k` candidate tokens `d_1..d_k` and stores draft probabilities `q_1..q_k` (plus tree parent pointers if branching).
2. **Pack verification batch:** Append `[last_accepted, d_1, ..., d_k]` to the target request's slot in the D-pool continuous batch. Under P/D disaggregation (Chapter 01), speculation happens purely inside the **D-pool** (prefill still runs once on P).
3. **Single target forward pass:** Run the target model once with causal (or tree) attention masking over the `k + 1` positions, outputting exact target distributions `p_1..p_{k+1}`.
4. **Vectorized accept/reject loop:** Walk `i = 1..k` left to right. Accept while `u_i < min(1, p_i(d_i) / q_i(d_i))`. Stop at the first rejection `j` and draw the bonus/corrected token from `normalize(max(0, p_j - q_j))` (or directly from `p_{k+1}` if all `k` passed).
5. **Truncate draft KV rollback:** Keep target and draft KV pages up through the accepted offset `j`, and discard/overwrite the rejected tail KV entries (`d_{j+1}..d_k`). Because PagedAttention tracks logical lengths, rollback is an O(1) pointer rewind.
6. **Adapt `k` dynamically:** Update rolling `alpha` per request/domain and current D-pool batch size `B`. Shrink `k` (or set `k = 0`) automatically when `B` approaches the compute break-even threshold.

```mermaid
sequenceDiagram
  participant D as Draft Head (EAGLE / MTP / N-gram)
  participant T as Target Model (D-Pool GPU)
  participant KV as Paged KV Manager
  D->>D: Propose [d1, d2, d3, d4] + q1..q4
  D->>T: Verify [last, d1, d2, d3, d4] (1 forward pass)
  T-->>D: Target logits p1..p5
  Note over D,T: Accept d1 (ok), Accept d2 (ok), Reject d3 -> sample y3 from max(0, p3 - q3)
  D->>KV: Commit [d1, d2, y3] & rewind d3, d4 KV offset
  D-->>T: Next round starts from y3 (3 tokens in ~1.2 step times)
```

![Diagram 2](./images/diagram-2.svg)


```mermaid
flowchart TD
  Start["Decode Step Ready"] --> CheckB{"Active batch B < B_crossover?"}
  CheckB -->|"No (compute-bound)"| Plain["Disable Speculation (k=0)"]
  CheckB -->|"Yes (bandwidth-bound)"| CheckAlpha{"Rolling alpha >= 0.55?"}
  CheckAlpha -->|"No (low hit domain)"| Plain
  CheckAlpha -->|"Yes"| Mode{"Repetitive edit / RAG?"}
  Mode -->|"Yes"| NGram["Use Prompt-Lookup / N-gram (free)"]
  Mode -->|"No"| Head["Use EAGLE-3 / MTP / Draft Model (tuned k)"]
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable **Python 3.9+** simulation (stdlib only) performs three checks: (1) empirical proof over 200,000 trials that rejection sampling preserves a target distribution `p(x)` identically even with a terrible draft `q(x)`, (2) expected tokens & speedup sweep over `alpha` and `k`, and (3) exact batch-size crossover where speculation turns net-negative.

```python
# Speculative decoding rejection-sampling proof + expected speedup + batch crossover (Python 3.9+)
import random

# --- Part 1: Empirical proof that accept + residual preserves target p(x) ---
random.seed(42)
target_p = [0.55, 0.25, 0.12, 0.08]
draft_q  = [0.20, 0.45, 0.25, 0.10]  # Deliberately poorly aligned draft!

def sample_categorical(probs):
    r, acc = random.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1

residual_unnorm = [max(0.0, p - q) for p, q in zip(target_p, draft_q)]
residual_p = [v / sum(residual_unnorm) for v in residual_unnorm]

N, counts, accepted = 200_000, [0] * len(target_p), 0
for _ in range(N):
    x = sample_categorical(draft_q)
    if random.random() < min(1.0, target_p[x] / draft_q[x]):
        counts[x] += 1; accepted += 1
    else:
        counts[sample_categorical(residual_p)] += 1

emp = [c / N for c in counts]
tvd = 0.5 * sum(abs(e - p) for e, p in zip(emp, target_p))
print("=== Lossless Rejection Sampling Proof (200,000 trials) ===")
print("Target p(x):     ", [round(x, 4) for x in target_p])
print("Draft  q(x):     ", [round(x, 4) for x in draft_q])
print("Speculative emp: ", [round(x, 4) for x in emp])
print(f"Accept rate: {accepted/N:.4f} (theory sum min(p,q) = {sum(min(p,q) for p,q in zip(target_p,draft_q)):.4f}) | TVD={tvd:.4f}")

# --- Part 2: E[tokens] = (1 - alpha^(k+1)) / (1 - alpha) ---
def expected_tokens(alpha, k):
    return k + 1.0 if abs(1.0 - alpha) < 1e-9 else (1.0 - alpha ** (k + 1)) / (1.0 - alpha)

print("\n=== Expected Tokens & Low-Batch Speedup (draft cost c = 0.05 * t_target) ===")
c = 0.05
for alpha in [0.50, 0.70, 0.85, 0.92]:
    row = [f"k={k}: E={expected_tokens(alpha,k):.2f} ({expected_tokens(alpha,k)/(k*c+1.0):.2f}x)" for k in [2, 4, 6, 8]]
    print(f"alpha={alpha:.2f} | " + " | ".join(row))

# --- Part 3: Batch-size crossover (illustrative B_ridge = 160 for plain decode) ---
print("\n=== Batch-Size Crossover (alpha=0.80, k=4, E[tok]=3.36, c=0.05, B_ridge=160) ===")
et_k4, t_bw, b_ridge = expected_tokens(0.80, 4), 1.0, 160.0
for B in [1, 8, 16, 32, 64, 96, 128, 160]:
    t_plain = max(t_bw, B / b_ridge)
    t_spec_verify = max(t_bw, (B * 5) / b_ridge)
    t_spec_total = 4 * c * max(t_bw, B / (b_ridge * 4)) + t_spec_verify
    ratio = ((B * et_k4) / t_spec_total) / (B / t_plain)
    print(f"B={B:3d} | t_plain={t_plain:.2f} | t_spec={t_spec_total:.2f} | tok/s ratio={ratio:.2f}x | {'SPEC WINS' if ratio > 1.0 else 'DISABLE SPEC'}")
```

Verified output from running `python3 ch04-spec-sim.py`:

```text
=== Lossless Rejection Sampling Proof (200,000 trials) ===
Target p(x):      [0.55, 0.25, 0.12, 0.08]
Draft  q(x):      [0.2, 0.45, 0.25, 0.1]
Speculative emp:  [0.5496, 0.2494, 0.1199, 0.0811]
Accept rate: 0.6501 (theory sum min(p,q) = 0.6500) | TVD=0.0011

=== Expected Tokens & Low-Batch Speedup (draft cost c = 0.05 * t_target) ===
alpha=0.50 | k=2: E=1.75 (1.59x) | k=4: E=1.94 (1.61x) | k=6: E=1.98 (1.53x) | k=8: E=2.00 (1.43x)
alpha=0.70 | k=2: E=2.19 (1.99x) | k=4: E=2.77 (2.31x) | k=6: E=3.06 (2.35x) | k=8: E=3.20 (2.28x)
alpha=0.85 | k=2: E=2.57 (2.34x) | k=4: E=3.71 (3.09x) | k=6: E=4.53 (3.48x) | k=8: E=5.12 (3.66x)
alpha=0.92 | k=2: E=2.77 (2.51x) | k=4: E=4.26 (3.55x) | k=6: E=5.53 (4.25x) | k=8: E=6.60 (4.71x)

=== Batch-Size Crossover (alpha=0.80, k=4, E[tok]=3.36, c=0.05, B_ridge=160) ===
B=  1 | t_plain=1.00 | t_spec=1.20 | tok/s ratio=2.80x | SPEC WINS
B=  8 | t_plain=1.00 | t_spec=1.20 | tok/s ratio=2.80x | SPEC WINS
B= 16 | t_plain=1.00 | t_spec=1.20 | tok/s ratio=2.80x | SPEC WINS
B= 32 | t_plain=1.00 | t_spec=1.20 | tok/s ratio=2.80x | SPEC WINS
B= 64 | t_plain=1.00 | t_spec=2.20 | tok/s ratio=1.53x | SPEC WINS
B= 96 | t_plain=1.00 | t_spec=3.20 | tok/s ratio=1.05x | SPEC WINS
B=128 | t_plain=1.00 | t_spec=4.20 | tok/s ratio=0.80x | DISABLE SPEC
B=160 | t_plain=1.00 | t_spec=5.20 | tok/s ratio=0.65x | DISABLE SPEC
```

- **Exact preservation:** Even with `q` drastically misaligned (`0.20` vs `0.55` on token 0), empirical TVD is **0.0011** (pure Monte Carlo noise; vanishes as `N -> infinity`).
- **Draft-depth sweet spot:** At `alpha = 0.70`, speedup peaks at `k = 6` (`2.35×`) and drops at `k = 8` (`2.28×`). Higher `alpha` (like code edits or EAGLE-3) justifies deeper `k`.
- **Hard crossover:** Past `B = 32` (`B_ridge / (k + 1)`), verification FLOPs bend upward; past `B ≈ 100`, speculation drops **below 1.0×** — hitting `0.65×` (35% throughput *loss*) at `B = 160`.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| EAGLE / EAGLE-3 | Feature-level draft head | Feeds target hidden features into a tiny autoregressive head; high acceptance with minimal VRAM |
| DeepSeek-V3 / R1 MTP | Native Multi-Token Prediction | Pre-trained extra prediction heads built straight into the checkpoint; zero third-party draft matching |
| Prompt-Lookup / N-gram Speculation | Zero-parameter drafter | Supported directly in vLLM/SGLang/TensorRT-LLM; shines on code diffs, boilerplate JSON, and RAG quotes |
| Medusa | Parallel MLP heads | Single-model multi-head tree decoding for deployments where adding a second draft model is inconvenient |

**Important nuance:** Speculative decoding accelerates **per-user token speed (ITL)** and **low-batch goodput** — it does *not* make a single already-saturated batch server magically produce more aggregate tokens/sec. Think of it as buying lower latency with idle Tensor Core FLOPs.

### Practical Meaning for Node.js Backend Engineers

Even when your serving engine supports `speculative_config`, your **Node.js router/controller** should tag request classes (`code_edit`, `rag_extract`, `creative_chat`) and dynamically adjust or bypass speculation when D-pool load climbs.

```ts
// Illustrative Node.js 22+ adaptive speculation policy passed per request/pool
export interface SpecPolicy { mode: "off" | "ngram" | "eagle"; draftTokens: number }

export function chooseSpecPolicy(params: {
  activeBatch: number;
  ridgeBatch: number;
  taskType: "code_edit" | "rag_quote" | "reasoning" | "creative";
  rollingAlpha: number;
}): SpecPolicy {
  const { activeBatch, ridgeBatch, taskType, rollingAlpha } = params;
  // Disable speculation before verification FLOPs push batch over compute cliff
  if (activeBatch >= ridgeBatch * 0.55) return { mode: "off", draftTokens: 0 };
  if (taskType === "code_edit" || taskType === "rag_quote") {
    return { mode: "ngram", draftTokens: activeBatch < ridgeBatch * 0.25 ? 8 : 4 };
  }
  if (rollingAlpha < 0.55) return { mode: "off", draftTokens: 0 };
  const k = rollingAlpha >= 0.85 ? 6 : rollingAlpha >= 0.72 ? 4 : 2;
  return { mode: "eagle", draftTokens: activeBatch > ridgeBatch * 0.35 ? Math.min(k, 2) : k };
}
```

- **Task-aware routing:** Whole-file code edits and RAG quotes frequently achieve >0.85 n-gram acceptance at zero extra GPU VRAM.
- **Load-proportional `k`:** Tapers `draftTokens` smoothly (`6 -> 2 -> 0`) as `activeBatch` approaches the compute cliff, preventing sudden p99 ITL inversions during traffic spikes.
- **Circuit breaker on `rollingAlpha`:** Automatically turns speculation off if a sudden prompt domain shift (e.g., high-entropy multilingual or random IDs) tanks acceptance rate.

---

## Trade-offs and When NOT to Use It

| Workload / State | Use Speculation? | Why |
|---|---|---|
| Interactive coding agent / cursor autocomplete (`B < 32`) | **Yes** (n-gram or EAGLE-3) | Repetitive structure + strict latency budget = 2.5×–4× faster UX |
| Low-traffic enterprise 70B+ deployment | **Yes** | Idle FLOPs are already paid for; speculation is virtually free latency |
| Offline batch processing / evals (`B = 128+`) | **No** | Already compute-bound; speculation *reduces* aggregate tokens/sec and increases cost |
| High-temperature creative brainstorming (`temp >= 1.2`) | **Rarely** | High entropy drops `alpha` below 0.50; draft overhead outweighs wins |
| Different-tokenizer draft/target pair | **No** (unless byte-level bridge) | Token mismatch ruins verification alignment and complicates residual resampling |

---

## Failure Modes and Debugging

- **Throughput regression during peak hours:** *Symptom:* Adding traffic causes ITL to double *worse* than before speculation was turned on; GPU SM utilization hits 100%. *Diagnose:* Plot `tokens_per_sec` and `mean_acceptance_length` against `active_batch_size`. *Fix:* Enable dynamic/batch-gated speculation disabling (`k = 0` above crossover batch) or move excess concurrency onto an additional D-pool replica.
- **Sudden acceptance collapse (`mean_accepted ≈ 1.1`):** *Symptom:* Speculation adds draft latency with almost zero accepted tokens. *Diagnose:* Slice `mean_acceptance_length` by tenant, language, and temperature. Common culprits: **mismatched chat template/tokenizer**, a newly deployed LoRA adapter that diverged from the frozen draft head, or high sampling temperature. *Fix:* Retrain/swap the draft head alongside major fine-tunes, or disable speculation per LoRA adapter.
- **Non-determinism / numerical drift bugs:** *Symptom:* Slightly different distribution under greedy (`temp=0`) when comparing plain vs speculative decoding. *Diagnose:* Floating-point batch-size invariance inside BF16/FP8 matmuls flips near-tie logits between `batch=1` and `batch=k+1` verification. *Fix:* Expected in FP16/BF16 — verify statistically across prompts rather than asserting bit-exact greedy strings across batch shapes.
- **Padding / ragged-batch stalls:** *Symptom:* One request runs `k = 8` while 15 others run plain decode; GPU step stalls for the slowest shape. *Diagnose:* Check CUDA graph padding and draft scheduler alignment. *Fix:* Align speculative and non-speculative pools (or bucket by `k`) inside the D-pool scheduler.

---

## Common Misconceptions

**"Speculative decoding is approximate and hurts output quality like a smaller model."**
False when implemented with the **accept/residual-resample rule**. Even with a badly aligned draft model, output samples match the target model's exact distribution mathematically. (Only explicitly *lossy/relaxed* acceptance thresholds trade quality for extra speedup.)

**"Speculative decoding always improves GPU cost efficiency (dollars per million tokens)."**
Only in the **latency-constrained, under-utilized regime** (where you'd otherwise buy extra GPUs purely to meet ITL SLOs at small batch sizes). On an already-saturated batch server running near peak FLOPs, speculative decoding raises cost per token because rejected tokens burn real Tensor Core cycles.

**"You need a separate 7B–8B draft model for a 70B target."**
Not anymore. Tiny **EAGLE-3 feature heads**, native **MTP heads**, and zero-weight **prompt-lookup n-grams** outperform classic standalone draft models on both acceptance rate and VRAM footprint.

---

## Choosing N-Gram / Prompt-Lookup vs EAGLE-3 / MTP

1. **Does your workload copy, edit, or quote long input contexts (diffs, RAG JSON, refactoring)?**
   - *Yes:* Enable **prompt-lookup / n-gram** first — zero VRAM, zero training, instant wins.
   - *No (open-ended chat, reasoning, synthesis):* Use **EAGLE-3** or checkpoint-native **MTP**.
2. **Are you fine-tuning the target model heavily (e.g., aggressive domain LoRA / RL)?**
   - *Light prompting / RAG:* Frozen EAGLE/MTP heads retain high acceptance rates.
   - *Heavy weight shift:* Acceptance rate drops — evaluate re-training the small draft head on target outputs or gating speculation off for shifted adapters.

---

## Interview Tips

When asked *"How do you hit 150 tokens/sec per user on a 70B model without shrinking the model?"*:

1. **Start with the physics:** Compute `weight_bytes / HBM_BW` (~16–20 ms/step on a 4-GPU Hopper node → max ~50–60 tok/s plain!). Prove mathematically that hitting 150 tok/s requires **breaking the 1-token-per-weight-read barrier** (plus quantization/higher TP).
2. **Derive lossless rejection sampling:** Write `min(1, p/q)` and residual `max(0, p-q)` on the whiteboard — interviewers immediately distinguish candidates who *know* the math from those who only recite buzzwords.
3. **Name the practical drafter:** Recommend **MTP / EAGLE-3** for general chat and **n-gram lookup** for code edits/RAG, mentioning **tree masks** for extra acceptance.
4. **End with the batch-size caveat:** Explicitly state when to turn speculation *off* (`B * (k+1) > B_ridge`) so you don't tank cluster throughput at peak load.

---

## Exercises

1. **(Easy)** Compute `E[tokens]` for draft length `k = 3` and token acceptance probability `alpha = 0.8`.
   <details><summary>Answer</summary>`E = (1 - 0.8^4) / (1 - 0.8) = (1 - 0.4096) / 0.2 = 0.5904 / 0.2 = 2.952` tokens per verification pass.</details>

2. **(Medium)** Suppose `alpha = 0.65`, `k = 4`, and a standalone draft model takes `c = 0.12` of a target step (slower than EAGLE's `0.05`). What is the low-batch speedup? Would you ship it?
   <details><summary>Answer</summary>`E = (1 - 0.65^5) / 0.35 = (1 - 0.1160) / 0.35 = 2.53`. Cost per round = `4 * 0.12 + 1.0 = 1.48`. Speedup = `2.53 / 1.48 = 1.71x`. Worth shipping only at low batch if latency matters; switching to a cheaper draft head (`c = 0.05`) lifts it to `2.53 / 1.20 = 2.11x`.</details>

3. **(Medium)** Verify analytically why `P(emit token z)` equals `p(z)` in speculative rejection sampling for *both* cases: (a) `p(z) >= q(z)` and (b) `p(z) < q(z)`.
   <details><summary>Answer</summary>(a) When `p(z) >= q(z)`, `min(1, p/q) = 1`, so `z` is always accepted when drafted (`q(z)`). In the residual distribution, `max(0, p(z) - q(z)) = p(z) - q(z)`, and rejection probability cancels the normalizing constant, giving `q(z) + (p(z) - q(z)) = p(z)`. (b) When `p(z) < q(z)`, `z` is accepted with probability `q(z) * (p(z)/q(z)) = p(z)` and has `0` mass in the residual distribution, giving `p(z) + 0 = p(z)`.</details>

4. **(Hard)** You run a disaggregated cluster (Chapter 01) with separate P and D pools. A new coding-agent rollout causes D-pool `active_batch` to swing from `B = 12` at night to `B = 140` at noon, using a model with `B_ridge = 160` and `k = 4` speculation. What happens at noon, and how would you redesign the D-pool autoscaler and scheduler?
   <details><summary>Answer</summary>At `B = 140`, `B * (k + 1) = 700 >> 160`, so verification hits the compute wall and throughput drops well below plain decoding, spiraling queues higher (positive feedback loop!). Redesign: (1) make the scheduler dynamically taper `k` (`4 -> 2 -> 0`) once `active_batch` passes ~`0.5 * B_ridge`; (2) size autoscaling replicas on **compute-equivalent batch load** (`sum(B_i * (k_i + 1))`), not raw request count; (3) optionally split a latency-VIP pool (low batch + speculation ON) from a high-batch background pool (speculation OFF).</details>

---

## Key Takeaways

- **Speculative decoding beats memory bandwidth, not compute:** Checking `k + 1` tokens in one weight read turns idle low-batch FLOPs into 2×–4× lower ITL.
- **Exact distribution preservation is math, not luck:** `min(1, p/q)` acceptance plus `max(0, p - q)` residual resampling gives TVD = 0 against the target model.
- **Modern drafters beat standalone small models:** Prefer prompt-lookup n-grams for copy/edit tasks, EAGLE-3 feature heads for general workloads, and native MTP when pre-trained in.
- **Optimal draft depth `k` depends on `alpha` and `c`:** Higher `k` hurts once extra draft overhead outpaces diminishing geometric gains.
- **Never leave speculation blindly ON at peak batch:** Past `B * (k+1) > B_ridge`, verification FLOPs saturate Tensor Cores and drop throughput below plain decoding.
- **Gate dynamically:** Control `k` from live `activeBatch` and rolling `alpha` per task/adapter.

---

## Learning Resources

### YouTube (Search Terms)
- "Fast Inference from Transformers via Speculative Decoding Leviathan walkthrough"
- "EAGLE-3 speculative decoding feature drafting explained"
- "DeepSeek-V3 Multi-Token Prediction MTP serving"

### Books & Courses
- *Stanford CS336 (Language Modeling from Scratch)* — inference roofline & speculative decoding lectures
- *EfficientML.ai (MIT 6.5940)* — LLM decoding acceleration

### Articles
- "Fast Inference from Transformers via Speculative Decoding" (ICML 2023 — Leviathan et al.)
- "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty" & EAGLE-2/3 papers
- "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads" (ICML 2024)
- "vLLM / SGLang Speculative Decoding Tuning Guides" (official engine docs)

---

[← Previous: Production Quantization & Multi-LoRA](../03-production-quantization-and-multi-lora/README.md) | [Next: Constrained Decoding & Native Edge Runtimes →](../05-constrained-decoding-and-native-edge-runtimes/README.md) | [Back to 01 - Distributed Inference & Serving Index](../README.md)
