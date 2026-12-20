# Continued Pre-Training, Merging & Pruning

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [04 - Distributed Training & 5D Parallelism](../04-distributed-training-and-5d-parallelism/README.md), [Prompt vs RAG vs Fine-Tune](../../../AIEngineering/06-model-customisation/01-prompt-vs-rag-vs-fine-tune/README.md)

---

## What You'll Learn

- By the end you can decide when **Continued Pre-Training (CPT) / mid-training** genuinely beats RAG and SFT, and design its **replay buffer, WSD schedule, and context-extension stages**.
- By the end you can compare **Model Soups, SLERP, Task Arithmetic, TIES-Merging, and DARE** — and predict when weight-space merging collapses.
- By the end you can run a working Python implementation of **Task Arithmetic, TIES-Merging, DARE, and SLERP** to measure norm growth and sign interference.
- By the end you can distinguish **structured width/depth pruning (Minitron-style), Wanda, and unstructured/2:4 sparsity** and explain why random sparsity rarely accelerates serving.

---

## Introduction

Hiring a senior software engineer who has never seen your proprietary chip architecture creates a different problem than looking up a Jira ticket. Putting a wiki beside them (RAG) helps with isolated facts, but fluency — thinking natively in your HDL syntax, legal dialect, or low-resource language — only comes from **immersive practice without forgetting how to speak English**.

Post-base model adaptation works in three distinct levers beyond standard SFT: **Continued Pre-Training (CPT)** shifts a base model's knowledge and fluency distribution; **weight-space merging** fuses compatible specialist checkpoints without GPU-months of joint training; and **structured pruning plus distillation** carves a smaller, faster dense model out of a larger teacher.

---

## The Problem It Solves

If you already know the basic prompt-vs-RAG-vs-fine-tune split (see [Prompt vs RAG vs Fine-Tune](../../../AIEngineering/06-model-customisation/01-prompt-vs-rag-vs-fine-tune/README.md)), the harder systems problem starts when you own open weights and need capabilities that neither prompting nor SFT can buy.

Teams burn compute when they miss these constraints:

- **Running CPT on 100% domain data.** The model masters medical notes or COBOL and suffers **catastrophic forgetting**, dropping 15 points on general reasoning and instruction following.
- **Merging incompatible checkpoints.** Averaging models with different tokenizers, different base ancestors, or drifted normalization statistics produces incoherent noise.
- **Trusting unstructured sparsity numbers on slides.** Pruning 50% of weights to zero cuts file size only if compressed — generic CUDA/vLLM GEMMs still fetch and multiply zeros at full latency.
- **Skipping recovery training after pruning.** Cutting layers or hidden channels without a distillation pass drops accuracy off a cliff.

---

## Core Concepts

### Continued Pre-Training (CPT) and Mid-Training

**CPT** resumes next-token prediction from an existing base checkpoint on tens to hundreds of billions of domain tokens (code, math, low-resource languages, enterprise corpora). **Mid-training** is the specialized late-pretraining stage before post-training (SFT/RL) where frontier labs anneal on **high-quality curated data** (textbooks, synthetic reasoning traces, tool-use syntax) and progressively **extend context length** (e.g., 8k → 32k → 128k+ via RoPE base-frequency scaling/YaRN).

Three mechanics keep CPT from wrecking your base model:

1. **Replay buffers.** Mix a fraction of the original pre-training distribution (commonly 10–30%, tuned via ablations) alongside domain tokens. Like database compaction retaining hot keys, replay anchors general representations against drift.
2. **LR re-warming and WSD schedules.** Dropping into a fully decayed checkpoint with a flat low LR adapts too slowly; slamming it with peak LR causes a massive loss spike. Labs either **re-warm smoothly** to a moderate peak and cosine-decay, or train the main run on a **Warmup-Stable-Decay (WSD)** schedule — branching multiple CPT/mid-training cooldowns straight from the *stable* checkpoint instead of paying to restart from zero.
3. **When CPT beats RAG.** Use RAG for volatile, tenant-ACL'd, or citable facts. Use CPT only when the task demands **new internal syntax, compressed reasoning fluency, or low-resource language tokens** that overwhelm context windows and retrieval latency (e.g., translating internal assembly, reading protein/genomic sequences, or fluent reasoning in under-represented languages).

```mermaid
flowchart LR
    B["Base Checkpoint (Stable WSD State)"] --> M["Data Mix: 70-90% Domain + 10-30% Replay"]
    M --> S1["Stage 1: CPT / Mid-Training (8k ctx, LR re-warm)"]
    S1 --> S2["Stage 2: Long-Context Extension (32k -> 128k, RoPE/YaRN)"]
    S2 --> S3["Stage 3: Cool-Down Annealing (High-Quality Mix)"]
    S3 --> PT["Post-Training (SFT + RL / DPO)"]
```

![Diagram 1](./images/diagram-1.svg)


```mermaid
xychart-beta
    title "Illustrative Learning Rate: WSD Branching vs Cosine"
    x-axis [0, 10, 20, 40, 60, 80, 90, 100]
    y-axis "Relative LR" 0 --> 1.0
    line [0.0, 1.0, 0.96, 0.78, 0.50, 0.22, 0.08, 0.02]
    line [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.45, 0.02]
```

![Diagram 2](./images/diagram-2.svg)


*(Top curve: standard Cosine decay; flat-plateau curve: WSD, which lets you fork fresh CPT/mid-training decays from step 60–80 without re-running the stable phase.)*

### Weight-Space Model Merging

When two checkpoints start from the **same pretrained base** $W_0$, they often sit inside the same flat loss basin (**linear mode connectivity**). You can combine their specializations arithmetically in seconds on CPU RAM — zero gradient steps.

| Method | Formula / Core Idea | Best For | Primary Weakness |
|---|---|---|---|
| **Model Soups** | $\sum_i \alpha_i W_i$ ($\sum \alpha_i = 1$) | Averaging checkpoints from the same run or hyperparam sweep | Dilutes distinct specialist task deltas equally |
| **SLERP** | Spherical linear interpolation along the hypersphere arc | Merging **2 models** while preserving parameter vector norms | Only pairwise (must nest for 3+); ignores sign conflicts |
| **Task Arithmetic** | $W_0 + \lambda \sum_i \tau_i$, where $\tau_i = W_i - W_0$ | Composing or negating skills (e.g., $-\lambda \tau_{\text{toxic}}$) | Norm grows with task count; destructive interference |
| **TIES-Merging** | **Trim** small $|\tau_i|$, **Elect** dominant sign, **Merge** agreeing deltas | Multi-task merging (3–8 specialists) with conflicting gradients | Dominant-norm task can hijack sign election |
| **DARE** | Randomly **Drop** entries ($p$), **Rescale** by $1/(1-p)$, then merge | Redundant high-dim deltas where many parameters are noisy | High variance on small/non-redundant tensors |

**When merging fails hard:** Never merge across **different base initializations**, **mismatched tokenizers/vocab permutations**, **different layer norms/architectures**, or checkpoints that diverged heavily (full aggressive CPT at high LR breaks linear mode connectivity). Always evaluate the merged checkpoint against *each* parent task — a merge that drops 3% on Code and gains 4% on Math is a deliberate product trade-off, not free magic.

```mermaid
flowchart TD
    IN["Task Vectors: tau_i = W_i - W_0"] --> TIES["TIES-Merging Path"]
    IN --> DARE["DARE Path"]
    TIES --> T1["1. Trim: keep top-k percent by magnitude"]
    T1 --> T2["2. Elect: pick dominant sign per coordinate"]
    T2 --> T3["3. Disjoint Merge: average agreeing deltas only"]
    DARE --> D1["1. Drop: zero entries randomly with prob p"]
    D1 --> D2["2. Rescale: multiply kept entries by 1/(1-p)"]
    D2 --> D3["3. Merge: combine via Task Arithmetic or TIES"]
    T3 --> OUT["W_merged = W_0 + lambda * tau_merged"]
    D3 --> OUT
```

![Diagram 3](./images/diagram-3.svg)


### Structured Pruning and Depth/Width Compression

**Pruning** shrinks a model by removing parameters permanently:

- **Unstructured & random pruning** zeros individual weights anywhere in a matrix. You still run the exact same dense matrix dimensions unless specialized sparse kernels exist — memory bandwidth and latency barely budge on standard vLLM/TensorRT-LLM serving.
- **2:4 N:M semi-structured sparsity** enforces exactly two zeros in every four contiguous weights, unlocking hardware sparse Tensor Core math (up to 2x peak matmul math, though real end-to-end serving speedups are smaller once memory bandwidth, KV cache, and non-GEMM ops dominate).
- **Magnitude vs Wanda (Pruning by Weights and Activations).** Simple magnitude pruning drops small $|W_{ij}|$. **Wanda** scores each weight by $|W_{ij}| \cdot \|X_j\|_2$, factoring in activation norms from a small calibration set so a small weight sitting on a massive outlier channel is not amputated.
- **Structured width/depth pruning + recovery distillation (Minitron-style).** Instead of poking holes inside matrices, you drop **entire attention heads, FFN hidden channels, MLP widths, or Transformer layers** ranked by activation importance on a calibration batch. Because the surviving tensors are strictly **smaller dense matrices**, every GPU kernel speeds up immediately. A short **knowledge distillation** recovery pass (matching teacher logits/hidden states, typically using a tiny fraction of original pre-training tokens) restores most lost accuracy.

```mermaid
flowchart LR
    T["Large Dense Teacher (e.g., 15B)"] --> CAL["Calibration Forward Pass (Importance Scores)"]
    CAL --> CUT["Structured Cuts: Width (FFN/Heads) or Depth (Layers)"]
    CUT --> S["Smaller Dense Student (e.g., 8B, standard GEMMs)"]
    T -->|"Soft logits + intermediate loss"| KD["Recovery Distillation (Fraction of Pre-Train Tokens)"]
    S --> KD
    KD --> DEP["Fast Serving (Drop-in vLLM/SGLang Dense Model)"]
```

![Diagram 4](./images/diagram-4.svg)


---

## How It Works (Step by Step)

Here is the practical lifecycle for building a specialized, compact domain model via CPT + merging + pruning:

1. **Prove RAG/prompting hits a ceiling.** Capture eval failures that stem from fluency/token efficiency/reasoning rather than stale facts.
2. **Branch from a stable checkpoint (WSD or moderate re-warm).** Build a mixed dataloader with 10–30% replay corpus, monitor general benchmarks every few hundred steps to catch forgetting early.
3. **Train specialists or run checkpoint soup.** Instead of one brittle multi-objective run, train separate lightweight CPT/SFT branches from the same $W_0$ (e.g., Code, SQL, Reasoning) and merge via TIES/DARE + grid-search $\lambda$ and density $k$ on a held-out validation suite.
4. **Compress via structured pruning if serving cost exceeds SLO.** Score layers/widths on domain calibration data, prune symmetrically to hardware-friendly multiples (e.g., warp-friendly dimensions divisible by 128), and run logit distillation recovery.
5. **Gate deployment on regression evals.** Test general reasoning, domain accuracy, tool formatting, and **safety refusals** (merging and pruning both silently weaken RLHF refusal directions).

---

## Hands-On Example

This self-contained Python 3.9+ script (stdlib only) compares **Model Soup, Task Arithmetic, TIES-Merging, DARE, and SLERP** on a synthetic 12-parameter weight slice with deliberate sign conflicts between two specialists (`Code` and `Math`).

```python
# merge_demo.py — Pure Python 3.9+ stdlib demo: Task Arithmetic, TIES, DARE, SLERP
import math, random

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(sum(x * x for x in a))
def cos(a, b):
    na, nb = norm(a), norm(b)
    return 0.0 if na == 0 or nb == 0 else dot(a, b) / (na * nb)
def sub(a, b): return [x - y for x, y in zip(a, b)]
def add(a, b): return [x + y for x, y in zip(a, b)]
def scale(a, s): return [x * s for x in a]

base   = [ 0.50, -0.30,  0.10,  0.80, -0.40,  0.20,  0.60, -0.10,  0.30, -0.50,  0.40, -0.20]
tau_a  = [ 0.80, -0.60,  0.02, -0.70,  0.01,  0.50, -0.02,  0.40, -0.55,  0.03,  0.70, -0.01]
tau_b  = [ 0.75,  0.55, -0.03,  0.65, -0.02, -0.45,  0.04,  0.35,  0.50, -0.02, -0.05,  0.60]

conflicts = sum(1 for a, b in zip(tau_a, tau_b) if abs(a) >= 0.05 and abs(b) >= 0.05 and a * b < 0)
print(f"Significant sign conflicts: {conflicts} / {len(tau_a)} parameters")

tau_soup = [0.5 * (a + b) for a, b in zip(tau_a, tau_b)]
tau_ta = scale(add(tau_a, tau_b), 0.7)

def ties_merge(vectors, density=0.5, scaling=1.0):
    n = len(vectors[0])
    k = max(1, int(round(n * density)))
    trimmed = []
    for v in vectors:
        thresh = sorted((abs(x) for x in v), reverse=True)[k - 1]
        trimmed.append([x if abs(x) >= thresh else 0.0 for x in v])
    elected = [1 if sum(t[i] for t in trimmed) >= 0 else -1 for i in range(n)]
    merged = []
    for i in range(n):
        agreeing = [t[i] for t in trimmed if t[i] != 0.0 and (1 if t[i] > 0 else -1) == elected[i]]
        merged.append(scaling * (sum(agreeing) / len(agreeing)) if agreeing else 0.0)
    return merged

def dare_merge(vectors, drop_p=0.5, scaling=0.5, seed=42):
    rng = random.Random(seed)
    acc = [0.0] * len(vectors[0])
    rescale = 1.0 / (1.0 - drop_p)
    for v in vectors:
        for i, x in enumerate(v):
            if rng.random() >= drop_p:
                acc[i] += x * rescale
    return [scaling * x for x in acc]

def slerp(v0, v1, t=0.5):
    theta = math.acos(max(-1.0, min(1.0, cos(v0, v1))))
    if theta < 1e-6:
        return [(1 - t) * a + t * b for a, b in zip(v0, v1)]
    s0, s1 = math.sin((1 - t) * theta) / math.sin(theta), math.sin(t * theta) / math.sin(theta)
    return [s0 * a + s1 * b for a, b in zip(v0, v1)]

tau_ties = ties_merge([tau_a, tau_b], density=0.5, scaling=1.0)
tau_dare = dare_merge([tau_a, tau_b], drop_p=0.5, scaling=0.5, seed=42)
tau_slerp = sub(slerp(add(base, tau_a), add(base, tau_b), 0.5), base)

print(f"\nOriginal task norms: ||tau_a||={norm(tau_a):.3f}, ||tau_b||={norm(tau_b):.3f}, cos(tau_a,tau_b)={cos(tau_a,tau_b):.3f}")
print("\nMethod            | ||tau_m|| | cos(m, A) | cos(m, B) | Mean Cos")
for name, tm in [
    ("Model Soup (0.5)", tau_soup),
    ("Task Arith (0.7)", tau_ta),
    ("TIES (k=50%, 1.0)", tau_ties),
    ("DARE (p=0.5, 0.5)", tau_dare),
    ("SLERP (t=0.5)", tau_slerp),
]:
    ca, cb = cos(tm, tau_a), cos(tm, tau_b)
    print(f"{name:<17} | {norm(tm):9.3f} | {ca:9.3f} | {cb:9.3f} | {0.5*(ca+cb):8.3f}")

cos_means = [
    0.5 * (cos(td, tau_a) + cos(td, tau_b))
    for s in range(200)
    for td in [dare_merge([tau_a, tau_b], drop_p=0.5, scaling=0.5, seed=s)]
]
print(f"\nDARE (p=0.5) over 200 seeds on d=12: mean cos={sum(cos_means)/len(cos_means):.3f}, min={min(cos_means):.3f}, max={max(cos_means):.3f}")
print("(Note: variance shrinks sharply at real LLM scale where d >> 10^6 and task deltas are redundant.)")
```

Actual output produced by `python3`:

```text
Significant sign conflicts: 5 / 12 parameters

Original task norms: ||tau_a||=1.641, ||tau_b||=1.493, cos(tau_a,tau_b)=-0.240

Method            | ||tau_m|| | cos(m, A) | cos(m, B) | Mean Cos
Model Soup (0.5)  |     0.968 |     0.663 |     0.568 |    0.615
Task Arith (0.7)  |     1.355 |     0.663 |     0.568 |    0.615
TIES (k=50%, 1.0) |     1.689 |     0.904 |    -0.150 |    0.377
DARE (p=0.5, 0.5) |     1.148 |    -0.035 |     0.727 |    0.346
SLERP (t=0.5)     |     1.245 |     0.623 |     0.585 |    0.604

DARE (p=0.5) over 200 seeds on d=12: mean cos=0.379, min=-0.014, max=0.588
(Note: variance shrinks sharply at real LLM scale where d >> 10^6 and task deltas are redundant.)
```

- Notice **5 of 12 coordinates collide in sign**: `cos(tau_a, tau_b) = -0.240`. Model Soup shrinks the merged norm from ~1.55 down to `0.968` because opposing deltas cancel out.
- In this tiny 12-d slice where `||tau_a|| > ||tau_b||`, TIES's sign election systematically favors task A (`cos=0.904` vs `-0.150`) — a real phenomenon in production merges when one fine-tune ran longer or used a higher LR, requiring normalized task scaling.
- DARE exhibits wide seed variance at `d=12` (`-0.014` to `0.588`), which concentrates rapidly by law of large numbers when matrices span millions of redundant parameters.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **mergekit** | Model merging toolkit | Standard YAML-driven CPU/GPU runner for SLERP, TIES, DARE, linear soups, and passthrough frankenmerges |
| **Model Soups** | Linear averaging | Averages multiple fine-tuned runs from one base to cut variance and improve OOD robustness |
| **TIES-Merging / DARE** | Multi-task vector merging | Reduces parameter sign collision and noise interference when fusing 3+ specialists |
| **Wanda** | One-shot pruning | Activation-weighted pruning (`|W| * ||X||_2`) that protects outlier channels without retraining |
| **NVIDIA Minitron** | Structured pruning + KD | Prunes width (embedding/FFN/heads) and depth (layers) then distills to build faster dense models |
| **WSD + YaRN / RoPE scaling** | Mid-training & long ctx | Enables branched cooldowns and 8k → 128k+ context extension without redoing pre-training |

**Important nuance:** Most published merging wins involve **SFT/RL specialists sharing one exact base checkpoint**, often fine-tuned with modest LRs. Merging two heavy CPT models that each consumed hundreds of billions of divergent tokens frequently underperforms a single multi-task run — their weight vectors drift out of the same linear mode basin.

### Practical meaning for Node.js backend engineers

You treat a model-merge pipeline like a **schema-checked CI/CD artifact build**. Before burning CPU RAM or GPU eval clusters running `mergekit`, your TypeScript orchestrator enforces compatibility invariants — preventing silent garbage artifacts:

```typescript
// merge-preflight.ts — Node.js 22+ illustrative manifest validator before enqueueing merges
interface ModelManifest {
  id: string;
  baseCheckpointSha256: string;
  tokenizerSha256: string;
  vocabSize: number;
  numLayers: number;
  hiddenSize: number;
  normType: "rmsnorm" | "layernorm";
}

function assertMergeCompatible(candidates: ModelManifest[]): void {
  if (candidates.length < 2) throw new Error("Need >= 2 checkpoints to merge");
  const ref = candidates[0];
  for (const c of candidates.slice(1)) {
    if (c.baseCheckpointSha256 !== ref.baseCheckpointSha256)
      throw new Error(`Base mismatch: ${c.id} drifted from ${ref.id} ancestor`);
    if (c.tokenizerSha256 !== ref.tokenizerSha256 || c.vocabSize !== ref.vocabSize)
      throw new Error(`Tokenizer/vocab mismatch on ${c.id}; refuse merge`);
    if (c.numLayers !== ref.numLayers || c.hiddenSize !== ref.hiddenSize || c.normType !== ref.normType)
      throw new Error(`Architecture mismatch on ${c.id}`);
  }
}
```

- **Ancestry SHA check** catches accidentally pairing Llama-3-derived vs Qwen-derived or mismatched pre-training snapshots.
- **Tokenizer SHA check** blocks the classic failure where added special tokens shifted embedding rows across two SFT runs.
- **Post-merge gate** (run downstream in your worker queue) must include safety refusal and JSON schema compliance tests, not just the target benchmark.

---

## Trade-offs and When NOT to Use It

| Approach | Compute Cost | Serving Speedup | Risk |
|---|---|---|---|
| **RAG + Prompting** | Zero training | None (extra context tokens) | Context bloat, retrieval miss |
| **CPT + Replay** | High (multi-day cluster) | None (same size) | Catastrophic forgetting, stale facts baked in |
| **Weight Merging** | Very low (minutes on CPU) | None (same size) | Incompatible basins, eroded safety refusals |
| **Structured Pruning + KD** | Moderate (fraction of pre-train) | High (smaller dense GEMMs) | Permanent capability drop if cut too aggressively |

**When NOT to use CPT:** Volatile business data (pricing, policies, customer tickets) and per-tenant ACLs never belong in weights. **When NOT to use unstructured pruning:** If your goal is lower p99 latency on generic GPU serving engines (vLLM/SGLang), unstructured sparsity does not speed up standard dense matrix kernels; use **structured pruning + KD** or **quantization (FP8/INT4)** instead.

---

## Failure Modes and Debugging

- **Symptom: CPT domain loss drops, but general reasoning and instruction-following tank.** *Cause:* Replay fraction too low or LR peak too high. *Fix:* Increase general replay share (15–30%), lower peak LR, and re-warm gradually before decay.
- **Symptom: Merged model outputs repeating garbage tokens or broken chat stops.** *Cause:* Diverged `<|eot|>`/`<|im_end|>` special token embeddings or mismatched tokenizer IDs. *Fix:* Verify tokenizer SHA and check embedding-row norms; freeze/inspect special token rows during SFT.
- **Symptom: Merged model passes math/code evals but suddenly answers unsafe prompts.** *Cause:* Averaging a helpful specialist diluted the narrow safety-refusal direction. *Fix:* Always run red-team/refusal regressions post-merge; consider lightweight post-merge DPO/SFT alignment repair.
- **Symptom: 50% magnitude-pruned model runs at the exact same tok/s as dense.** *Cause:* Matrix dimensions did not shrink; CUDA kernels still execute full-width GEMMs. *Fix:* Switch to structured width/depth pruning aligned to GPU tile multiples (e.g., 64/128).

---

## Common Misconceptions

- **"CPT is just a bigger RAG index stored inside weights."**
  Correction: Weights are lossy, unaddressable, and impossible to ACL-filter or delete per row. CPT teaches syntax, reasoning style, and domain fluency — RAG serves accurate, mutable facts.
- **"TIES-Merging and DARE let you merge any two open-weight LLMs on Hugging Face."**
  Correction: They require shared architecture, tokenizer, and linear mode connectivity (normally fine-tunes from the same base checkpoint).
- **"Zeroing 50% of weights automatically halves GPU latency."**
  Correction: Standard dense kernels read full matrices unless you prune structurally (whole heads/channels/layers) or use specialized hardware/kernels (such as 2:4 sparse Tensor Cores where supported).
- **"Wanda replaces recovery training after large compression."**
  Correction: Wanda minimizes one-shot damage for moderate unstructured/2:4 sparsity; aggressive structured width/depth cuts (e.g., 15B → 8B) still require recovery distillation to regain accuracy.

---

## Choosing CPT vs Merging vs Structured Pruning

1. **Are you trying to add new behavior/domain fluency or shrink serving cost?**
   - Add domain fluency across huge corpora → **CPT with replay buffer** (or SFT if format-only).
   - Shrink latency and VRAM permanently → **Structured pruning + distillation** (or quantize first if quality permits).
2. **Do you already have multiple strong checkpoints derived from the same base?**
   - Yes, and they share tokenizer + base → **Merge first** (minutes on CPU; validate regressions).
   - No, or skills conflict sharply → **Run joint CPT/mid-training mix** from a stable WSD checkpoint.

---

## Interview Tips

Interviewers ask: *"You fine-tuned one model for SQL and another for incident triage from the same base. How do you combine them — and what breaks?"*

1. **Start with compatibility gates:** Same base SHA, identical tokenizer/special tokens, same norm/architecture, verify loss-basin proximity.
2. **Walk through interference mechanics:** Contrast Model Soup (norm shrinkage), Task Arithmetic (norm growth), TIES (Trim-Elect-Disjoint Merge), and DARE (random drop + rescale) — mention that a higher-norm specialist can dominate TIES sign election unless task vectors are scaled.
3. **Call out silent regressions:** Merging erodes RLHF refusal behavior and structured output strictness; gate shipping on regression evals, and mention structured pruning + KD only if serving cost requires shrinking the combined model.

---

## Exercises

1. **(Easy)** You want an LLM to quote up-to-the-hour warehouse inventory counts filtered by user region, while also writing a proprietary warehouse DSL with zero syntax errors. Which parts belong in RAG vs CPT/SFT?
   <details><summary>Answer</summary>
   Inventory counts and regional ACLs belong in **RAG / tool calls** (fresh, exact, access-controlled, deletable). Fluency in the proprietary DSL syntax belongs in **CPT or SFT** (stable structural language learned into weights).
   </details>

2. **(Medium)** In Task Arithmetic with 4 orthogonal unit-norm task vectors ($\tau_1 \dots \tau_4$), what happens to $\|\sum_{i=1}^4 \tau_i\|_2$ if $\lambda = 1$? What $\lambda$ restores unit norm?
   <details><summary>Answer</summary>
   For 4 mutually orthogonal unit vectors, $\|\sum \tau_i\|_2 = \sqrt{1^2 + 1^2 + 1^2 + 1^2} = 2.0$. Setting $\lambda = 1/\sqrt{4} = 0.5$ restores unit norm (unlike Model Soup's $1/4 = 0.25$, which halves the norm).
   </details>

3. **(Medium)** Why does Wanda multiply $|W_{ij}|$ by $\|X_j\|_2$ instead of ranking weights by $|W_{ij}|$ alone?
   <details><summary>Answer</summary>
   LLM activations exhibit massive outlier channels. A small weight connected to a huge activation feature contributes heavily to the layer output (`W_ij * X_j`); magnitude pruning mistakenly deletes it and spikes perplexity. Wanda scores true output-perturbation importance.
   </details>

4. **(Hard)** Design a WSD-based CPT schedule for a lab refreshing a model every quarter on new proprietary code without redoing full pre-training.
   <details><summary>Answer</summary>
   Maintain the main pre-training run in a **stable constant-LR phase** (saving reusable stable checkpoints periodically). Each quarter, fork a branch from the latest stable checkpoint, blend 70–85% new proprietary code + 15–30% original replay corpus, anneal through a **context-extension + cool-down decay** phase (e.g., 10–15% of total compute), run post-training (SFT/RL), and promote only after regression evals beat the prior quarter's release.
   </details>

---

## Key Takeaways

- **CPT requires replay buffers:** Mix 10–30% original distribution data and re-warm gently (or fork off a WSD stable checkpoint) to prevent catastrophic forgetting.
- **CPT teaches fluency, not mutable facts:** Keep volatile, citable, and ACL-protected knowledge in RAG/tools.
- **Weight merging lives inside shared loss basins:** SLERP handles 2 models; TIES and DARE handle multi-task sign conflicts and noise — none work across mismatched bases or tokenizers.
- **Validate merged checkpoints holistically:** Merging can erode RLHF refusals, tool schemas, and special tokens even when target evals rise.
- **Unstructured sparsity rarely speeds up generic serving:** Prefer **structured width/depth pruning + recovery distillation** (Minitron-style) for dense latency wins on vLLM/SGLang.
- **Gate merges like CI artifacts:** Check base SHA, tokenizer SHA, vocab size, and dimensions before spending compute.

---

## Learning Resources

### YouTube (Search Terms)
- "TIES-Merging DARE Task Arithmetic explained"
- "NVIDIA Minitron structured pruning distillation LLM"
- "Warmup Stable Decay WSD learning rate schedule LLM"
- "Wanda pruning weights and activations"

### Books & Courses
- *LLM Engineer's Handbook* (chapters on continued pre-training, merging, and optimization)
- Hugging Face *LLM Course* / mergekit documentation

### Articles
- "Model Soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time" (Wortsman et al.)
- "Editing Models with Task Arithmetic" (Ilharco et al.)
- "TIES-Merging: Resolving Interference When Merging Models" (Yadav et al.)
- "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch" (DARE, Yu et al.)
- "A Simple and Effective Pruning Approach for Large Language Models" (Wanda, Sun et al.)
- "Compact Language Models via Pruning and Knowledge Distillation" (Minitron, NVIDIA)

---

[← Previous: Pre-Training Cluster Ops & Fault Tolerance](../05-pretraining-cluster-ops-and-fault-tolerance/README.md) | [Next: Interpretability Probes & AI Control Systems →](../07-interpretability-probes-and-ai-control-systems/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
