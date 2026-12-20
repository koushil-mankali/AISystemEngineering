# Test-Time Compute & Search Serving

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [02 - Reasoning Post-Training: GRPO & RLVR Systems](../02-reasoning-post-training-grpo-and-rlvr-systems/README.md), [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Compare **sequential thinking budgets** against **parallel compute** (Best-of-N, self-consistency, majority vote, PRM-weighted vote) in latency and cost.
- Size the serving overhead of **Process Reward Models (PRMs)** vs **Outcome Reward Models (ORMs)** alongside generator pools.
- Architect **beam search and MCTS / lookahead** over **copy-on-write KV-forked prefix trees** in SGLang/vLLM without duplicating prompt memory.
- Build **adaptive difficulty routers**, analyze the **compute-optimal Pareto frontier** (small model + search vs large single-shot), and wire **end-to-end cancellation** so abandoned streams stop burning GPUs.

---

## Introduction

When a backend engineer hits a nasty concurrency bug, two strategies work: stare quietly at one whiteboard for 20 minutes (**sequential depth**), or spin up four parallel hypotheses, test each one against a quick sanity check, discard the dead ends, and double down on the winner (**parallel breadth + verification**). Even better, you don't re-clone the entire 20 GB repository from scratch for every hypothesis — you check out lightweight **copy-on-write git worktrees** sharing the same base objects.

That is **test-time compute (TTC) & search serving**. While basic reasoning-model API usage lives in [Reasoning Models](../../../AIEngineering/02-working-with-llms/11-reasoning-models/README.md), Staff AI architects own the **serving runtime behind the API**: sharing KV prefix blocks across branching searches, orchestrating PRM/ORM sidecars, routing easy queries cheaply, and cancelling runaway searches the instant a user closes their browser tab.

---

## The Problem It Solves

Serving reasoning search as naive repeated REST calls destroys both unit economics and tail latency:

- **Exploding prefill duplication:** Firing `N = 16` independent calls with a 4,096-token RAG/system prompt recomputes 65,536 prompt tokens and stores 16 identical copies of the KV cache.
- **Overpaying on trivial queries:** Sending "reset my password" or simple lookups into a 16x search + PRM pipeline multiplies GPU cost and latency by 10–20x for zero accuracy gain.
- **Orphaned GPU burn on disconnect:** Users close tabs mid-thought. Without cancellation propagation across the entire branch tree, orphaned search workers keep decoding thousands of tokens nobody will read.
- **Verifier bottlenecks:** Calling a heavy neural PRM at every reasoning step creates a hidden serial RPC bottleneck inside your decode loop.

---

## Core Concepts

### Sequential Thinking Budgets vs Parallel Compute

TTC scales along two orthogonal axes:

- **Sequential compute (depth):** One autoregressive chain spending more tokens thinking, backtracking, and self-checking. **Low extra memory per request**, yet strictly bound by single-stream **decode latency** (e.g., 60 tok/s => 100 s for 6,000 tokens).
- **Parallel compute (width):** Sampling `N` candidate completions (or branching steps) concurrently and aggregating:
  - **Majority vote (self-consistency):** Pick the most frequent normalized final answer (free verifier! works only when answers are extractable/discrete).
  - **Best-of-N (BoN):** Pick the highest-scoring candidate from a reward model or programmatic verifier (code tests, Lean, SQL explain).
  - **PRM-weighted vote:** Combine self-consistency counts weighted by reward scores (`sum_i score_i * 1[ans_i == a]`), often outperforming raw BoN when multiple valid traces agree.

| Strategy | Extra Decode Latency vs N=1 | Verifier Needed? | Works on Open-Ended Text? | Best For |
|---|---|---|---|---|
| **Sequential budget** | High (linear in tokens) | No | Yes | Deep single-chain deduction, planning |
| **Majority vote (N)** | Low (~1x wall if parallel slots free) | No (answer extractor only) | No (discrete answers) | Math, classification, structured extraction |
| **Best-of-N + ORM** | Low + 1 batched score pass | Yes (ORM / test suite) | Yes | Code gen, essays, verified tool outputs |
| **PRM-guided beam / MCTS** | Medium (step-sync barriers) | Yes (step-level PRM) | Mostly math/code/steps | Hard multi-step reasoning under fixed compute budget |

### Process Reward Models (PRMs) vs Outcome Reward Models (ORMs)

- **ORMs** score **only the completed response** once at the end — one forward pass per candidate (`N` total calls). Cheap to batch, trivial to hide behind a tiny sidecar pool, and unable to kill a doomed branch at step 2 of 15.
- **PRMs** score **every intermediate reasoning step** (delimited by `\n\n`, tool call boundary, or code block). Early pruning saves wasted decode tokens, **but** step-level scoring creates `N * S` scorer invocations (`S` steps) plus **frequent host/GPU sync barriers**!

To keep PRMs fast, serve them **co-located or on the same NVLink rack** using prefix-cached forward passes (the PRM itself caches the prompt + steps `1..k-1` so scoring step `k` only prefills the delta!) and **never call PRMs via public-internet JSON hops**.

### Beam Search and MCTS over KV-Forked Prefix Trees

Just like OS `fork()` shares physical RAM pages via **copy-on-write (CoW)** until a child mutates them — and just like [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md) shares paged KV blocks across users — **KV-forked prefix trees** (SGLang RadixAttention, vLLM PagedAttention prefix sharing) let `N = 16` search branches reference the **exact same physical prompt KV blocks**:

```mermaid
flowchart TD
  P["Shared Prompt KV Blocks (4096 tok, refcount=16)"] --> S1["Step 1 Branch A (PRM 0.91)"]
  P --> S2["Step 1 Branch B (PRM 0.24 - PRUNED)"]
  S1 --> S1A["Step 2A (refcount child)"]
  S1 --> S1B["Step 2B (refcount child)"]
  S1A --> F1["Final Answer Candidate 1"]
  S1B --> F2["Final Answer Candidate 2"]
```

![Diagram 1](./images/diagram-1.svg)


- **Beam search (width `W`, expansions `K`):** At each step boundary, fork the top `W` surviving prefixes into `K` continuations, score deltas with the PRM, drop low-scoring branches (**decrementing KV block refcounts to free HBM immediately**), and repeat.
- **MCTS / Lookahead:** Maintains a tree with UCB exploration scores, backing up PRM/ORM values from simulated rollouts to revisit earlier promising steps. Higher accuracy ceilings on puzzle/proof tasks, **harder serving scheduler** because active batch shapes mutate dynamically and PRM latency gates node expansion.

**Key constraint:** Pin all branches of a single search tree to the **same serving replica** (sticky session routing by `request_id` / prefix hash). Scattering branches across 16 replicas destroys CoW KV sharing!

### Adaptive Compute Allocation and the Compute-Optimal Pareto Frontier

Instead of one fixed search depth, route requests dynamically with a lightweight **difficulty estimator** (tiny classifier, router LLM, or prompt entropy/probe — analogous to tiered API rate/SLA routing):

- **Easy queries (e.g., 60% of traffic):** Route straight to `N = 1` small/fast model (skip search & PRM).
- **Medium queries (e.g., 25%):** Fan out `N = 4` KV-forked branches + ORM/majority vote.
- **Hard queries (e.g., 15%):** Route to `N = 16` KV-forked search + PRM/verifier — or escalate to a larger reasoning model if confidence remains low!

That produces a **compute-optimal Pareto frontier**: for any fixed dollar/FLOP budget, **a smaller model paired with KV-forked search + verifier frequently beats a 10x larger single-shot model** — especially on verifiable tasks (code, SQL, math) — until prompt ambiguity or knowledge gaps exceed what the smaller model can ever propose (`pass@N` ceiling).

```mermaid
flowchart LR
  Q["Incoming Query"] --> R["Difficulty Estimator (<15 ms)"]
  R -->|"Easy (low uncertainty)"| E["Small Model N=1 (Direct)"]
  R -->|"Medium"| M["KV-Forked N=4 + ORM / Vote"]
  R -->|"Hard / High Value"| H["KV-Forked N=16 + PRM / Verifier"]
  E --> Out["Streamed SSE + Usage Ledger"]
  M --> Out
  H --> Out
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

Here is the end-to-end lifecycle of a **KV-forked PRM-guided beam search** with streaming progress and hard cancellation:

1. **Sticky routing & difficulty tiering:** The Node.js API gateway scores query difficulty (or honors an explicit `reasoning_effort` header), picks `(model, width, max_steps, prm_enabled)`, and routes to a replica holding warm prefix blocks if available.
2. **One-shot root prefill:** The engine prefills the shared prompt once into paged KV blocks with a logical root node (`refcount = N`).
3. **CoW branching & delta decode:** Worker slots decode one step (or up to `\n\n` / tool stop token) in parallel across active beams, allocating **only new leaf KV blocks** while reading shared parent blocks zero-copy.
4. **Batched PRM delta scoring:** Completed step chunks batch together to the PRM sidecar (returning per-branch scores). Pruned branches immediately release leaf blocks; surviving winners increment parent refcounts and spawn new leaves.
5. **Streaming progress & abort guard:** The gateway emits lightweight SSE status events (`phase: "searching"`, `branches_active`, `elapsed_ms`, `tokens_used`) — **not raw spam from discarded branches** — while binding an `AbortController` to the client socket so disconnects fire an upstream cancel request freeing every branch slot.

```mermaid
sequenceDiagram
  participant U as Client (SSE)
  participant GW as Node.js Gateway (AbortController)
  participant Eng as SGLang / vLLM Replica (CoW KV)
  participant PRM as PRM / Verifier Sidecar

  U->>GW: POST /solve (stream=true, budget=medium)
  GW->>Eng: Start root prefill + fork N=4 (tree_id)
  loop Each reasoning step
    Eng-->>PRM: Batched step deltas (sticky KV)
    PRM-->>Eng: Step scores -> prune bottom branches
    Eng-->>GW: Progress event (active beams, tokens)
    GW-->>U: SSE progress heartbeat
  end
  alt Client disconnects mid-search
    U--xGW: TCP close / abort
    GW->>Eng: DELETE /v1/trees/{tree_id} (free KV blocks!)
  else Winner finalized
    Eng-->>GW: Winning trace + usage ledger
    GW-->>U: Final answer SSE + done
  end
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This self-contained Node.js script (runs directly via `node`) models a **compute-optimal Pareto comparison** using **synthetic placeholder** accuracy curves and relative compute units (normalized to small-model decode = `1.0` per 1k tokens) across a 60/25/15 easy/medium/hard query mix.

```javascript
// Runnable on Node.js 22+ (.mjs / node) — SYNTHETIC ILLUSTRATIVE PLACEHOLDER inputs!
const QUERY_MIX = { easy: 0.6, medium: 0.25, hard: 0.15 };

// Relative compute units per 1k tokens (normalized to small 8B decode = 1.0)
const MODELS = {
  small_8b: {
    prefillCostPer1k: 0.25,
    decodeCostPer1k: 1.0,
    prmScoreCostPerSample: 0.18, // coarse PRM/ORM forward cost per candidate
    acc: {
      easy:   { 1: 0.90, 4: 0.95, 16: 0.97 },
      medium: { 1: 0.52, 4: 0.72, 16: 0.84 },
      hard:   { 1: 0.18, 4: 0.36, 16: 0.56 },
    },
  },
  large_70b: {
    prefillCostPer1k: 2.0,
    decodeCostPer1k: 8.0,
    prmScoreCostPerSample: 0.0,
    acc: {
      easy:   { 1: 0.95 },
      medium: { 1: 0.76 },
      hard:   { 1: 0.42 },
    },
  },
};

function queryCostUnits(model, n, prefixTok, decodeTok, kvForked, usePrm) {
  const prefillCount = kvForked ? 1 : n;
  const prefill = prefillCount * (prefixTok / 1000) * model.prefillCostPer1k;
  const decode = n * (decodeTok / 1000) * model.decodeCostPer1k;
  const prm = usePrm && n > 1 ? n * model.prmScoreCostPerSample : 0;
  return prefill + decode + prm;
}

const PREFIX_TOK = 4096;
const DECODE_TOK = 512;

const strategies = [
  { name: "Large 70B single-shot (N=1)", plan: { easy: [MODELS.large_70b, 1, false, false], medium: [MODELS.large_70b, 1, false, false], hard: [MODELS.large_70b, 1, false, false] } },
  { name: "Small 8B single-shot (N=1)", plan: { easy: [MODELS.small_8b, 1, true, false], medium: [MODELS.small_8b, 1, true, false], hard: [MODELS.small_8b, 1, true, false] } },
  { name: "Small 8B BoN=16 unshared + PRM", plan: { easy: [MODELS.small_8b, 16, false, true], medium: [MODELS.small_8b, 16, false, true], hard: [MODELS.small_8b, 16, false, true] } },
  { name: "Small 8B BoN=16 KV-forked + PRM", plan: { easy: [MODELS.small_8b, 16, true, true], medium: [MODELS.small_8b, 16, true, true], hard: [MODELS.small_8b, 16, true, true] } },
  { name: "Adaptive 8B (1/4/16) KV-forked + PRM", plan: { easy: [MODELS.small_8b, 1, true, false], medium: [MODELS.small_8b, 4, true, true], hard: [MODELS.small_8b, 16, true, true] } },
];

console.log("=== Synthetic Compute-Optimal Frontier (prefix=4096 tok, decode=512 tok/branch) ===");
console.log("Strategy                                 | Avg Acc | Avg Cost | Prefill Share | vs 70B Cost");
console.log("-----------------------------------------+---------+----------+---------------+------------");

let baseCost = 0;
for (const s of strategies) {
  let avgAcc = 0, avgCost = 0, avgPrefill = 0;
  for (const [diff, weight] of Object.entries(QUERY_MIX)) {
    const [model, n, kvForked, usePrm] = s.plan[diff];
    const c = queryCostUnits(model, n, PREFIX_TOK, DECODE_TOK, kvForked, usePrm);
    const p = (kvForked ? 1 : n) * (PREFIX_TOK / 1000) * model.prefillCostPer1k;
    avgAcc += weight * model.acc[diff][n];
    avgCost += weight * c;
    avgPrefill += weight * p;
  }
  if (s.name.startsWith("Large 70B")) baseCost = avgCost;
  const prefillPct = ((avgPrefill / avgCost) * 100).toFixed(1).padStart(5) + "%";
  const ratio = (avgCost / baseCost).toFixed(2) + "x";
  console.log(`${s.name.padEnd(40)} | ${(avgAcc * 100).toFixed(1).padStart(6)}% | ${avgCost.toFixed(2).padStart(8)} | ${prefillPct.padStart(13)} | ${ratio.padStart(11)}`);
}

const kvPerTokKB = 128; // placeholder for ~8B GQA model in BF16 (varies by architecture)
const unsharedMB = (16 * (PREFIX_TOK + DECODE_TOK) * kvPerTokKB) / 1024;
const forkedMB = ((PREFIX_TOK + 16 * DECODE_TOK) * kvPerTokKB) / 1024;
console.log(`\nKV Cache Footprint (N=16, 128 KB/tok placeholder): unshared=${unsharedMB.toFixed(0)} MB vs KV-forked=${forkedMB.toFixed(0)} MB (${(unsharedMB / forkedMB).toFixed(2)}x reduction)`);
```

Verified output from running with `node`:

```text
=== Synthetic Compute-Optimal Frontier (prefix=4096 tok, decode=512 tok/branch) ===
Strategy                                 | Avg Acc | Avg Cost | Prefill Share | vs 70B Cost
-----------------------------------------+---------+----------+---------------+------------
Large 70B single-shot (N=1)              |   82.3% |    12.29 |         66.7% |       1.00x
Small 8B single-shot (N=1)               |   69.7% |     1.54 |         66.7% |       0.13x
Small 8B BoN=16 unshared + PRM           |   87.6% |    27.46 |         59.7% |       2.23x
Small 8B BoN=16 KV-forked + PRM          |   87.6% |    12.10 |          8.5% |       0.98x
Adaptive 8B (1/4/16) KV-forked + PRM     |   80.4% |     3.68 |         27.8% |       0.30x

KV Cache Footprint (N=16, 128 KB/tok placeholder): unshared=9216 MB vs KV-forked=1536 MB (6.00x reduction)
```

- **KV forking flips the ROI completely:** Unshared `BoN=16` burns **59.7% of compute re-prefilling** and costs `2.23x` the 70B model. Turn on CoW prefix sharing and prefill share drops to **8.5%** — beating the 70B baseline (**87.6% vs 82.3%**) at **0.98x cost** and **6.00x smaller KV cache**.
- **Adaptive routing slashes average spend:** Routing 60/25/15 traffic to `1/4/16` hits `80.4%` at **0.30x of 70B cost** — nearly matching the big model for less than a third of the compute.

---

## Real-World Examples / In Practice

| Runtime / Pattern | Category | How It Serves TTC |
|---|---|---|
| **SGLang (RadixAttention)** | Serving Engine | Automatic radix-tree CoW KV reuse across parallel branches, beam steps, and PRM lookahead |
| **vLLM (`n > 1` + Prefix Caching)** | Serving Engine | PagedAttention block refcounting shares prompt KV blocks across parallel Best-of-N sequences |
| **Dedicated PRM Sidecar Pool** | Scorer Tier | Prefix-cached small/medium scorer batches step deltas separately from decode replicas |
| **Sandbox Verifier (Code/SQL/Lean)** | Ground-Truth Filter | Replaces neural PRM/ORM with deterministic execution in parallel BoN loops |
| **API Reasoning Effort Tiers** | Product Surface | Maps `low` / `medium` / `high` SLA headers to explicit token budgets and search widths |

**Important nuance:** Real Pareto crossover points vary dramatically by **domain verifiability, prompt-to-decode ratio, and model knowledge ceiling**. Test-time search shines when a small model can *verify or stumble onto* the right path (`pass@16 >> pass@1`); it **cannot invent missing domain facts** (e.g., obscure legal citations absent from its weights).

### Practical Meaning for Node.js Backend Engineers

**Cancellation economics** makes or breaks TTC serving margins. If 15% of users close tabs or hit Retry mid-search on a 16-branch run, uncancelled branches quietly burn ~15% of your GPU fleet. Wire end-to-end `AbortController` propagation exactly like cancelling slow Postgres queries on HTTP disconnect:

```typescript
// Node.js 22+ TypeScript SSE streaming + upstream tree cancellation (untested snippet)
import type { IncomingMessage, ServerResponse } from "node:http";

export async function handleSearchStream(
  req: IncomingMessage,
  res: ServerResponse,
  treeId: string,
  engineBaseUrl: string
): Promise<void> {
  const ac = new AbortController();
  let cancelledUpstream = false;

  const cancelTree = async () => {
    if (cancelledUpstream) return;
    cancelledUpstream = true;
    ac.abort();
    // Explicitly release all forked KV branches on the serving replica
    await fetch(`${engineBaseUrl}/v1/trees/${encodeURIComponent(treeId)}`, {
      method: "DELETE",
    }).catch(() => {});
  };

  req.on("close", () => {
    if (!res.writableEnded) void cancelTree();
  });

  res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" });
  const upstream = await fetch(`${engineBaseUrl}/v1/trees/${encodeURIComponent(treeId)}/events`, {
    signal: ac.signal,
  });

  if (!upstream.body) {
    res.end();
    return;
  }
  for await (const chunk of upstream.body) {
    if (!res.write(chunk)) {
      // Backpressure guard: wait for drain instead of buffering unbounded search logs
      await new Promise<void>((resolve) => res.once("drain", resolve));
    }
  }
  res.end();
}
```

- **Always bill/budget against generated branch tokens, not just winning answer tokens:** Record `total_branch_tokens`, `prm_calls`, and `cancelled_tokens` per tenant so pricing covers the real GPU cost of `N=16` search.
- **Apply backpressure on SSE streams:** A busy MCTS engine emits dozens of branch updates per second; awaiting `drain` protects Node.js heap memory when mobile clients sit on slow cellular links.
- **Enforce hard budget caps (`max_wall_ms`, `max_total_tokens`):** Fall back cleanly to the best completed branch so far rather than timing out with a 504 and zero answer.

---

## Trade-offs and When NOT to Use It

| Mechanism | Win | Hidden Cost | Avoid When |
|---|---|---|---|
| **Best-of-N + Majority Vote** | Zero verifier cost, embarrassingly parallel | Fails when answers aren't canonicalizable or share one systematic misconception | Open-ended prose, creative drafts, subtle code diffs |
| **PRM-guided beam / MCTS** | Early pruning cuts wasted decode on doomed chains | Complex scheduler, step sync barriers, extra PRM VRAM/RPCs | Tasks with short outputs (<300 tok) where BoN+ORM finishes faster |
| **Adaptive difficulty router** | Huge fleet cost savings on mixed traffic | Misrouted hard queries silently lose accuracy | Strict safety-critical queries where every prompt warrants max verification |

**Decision rule:** Only turn on multi-step PRM/MCTS if you have **both** a strong `pass@16 - pass@1` gap **and** a reliable step-level scorer; otherwise **sequential thinking or simple KV-forked Best-of-N + ORM** delivers 90% of the gain at a fraction of the operational complexity.

---

## Failure Modes and Debugging

| Symptom | Root Cause | Diagnosis | Fix |
|---|---|---|---|
| **HBM spikes OOM under `N=16` load** | Load balancer scattered branches across replicas, disabling CoW prefix sharing | Check replica cache-hit ratio (`prefix_cache_hits`) and block count per `tree_id` | Pin all branches of `tree_id` to one replica; enforce admission-control semaphore |
| **Search latency jumps 4x despite idle decoder GPUs** | Serialized PRM RPCs waiting on single-threaded Python server | Compare decode wait time vs PRM queue p99 | Batch step deltas across requests; co-locate PRM with prefix caching |
| **GPU bill climbs with flat DAU** | Retries / tab closes leave orphaned branches decoding | Compare client `200 completed` count vs replica `tokens_generated` | Wire `AbortController` + explicit `DELETE /v1/trees/{id}` and TTL lease expiry on engine |
| **Adaptive router sends everything to `N=16`** | Uncalibrated difficulty thresholds or drift in prompt lengths | Plot bucket distribution (`1x / 4x / 16x`) daily | Recalibrate router quantiles; add per-tenant daily search-token budget caps |

---

## Common Misconceptions

**"Best-of-16 costs 16x more than single-shot."**
Only if you skip KV sharing and run unshared REST calls. With **CoW KV-forked prefix sharing**, prompt prefill is paid **once** (`1x`), so when prompts are much longer than generations (RAG, codebases), `N=16` costs far less than 16x — in our simulation, unshared `BoN=16` was `2.23x` of 70B while KV-forked was `0.98x`.

**"A PRM is always better than an ORM."**
PRMs excel when a bad step can be detected early and pruned across long chains. However, noisy PRMs over-prune creative recovery steps ("Wait, let me double-check that...") and add step-sync RPC overhead. Always benchmark PRM beam search against simpler **KV-forked BoN + ORM** on identical **wall-clock + total-FLOP** budgets!

**"Client TCP disconnect automatically stops vLLM/SGLang from finishing the batch."**
Never assume intermediate reverse proxies (ALB, Nginx, Envoy, Node.js fetch chains) propagate abort cleanly across async queued trees. Build explicit **cancel endpoints + server-side lease TTLs** and verify them with chaos tests.

**"Small model + infinite search always beats a frontier model."**
Search amplifies what the model already has non-zero probability of proposing (`pass@N`). When a small model lacks memorized facts or algorithmic insight (`pass@1 ≈ 0`), sampling 64 branches just gives you 64 confident variations of the same misconception.

---

## Choosing KV-Forked BoN/ORM vs PRM Beam Search vs Bigger Single-Shot

1. **Do you have high `pass@N - pass@1` headroom and a cheap verifier?**
   - Yes (math, code tests, SQL, structured tools) -> **KV-forked BoN** (add adaptive routing for cost efficiency).
   - No (missing factual knowledge or subjective writing) -> **Escalate to a larger single-shot model** or RAG first.
2. **Are decode chains long (>2k tokens) with detectable early mistakes?**
   - Yes and you have a validated PRM + tight rack latency -> **PRM-guided beam / lookahead over CoW KV trees**.
   - No (short chains or weak PRM) -> **Simpler BoN + ORM / majority vote** avoids step-barrier stalls and noisy pruning.

---

## Interview Tips

- **Always normalize comparisons by fixed FLOPs / dollar budget:** Saying "8B BoN=16 beat 70B" sounds naive until you clarify whether prefill was KV-forked, include PRM overhead, and state `pass@N` ceiling limits.
- **Name OS `fork()` copy-on-write and refcounting:** Connecting RadixAttention / PagedAttention prefix trees to OS virtual memory shows crisp systems mastery.
- **Bring up cancellation and backpressure unprompted:** Backend/AI System Design interviewers love hearing how `AbortController`, sticky routing, SSE heartbeats, and `DELETE /v1/trees/{id}` prevent orphaned HBM leaks.
- **Highlight verifier cost & latency:** Separate the **decode pool**, **PRM/ORM scorer pool**, and **sandboxed verifier pool** — they scale on totally different bottlenecks.

---

## Exercises

1. **(Easy)** A prompt is **8,192 tokens** long and each branch decodes **256 tokens**. Assume BF16 KV cache costs `128 KB/token`. Compare KV memory for `N = 8` **unshared** vs **KV-forked** branches.
   <details><summary>Answer</summary>
   Unshared: `8 * (8192 + 256) * 128 KB = 8 * 8448 * 128 KB = 8,650,752 KB = 8,448 MB` (~8.45 GB). KV-forked: `(8192 + 8 * 256) * 128 KB = 10,240 * 128 KB = 1,310,720 KB = 1,280 MB` (~1.28 GB). **6.60x KV memory reduction!**
   </details>

2. **(Medium)** Your adaptive router sends 50% easy (`N=1`), 30% medium (`N=4`), and 20% hard (`N=16`) queries to a KV-forked 8B model. Suppose 20% of users on `hard` queries cancel halfway through decoding, and your gateway forgets to propagate upstream abort. How much wasted **decode compute** is incurred as a % of total non-cancelled decode?
   <details><summary>Answer</summary>
   Expected branches per query = `0.50*1 + 0.30*4 + 0.20*16 = 0.5 + 1.2 + 3.2 = 4.9` branches/query. Cancelled hard queries account for `0.20 * 16 * 0.20 = 0.64` branches/query of hard traffic cancelling halfway — wasting **`0.32` branches/query** of unneeded post-disconnect decode (assuming linear progress after halfway mark), or `0.32 / (4.9 - 0.32) ≈ 7.0%` of useful decode compute! If users cancel immediately after clicking retry, waste nearly doubles to ~14%.
   </details>

3. **(Medium)** A product runs `BoN=16` on SQL generation using a 70B replica behind a standard round-robin Kubernetes Service. Prefix cache hit rate is only 6%, and p99 latency spikes. Diagnose the bug and specify the exact routing fix.
   <details><summary>Answer</summary>
   Round-robin scatters the 16 sibling requests across different pods, so **every pod recomputes the full schema prefill** and stores duplicate KV caches. Fix: (1) use **single-request `n=16` tree API** or **consistent-hashing sticky routing** on `tree_id` / `schema_prefix_hash` (see [01-02 - Hierarchical KV Caching & Cluster Routing](../../01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md)); (2) cap concurrent active trees per replica with admission control so one hot tenant cannot evict shared schema blocks.
   </details>

4. **(Hard)** Design an **adaptive test-time compute API** for an enterprise code-assistant with strict P95 SLA (`<8 s` for edits, `<60 s` for complex bug fixes) and per-tenant dollar budgets. Include routing tiers, KV-forked serving topology, verifier choice, streaming UX, and cancellation/circuit-breaker rules.
   <details><summary>Answer</summary>
   Classify requests in `<15 ms` (AST diff size, repo test availability, explicit user effort flag) into 3 tiers: **Tier 1 (edits)** -> single-shot fast model (`N=1`, `<2 s` TTFT); **Tier 2 (medium)** -> `N=4` KV-forked on sticky replica + lightweight AST/lint check; **Tier 3 (bug fixes)** -> `N=8–16` KV-forked + **isolated sandboxed unit-test verifier** (reusing Chapter 02 microVMs!) or PRM fallback when no tests exist, streaming SSE phase heartbeats (`generating 8 hypotheses`, `running tests 3/8`). Enforce tenant token-budget ledger checks in Redis Lua before branching, downgrade Tier 3 -> Tier 2 automatically when queue depth rises (circuit breaker), and attach `AbortController` + replica `DELETE /v1/trees/{id}` + 65 s server-side TTL lease so cancelled runs release KV blocks immediately.
   </details>

---

## Key Takeaways

- **Two axes of TTC:** Sequential thinking buys depth at serial decode latency; parallel search buys breadth at HBM/branch cost — combine them with **KV-forked prefix sharing**.
- **CoW KV trees make search economical:** Sharing prompt KV blocks across `N=16` branches cut prefill share from **59.7% to 8.5%** and memory **6.00x** in our illustrative workload.
- **ORMs are cheap; PRMs require low-latency plumbing:** PRMs score every step to prune doomed paths early, so batch deltas and co-locate them with prefix caching to prevent serial RPC stalls.
- **Route compute adaptively:** Easy queries get `1x`; hard queries get `16x` + verification — shifting the **compute-optimal Pareto frontier** well below a large single-shot model's cost.
- **Sticky routing is mandatory for CoW trees:** Round-robin across replicas shatters prefix sharing and turns `BoN` back into naive duplicated prefill.
- **Propagate cancellations end to end:** Wire socket close -> `AbortController` -> engine `DELETE /v1/trees/{id}` plus TTL leases so abandoned branches stop burning HBM immediately.

---

## Learning Resources

### YouTube (Search Terms)
- "Scaling LLM Test-Time Compute Optimally Snell et al"
- "SGLang RadixAttention prefix caching tree search"
- "Process Reward Models vs Outcome Reward Models beam search MCTS"

### Books & Courses
- *AI Engineering* — Chip Huyen (inference latency, routing, and evaluation trade-offs)
- *Reinforcement Learning from Human Feedback* — Nathan Lambert (PRM/ORM and test-time scaling notes)

### Articles
- "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters" (Snell et al.)
- "Let's Verify Step by Step" (Lightman et al., PRM vs ORM foundations)
- "SGLang: Efficient Execution of Structured Language Model Programs" (RadixAttention CoW prefix trees)

---

[← Previous: Reasoning Post-Training: GRPO & RLVR Systems](../02-reasoning-post-training-grpo-and-rlvr-systems/README.md) | [Next: Continual Online Learning & Machine Unlearning →](../04-continual-online-learning-and-machine-unlearning/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
