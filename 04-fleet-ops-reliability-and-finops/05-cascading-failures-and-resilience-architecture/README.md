# Cascading Failures & Resilience Architecture

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [04 - Zero-Downtime Model & Stateful Agent Rollouts](../04-zero-downtime-model-and-stateful-agent-rollouts/README.md), [Errors, Rate Limits and Retries](../../../AIEngineering/02-working-with-llms/16-errors-rate-limits-retries/README.md), [Monitoring and Incident Response](../../../AIEngineering/07-production/08-monitoring-and-incident-response/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Diagnose six **AI-specific failure cascades** that classic SRE playbooks miss: **multiplicative retry storms, KV-cache preemption thrash (metastable collapse), multi-agent loops/deadlocks, silent alias/provider drift, poison-pill oversized contexts, and hallucinated tool-call storms**.
- Apply **fleet-wide retry budgets**, **bulkheads**, **Little's-law / Gradient2 adaptive concurrency limits**, and **priority load shedding** (shedding batch and reasoning/thinking budgets before interactive requests).
- Tune **circuit breakers for slow streaming dependencies** and design **graceful degradation ladders** plus **tiered kill switches** (per-tool, per-model, per-tenant, global).

---

## Introduction

When a highway lane closes during rush hour, traffic slows — that is a degraded state. What turns a 5-minute fender-bender into a 4-hour gridlock *long after the wreck is towed away* is drivers angrily circling the block, blocking intersections, and honking so tow trucks cannot exit. Classic distributed-systems engineers call that **metastable failure**: a self-sustaining traffic jam that persists even after the original trigger disappears.

AI systems trigger metastable collapses *far* faster than CRUD apps because a single retry burns massive GPU HBM, agents loop autonomously without human boredom, and prompts vary 1000x in size. Surviving them requires **AI-aware resilience architecture** layered on top of basic retry hygiene *(see [Errors, Rate Limits and Retries](../../../AIEngineering/02-working-with-llms/16-errors-rate-limits-retries/README.md) and [Monitoring and Incident Response](../../../AIEngineering/07-production/08-monitoring-and-incident-response/README.md))*.

---

## The Problem It Solves

Textbook backend resilience ("add 3 retries with exponential backoff and a 500 ms circuit breaker") actively destroys LLM platforms:

- **Multiplicative retry storms (`3×3×3 = 27x`):** Client SDK retries 3x → AI Gateway retries 3x → Agent framework retries 3x. One 20-second provider hiccup unleashes 27x traffic and turns a blip into an hour-long total outage and massive bill!
- **KV-cache preemption thrash:** Retrying timed-out long-context requests keeps GPU HBM jammed full of prefills and evicted KV blocks. Every second goes to recomputation/swapping — zero requests finish, even after normal incoming RPM drops!
- **Autonomous feedback loops:** Agent A delegates to Agent B, B hits an ambiguity and asks A for clarification, forever — burning tokens at machine speed until billing caps or step budgets stop them.
- **Silent alias / provider drift:** Calling a mutable alias (`provider-model-latest` or silent vendor checkpoint swap) shifts tool-call JSON syntax or refusal rates overnight without a single deploy on your side.
- **Poison-pill oversized contexts:** One corrupted log dump injects 200k tokens into a queue consumer, OOMing or stalling worker after worker on every DLQ retry.
- **Hallucinated tool-call storms:** A confused model invokes `search_crm` 40 times in parallel with bad regexes, knocking over your *own* Postgres replica rather than the LLM provider.

---

## Core Concepts

### Anatomy of AI Failure Cascades

Map each failure mode to its root backend twin so you diagnose quickly under pager pressure:

| AI Failure Cascade | Classic Backend Twin | Trigger | Signature Symptom |
|---|---|---|---|
| **Multiplicative retry storm** | Thundering herd | 3 layers each doing `retries=3` | Ingress RPM flat; GPU/API QPS spikes 10–27x |
| **KV-cache preemption thrash** | Postgres lock / GC thrash | Admitting more tokens than HBM holds | `gpu_util ~99%`, `tok/s -> ~0`, preemptions skyrocket |
| **Multi-agent loop / deadlock** | Distributed mutual recursion | Unbounded cyclic handoffs | Flat error rate, exploding cost per `workflow_id` |
| **Silent alias / provider drift** | Unpinned third-party API break | Vendor updates weights behind alias | Sudden tool-parse failure spike with zero git deploys |
| **Poison-pill context** | Unprocessable SQS poison message | 1 giant/malformed prompt crashes worker | Same `request_id` hits max retries and OOMs pool |
| **Hallucinated tool storm** | Accidental self-DDoS | Parallel bad tool args / retries | Primary DB CPU hits 100% triggered by AI workers |

```mermaid
flowchart LR
    SDK["Client SDK (3x retries)"] --> GW["AI Gateway (3x retries)"]
    GW --> OR["Agent Orchestrator (3x retries)"]
    OR --> GPU["LLM Pool (HBM KV Saturated)"]
    GPU -- "Timeout / 503" --> OR
    OR -- "Amplifies up to 27x!" --> GPU
    GPU -. "Preemption Thrash (0 goodput)" .-> GPU
```

![Diagram 1](./images/diagram-1.svg)


### Retry Budgets, Bulkheads, and Adaptive Concurrency

Replace blind fixed retries and static thread limits with **three self-regulating valves**:

1. **Retry budget (retry *at one layer only*):** Cap retries across the entire gateway fleet to **<= 10% of normal successful traffic** (Envoy/gRPC-style token ratio). When a downstream pool is healthy, occasional blips retry smoothly; when it is actually down, retries shut off immediately instead of multiplying pain. Propagate an `X-Retry-Attempt` header so downstream layers *never* stack retries!
2. **Bulkheads (strict resource isolation):** Isolate **interactive user chat**, **internal batch/eval**, and **background autonomous agents** into separate connection pools, Redis queues, and GPU node pools (or strict MIG slices / Kueue reserved quotas). A runaway batch backfill can saturate 100% of its bulkhead while interactive chat cruises untouched at 250 ms TTFT.
3. **Adaptive concurrency limits (Little's Law / Vegas / Gradient2):** Instead of hard-coding `max_inflight = 128` (too high during 64k-prompt bursts, too low for 500-token prompts!), measure baseline `minRTT` and current `RTT` continuously. Recall **Little's Law**: `Concurrency = Throughput × Latency`. When `TTFT` / queue latency inflates sharply above baseline (`gradient = minRTT / curRTT < 1`), shrink `limit` multiplicatively; when latency stays flat, probe `limit` up additively (`AIMD`).

```mermaid
flowchart TD
    In["Incoming AI Traffic"] --> Shed{"Priority Load Shedder"}
    Shed -- "Overloaded: Drop Batch & Cap Thinking" --> D429["429 / Degraded Response"]
    Shed -- "Interactive (P0)" --> B1["Bulkhead 1: Interactive Pool (75% Limit)"]
    Shed -- "Background Agents (P1)" --> B2["Bulkhead 2: Agent Pool (20% Limit)"]
    Shed -- "Batch / Eval (P2)" --> B3["Bulkhead 3: Batch Pool (5% Limit)"]
    B1 --> AC["Adaptive Limit (Gradient2) + 10% Retry Budget"]
    B2 --> AC
    B3 --> AC
    AC --> LLM["Model Pool / Provider"]
```

![Diagram 2](./images/diagram-2.svg)


### Circuit Breakers Tuned for Streaming, Degradation Ladders & Kill Switches

Classic HTTP circuit breakers trip when `latency > 500 ms`. On an LLM streaming a 1,500-token answer, total request duration is *normally* 15–30 seconds! Tune breakers on **AI-native signals**:

- Trip on **connect / TTFT timeout** (e.g., no first token within 4 s), **mid-stream abort/5xx ratio**, or **structured-output validation failure spike** — NOT total stream duration.
- Use **half-open canary probes** with tiny `max_tokens: 16` synthetic prompts instead of slamming full customer load back on recovery.

Pair breakers with an explicit **graceful degradation ladder** and **tiered kill switches** (stored in Redis / LaunchDarkly / config-sync polled every 2 s):

1. **Level 0 (Normal):** Frontier model + full reasoning/thinking budget + RAG + tools.
2. **Level 1 (Mild pressure):** Trim **reasoning/thinking token budget** and drop optional rerankers/extra RAG chunks (`k: 12 → 5`).
3. **Level 2 (High pressure):** Shed P2 batch & async agents; route P0 interactive to **fast fallback model** (smaller/cached/alternate provider).
4. **Level 3 (Severe outage):** Serve cached FAQ / deterministic search results / static workflow form + polite bounded queue message.

Kill switches must slice at **four scopes independently**: **per-tool** (stop a hallucinated `refund_order` storm without killing chat), **per-model**, **per-tenant** (isolate one abusive loop), and **global** (emergency cost cap).

```mermaid
stateDiagram-v2
    [*] --> L0_Normal
    L0_Normal --> L1_Trimmed: "TTFT > SLA or KV > 80%"
    L1_Trimmed --> L2_Fallback: "Breaker open / Queue rising"
    L2_Fallback --> L3_Static: "Multi-provider outage"
    L1_Trimmed --> L0_Normal: "Clean canary probe (sustained)"
    L2_Fallback --> L1_Trimmed: "Healthy recovery ramp"
    L3_Static --> L2_Fallback: "Fallback pool restored"
```

![Diagram 3](./images/diagram-3.svg)


---

## How It Works (Step by Step)

Trace how a resilient AI Gateway absorbs a sudden 50% GPU brownout without metastable collapse:

1. **Budget & scope checks:** Gateway verifies kill switches (`tenant`, `model`, `tool`) and enforces per-run **max steps, max wall-clock time, max tool calls per turn, and max context bytes** (stopping poison pills at the door!).
2. **Priority admission:** Request is classified (`P0 interactive`, `P1 agent`, `P2 batch`). Under pressure, the shedder rejects `P2` first with `429 Retry-After` (with jitter!) and caps `P1` thinking tokens.
3. **Bulkhead + adaptive concurrency:** Request acquires a slot from its bulkhead bounded by the current **Gradient2 `limit`**. If KV queue pressure grows, `limit` contracts before HBM enters preemption thrash.
4. **Single-layer retry with budget:** Only the **gateway** retries transient 429/503 errors — and only if the global 10% retry-budget bucket has tokens left and `X-Retry-Attempt == 0`.
5. **Tool blast-radius guard:** Agent runtime validates every tool call against idempotency keys, per-workflow rate limits, and read/write circuit breakers so LLM hallucinations cannot DDoS internal Postgres.
6. **Degrade & recover:** If TTFT breaches or circuit opens, traffic shifts down the degradation ladder to a fallback model/provider. As latency normalizes, the adaptive limiter probes upward gradually — avoiding a second spike!

---

## Hands-On Example

Let's run `ch05-resilience-sim.ts` directly in Node.js (`v22.18+ / v24+ / v26+`). Over 12 ticks, downstream GPU capacity drops from `60` to `30` (`t03–t07` brownout) then recovers (`t08–t11`). Compare **unguarded `3×3×3` retries** against **Bulkhead + 10% Retry Budget + Adaptive Concurrency Limit**.

```ts
// ch05-resilience-sim.ts — Runnable directly with `node ch05-resilience-sim.ts`.
interface SimResult {
  name: string;
  incoming: number;
  downstreamCalls: number;
  amplification: string;
  interactiveOk: number;
  batchOk: number;
  shed: number;
}

function runScenario(guarded: boolean): SimResult {
  const capacityPerTick = 60;
  let limit = 60; // adaptive concurrency limit
  const retryBudgetPct = 0.10;
  let totalCalls = 0;
  let interactiveOk = 0;
  let batchOk = 0;
  let shed = 0;
  let incoming = 0;

  // Ticks 0-2 normal, 3-7 brownout (eff cap 30), 8-11 recovery.
  const effCaps = [60, 60, 60, 30, 30, 30, 30, 30, 60, 60, 60, 60];
  for (const cap of effCaps) {
    const iReq = 40; // interactive users
    const bReq = 35; // background batch agents
    incoming += iReq + bReq;

    if (!guarded) {
      // 3x SDK * 3x Gateway * 3x Agent = 27x worst-case retry fanout on overload.
      const overload = Math.max(0, iReq + bReq - cap);
      const retries = overload * (3 * 3 * 3 - 1);
      const attempts = iReq + bReq + retries;
      totalCalls += attempts;
      const collapseFactor = attempts > cap * 3 ? 0.08 : 1;
      interactiveOk += Math.round(Math.min(iReq, cap * 0.5) * collapseFactor);
      batchOk += Math.round(Math.min(bReq, cap * 0.5) * collapseFactor);
      continue;
    }

    // Guarded: bulkhead reserves 75% of adaptive limit for interactive traffic.
    const iCap = Math.max(10, Math.round(limit * 0.75));
    const bCap = Math.max(0, limit - iCap);
    const iAdmitted = Math.min(iReq, iCap);
    const bAdmitted = Math.min(bReq, bCap);
    shed += (iReq - iAdmitted) + (bReq - bAdmitted);

    const admitted = iAdmitted + bAdmitted;
    const rawOk = Math.min(admitted, cap);
    const failed = admitted - rawOk;
    const allowedRetries = Math.min(failed, Math.floor(admitted * retryBudgetPct));
    totalCalls += admitted + allowedRetries;

    const iOk = Math.min(iAdmitted, cap);
    const bOk = Math.min(bAdmitted, Math.max(0, cap - iOk));
    interactiveOk += iOk;
    batchOk += bOk;

    // Gradient-style adaptive limit: contract on queue pressure, probe up cleanly.
    const queueRatio = admitted / Math.max(1, cap);
    if (queueRatio > 1.05) {
      limit = Math.max(24, Math.floor(limit * 0.78));
    } else if (queueRatio < 0.90) {
      limit = Math.min(capacityPerTick, limit + 6);
    }
  }

  return {
    name: guarded ? "Guarded (Bulkhead+Budget+Adaptive)" : "Unguarded (3x3x3 Retries)",
    incoming,
    downstreamCalls: totalCalls,
    amplification: (totalCalls / incoming).toFixed(2) + "x",
    interactiveOk,
    batchOk,
    shed,
  };
}

console.table([runScenario(false), runScenario(true)]);
```

Verified output (`node ch05-resilience-sim.ts`):

```text
┌─────────┬──────────────────────────────────────┬──────────┬─────────────────┬───────────────┬───────────────┬─────────┬──────┐
│ (index) │ name                                 │ incoming │ downstreamCalls │ amplification │ interactiveOk │ batchOk │ shed │
├─────────┼──────────────────────────────────────┼──────────┼─────────────────┼───────────────┼───────────────┼─────────┼──────┤
│ 0       │ 'Unguarded (3x3x3 Retries)'          │ 900      │ 9480            │ '10.53x'      │ 19            │ 19      │ 0    │
│ 1       │ 'Guarded (Bulkhead+Budget+Adaptive)' │ 900      │ 511             │ '0.57x'       │ 354           │ 99      │ 401  │
└─────────┴──────────────────────────────────────┴──────────┴─────────────────┴───────────────┴───────────────┴─────────┴──────┘
```

What this demonstrates:

- Notice `Unguarded` generates **9,480 downstream calls** from just 900 user requests (**10.53x average amplification** across the window, worse during the brownout ticks!) and collapses goodput to **19 interactive + 19 batch** successes.
- `Guarded` sheds **401 excess/low-priority requests** cleanly up front (mostly batch!), cuts downstream load to **511 calls (`0.57x`)**, and delivers **354 interactive successes** (~18.6x more live user throughput!) with zero GPU thrash.

---

## Real-World Examples / In Practice

| Name | Category | Why It Matters |
|---|---|---|
| **Envoy Outlier Detection & Retry Budgets** | Proxy resilience | Enforces fleet-wide `%` retry budgets and stops retry layering (`x-envoy-max-retries`) |
| **Netflix `concurrency-limits` (Vegas / Gradient2)** | Adaptive limiters | Concept behind dynamic Little's-Law concurrency control without magic static caps |
| **Temporal / BullMQ Dead-Letter & Poison Quarantine** | Queue safety | Isolates crashing oversized prompts after 1–2 attempts instead of looping forever |
| **Pinned Snapshot Model IDs** | Drift defense | Avoids silent vendor alias swaps; canary new snapshots deliberately |
| **Redis / Flagship Kill-Switch Store** | Emergency brakes | Sub-2s toggles per `tool`, `model`, `tenant`, or `global` scope |

**Important nuance:** For **multi-agent feedback loops**, infrastructure circuit breakers alone cannot detect semantic circling (every HTTP call returns 200 OK!). You *must* enforce **semantic loop guards** inside the orchestrator: `maxSteps`, `maxCostUsdPerRun`, **visited-state hash detection** (calling the same tool with identical args twice → stop & escalate to human!).

### Practical meaning for Node.js backend engineers

Here is a compact **per-run loop & kill-switch guard** inside a Node.js agent orchestrator (illustrative — pair with Redis-synced kill-switch sets polled every 2 seconds):

```ts
// Semantic loop + kill-switch guard before each agent step / tool invocation.
const seenCalls = new Set<string>();
export function assertStepSafe(
  state: { steps: number; costUsd: number; tool: string; argsHash: string; tenant: string; model: string },
  flags: { killedTools: Set<string>; killedModels: Set<string>; killedTenants: Set<string>; globalStop: boolean },
) {
  if (flags.globalStop) throw new Error("KILL_SWITCH_GLOBAL");
  if (flags.killedTenants.has(state.tenant)) throw new Error("KILL_SWITCH_TENANT");
  if (flags.killedModels.has(state.model)) throw new Error("KILL_SWITCH_MODEL");
  if (flags.killedTools.has(state.tool)) throw new Error("KILL_SWITCH_TOOL");
  if (state.steps > 15 || state.costUsd > 2.50) throw new Error("AGENT_BUDGET_EXCEEDED");
  const sig = `${state.tool}:${state.argsHash}`;
  if (seenCalls.has(sig)) throw new Error("LOOP_DETECTED_IDENTICAL_TOOL_CALL");
  seenCalls.add(sig);
}
```

- Notice `seenCalls` catches **HTTP-200 infinite agent loops** that retries, circuit breakers, and CPU alerts miss completely.
- Always keep the flag snapshot in local process memory (refreshed asynchronously via Redis pub/sub or 2 s poll) so a Redis hiccup never blocks your kill switch from failing closed/safe.
- Combine with a strict **input-token pre-check** (`promptTokens <= modelSafeMax`) to quarantine poison-pill contexts straight to DLQ before touching a GPU.

---

## Trade-offs and When NOT to Use It

| Defense | Benefit | Trade-off | When NOT to Use |
|---|---|---|---|
| **Strict retry budget (10%)** | Eliminates retry amplification storms | Legitimate retries fail fast during micro-blips | Tiny offline batch jobs where throughput matters less than eventual success |
| **Dedicated bulkheads** | Guarantees P0 chat survives batch spikes | Slightly lowers peak pooled utilization vs shared queue | Single-workload fleet serving only uniform traffic |
| **Adaptive concurrency (Gradient2)** | Self-tunes across prompt-length shifts | Needs warmup samples & careful `minRTT` reset (avoid drift) | Fixed tiny workloads with rock-solid predictable token shapes |
| **Aggressive load shedding / degrade** | Protects platform uptime & latency floor | Some users get fallback model or `429` during surge | Zero-tolerance regulated workflows needing explicit async queuing |

---

## Failure Modes and Debugging

- **Symptom: Provider outage ended 20 minutes ago, yet self-hosted vLLM cluster is still 100% down with 0 completed tokens.**
  - *Cause:* **Metastable KV-cache preemption thrash** — backlog + client retries continuously refill HBM faster than decodes complete.
  - *Fix:* **Trip the global/ingress shed valve briefly** (drop queued traffic or return `503 Retry-After: 30s + jitter`) to flush HBM below 50%, then ramp adaptive concurrency back up slowly.
- **Symptom: Token bill jumps 8x overnight with normal HTTP 200 counts and zero error alerts.**
  - *Cause:* Multi-agent loop or hallucinated tool retry storm returning 200s while burning huge outputs/thinking tokens.
  - *Fix:* Alert on **p95 tokens-per-workflow**, **tool-calls-per-run**, and **spend burn rate ($/min)** — not just HTTP 5xx!
- **Symptom: Circuit breaker keeps flapping open even when the LLM works cleanly.**
  - *Cause:* Breaker timeout was tuned for total stream duration (e.g. 2 s) instead of **TTFT / first-chunk latency**.
  - *Fix:* Separate `connect/TTFT timeout` (short) from `idle chunk timeout` (medium) and `total wall timeout` (long).
- **Symptom: Queue consumer pod crashes in a loop every 45 seconds.**
  - *Cause:* Poison-pill oversized prompt or malformed image payload triggering OOM on every retry.
  - *Fix:* Enforce max serialized bytes + token count *before* inference, cap `maxAttempts: 2` on OOM/timeout classes, and quarantine offenders to a DLQ with alerting.

---

## Common Misconceptions

- **"Adding retries at SDK, gateway, *and* agent layers makes the app three times more reliable."**
  No — it makes outages **27x louder** (`3×3×3`). Retry **at one well-informed layer** with exponential backoff, full jitter, and a fleet-wide retry budget.
- **"An HTTP 200 response means the dependency didn't drift."**
  Silent alias swaps and vendor quant changes break tool schemas and refusal behavior under HTTP 200. Pin immutable snapshot IDs and run continuous synthetic golden canary probes.
- **"When latency spikes on a GPU fleet, we should increase concurrency so more users get served."**
  That worsens HBM KV contention and flips the cluster straight into **preemption thrash** (throughput drops toward zero!). Cut concurrency (Little's Law / adaptive limit) and shed low priority instead.

---

## Choosing Shedding vs Queuing vs Degradation

1. **Is a human waiting synchronously at a cursor/chat box right now?**
   - Yes → **Shed P2 batch**, cap thinking tokens, **degrade to fast fallback model** or return quick honest error — never hold a browser hanging for 90 seconds.
   - No (async report, eval, ETL extraction) → **Persist to durable queue** (BullMQ/Kafka) with backpressure and resume when capacity recovers.
2. **Is the fault coming from a single tool or a model endpoint?**
   - One tool (`refund_order` hammering DB or hallucinating args) → Flip **per-tool kill switch** and let chat stay alive.
   - Whole model/provider → Open **TTFT circuit breaker** and walk down the **degradation ladder** to fallback provider/model.

---

## Interview Tips

When asked *"Your AI platform suffered a total outage and a $50k surprise bill after a 3-minute provider blip. Diagnose it and redesign resilience."*:

1. Call out **multiplicative retry amplification** (`SDK × Gateway × Agent`) immediately and prescribe **single-layer retries + 10% retry budget + jitter**.
2. Explain **metastable KV-cache preemption thrash** and why you must **flush/shed load** to recover rather than waiting passively.
3. Add **bulkheads** (interactive vs batch vs agents), **Gradient2 adaptive concurrency**, and **priority degradation** (cut thinking tokens & optional RAG before failing P0 chat).
4. Mention **semantic loop guards** (`maxSteps`, `costUsd`, duplicate tool-arg hash) and **4-tier kill switches** (tool / model / tenant / global).

---

## Exercises

1. *(Easy)* Suppose your frontend retries 4x, your Node.js BFF retries 3x, and your LLM SDK defaults to 2x retries. What is the worst-case number of downstream LLM calls for a single user click?
   <details><summary>Answer</summary>Note retry counts mean `1 + retries` attempts per layer: `(1+4) × (1+3) × (1+2) = 5 × 4 × 3 = 60` downstream calls for a single click! (Even if counting total attempts as `4 × 3 × 2`, it is `24x`.) Always disable lower/upper layer retries so only one layer retries under a budget.</details>

2. *(Medium)* Why does tripping a circuit breaker on **total request duration** break streaming LLM endpoints, and what metric should replace it?
   <details><summary>Answer</summary>Healthy streaming responses legitimately run 10–60+ seconds for long outputs, causing total-duration breakers to false-trip constantly. Replace with **TTFT timeout** (e.g., 3–6 s), **inter-token stall timeout** (e.g., 3 s gap between SSE chunks), and **stream error ratio**.</details>

3. *(Medium)* Your self-hosted GPU cluster shows `gpu_util = 99%`, `kv_cache_usage = 100%`, and `completed_tokens_per_sec` dropped by 92% even though user traffic returned to normal 10 minutes ago. Name the phenomenon and the exact first operational step to restore service.
   <details><summary>Answer</summary>**Metastable KV-cache preemption thrash.** First step: **temporarily shed/reject excess incoming traffic** (or pause batch consumers / return `503 Retry-After` with jitter) to drain active KV blocks well below ~50–60%, then slowly lift the concurrency limit once goodput recovers.</details>

4. *(Hard)* Design a **3-tier alert matrix** that catches all six AI cascades (*retry storms, KV thrash, agent loops, alias drift, poison pills, hallucinated tool storms*) within 2 minutes. Specify one golden metric per cascade.
   <details><summary>Answer</summary>1. **Retry storms:** `downstream_llm_attempts / ingress_user_requests > 1.3` over 2 min. 2. **KV thrash:** `kv_preemptions_per_sec > threshold` paired with `output_tok_per_sec` drop `> 40%`. 3. **Agent loops:** `p95_steps_per_run` or `usd_burn_per_workflow_id` spike (while HTTP 200 stays flat). 4. **Alias drift:** continuous synthetic canary prompt failing JSON schema / exact golden assertion rate `> +3%`. 5. **Poison pills:** same `job_id`/`trace_id` causing `OOM`/timeout twice or input tokens exceeding p99.9 cap. 6. **Hallucinated tool storms:** per-tool QPS / 4xx error rate spike relative to active conversation count.</details>

---

## Key Takeaways

- **Retry at one layer with a budget:** Stacking SDK, gateway, and agent retries multiplies outages and token bills 10–60x; cap fleet retries at ~10% and propagate attempt headers.
- **Shed load to escape metastable KV thrash:** When HBM is jammed with preemptions, extra concurrency yields zero goodput — briefly shed/flush to recover.
- **Isolate blast radius with bulkheads:** Never share one queue between P0 interactive chat, autonomous agents, and overnight batch jobs.
- **Scale limits adaptively and degrade gracefully:** Use Little's Law / Gradient2 concurrency, trim thinking tokens & RAG depth first, and fall back down a rehearsed model ladder.
- **Guard against HTTP-200 AI failures:** Semantic loop detectors (`steps`, `cost`, duplicate tool hashes), pinned snapshot IDs, poison-pill DLQs, and 4-tier kill switches catch what classic SRE monitors miss.

---

## Learning Resources

### YouTube (Search Terms)
- "Metastable failures distributed systems Marc Brooker"
- "Netflix adaptive concurrency limits Vegas Gradient2"
- "Envoy retry budgets preventing retry storms"
- "Multi-agent runaway loops production guardrails"

### Books & Courses
- *Release It!* by Michael Nygard (Bulkheads, Circuit Breakers, Load Shedding, Stability Patterns)
- *Google SRE Workbook* (Handling Overload, Retry Budgets, Graceful Degradation)

### Articles
- Marc Brooker's blog posts on exponential backoff, full jitter, and metastable failures
- AWS Builders' Library: *Timeouts, retries, and backoff with jitter* & *Avoiding fallback in distributed systems*
- Envoy Proxy documentation: Retry Budgets & Circuit Breakers

---

[← Previous: Zero-Downtime Model & Stateful Agent Rollouts](../04-zero-downtime-model-and-stateful-agent-rollouts/README.md) | [Next: 05 - Agent Infra, Sandboxes & Realtime →](../../05-agent-infra-sandboxes-and-realtime/README.md) | [Back to 04 - Fleet Ops, Reliability & FinOps Index](../README.md)
