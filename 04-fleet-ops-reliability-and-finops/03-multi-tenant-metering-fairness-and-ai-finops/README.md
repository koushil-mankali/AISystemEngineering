# Multi-Tenant Metering, Fairness & AI FinOps

> **Track:** P0 — Core Architect | **Estimated Time:** 1.25 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [02 - Autoscaling, Cold Starts & Multi-Region Fleets](../02-autoscaling-cold-starts-and-multi-region-fleets/README.md), [Cost Optimisation](../../../AIEngineering/07-production/03-cost-optimisation/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Design a **double-entry token and GPU-second ledger** using **reserve-then-settle** semantics that stays accurate through streaming disconnects, cached tokens, thinking tokens, and speculative decoding.
- Stop whale tenants from starving interactive traffic using **Weighted Fair Queuing (WFQ) / Deficit Round Robin (DRR)** and **Redis Lua TPM/ITPM/OTPM token buckets**.
- Compute honest **self-hosting vs reserved vs on-demand vs spot vs hosted API break-even math** factoring in realistic diurnal utilization, failover headroom, and SRE headcount.
- Attribute **cost-per-task and gross margin** across tenants, features, and model tiers so pricing never quietly goes underwater.

---

## Introduction

Think of a shared espresso bar running on a prepaid tab system. A single corporate assistant walks in with a 200-drink catering order (`128k-token prompt`), slams the counter, and holds the only espresso machine hostage for 20 minutes while 40 regulars wanting one quick americano walk out angry. Even worse, when the assistant cancels halfway through drink #90 after their card expires, the cafe has no ledger recording how many beans were already burned.

Multi-tenant AI platforms face that exact double hazard: **noisy neighbors** starving interactive users and **unbounded token bleed** on aborted or mispriced requests. Combining **accurate platform metering**, **fair-queuing isolation**, and **unit-economics FinOps** keeps both latency and margins intact. *(For basic prompt compression and response-caching savings, see [Cost Optimisation](../../../AIEngineering/07-production/03-cost-optimisation/README.md).)*

---

## The Problem It Solves

Standard SaaS metering counts flat `POST /api/chat` requests in Stripe. That collapses completely once one API call can cost `$0.0002` or `$4.00`:

- **Bill-shock race conditions:** Checking a tenant's balance before launching 50 concurrent 100k-token agent runs lets every request pass the check simultaneously and drain 50x the tenant's budget.
- **Lost usage on stream disconnects:** A client closes its browser tab halfway through an SSE stream; without server-side metering on emitted chunks + upstream finish events, the GPU burned tokens you never billed.
- **Whale starvation:** FIFO queues let one batch tenant blasting 128k-token prefills delay 500 interactive 2k-token users from 300 ms TTFT to 18 seconds.
- **Fake self-host savings:** Teams divide GPU hourly price by peak theoretical `tok/s` and declare self-hosting "4x cheaper than APIs" — forgetting 40–55% diurnal troughs, 20% failover headroom, and a full-time infra engineer.
- **Hidden negative-margin power users:** Flat `$29/mo` seats subsidize heavy agentic-coding customers burning `$400/mo` in reasoning/thinking tokens.

---

## Core Concepts

### Double-Entry Token & GPU-Second Ledger (Reserve-Then-Settle)

Model AI billing like a payment ledger, not a mutable `balance -= cost` counter. Use an **append-only ledger** (`ledger_entries` in Postgres) with **reserve-then-settle** holds (exactly like a gas-station pre-authorization hold):

1. **Estimate & Reserve:** Before calling the LLM/GPU pool, compute upper-bound cost (`inputTokens + maxOutputTokens + safetyMargin`) and atomically lock a `RESERVE` hold in Redis/Postgres keyed by an **idempotency key**.
2. **Track Complex Token Classes:** Separate counters for:
   - `uncached_input_tokens` vs `cached_input_tokens` (prompt-cache reads cost a fraction of fresh prefill!)
   - `output_tokens` vs **`reasoning_thinking_tokens`** (often billed at output rate even when hidden from UI!)
   - **Self-hosted GPU-seconds** (for dedicated/image/audio/custom-LoRA pools where tokens do not capture prefill compute or idle VRAM reservation equally)
   - **Speculative decoding nuance:** Bill tenants on *accepted/emitted* tokens (or uniform GPU-time), never double-charge rejected draft tokens.
3. **Settle or Release:** In a `finally` block (including client `req.on("close")` disconnects!), write a `SETTLE` entry for actual consumed tokens and a compensating `RELEASE` entry for unused hold headroom. Never lose unbilled GPU spend on client aborts.

```mermaid
sequenceDiagram
    participant C as Client
    participant GW as Node.js AI Gateway
    participant R as Redis Lua (Quota + Hold)
    participant LLM as Model Pool
    participant DB as Postgres Append-Only Ledger
    C->>GW: POST /v1/chat (idempotency-key)
    GW->>R: Atomic check TPM/ITPM/OTPM + reserve max cost
    R-->>GW: HOLD ok (hold_id)
    GW->>LLM: Stream inference
    Note over C,GW: Even if C disconnects mid-stream, record emitted tokens!
    LLM-->>GW: Final usage (in, cached, out, thinking, gpu_ms)
    GW->>DB: Append SETTLE + RELEASE delta (idempotent)
    GW->>R: Refund unused reservation delta
```

![Diagram 1](./images/diagram-1.svg)


### Per-Tenant Token Buckets (TPM / ITPM / OTPM) in Redis Lua

Flat **RPS (requests per second)** fails when one request is 100 tokens and another is 128,000 tokens. Enforce **three distinct Redis token buckets** atomically inside a single **Lua script** (zero TOCTOU race across 50 gateway pods):

- **TPM:** Total tokens per minute (rough overall budget).
- **ITPM:** Input tokens per minute (guards **prefill GPU compute** & KV allocation spikes).
- **OTPM:** Output tokens per minute (guards **decode HBM bandwidth**, typically 3–10x pricier/heavier than input!).

Use **estimate-on-admit, reconcile-on-complete**: deduct estimated input + partial output up front, then refund/charge the exact difference after the stream finishes.

### Noisy-Neighbor Isolation: WFQ and Deficit Round Robin (DRR)

Rate limits cap total *volume* per minute, but a whale can still dump its entire 1M-token allowance in one 200 ms burst and stall everyone sharing the GPU queue. Smooth *instantaneous scheduling* using **Weighted Fair Queuing (WFQ)** or **Deficit Round Robin (DRR)** keyed by `tenant_id` (and priority tier):

- Each active tenant gets a separate FIFO queue and a **weight** (e.g., Enterprise = 4, Pro = 2, Free = 1).
- In **DRR**, each scheduling round credits every active queue with `weight * quantum` (say `quantum = 8000` tokens).
- A queue dispatches its head request only if `head.estimatedTokens <= queue.deficit`, subtracting the token cost afterward. Small `2k`-token interactive prompts sail out immediately while a `128k`-token prompt saves credits across rounds until it earns its turn.

```mermaid
flowchart LR
    W["Whale Queue (128k prompts, weight=1)"] --> DRR["DRR Scheduler (quantum = 8k/round)"]
    U1["Tenant A (2k prompts, weight=1)"] --> DRR
    U2["Tenant B (2k prompts, weight=1)"] --> DRR
    DRR --> Pool["Shared GPU Worker Pool"]
```

![Diagram 2](./images/diagram-2.svg)


Important trade-off: **Pure DRR can make whales wait many rounds** if small interactive traffic arrives continuously — pair it with a **separate batch queue/pool** (Bulkhead, see Chapter 05) or a **max-age starvation boost** so whale jobs make steady guaranteed progress without harming P99 interactive TTFT.

### Honest Self-Host vs API Break-Even Math

Vendor marketing benchmarks quote *peak saturated* `$/1M tokens`. Real production fleets pay for **four hidden multipliers**:

1. **Diurnal utilization (`U`):** Traffic rarely stays flat 24/7. A realistic B2B fleet averages **35–60% daily utilization** unless filled with offline batch.
2. **Failover & upgrade headroom (`H`):** Rolling deployments + AZ failover require **1.15x–1.30x** extra GPUs running warm.
3. **Engineering & ops tax (`SRE`):** Cluster upgrades, vLLM tuning, incident pages, and eval harnesses take real headcount (amortize across your fleet!).
4. **Input/output/cache mix:** Hosted APIs price prompt-cache reads deeply discounted and spread idle troughs across thousands of customers — hard to beat below high sustained volume!

Formula for honest **self-hosted blended `$/1M tokens`**:

`cost_per_M = (gpus * H * 730 * hourly_sku + monthly_sre_cost) / (effective_monthly_M_tokens)`

where `effective_monthly_M_tokens = (gpus * 730 * 3600 * sustained_tok_per_sec * U) / 1_000_000`.

### Cost-per-Task & Margin Attribution

Tag **every LLM/tool/embedding/sandbox call** with structured attribution headers propagated via OpenTelemetry baggage / AsyncLocalStorage:

`{ tenant_id, feature, workflow_id, model_tier, prompt_version, cache_hit }`

Aggregate upward from **tokens → workflow run → resolved business task → tenant monthly gross margin**:
- **Cost-per-token** tells you if routing is cheap.
- **Cost-per-resolved-task** tells you if a cheaper model looping 6 times is actually *more expensive* than a frontier model solving it in 1 turn!

```mermaid
erDiagram
    TENANT ||--o{ LEDGER_ENTRY : owns
    WORKFLOW_RUN ||--o{ LEDGER_ENTRY : attributes
    TENANT {
        string tenant_id PK
        string tier
        bigint monthly_cap_micros
    }
    LEDGER_ENTRY {
        string idempotency_key PK
        string entry_type "RESERVE | SETTLE | RELEASE"
        int uncached_in_tok
        int cached_in_tok
        int out_and_thinking_tok
        int gpu_wall_ms
        bigint usd_micros
    }
```

![Diagram 3](./images/diagram-3.svg)


---

## How It Works (Step by Step)

Trace how a multi-tenant request flows through metering, fairness, and FinOps attribution:

1. **Attribution envelope:** Gateway assigns `trace_id`, validates `tenant_id`, `tier`, `feature`, and `idempotency_key` inside Node.js `AsyncLocalStorage`.
2. **Atomic quota + reserve:** One Redis Lua call checks per-tenant `ITPM/OTPM/TPM` buckets and deducts a conservative prepaid reserve hold.
3. **Fair enqueue:** If the serving pool nears KV saturation, the request enters the tenant's **DRR queue** rather than a single global FIFO list.
4. **Stream metering:** As SSE chunks arrive, gateway counts emitted tokens (or reads final provider `usage` chunk including `cached_tokens` and `reasoning_tokens`). On client abort, it fires `AbortController.abort()` upstream immediately to stop wasted decode compute!
5. **Idempotent settle:** Gateway appends immutable `SETTLE` and `RELEASE` rows to Postgres (unique index on `idempotency_key + entry_type`) and reconciles Redis token-bucket deltas.
6. **Rollup & margin alert:** Background worker rolls usage into hourly tenant/feature materialized views, firing alerts if any tenant's 7-day rolling cost exceeds plan revenue margin threshold.

---

## Hands-On Example

Let's run `ch03-finops-drr.mjs` (Node.js 22+): **Part A** proves DRR protects interactive `2k`-token tenants from a `128k`-token whale; **Part B** computes honest self-hosted `$/1M tokens` across utilization levels with **placeholder illustrative prices** (replace with your actual cloud quotes and measured `tok/s`).

```js
// ch03-finops-drr.mjs — Token-weighted DRR + illustrative self-host break-even.
// Part A: DRR fairness (whale=128k prompts vs two interactive tenants=2k prompts).
const queues = [
  { id: "whale", weight: 1, deficit: 0, jobs: [128, 128, 128, 128] },
  { id: "userA", weight: 1, deficit: 0, jobs: [2, 2, 2, 2] },
  { id: "userB", weight: 1, deficit: 0, jobs: [2, 2, 2, 2] },
];
const quantum = 8; // 8k token credits per round
const served = [];
const finishTurn = {};
let step = 0;

while (queues.some((q) => q.jobs.length > 0)) {
  for (const q of queues) {
    if (q.jobs.length === 0) { q.deficit = 0; continue; }
    q.deficit += q.weight * quantum;
    while (q.jobs.length > 0 && q.jobs[0] <= q.deficit) {
      const cost = q.jobs.shift();
      q.deficit -= cost;
      step++;
      served.push(`${q.id}(${cost}k)`);
      finishTurn[`${q.id}:${q.jobs.length}`] = step;
    }
  }
}
console.log("=== DRR Dispatch Order (whale=128k, users=2k, quantum=8k) ===");
console.log(served.join(" -> "));
console.log("Interactive userA first/last step:", finishTurn["userA:3"], "/", finishTurn["userA:0"]);
console.log("Whale first/last step:           ", finishTurn["whale:3"], "/", finishTurn["whale:0"]);

// Part B: Illustrative placeholder prices (varies by region, GPU SKU, commit, model).
const hourlyOnDemand = 4.00;
const hourlyReserved = 2.40;
const hourlySpot = 1.30;
const apiBlendedPerM = 1.25;
const maxTokPerSec = 1800; // illustrative sustained output/blended tok/s per GPU
const sreMonthly = 18000;  // illustrative amortized engineer cost $/mo
const gpus = 8;
const hoursPerMonth = 730;
const failoverHeadroom = 1.20; // +20% standby/drain capacity

console.log("\n=== Illustrative $/1M Tokens by Utilization (8-GPU Pool, +20% Headroom) ===");
for (const util of [0.15, 0.30, 0.45, 0.60, 0.75]) {
  const effectiveTokM = (gpus * hoursPerMonth * 3600 * maxTokPerSec * util) / 1e6;
  const billedGpuHrs = gpus * failoverHeadroom * hoursPerMonth;
  const od = (billedGpuHrs * hourlyOnDemand + sreMonthly) / effectiveTokM;
  const res = (billedGpuHrs * hourlyReserved + sreMonthly) / effectiveTokM;
  const spot = (billedGpuHrs * hourlySpot + sreMonthly) / effectiveTokM;
  console.log(`util=${(util * 100).toFixed(0)}% | vol=${effectiveTokM.toFixed(0)}M tok/mo | on-demand=$${od.toFixed(2)} | reserved=$${res.toFixed(2)} | spot=$${spot.toFixed(2)} | api=$${apiBlendedPerM.toFixed(2)}`);
}
```

Verified output (`node ch03-finops-drr.mjs`):

```text
=== DRR Dispatch Order (whale=128k, users=2k, quantum=8k) ===
userA(2k) -> userA(2k) -> userA(2k) -> userA(2k) -> userB(2k) -> userB(2k) -> userB(2k) -> userB(2k) -> whale(128k) -> whale(128k) -> whale(128k) -> whale(128k)
Interactive userA first/last step: 1 / 4
Whale first/last step:            9 / 12

=== Illustrative $/1M Tokens by Utilization (8-GPU Pool, +20% Headroom) ===
util=15% | vol=5676M tok/mo | on-demand=$8.11 | reserved=$6.13 | spot=$4.78 | api=$1.25
util=30% | vol=11353M tok/mo | on-demand=$4.05 | reserved=$3.07 | spot=$2.39 | api=$1.25
util=45% | vol=17029M tok/mo | on-demand=$2.70 | reserved=$2.04 | spot=$1.59 | api=$1.25
util=60% | vol=22706M tok/mo | on-demand=$2.03 | reserved=$1.53 | spot=$1.19 | api=$1.25
util=75% | vol=28382M tok/mo | on-demand=$1.62 | reserved=$1.23 | spot=$0.96 | api=$1.25
```

What this demonstrates:

- Under FIFO, if `whale` arrived first, `userA` and `userB` would wait behind 512k tokens. Under DRR, `userA` completes at step 4 and `userB` at step 8 while `whale` accumulates deficit credits cleanly across rounds.
- At **15–45% utilization**, even **spot GPUs** lose to the illustrative `$1.25/M` hosted API once you honestly include `+20%` failover headroom and amortized SRE cost!
- **Reserved GPUs** only cross below `$1.25/M` near **~75% sustained utilization** on this small 8-GPU illustrative pool (scaling to 64+ GPUs amortizes SRE cost much better!).

---

## Real-World Examples / In Practice

| Name | Category | Why Teams Use It |
|---|---|---|
| **LiteLLM / Envoy AI Gateway** | AI Proxy & Limits | Centralized TPM/RPM enforcement, fallback routing, per-key spend caps |
| **OpenMeter / Orb / Lago** | Usage-Based Billing | Event-driven streaming token ingestion, idempotent billable aggregation |
| **Redis Lua (`EVALSHA`)** | Hot-Path Quota Gate | Atomic multi-bucket (`ITPM`/`OTPM`/`TPM`) + reserve-hold checks under 1 ms |
| **Postgres Append-Only Ledger** | System of Record | Double-entry `RESERVE` / `SETTLE` / `RELEASE` audit trail for chargeback disputes |
| **OpenTelemetry GenAI SemConv** | Attribution Telemetry | Standardized span attributes for model, cached/reasoning tokens, tenant & cost |

**Important nuance:** Never run invoice billing directly off Redis keys (volatile memory loses audit trails) or off LLM provider monthly CSVs (no per-feature breakdown). **Redis enforces hot-path safety; Postgres immutable ledger owns financial truth.**

### Practical meaning for Node.js backend engineers

Here is the core atomic **Redis Lua token-bucket check** pattern (simplified illustrative script — add sliding-window/clock skew checks in production) invoked from your Node.js gateway:

```lua
-- Atomic check-and-deduct across ITPM and OTPM buckets (illustrative).
-- KEYS: [1] itpm_key, [2] otpm_key
-- ARGV: [1] now_ms, [2] est_in, [3] est_out, [4] itpm_cap, [5] otpm_cap
local function take(key, now, cost, cap)
  local rate = cap / 60000.0
  local data = redis.call("HMGET", key, "tokens", "ts")
  local tokens = tonumber(data[1]) or cap
  local last = tonumber(data[2]) or now
  tokens = math.min(cap, tokens + math.max(0, now - last) * rate)
  if tokens < cost then return 0, tokens end
  redis.call("HMSET", key, "tokens", tokens - cost, "ts", now)
  redis.call("PEXPIRE", key, 120000)
  return 1, tokens - cost
end
local ok1 = take(KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[4]))
if ok1 == 0 then return {0, "ITPM_EXCEEDED"} end
local ok2 = take(KEYS[2], tonumber(ARGV[1]), tonumber(ARGV[3]), tonumber(ARGV[5]))
if ok2 == 0 then
  redis.call("HINCRBYFLOAT", KEYS[1], "tokens", tonumber(ARGV[2])) -- rollback ITPM!
  return {0, "OTPM_EXCEEDED"}
end
return {1, "OK"}
```

- Notice the **compensating rollback** on `KEYS[1]` if `OTPM` fails — never burn a tenant's input quota for a rejected request.
- Run `EVALSHA` (preloaded script) to avoid transmitting Lua bytes on every LLM call; keep Redis on the same VPC AZ for `< 1 ms` overhead.
- Pair this hot-path gate with an asynchronous **BullMQ / Kafka ledger writer** (plus idempotency keys) so Postgres write blips never stall inference streaming.

---

## Trade-offs and When NOT to Use It

| Choice | Gain | Trade-off | When NOT to Use |
|---|---|---|---|
| **Strict double-entry ledger** | Exact dispute-proof chargeback, zero silent leakage | Extra schema & async settle worker complexity | Internal-only hackathons with zero external billing |
| **Per-tenant DRR queues** | Protects interactive tail latency from whales | Small queue-management state; whales need starvation guard | Dedicated single-tenant GPU pools |
| **Self-hosting (Reserved)** | Lowest $/1M at high sustained util + custom weights/privacy | SRE burden, capacity risk, slow model swaps | Early PMF stage under ~40–50% sustained pool utilization |
| **Hosted API** | Zero idle waste, elastic bursts, instant frontier upgrades | Higher $/token at scale, vendor limits, data-trust review | Massive steady 24/7 volume (>65–75% util) or strict air-gap |

---

## Failure Modes and Debugging

- **Symptom: Postgres ledger balance drifts higher than actual provider invoice by 18%.**
  - *Cause:* Missing metering on `reasoning_thinking_tokens`, retried failed requests billed upstream, or aborted streams not flushing final chunk counters.
  - *Fix:* Reconcile daily against provider usage API (`ledger_sum` vs `provider_bill` diff alert > 2%); always log upstream `request_id` and abort upstream `fetch` via `AbortSignal` when client disconnects.
- **Symptom: One enterprise tenant gets `429 OTPM_EXCEEDED` despite sending tiny prompts.**
  - *Cause:* Pre-admission hold reserved `max_tokens: 16384` even though replies average `300` tokens, and settlement refund failed.
  - *Fix:* Cap default `max_tokens` per feature, reserve using P90 output estimate for soft tiers (hard cap for strict prepaid), and alert on stuck `RESERVE` holds older than 10 minutes (**reaper cron**).
- **Symptom: Whale batch jobs never finish between 9 AM and 6 PM.**
  - *Cause:* Continuous interactive traffic keeps DRR rounds servicing `2k` prompts first without a floor or dedicated batch lane.
  - *Fix:* Route >32k-token async jobs onto a **separate batch GPU pool / queue** or add guaranteed minimum share (`weight >= 2` + max-wait aging boost).

---

## Common Misconceptions

- **"Self-hosting an open-weight model is always 5x cheaper than hosted APIs."**
  Only if you ignore utilization troughs, HA failover headroom, and SRE salaries — and only compare against expensive flagship APIs instead of frontier *mini/flash* tiers. Always model realistic `40–60%` diurnal utilization before committing to 1-year GPU reservations.
- **"Rate limiting on requests-per-minute (RPM) protects GPU spend."**
  A tenant capped at 60 RPM can still fire sixty `128k`-token reasoning prompts per minute (`7.68M input tokens/min`!) and blow out your cluster. Always enforce **ITPM + OTPM + prepaid reserve holds**.
- **"If the user cancels their browser tab, our LLM bill stops automatically."**
  Only if your Node.js proxy listens for socket close and forwards `AbortController.abort()` upstream *and* settles whatever tokens were already generated before cancellation.

---

## Choosing Self-Host vs Hosted API for Your Situation

1. **What is your realistic 24-hour average GPU utilization?**
   - Under ~45–50% with spiky B2B peaks (and no offline batch filler) → Stay on **Hosted API** (or serverless per-token inference).
   - Above ~60–70% sustained (or daytime serving + nighttime batch) → Run **Reserved baseline + Spot/API burst** self-hosted fleet.
2. **Do you need custom weights, strict VPC air-gap, or guaranteed latency isolation?**
   - Yes → Self-host even below break-even; budget the delta explicitly as **compliance/differentiation margin**.
   - No, standard frontier/open capabilities → Follow pure unit economics and negotiate committed API volume tiers first.

---

## Interview Tips

When asked *"How do you build multi-tenant billing and fair queuing for an AI SaaS?"*:

1. Separate **hot-path safety** (Redis Lua `ITPM/OTPM/TPM` + reserve-hold) from **financial truth** (Postgres immutable double-entry ledger: `RESERVE / SETTLE / RELEASE` with idempotency keys).
2. Explicitly call out **tricky token classes**: prompt-cache hits, hidden reasoning/thinking tokens, speculative drafts, and **client-abort disconnects**.
3. Explain **DRR / WFQ** for instantaneous fairness so a whale's burst doesn't crush interactive TTFT even inside its monthly quota.
4. Close with **unit-economics discipline**: cost-per-*resolved-task*, not just cost-per-token, plus realistic self-host break-even variables (`util`, `headroom`, `SRE`).

---

## Exercises

1. *(Easy)* Why must `RESERVE` use `idempotency_key`, and what happens if a Node.js worker retries a `SETTLE` message from Kafka?
   <details><summary>Answer</summary>Without an idempotency key (`UNIQUE (idempotency_key, entry_type)`), a network timeout + retry double-reserves quota on admission or double-charges a tenant on settlement. Idempotency makes ledger writes safely retryable (at-least-once delivery → exactly-once accounting).</details>

2. *(Medium)* A customer sends 100 parallel requests with `max_tokens=8000` against a remaining balance equivalent to 10,000 tokens. What goes wrong without reserve-then-settle?
   <details><summary>Answer</summary>A classic TOCTOU race: all 100 pre-checks read `balance = 10,000 >= 8,000` and execute concurrently, letting the tenant burn up to `800,000` tokens (80x their balance) before settlements roll in. Atomic Redis holds prevent overdrafts.</details>

3. *(Medium)* Using the formula from Part B of `ch03-finops-drr.mjs`, why does scaling from 8 GPUs to 64 GPUs drop the reserved break-even utilization threshold?
   <details><summary>Answer</summary>Fixed costs — especially amortized SRE headcount (`$18,000/mo` in the illustration) — get divided across 8x more token volume (`$18k / 8 GPUs` vs `$18k / 64 GPUs` assuming headcount grows sub-linearly), leaving almost pure GPU compute cost per million tokens.</details>

4. *(Hard)* Design a **hybrid billing rule** for a speculative-decoding endpoint with prompt caching and hidden thinking tokens. What fields must the `SETTLE` row capture so Finance can audit margin?
   <details><summary>Answer</summary>Capture `uncached_input_tokens`, `cached_input_tokens`, `visible_output_tokens`, `thinking_tokens`, `gpu_wall_ms` (plus `spec_accept_rate` internally for infra cost only, NOT billed directly to tenants), `model_release_id`, `tier`, and `billable_usd_micros` alongside `estimated_infra_cost_micros` so gross margin (`billable - infra_cost`) is queryable per tenant and feature.</details>

---

## Key Takeaways

- **Meter tokens and GPU-seconds via reserve-then-settle:** Append-only Postgres ledgers plus Redis Lua holds eliminate race-condition overdrafts and dropped-stream leakage.
- **Limit ITPM and OTPM, not just RPM:** Prefill compute and decode bandwidth scale unevenly; always roll back failed Lua bucket deductions.
- **Account for modern token classes:** Track prompt-cache reads, hidden thinking tokens, client aborts, and avoid charging tenants for rejected speculative drafts.
- **Fair-queue with DRR / WFQ:** Rate limits cap monthly/minute volume, while Deficit Round Robin stops single-burst whales from wrecking interactive TTFT.
- **Self-host math must include reality:** Factor diurnal 40–60% utilization, +20% failover headroom, and amortized SRE salaries before signing GPU commitments.
- **Optimize cost-per-resolved-task:** A cheaper model that retries 5 times destroys gross margin compared to a frontier model finishing cleanly in 1 turn.

---

## Learning Resources

### YouTube (Search Terms)
- "Deficit Round Robin vs Weighted Fair Queuing explained"
- "Redis Lua token bucket rate limiter distributed systems"
- "Double entry ledger software engineering Stripe design"
- "LLM self-hosting vs API break-even unit economics"

### Books & Courses
- *Designing Data-Intensive Applications* (Idempotency, event logs, append-only ledgers)
- FinOps Foundation free training (*FinOps for AI* modules)

### Articles
- OpenTelemetry Semantic Conventions for Generative AI (`gen_ai.usage.*` attributes)
- Envoy AI Gateway / LiteLLM documentation on TPM/cost routing & multi-tenant budgets
- Stripe Engineering blog posts on building immutable double-entry ledgers

---

[← Previous: Autoscaling, Cold Starts & Multi-Region Fleets](../02-autoscaling-cold-starts-and-multi-region-fleets/README.md) | [Next: Zero-Downtime Model & Stateful Agent Rollouts →](../04-zero-downtime-model-and-stateful-agent-rollouts/README.md) | [Back to 04 - Fleet Ops, Reliability & FinOps Index](../README.md)
