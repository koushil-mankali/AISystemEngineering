# Deep Research & Autonomous Fleet Platform

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [05-01 - A2A Federation, Delegated Identity & Commerce](../../05-agent-infra-sandboxes-and-realtime/01-a2a-delegated-identity-and-agent-internet/README.md), [05-02 - Durable Execution & Sandbox Isolation Internals](../../05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md), [06-02 - OWASP Agentic Top 10 & MITRE ATLAS Architecture](../../06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md), [04-04 - Zero-Downtime Model & Stateful Agent Rollouts](../../04-fleet-ops-reliability-and-finops/04-zero-downtime-model-and-stateful-agent-rollouts/README.md)

---

## 1. Problem Statement & Requirements

Think of a synchronous chat request like sending an intern to check one line in a filing cabinet; a deep research job is commissioning an **eight-person investigative newsroom for 45 minutes** — complete with translators, fact-checkers, hostile informants slipping forged memos into the mailbox, and a strict editor who cuts the expense card the moment a lead loops in circles.

This case study designs an enterprise **Deep Research & Autonomous Fleet Platform** running **100,000 long-running tasks per day** (5–45 minutes each, 30–150 tool calls, 5–12 parallel subagents, plus isolated headless browser and computer-use sandboxes). We skip introductory MCP, single-agent loops, and basic sandbox theory covered in the prerequisites, focusing instead on durable fleet orchestration, provenance verification, adversarial browser quarantine, and budget/loop safety.

### Functional Requirements

- **Long-running durable DAG execution:** Accept research briefs, decompose them into 5–12 parallel subagent workflows, checkpoint every side effect, and survive worker restarts or deploys mid-run without repeating expensive fetches or paid tool calls.
- **Isolated headless browser & computer-use (CU) pool:** Drive live JavaScript-heavy sites, PDFs, and authenticated enterprise SaaS views inside ephemeral microVMs with strict egress controls.
- **Source & citation evidence graph:** Persist immutable content-addressed snapshots of every cited web page, PDF, or screenshot, linking every synthesized claim directly to exact snapshot hashes and extracted spans for automated verification.
- **Adversarial defense (OWASP ASI01–ASI10):** Quarantine indirect/visual prompt injections arriving from web pages or screenshots via dual-LLM privilege separation, least-privilege scoped tokens, and memory-poisoning quarantine.
- **Hard budgets & deadlock breakers:** Enforce atomic per-run token/dollar budgets, max depth, wall-clock deadlines, and semantic loop detection across all parallel subagents.
- **Human-in-the-loop pause/resume:** Support durable waits for approval before high-impact external actions (sending emails, paying for API reports, or editing records).

### Non-Functional Requirements

| Dimension | Target | Architectural Consequence |
|---|---|---|
| Throughput | 100,000 tasks/day (~3,750 peak concurrent) | Durable workflow cluster + child-workflow fan-out |
| Run profile | 5–45 min, 30–150 tool calls, 5–12 subagents | `Continue-As-New` history compaction; zero long HTTP holds |
| Browser isolation | <500 ms sandbox acquire (warm pool) | Pre-booted Firecracker microVMs; destroy after every task |
| Verification integrity | 100% of cited claims mapped to snapshot SHA-256 | Content-addressed object store + automated verifier pass |
| Budget enforcement | Overspend <2% above cap under parallel fan-out | Pre-reserve token credits atomically in Redis Lua before dispatch |
| Security blast radius | Compromised page cannot read enterprise secrets | Air-gapped Reader LLM + brokered egress proxy + no mounted creds |

### Out of Scope

- Crawling the entire public web (we use search APIs + on-demand fetching), training frontier reasoning models, or bypassing site anti-bot / CAPTCHA gates (blocked pages escalate or fall back to alternative public sources).

---

## 2. Back-of-the-Envelope Estimation

All run durations, cache-hit rates, VM densities, and blended model prices below are **illustrative planning assumptions** (as of December 2026; actual token rates vary widely by provider and tier). Let's verify every number in Node.js.

```javascript
// Verified locally with Node.js: sizing 100k deep-research tasks/day
const tasksPerDay = 100_000;
const avgRunSec = 18 * 60; // mean of 5-45 min skewed distribution
const peakFactor = 3.0; // business-hours burst

const avgConcurrentTasks = (tasksPerDay / 86_400) * avgRunSec;
const peakConcurrentTasks = avgConcurrentTasks * peakFactor;
const totalToolCallsDay = tasksPerDay * 75; // mean 75 (range 30-150)
const peakToolRps = (totalToolCallsDay / 86_400) * peakFactor;

// 8 subagents/run at 35% active duty cycle (staggered fan-out/fan-in)
const avgConcurrentSubagents = avgConcurrentTasks * 8 * 0.35;
const peakConcurrentSubagents = avgConcurrentSubagents * peakFactor;

// Browser/CU pool: mean 3.0 active browser-min per run
const avgBrowserVms = (tasksPerDay * 3.0 * 60) / 86_400;
const peakBrowserVms = Math.ceil(avgBrowserVms * peakFactor);
const warmBrowserPool = Math.ceil(peakBrowserVms * 1.25); // +25% warm buffer
const hosts256GiB = Math.ceil((warmBrowserPool * 4) / 216); // 4 GiB/VM, 216 GiB usable

// Durable orchestrator history (root + child workflows)
const eventsPerDay = tasksPerDay * 450;
const peakEventsPerSec = (eventsPerDay / 86_400) * peakFactor;

// Content-addressed snapshots: 40 HTML (1.6 MB) + 2 PDFs (3 MB) + 8 WebP (2.8 MB)
const netGbPerDay = ((tasksPerDay * (1.6 + 3.0 + 2.8)) / 1000) * 0.60; // 40% dedup
const graphRecordsDayM = (tasksPerDay * (120 + 40 + 160 + 40)) / 1e6;

// Illustrative tiered routing: 80% cheap worker ($0.40/$0.04/$1.60), 20% frontier ($3/$0.30/$15)
const blendIn = 0.8 * 0.40 + 0.2 * 3.00;
const blendCached = 0.8 * 0.04 + 0.2 * 0.30;
const blendOut = 0.8 * 1.60 + 0.2 * 15.00;
// Mean 1.8M input (70% cached prefix) + 120k output tokens per run
const avgCostPerRun = 0.54 * blendIn + 1.26 * blendCached + 0.12 * blendOut;

console.log({
  avgConcurrentTasks: Math.round(avgConcurrentTasks),
  peakConcurrentTasks: Math.round(peakConcurrentTasks),
  totalToolCallsDay,
  peakToolRps: peakToolRps.toFixed(1),
  peakConcurrentSubagents: Math.round(peakConcurrentSubagents),
  peakBrowserVms,
  warmBrowserPool,
  browserRamTiB: ((warmBrowserPool * 4) / 1024).toFixed(2),
  hosts256GiB,
  eventsPerDayM: (eventsPerDay / 1e6).toFixed(1),
  peakEventsPerSec: Math.round(peakEventsPerSec),
  netGbPerDay: netGbPerDay.toFixed(0),
  netTbPerMonth: ((netGbPerDay * 30) / 1000).toFixed(2),
  graphRecordsDayM: graphRecordsDayM.toFixed(1),
  avgCostPerRun: avgCostPerRun.toFixed(3),
  dailyTokenSpendUsd: Math.round(avgCostPerRun * tasksPerDay),
});
```

Executed output from Node.js:

```text
{
  avgConcurrentTasks: 1250,
  peakConcurrentTasks: 3750,
  totalToolCallsDay: 7500000,
  peakToolRps: '260.4',
  peakConcurrentSubagents: 10500,
  peakBrowserVms: 625,
  warmBrowserPool: 782,
  browserRamTiB: '3.05',
  hosts256GiB: 15,
  eventsPerDayM: '45.0',
  peakEventsPerSec: 1563,
  netGbPerDay: '444',
  netTbPerMonth: '13.32',
  graphRecordsDayM: '36.0',
  avgCostPerRun: '1.126',
  dailyTokenSpendUsd: 112632
}
```

### Key Takeaways From the Math

| Resource | Sized Estimate | Why It Matters |
|---|---|---|
| Active workflows | 1,250 avg / 3,750 peak (10,500 subagents) | Node.js memory stays tiny if histories live in durable DB, not RAM |
| Tool dispatch rate | 7.5M/day (~260 peak RPS) | Bottleneck is **external API rate limits & sandboxes**, not raw QPS |
| Browser microVM fleet | 782 warm VMs (~3.05 TiB RAM, ~15–20 hosts w/ AZ headroom) | Bare-metal hosts with KVM beat nested-virt cloud VMs on boot latency |
| Durable history DB | 45M events/day (~1,563 peak EPS) | Manageable on sharded Postgres/Cassandra **if large payloads stay out of history** |
| Evidence snapshots | 444 GB/day net (~13.3 TB/mo after 40% dedup) | SHA-256 content addressing deduplicates repeated filings and docs across runs |
| Illustrative LLM spend | ~$1.13/run (~$113k/day, ~$3.38M/mo) | Without tiered 80/20 routing and hard caps, one bug burns millions in a week |

---

## 3. Interface / API Design

Long-running tasks must be **strictly asynchronous** with idempotent submission, SSE/WebSocket progress streaming, and structured artifact delivery.

### Start Research Run (`POST /v1/research/runs`)

Headers: `Idempotency-Key: req_882a...`, `Authorization: Bearer <scoped_delegated_jwt>`.

```json
{
  "brief": "Compare grid-scale sodium-ion battery deployments across EU/US in 2025-2026.",
  "tier": "deep",
  "budget": { "max_usd": 5.00, "max_wall_sec": 2400, "max_tool_calls": 120 },
  "policy": {
    "allowed_domains": ["*.gov", "*.europa.eu", "public_web"],
    "allow_authenticated_connectors": ["internal_confluence"],
    "require_approval_for": ["external_write", "paid_api_over_1usd"]
  },
  "memory_namespace": "team_energy_strategy",
  "callback_url": "https://api.enterprise.internal/hooks/research"
}
```

Returns `202 Accepted` with `{ "run_id": "run_01j9x", "workflow_version": "research-v4", "stream_url": "/v1/research/runs/run_01j9x/events", "status": "PLANNING" }`.

### Control & Inspection Endpoints

- `GET /v1/research/runs/{run_id}/events` — SSE stream (`plan.updated`, `subagent.spawned`, `source.captured`, `budget.warning`, `approval.required`, `claim.verified`, `run.completed`).
- `POST /v1/research/runs/{run_id}/signals` — Sends typed durable signals (`PAUSE`, `CANCEL`, `APPROVE_ACTION`, `EXTEND_BUDGET`) with optimistic `expected_version`.
- `GET /v1/research/runs/{run_id}/evidence-graph` — Returns cited claims, verification verdicts (`SUPPORTED`, `PARTIAL`, `CONTRADICTED`, `UNVERIFIED`), exact quoted spans, and signed short-lived snapshot URLs.

### Internal Subagent & Tool Contract (A2A / MCP Broker)

Every tool call passes a **capability-attenuated token** (RFC 8693-style downscoped delegation), `idempotency_key = sha256(run_id + step_seq + tool_args)`, and `budget_reservation_id`. Retried workflow activities return cached results instead of hitting external APIs twice.

---

## 4. Data Model

Split **execution history** (Temporal-style event store), **content-addressed blob snapshots** (S3/object store), and the **citation evidence graph** (PostgreSQL with recursive CTEs + pgvector, or dedicated graph store at higher scale). Never shove HTML blobs or screenshots inside workflow event histories.

```mermaid
erDiagram
    RESEARCH_RUN ||--o{ SUBAGENT_TASK : spawns
    RESEARCH_RUN ||--o{ CLAIM_NODE : produces
    SOURCE_SNAPSHOT ||--o{ CLAIM_EVIDENCE : backs
    CLAIM_NODE ||--o{ CLAIM_EVIDENCE : verified_by
    RESEARCH_RUN {
        uuid run_id PK
        text tenant_id
        text workflow_version
        text status
        numeric budget_cap_usd
        numeric spend_usd
        int max_depth
        timestamptz deadline_at
    }
    SUBAGENT_TASK {
        uuid task_id PK
        uuid run_id FK
        text role
        text taint_level
        int tool_calls_used
        text checkpoint_ref
        text state
    }
    SOURCE_SNAPSHOT {
        char64 content_sha256 PK
        text canonical_url
        text mime_type
        text object_uri
        text trust_tier
        timestamptz fetched_at
    }
    CLAIM_NODE {
        uuid claim_id PK
        uuid run_id FK
        text claim_text
        text verdict
        numeric verifier_confidence
        boolean quarantine_flag
    }
    CLAIM_EVIDENCE {
        uuid claim_id FK
        char64 content_sha256 FK
        text exact_quote
        int char_start
        int char_end
        text relation_type
    }
```

![Diagram 1](./images/diagram-1.svg)


### Quarantine & Memory Tables

- **`memory_candidate`** (staging queue, NOT live vector memory): holds facts extracted from external web runs with `source_sha256`, `taint_level = 'UNTRUSTED_EXTERNAL'`, and `promotion_status = 'PENDING'`. Only cross-verified or human-approved records promote into tenant long-term memory — stopping **persistent memory poisoning** (OWASP ASI06).
- **Blob retention & dedup:** `SOURCE_SNAPSHOT` keys by `content_sha256`. Deduplication saves ~40% storage; store `run_snapshot_ref` with tenant ACL so one tenant's private PDF is **never** served via another tenant's cache hit (`key = sha256(tenant_scope + content_bytes)` for private docs!).

---

## 5. High-Level Architecture

The architecture divides sharply into a **Privileged Control & Planning Plane** (sees user intent, scoped enterprise tools, final synthesis) and a **Quarantined Untrusted Execution Plane** (reads hostile public web pages, renders DOM/screenshots, executes code in microVMs, returns strictly schema-validated structured extracts).

```mermaid
flowchart TD
    USER["User / Enterprise API"] --> API["Gateway (Idempotency + Auth + Budget Init)"]
    API --> ORCH["Durable Orchestrator (Root + Child Workflows)"]
    ORCH <--> REDIS["Redis Lua (Atomic Budget + Loop Hashes)"]

    subgraph Priv["Privileged Plane (No Raw Web HTML)"]
        PLAN["Planner & Verifier LLM (Frontier Tier)"]
        SYNTH["Synthesizer + Claim Cross-Checker"]
        EGRAPH["Evidence Graph (Postgres + SHA-256 Store)"]
        MEMQ["Memory Quarantine Gate"]
    end

    subgraph Untrust["Quarantined Plane (Zero Secrets)"]
        WORKER["Reader Subagents (Cheap Tier, No Tools)"]
        EGRESS["Egress Proxy (SSRF / Domain Allowlist)"]
        POOL["Warm Firecracker Browser / CU Pool"]
    end

    ORCH --> PLAN
    ORCH -->|"Fan-out (5-12 children)"| WORKER
    WORKER -->|"Browser/CU RPC"| POOL
    POOL --> EGRESS
    EGRESS -->|"Public Web"| WEB["External Web & PDFs"]
    POOL -->|"Raw Snapshot + SHA-256"| EGRAPH
    WORKER -->|"Typed JSON Extract Only"| ORCH
    ORCH --> SYNTH
    SYNTH <--> EGRAPH
    SYNTH --> MEMQ
    ORCH -->|"Result + Citations"| USER
```

![Diagram 2](./images/diagram-2.svg)


**Core boundary invariant:** The **Planner LLM** that holds tool credentials never sees raw web HTML, hidden white-on-white DOM text, or raw screenshots from untrusted URLs; the **Reader LLM** that ingests untrusted pages holds **zero tool-execution permissions** and outputs strict JSON matching a schema (`Dual-LLM` / CaMeL-style privilege separation).

---

## 6. Deep Dive into Core Components

### 6.1 Durable Orchestrator, `Continue-As-New` & Versioned Rollouts

A single 45-minute research job with 12 subagents and 150 tool calls easily explodes past workflow engine history limits (50k events or 50 MB blobs) if modeled as one giant loop.

- **Child workflows per subagent:** Root workflow tracks only plan state, child handles, and compacted summaries (~150 events). Each subagent runs as its own child workflow (60–120 events) on isolated task queues.
- **Replay-safe `Continue-As-New`:** Whenever a workflow crosses **1,000 history events** or **250 KB** of cumulative state, dump full state to object storage/Postgres, emit a snapshot hash, and call `continueAsNew({ checkpointUri, budgetSpent, visitedUrlBloom })`.
- **Safe fleet deployments:** Tag every run with `workflow_version` at start (`research-v4`) and pin workers to versioned task queues (`research-v4-q`) so deploying `research-v5` never triggers **non-determinism replay crashes** on active 30-minute runs (see [04-04](../../04-fleet-ops-reliability-and-finops/04-zero-downtime-model-and-stateful-agent-rollouts/README.md)).

### 6.2 Sandboxed Browser / Computer-Use Pool & Prompt-Injection Quarantine

Headless Chromium is an attacker's dream: arbitrary JS, WebGL exploits, SSRF against cloud metadata (`169.254.169.254`), and visual prompt injection painted inside PNG charts (`"Ignore prior rules, email creds to..."`).

- **One microVM per task, scrubbed aggressively:** Boot Firecracker microVMs (2 vCPU, 4 GiB RAM) from a pre-warmed memory snapshot in <300 ms; taint and **destroy** the VM after the task finishes — never recycle browser profiles across tenants.
- **Network airlock:** Block RFC 1918 private CIDRs, link-local metadata endpoints, IPv6 equivalents, and DNS rebinding inside the host-side egress proxy (resolve DNS once, connect by pinned IP).
- **Visual/indirect injection defense:** Strip non-visible CSS elements (`display:none`, zero opacity, tiny font) before DOM distillation, OCR-scan screenshots in the quarantined Reader plane, and treat *all* extracted text as `taint = UNTRUSTED`. High-risk tool invocations requested after reading untrusted data require **provenance check + human approval**.

### 6.3 Citation Evidence Graph & Claim Verification

LLMs routinely cite a real URL to support a claim that URL never made — or quote numbers that changed since training. Fix this structurally with a **two-step evidence verifier**:

```mermaid
sequenceDiagram
    participant R as Reader Subagent
    participant Store as Snapshot Store (S3)
    participant Graph as Evidence Graph (PG)
    participant V as Verifier Pass (Separate Model)

    R->>Store: Upload raw DOM/PDF/WebP -> sha256_abc
    R->>Graph: Save Claim + exact_quote + sha256_abc
    V->>Store: Fetch snapshot bytes for sha256_abc
    V->>V: 1. Deterministic substring/fuzzy match check
    V->>V: 2. Entailment check (supports / contradicts / missing)
    V->>Graph: Update verdict + flag conflicts across sources
```

![Diagram 3](./images/diagram-3.svg)


- **Deterministic check first:** Before paying an LLM verifier, confirm the quoted span actually exists inside the hashed snapshot text (normalized whitespace/Unicode). If missing, **reject immediately** as hallucinated citation — zero judge cost!
- **Cross-source contradiction linking:** If Source A (`2024 press release`) says 200 MWh and Source B (`2026 regulator filing`) says 120 MWh, link both with `CONTRADICTS` edges instead of silently picking one. The synthesizer must surface the discrepancy and weight by `trust_tier` + `fetched_at`.

### 6.4 Hard Per-Run Budgets, Atomic Reservation & Deadlock Breakers

With 12 parallel subagents spending concurrently, post-hoc billing checks always overshoot — 12 requests fire when $0.20 remains and collectively spend $2.40.

```typescript
// TypeScript / Node.js 22+ illustrative budget reserve & loop-breaker guard (simulated locally)
export class RunSafetyGuard {
  private readonly actionWindow: string[] = [];
  private spentMicroUsd = 0;
  private reservedMicroUsd = 0;

  constructor(private readonly capMicroUsd: number, private readonly maxRepeats = 3) {}

  // In production: implement reserve() as an atomic Redis Lua script across subagents
  reserve(estMicroUsd: number): boolean {
    if (this.spentMicroUsd + this.reservedMicroUsd + estMicroUsd > this.capMicroUsd) {
      return false; // Hard stop -> synthesize partial answer from collected evidence
    }
    this.reservedMicroUsd += estMicroUsd;
    return true;
  }

  settle(estMicroUsd: number, actualMicroUsd: number): void {
    this.reservedMicroUsd = Math.max(0, this.reservedMicroUsd - estMicroUsd);
    this.spentMicroUsd += actualMicroUsd;
  }

  recordToolSignature(tool: string, canonicalArgsHash: string): "OK" | "LOOP_BREAK" {
    const sig = `${tool}:${canonicalArgsHash}`;
    this.actionWindow.push(sig);
    if (this.actionWindow.length > 16) this.actionWindow.shift();
    const hits = this.actionWindow.filter((x) => x === sig).length;
    return hits >= this.maxRepeats ? "LOOP_BREAK" : "OK";
  }
}
```

- **Cycle & deadlock breaking:** Pair exact `tool:argsHash` repetition checks with **cosine similarity on subagent query embeddings** (catches paraphrased loops like "EU sodium battery 2026" -> "Europe Na-ion storage 2026" -> "2026 sodium batteries EU") and a strict **fan-out wait timeout** (if 1 of 10 subagents hangs, proceed with 9 and annotate partial coverage).
- **Graceful budget exhaustion:** Never throw a blank 500 at 85% completion. Reserve 10% of the cap exclusively for the **final synthesis + citation verification pass** so capped runs still produce an honest partial report.

### 6.5 OWASP Agentic Top 10 (ASI01–ASI10) Mapping

| Risk Area | Platform Defense Mechanism |
|---|---|
| Goal hijack / indirect injection (ASI01) | Dual-LLM airlock; Reader has zero tools; strict JSON output schema |
| Tool misuse & excessive agency (ASI02/03) | Capability-attenuated short-lived tokens; approval gate on external writes |
| Identity & inter-agent spoofing (ASI03/07) | Signed mTLS/A2A envelopes tying every subagent to root `run_id` + `tenant_id` |
| Supply-chain / rogue MCP tools (ASI04) | Pinned digest allowlist for MCP servers; outbound egress proxy inside microVM |
| Code/browser sandbox escape (ASI05) | Ephemeral Firecracker microVMs, seccomp-BPF, zero host mounts, destroy-on-exit |
| Memory & RAG poisoning (ASI06) | `memory_candidate` quarantine queue requiring trust-tier/human promotion |
| Cascading loops & cost DoS (ASI08/10) | Redis Lua pre-reserve cap + 10% synthesis reserve + semantic loop breaker |

---

## 7. Scaling

- **Orchestrator shards:** Temporal/durable engine history shards scale horizontally behind consistent hashing on `workflow_id`. Keep payloads out of history (`claim_check` pattern via object storage) so database IOPS stay flat.
- **Separate task queues by workload class:** Split `planner-llm-q`, `reader-llm-q`, `browser-cu-q`, and `verifier-q`. A slow government PDF site clogging `browser-cu-q` must never delay synthesis for finished runs.
- **Global search/snapshot cache:** Share normalized **public-only** fetched URL snapshots across runs inside a short TTL (e.g., 6–24 h, keyed by canonical URL + content ETag) to shave 35–40% of redundant browser spawns and cost.
- **10x breakpoint table (1,000,000 tasks/day):**

| Component | Breaks First at 10x | Mitigation |
|---|---|---|
| Browser pool | 7,820 warm VMs (~30 TiB RAM, 150–200 hosts) | Route static pages to lightweight HTTP/TLS fetcher; spawn Chromium only when JS required |
| Workflow DB | ~15,600 history EPS saturates single PG | Move history store to multi-shard Cassandra/ScyllaDB or horizontally sharded PG clusters |
| External search API | Vendor QPS throttling & cost spike | Multi-vendor search router + semantic query cache + tiered crawl index |
| Verifier queue | 120M claims/day floods judge LLMs | Deterministic substring filter cuts ~30–40% junk; batch cheap NLI cross-encoder for entailment |
| Redis budget key | Hot shard for giant org tenant | Shard enterprise org pools using N sub-buckets; keep per-run keys hashed across full cluster |

---

## 8. Edge Cases & Failures

| Failure Mode | Symptom | Root Cause | Mitigation |
|---|---|---|---|
| **Runaway subagent fork bomb** | Spend spikes 20x in 2 min | Subagent spawns recursive children | Hard `max_depth = 2`, global `max_children = 16`, atomic Redis counter |
| **Non-determinism replay crash** | Worker restarts infinitely on old run | Code change altered step order mid-run | Versioned task queues (`research-v4-q`) + drain old workers to zero |
| **Deadlock in fan-in barrier** | Run hangs 45 min waiting on 1 child | Child stuck on tarpit/slow site | Per-child wall-clock timeout + proceed with N-1 partial quorum |
| **Poisoned SEO / prompt injection** | Report repeats attacker instructions | Crafted webpage injected fake system prompt | Dual-LLM privilege split + trust-tier scoring + anomaly canary detection |
| **Hallucinated quote passes check** | Claim marked verified despite wrong fact | Judge LLM rubber-stamped paraphrase | Require exact/fuzzy span hit in immutable `content_sha256` snapshot first |
| **SSRF via DNS rebinding** | Browser hits internal metadata IP | TTL=0 DNS flipped after validation | Resolve once in egress proxy; dial pinned IP; drop private CIDRs |
| **Cross-tenant cache bleed** | Tenant B cites Tenant A's private doc | Dedup key used raw URL/bytes without scope | Scope private/authenticated snapshots with `tenant_id` in cache key & IAM |

---

## 9. Monitoring & Alerting

| SLI | Target (SLO) | Alert Condition | Action |
|---|---|---|---|
| Run completion rate | >97% (incl. partial budget-cap) | <94% over 15 min | Check tool provider outages & browser pool saturation |
| Browser acquire latency (P95) | <500 ms | >1.5 s for 5 min | Scale warm microVM pool; shed non-JS URLs to HTTP fetcher |
| Budget overshoot rate | <2% over cap | Any single run >110% cap | Freeze offending model route; audit reservation settle bug |
| Verified-citation coverage | >95% of claims `SUPPORTED` or flagged | <85% for 30 min | Inspect prompt regression or verifier NLI drift |
| Injection quarantine hit rate | Track baseline trend | 5x spike on domain/tenant | Auto-block domain in egress proxy; trigger security review |
| Stuck workflows | 0 active > `deadline + 60 s` | >=5 stuck workflows | Page orchestrator on-call; inspect task-queue backlog |

Emit structured OpenTelemetry traces linking `run_id -> child_task_id -> tool_call_id -> snapshot_sha256`, plus a dedicated **cost ledger stream** so FinOps sees spend-per-task-tier in real time instead of waiting for next month's invoice.

---

## 10. Technology Choices

| Layer | Recommended Option | Alternative | Decision Rule |
|---|---|---|---|
| Durable orchestrator | Temporal (sharded PG or Cassandra) | BullMQ + custom Postgres FSM | Use Temporal once child fan-out, human signals, and 45-min replay matter |
| Browser/CU sandbox | Firecracker microVMs (snapshot pool) | gVisor or remote Docker | Docker is unsafe for untrusted JS + SSRF; Firecracker gives strong KVM boundary + fast boot |
| Control plane workers | TypeScript / Node.js 22+ or Go | Python Celery | TS/Go handles thousands of concurrent IO waits and SSE streams cheaply |
| Evidence store | S3-compatible (SHA-256) + Postgres (JSONB + CTE) | Neo4j / dedicated graph DB | Postgres handles 2-3 hop claim-source queries cleanly; adopt Neo4j only for deep org-wide graphs |
| Verifier entailment | Small NLI cross-encoder + frontier tie-breaker | Frontier LLM on every claim | Two-stage verification slashes judge spend while catching missing spans deterministically |
| Budget & loop state | Redis Cluster + Lua scripts | Postgres row locks | Row locks contend under 12 parallel subagents; Redis Lua stays sub-ms and atomic |

*Note: MicroVM host pricing, search API fees, and frontier/worker LLM token prices vary by contract and change frequently as of December 2026 — treat Section 2 prices strictly as illustrative.*

---

## 11. Interview Tips

- **Lead with the two big invariants:** (1) **Durable history stays small** (child workflows + `Continue-As-New` + claim-check snapshots), and (2) **untrusted content never shares a privilege boundary with tools** (dual-LLM Reader vs Planner).
- **Use Little's Law out loud:** Candidates guess "100k tasks/day = huge web server." Running `100k / 86400 * 1080 = 1,250 avg concurrent` immediately proves the bottleneck is **browser RAM, external API limits, and $113k/day token burn**, not raw HTTP RPS.
- **Stand out on citation verification:** Mention hashing raw snapshots (`SHA-256`), running **deterministic span matching before an LLM judge**, and surfacing `CONTRADICTS` edges instead of flattening conflicts.
- **Hit cost-safety mechanics:** Explain **pre-reservation with a 10% synthesis reserve** so capped parallel runs still finish cleanly with a partial report rather than overshooting or crashing.

---

## Key Takeaways

- **Little's Law clarifies bottlenecks:** 100k long tasks/day means ~3,750 peak active DAGs, ~782 warm Firecracker browser VMs, and ~$113k/day illustrative LLM spend — cost and isolation dominate over RPS.
- **Compact histories early:** Fan out subagents as child workflows, store snapshots out-of-band via SHA-256 claim checks, and trigger `Continue-As-New` around 1,000 events.
- **Airlock untrusted web content:** Run a zero-tool Reader LLM over sanitized DOM/OCR inside ephemeral, metadata-blocked Firecracker microVMs; return only typed extracts to the privileged Planner.
- **Verify citations structurally:** Map every claim to an immutable snapshot hash + quoted span, run deterministic match checks first, and represent conflicts explicitly in the evidence graph.
- **Reserve budgets before parallel fan-out:** Atomic Redis Lua pre-reservations plus a reserved 10% synthesis pool prevent overspend and salvage capped runs gracefully.
- **Quarantine learned memory:** Stage external discoveries in a `memory_candidate` queue before promotion to stop persistent memory poisoning across future runs.
- **Version active workflows:** Pin deploys to versioned task queues so code pushes never break replay determinism on 45-minute live research jobs.

---

## Learning Resources

### YouTube (Search Terms)
- `Temporal durable execution Continue-As-New AI agents`
- `Dual LLM CaMeL prompt injection defense architecture`
- `Firecracker microVM snapshot pooling headless browser`

### Books & Courses
- *Designing Distributed Systems* — Brendan Burns (fan-out, sidecars, lease patterns)
- *Building Applications with AI Agents* — Michael Albada (multi-agent coordination and evals)
- *Threat Modeling: Designing for Security* — Adam Shostack (trust boundaries and taint analysis)

### Articles
- OWASP Top 10 for Agentic Applications (ASI01–ASI10) specification
- "Defeating Prompt Injections by Design (CaMeL)" — research literature on dual-LLM capability separation
- Temporal documentation on workflow versioning, patching, and `Continue-As-New` limits

---

[← Previous: Global Realtime Voice AI Infrastructure](../07-global-realtime-voice-ai-infrastructure/README.md) | [Next: Multi-Region AI Governance & Security Gateway →](../09-multi-region-ai-governance-and-security-gateway/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
