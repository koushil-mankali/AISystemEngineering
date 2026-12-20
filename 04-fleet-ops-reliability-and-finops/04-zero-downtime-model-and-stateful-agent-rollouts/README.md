# Zero-Downtime Model & Stateful Agent Rollouts

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [03 - Multi-Tenant Metering, Fairness & AI FinOps](../03-multi-tenant-metering-fairness-and-ai-finops/README.md), [Prompt and Model Versioning](../../../AIEngineering/07-production/06-prompt-and-model-versioning/README.md), [Deploying AI Apps](../../../AIEngineering/07-production/07-deploying-ai-apps/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Design **shadow / dark-launch mirroring** and **canary / interleaving rollouts** with automated eval-gate rollbacks — without triggering duplicate side effects from tool calls.
- Bundle coupled AI artifacts (**model weights, tokenizer, chat template, system prompt, tool schemas, quantization config, and LoRA adapter**) into an **immutable release manifest** to prevent silent skew.
- Execute **zero-downtime embedding and vector-index rollouts** via dual-write, backfill, parity checks, and atomic alias flip.
- Safely migrate **durable stateful agent checkpoints** paused for days on human-in-the-loop (HITL) approvals using **version pinning** vs **schema upcasters** and clean worker draining.

---

## Introduction

Deploying a stateless web API is like swapping a bridge tollbooth while cars cruise past: old booth closes, new booth opens, nobody remembers what car went through ten minutes ago. Deploying an AI agent platform is like swapping the engines, fuel recipe, road signs, *and* passenger manifests on an airplane while half the fleet is mid-flight and 400 planes are parked on a taxiway waiting for air-traffic approval for three days.

You cannot use plain blue-green Kubernetes rollouts when model weights depend on exact chat templates, vector indexes depend on matching embedding spaces, and paused workflows wake up expecting last Tuesday's tool schemas. Coordinating those moving pieces safely is **zero-downtime model and stateful agent rollout engineering**. *(For basic prompt/model tagging and CI deploys, see [Prompt and Model Versioning](../../../AIEngineering/07-production/06-prompt-and-model-versioning/README.md) and [Deploying AI Apps](../../../AIEngineering/07-production/07-deploying-ai-apps/README.md).)*

---

## The Problem It Solves

Standard web rollout habits break silently when applied to probabilistic, stateful AI stacks:

- **Silent artifact skew:** Deploying a new system prompt + updated tool schema against an old model replica (or upgrading a tokenizer/chat template mid-rollout) breaks structured JSON calling and spikes hallucinated arguments — with zero HTTP 500s!
- **Double side-effect disasters in shadow testing:** Mirroring live agent traffic to a dark-launch candidate executes `refund_order` or `send_email` *twice* unless side-effecting tools are stubbed or gated.
- **Mixed-embedding corruption:** Writing new `v2` embeddings directly into a `v1` HNSW vector index destroys cosine geometry overnight — queries return random garbage with HTTP 200.
- **Orphaned HITL agent checkpoints:** An approval workflow pauses for 4 days waiting on a manager click. When it resumes after Friday's deploy removed `tool_v1` or reshaped the workflow state JSON, the resumed worker crashes irreparably.
- **Blind rollback:** Rolling back a bad model deploy by flipping an image tag doesn't revert bad writes already committed to vector indexes or mutated durable agent states.

---

## Core Concepts

### Shadow Mirroring, Canary, and Interleaving Rollouts

Move high-risk model/agent changes through three progressively real stages before reaching 100% traffic:

| Stage | Traffic Exposure | Side Effects | Primary Signal | Auto-Rollback Gate |
|---|---|---|---|---|
| **Shadow / Dark Launch** | 100% async copy (user never sees candidate) | **Blocked / Mocked** (read-only tools only; write tools recorded as dry-run intents!) | Output diff, JSON validity, tool-call agreement, TTFT/ITL, token cost | Shadow pass stops promotion if regression exceeds threshold |
| **Canary** | 1% → 5% → 25% sticky by `tenant_id` / `session_id` | Live (monitored) | Error rate, tool failure rate, human thumbs-down, cost/task, latency | Automated revert `< 60 s` on burn-rate / eval-gate breach |
| **Interleaving / A-B** | Split cohorts or side-by-side tie-break on low-risk UI | Live | Business conversion, escalation rate, task resolution | Statistical guardrails (minimum sample size before decision) |

```mermaid
flowchart LR
    T["Live User Traffic"] --> GW["AI Gateway Router"]
    GW -- "Primary (sync response)" --> P["Stable Release N"]
    GW -- "Async Mirror (no user wait)" --> S["Shadow Release N+1"]
    S --> Mock["Read-Only Tools / Stubbed Writes"]
    S --> Eval["Async Diff + LLM-Judge + Cost + Schema Gate"]
    Eval -- "Pass" --> Can["Canary 5% Sticky by Session"]
    Eval -- "Fail" --> Stop["Block Promotion"]
```

![Diagram 1](./images/diagram-1.svg)


Critical rule: **Always make canary stickiness session-scoped** (hash `conversation_id` or `workflow_id`). Mid-conversation switching between Release N and Release N+1 poisons prompt caches, flips tone awkwardly, and mixes tool-call formats.

### Immutable Release Manifests (Skew-Free Upgrades)

An LLM service is never just a container image tag. Treat every deployable unit as an **immutable, content-addressed Release Manifest** tying together all seven coupled artifacts by digest:

1. **Model weights digest** (exact checkpoint SHA, never mutable `latest`)
2. **Tokenizer digest** (vocab + special tokens)
3. **Chat template digest** (exact `<|im_start|>` / tool-role formatting)
4. **System prompt / policy bundle digest**
5. **Tool JSON schema bundle digest**
6. **Quantization / serving config** (e.g. `fp8-e4m3-kv8`, RoPE scaling, speculative draft ID)
7. **LoRA adapter digest** (must match base weights exact digest!)

The inference gateway checks the manifest hash on handshake and refuses to route traffic or serve a checkpoint if **any** coupled digest drifts. Think of it like **lockfiles (`package-lock.json`) + Docker digests for probabilistic pipelines**.

```mermaid
flowchart LR
    W["Weights SHA"] --> M["Immutable Release Manifest"]
    Tok["Tokenizer SHA"] --> M
    CT["Chat Template SHA"] --> M
    SP["System Prompt SHA"] --> M
    TS["Tool Schemas SHA"] --> M
    Q["Quant Config"] --> M
    L["LoRA Adapter SHA"] --> M
    M --> Gate["Gateway Compatibility Check"]
```

![Diagram 2](./images/diagram-2.svg)


### Zero-Downtime Embedding & Vector-Index Rollouts

Changing embedding models (or chunking strategy) changes the vector space — you can never overwrite in place. Run the **expand-and-contract dual-write pattern** familiar from zero-downtime Postgres column migrations:

```mermaid
stateDiagram-v2
    [*] --> ReadV1: Serve queries from alias "docs_live" -> index_v1
    ReadV1 --> DualWrite: Create index_v2, enable dual-write (v1 + v2)
    DualWrite --> Backfill: Throttle backfill historical docs to index_v2
    Backfill --> ParityEval: Shadow queries on v2 (recall@k + latency check)
    ParityEval --> AliasFlip: Atomic alias flip "docs_live" -> index_v2
    AliasFlip --> Soak: Keep dual-write to v1 for instant rollback (24-72h)
    Soak --> Contract: Stop v1 writes, drop index_v1
    Contract --> [*]
```

![Diagram 3](./images/diagram-3.svg)


Watch the **CDC gap** during backfill: record a high-water mark (Kafka offset or Postgres LSN) *before* starting the backfill, write live deltas through the dual-write path **idempotently by `(doc_id, updated_at)`**, and confirm document counts + sampled cosine retrieval parity before flipping the read alias atomically.

### Durable Stateful Agent Checkpoint Migrations

Long-running agents (Temporal, DBOS, LangGraph checkpoints in Postgres, BullMQ workflows) pause for **hours or days** waiting on HITL approvals, webhooks, or scheduled retries. You have **three complementary strategies** when deploying `v2` workflow code over live `v1` checkpoints:

| Strategy | How It Works | Best For | Trade-off |
|---|---|---|---|
| **Worker Version Pinning** | Each run stamps `release_id` at start; `v1` workers stay alive draining old runs while `v2` workers take new runs | Risky control-flow rewrites, mid-tool-call runs | Paying extra worker pools until longest HITL run expires (set TTL!) |
| **Pure Schema Upcasters** | Pure deterministic transform `v1 -> v2 -> v3` runs when hydrating a paused checkpoint | Additive fields, renamed keys, safe resting states (`waiting_hitl`) | Cannot undo already-executed side effects or broken tool contracts |
| **Replay Patching (`patched()`)** | Deterministic branching inside workflow code (Temporal-style) executing old path for old histories, new path for new | Moderate DAG edits without standing up parallel fleets | Accumulates branching tech debt — prune once old runs finish |

Never mutate an in-flight checkpoint row in place during migration: write the upcasted snapshot under the new schema version *inside a transaction* (or lazily on read) with an optimistic concurrency lock (`version` / fencing token).

---

## How It Works (Step by Step)

Trace a zero-downtime upgrade from `rel-v1` to `rel-v2` across a live agent + RAG fleet:

1. **Build immutable manifest:** CI hashes weights, tokenizer, chat template, system prompt, tool schemas, quant config, and LoRA into `rel-v2.json` and stores it in your registry/DB.
2. **Pre-warm candidate pool:** Stand up `rel-v2` serving pods + `v2` agent workers (separate service/task-queue name) so `rel-v1` remains completely untouched.
3. **Dual-write index (if embeddings changed):** Enable async dual-write into `index_v2`, backfill historical docs idempotently, and validate recall/latency shadow metrics.
4. **Shadow mirror (`dry-run` tools):** Gateway mirrors 10–100% of read-safe prompts asynchronously to `rel-v2`; write tools return recorded stub responses or log proposed args for diffing (zero real side effects!).
5. **Eval gate check:** Automated scorer compares JSON schema validity, tool-arg F1/agreement, hallucination judge score, P95 TTFT, and token cost. Fail → halt before touching a single real user!
6. **Sticky canary ramp:** Ramp 1% → 5% → 25% → 100% *new sessions only* onto `rel-v2` (and flip `docs_live` alias if RAG changed).
7. **Drain or upcast old HITL runs:** Paused `waiting_hitl` checkpoints safely upcast `v1 -> v2` on wake; dangerous `mid_tool` runs stay pinned to `v1` workers until completion (reaped after TTL).

---

## Hands-On Example

Let's run `ch04-manifest-upcaster.ts` directly with Node.js (`v22.18+ / v24+ / v26+` native erasable TypeScript stripping — zero build step!). It validates a **coupled Release Manifest** for skew and routes **durable HITL checkpoints** between safe upcasting and worker pinning.

```ts
// ch04-manifest-upcaster.ts — Runnable directly with `node ch04-manifest-upcaster.ts`.
import { createHash } from "node:crypto";

interface ReleaseManifest {
  releaseId: string;
  weightsDigest: string;
  tokenizerDigest: string;
  chatTemplateDigest: string;
  toolSchemaDigest: string;
  quantConfig: string;
  loraDigest: string | null;
}

const digest = (s: string): string =>
  "sha256:" + createHash("sha256").update(s).digest("hex").slice(0, 12);

const makeManifest = (releaseId: string, toolVer: string, lora: string | null): ReleaseManifest => ({
  releaseId,
  weightsDigest: digest("qwen-style-70b-v2.1"),
  tokenizerDigest: digest("tok-bpe-152k-v2"),
  chatTemplateDigest: digest("chatml-tools-v3"),
  toolSchemaDigest: digest(`tools-${toolVer}`),
  quantConfig: "fp8-e4m3-kv8",
  loraDigest: lora ? digest(lora) : null,
});

function verifyCompatibility(expected: ReleaseManifest, live: ReleaseManifest): string[] {
  const diffs: string[] = [];
  for (const key of Object.keys(expected) as (keyof ReleaseManifest)[]) {
    if (key !== "releaseId" && expected[key] !== live[key]) {
      diffs.push(`${key}: expected ${expected[key]} got ${live[key]}`);
    }
  }
  return diffs;
}

type Checkpoint =
  | { schemaVersion: 1; runId: string; status: "waiting_hitl" | "mid_tool"; prompt: string }
  | { schemaVersion: 2; runId: string; status: "waiting_hitl" | "mid_tool"; prompt: string; releaseId: string }
  | { schemaVersion: 3; runId: string; status: "waiting_hitl" | "mid_tool"; prompt: string; releaseId: string; toolCallId: string | null };

function upcastToV3(cp: Checkpoint, pinnedFallbackRelease: string): { action: string; cp: Checkpoint } {
  if (cp.status === "mid_tool" && cp.schemaVersion < 3) {
    // Never rewrite in-flight side-effecting tool state mid-flight: pin worker.
    return { action: `PIN_TO_V${cp.schemaVersion}_WORKER`, cp };
  }
  let cur: Checkpoint = cp;
  if (cur.schemaVersion === 1) {
    cur = { ...cur, schemaVersion: 2, releaseId: pinnedFallbackRelease };
  }
  if (cur.schemaVersion === 2) {
    cur = { ...cur, schemaVersion: 3, toolCallId: null };
  }
  return { action: "UPCASTED_TO_V3", cp: cur };
}

const prod = makeManifest("rel-2026-12-01", "v4", "support-lora-v7");
const skewed = makeManifest("rel-2026-12-02", "v5", "support-lora-v7");
console.log("Skew check (prod vs skewed):", verifyCompatibility(prod, skewed));

const checkpoints: Checkpoint[] = [
  { schemaVersion: 1, runId: "run-hitl-91", status: "waiting_hitl", prompt: "Refund order #44" },
  { schemaVersion: 2, runId: "run-tool-12", status: "mid_tool", prompt: "Charge card", releaseId: "rel-2026-11-20" },
];
for (const cp of checkpoints) {
  const res = upcastToV3(cp, "rel-2026-11-15");
  console.log(cp.runId, "->", res.action, JSON.stringify(res.cp));
}
```

Verified output (`node ch04-manifest-upcaster.ts`):

```text
Skew check (prod vs skewed): [
  'toolSchemaDigest: expected sha256:795b6b6b9c42 got sha256:45ac3c3b6f69'
]
run-hitl-91 -> UPCASTED_TO_V3 {"schemaVersion":3,"runId":"run-hitl-91","status":"waiting_hitl","prompt":"Refund order #44","releaseId":"rel-2026-11-15","toolCallId":null}
run-tool-12 -> PIN_TO_V2_WORKER {"schemaVersion":2,"runId":"run-tool-12","status":"mid_tool","prompt":"Charge card","releaseId":"rel-2026-11-20"}
```

What this demonstrates:

- Even when `weightsDigest`, `tokenizerDigest`, and `loraDigest` match, `verifyCompatibility` catches the `toolSchemaDigest` drift before a single canary request hits a mismatched replica.
- `run-hitl-91` sits safely at rest (`waiting_hitl`), so pure sequential upcasters lift it `v1 → v2 → v3` deterministically with zero worker pool overhead.
- `run-tool-12` sits `mid_tool` on a payment call, so the dispatcher **pins it to the draining v2 worker** instead of guessing how to transform an in-flight side effect.

---

## Real-World Examples / In Practice

| Tool / Pattern | Category | Why It Works |
|---|---|---|
| **Temporal Worker Versioning** | Durable agent orchestration | Pins in-flight workflow histories cleanly to compatible worker Build IDs |
| **Qdrant / OpenSearch / Elasticsearch Aliases** | Vector index swaps | Atomic read-alias pointer swap (`docs_live`) with instant rollback to `index_v1` |
| **Envoy / Argo Rollouts** | Shadow + Canary traffic | Native mirror header injection (`x-shadow: true`) + Prometheus metric auto-rollback |
| **vLLM Dynamic Multi-LoRA** | Adapter hot-loading | Swap/canary per-tenant LoRA digests on shared base weights without full GPU reboot |
| **Event-Sourcing Upcasters** | Schema evolution | Pure chained converters (`v1→v2→v3`) keeping stored checkpoints immutable |

**Important nuance:** Shadow traffic **doubles your GPU/API bill** during the evaluation window! Always sample shadow traffic (e.g., 5–10% stratified across intents and prompt lengths) instead of mirroring 100% blindly onto expensive flagship GPUs — and set a hard token cap on shadow mirrors.

### Practical meaning for Node.js backend engineers

Here is the minimal **side-effect firewall** middleware your Node.js tool-executor runs so shadow-mirrored requests can *never* mutate databases, charge cards, or email customers:

```ts
// Shadow tool-execution guard inside Node.js agent runtime.
export async function executeTool(
  ctx: { isShadow: boolean; traceId: string },
  tool: { name: string; sideEffect: "read" | "write"; run: (args: unknown) => Promise<unknown> },
  args: unknown,
  recordDryRun: (entry: object) => Promise<void>,
) {
  if (ctx.isShadow && tool.sideEffect === "write") {
    await recordDryRun({ traceId: ctx.traceId, tool: tool.name, args });
    return { status: "SHADOW_DRY_RUN", message: "Write simulated; no mutation performed." };
  }
  return tool.run(args); // Read-only tools execute normally (against read replicas!)
}
```

- Enforce `sideEffect: "read" | "write"` as a **required compile-time property** on every registered tool (defaulting unknown tools to `"write"` so shadows fail safe!).
- Notice shadow reads should hit **read replicas** or rate-limited caches so dark launches cannot overload primary Postgres pools.
- Log the recorded `dry-run` intents and diff them against the primary run's actual tool calls (`tool_name`, normalized JSON args) — that is your highest-signal regression check before canarying!

---

## Trade-offs and When NOT to Use It

| Practice | Benefit | Cost / Trade-off | When NOT to Use |
|---|---|---|---|
| **Full shadow mirroring** | Real production prompt distribution, zero user risk | Extra GPU/API spend; needs side-effect firewall | Low-traffic internal tools where golden eval sets suffice |
| **Immutable 7-digest manifests** | Kills silent skew bugs completely | Slightly stricter CI/CD promotion pipeline | Rapid single-dev localhost prototyping |
| **Dual-write index + alias flip** | Zero-downtime RAG model upgrades + instant rollback | 2x vector storage & write IOPS during soak | Tiny (< 10k doc) indexes rebuilt in 5 seconds offline |
| **Parallel pinned worker fleets** | Safest possible migration for mid-flight agents | Multiple worker versions consuming RAM/GPUs briefly | Short stateless jobs (< 30 s) that can simply finish draining |

---

## Failure Modes and Debugging

- **Symptom: Canary passes shadow diffs, then crashes 2% of real sessions with `400 Invalid tool arguments`.**
  - *Cause:* Shadow mocked write tools optimistically without verifying downstream schema validator strictness, OR sticky routing wasn't enabled so mid-conversation history swapped chat templates.
  - *Fix:* Validate shadow dry-run args against the *exact* production Zod/JSON Schema validators; pin canary cohorts by `session_id` / `conversation_id`.
- **Symptom: RAG quality tanks right after embedding alias flip despite backfill finishing.**
  - *Cause:* Documents edited *during* the backfill were overwritten by stale backfill batches (missing version check), or query embedder pod still served `v1` embeddings against `index_v2`!
  - *Fix:* Enforce monotonic `updated_at` / version guard on backfill upserts and bundle `embedding_model_digest` inside both the query service manifest and index metadata (fail fast on mismatch!).
- **Symptom: Rolling out `v2` agent workers leaves 120 HITL runs stuck forever in `WAITING`.**
  - *Cause:* `v1` worker deployment scaled to zero before checking pending runs tagged `release=v1`.
  - *Fix:* Gate deployment cleanup on `SELECT count(*) FROM checkpoints WHERE status='active' AND release_id='v1'` hitting zero — or trigger explicit TTL expiry / upcast migration.
- **Symptom: LoRA adapter deploy crashes half the fleet with shape mismatch or degraded output.**
  - *Cause:* Base weights upgraded (`v2.1 → v2.2`) while LoRA adapter stayed pinned to `v2.1`.
  - *Fix:* Enforce immutable `baseWeightsDigest` equality check inside your Release Manifest gate before admitting adapters.

---

## Common Misconceptions

- **"A green HTTP 200 canary means our new LLM deployment is healthy."**
  LLMs return HTTP 200 when hallucinating, looping, emitting broken Markdown, or calling deprecated tools. Your canary rollback gate must watch **schema validity, tool-error rates, empty/refusal rates, latency, cost/request, and judge/user signals**.
- **"You can upgrade an embedding model in place with a nightly script."**
  Mixing two embedding vector spaces in one index produces nonsense nearest neighbors immediately. Always build `index_v2` separately, dual-write, verify parity, and flip an atomic alias.
- **"Rolling back a deployment restores all agent state cleanly."**
  False for stateful agents. If `v2` already wrote new checkpoint shapes or executed external API calls, rolling the container image back to `v1` will crash when `v1` tries to read `v2` checkpoints — keep schema changes **backward-compatible** (expand-then-contract) until soak ends!

---

## Choosing a Checkpoint Migration Strategy for Your Situation

1. **Is the run paused cleanly at a declarative resting point (e.g. `waiting_hitl`) with only additive schema fields?**
   - Yes → Write a pure, unit-tested **schema upcaster** (`v1 → v2 → v3`) and lazily migrate on wake.
   - No (mid-tool-call, changed DAG topology, or changed tool side-effect contract) → **Pin to old worker version** and drain safely.
2. **Are you upgrading a high-traffic vector index (> 1M vectors) with zero maintenance window?**
   - Yes → **Dual-write + version-guarded backfill + parity eval + atomic alias flip** with 24–72h soak.
   - No (tiny ephemeral index) → Rebuild side-by-side offline and atomically swap pointer.

---

## Interview Tips

When asked *"How do you deploy a new LLM, prompt, LoRA, embedding model, and agent graph with zero downtime?"*:

1. Start with the **immutable Release Manifest** bundling weights, tokenizer, chat template, system prompt, tool schemas, quant config, and LoRA digests to stop skew.
2. Describe **shadow mirroring with a hard write-tool dry-run firewall** → **session-sticky canary with automated eval-gate rollback**.
3. Draw the **expand-and-contract alias flip** for embeddings (dual-write + monotonic backfill + query-embedder compatibility check).
4. Close with **long-running HITL agent state**: distinguish **worker version pinning** (`mid_tool`), **pure schema upcasters** (`waiting_hitl`), and why rollback requires keeping `v1` readable during soak.

---

## Exercises

1. *(Easy)* Why must canary traffic routing be sticky by `session_id` rather than random 5% per HTTP request?
   <details><summary>Answer</summary>Per-request randomness mixes two model versions/chat templates/prompts inside the same multi-turn conversation, breaking KV prefix caching, shifting tone or reasoning style mid-thread, and corrupting canary metrics.</details>

2. *(Medium)* You enable 20% shadow traffic on an AI customer-support agent. Ten minutes later, customers complain they received duplicate shipping refunds. What architectural control was missing?
   <details><summary>Answer</summary>A **side-effect firewall** in the tool executor. Shadow-mirrored runs must intercept every `sideEffect: "write"` tool (defaulting unclassified tools to write), log proposed arguments for diffing, and return a simulated stub response instead of executing external mutations.</details>

3. *(Medium)* During an embedding rollout (`index_v1 → index_v2`), you finish backfilling 10M docs, flip the read alias to `index_v2`, and immediately stop writing to `index_v1`. One hour later, you spot a recall regression. Why is rollback now painful, and what should you have done?
   <details><summary>Answer</summary>Because you stopped dual-writing immediately, `index_v1` is now missing 1 hour of fresh documents (stale rollback). Keep dual-writing to `index_v1` during a **24–72 hour soak window** so flipping the alias back loses zero data.</details>

4. *(Hard)* Design a safe upgrade when changing `charge_card(amount_cents)` to `charge_card(amount_minor, currency)` while 500 HITL approvals sit paused in Postgres. Outline the exact 3-step rollout order.
   <details><summary>Answer</summary>(1) **Expand:** Deploy `v2` tool executor accepting *both* old and new payload shapes (defaulting missing `currency` safely from org metadata), keeping `v1` manifests readable. (2) **Pin & Migrate:** New runs use `v2` schema manifest; resting `waiting_hitl` checkpoints either stay pinned to `v1` workers or upcast deterministically with explicit `currency` recorded before resume; `mid_tool` runs drain on `v1`. (3) **Contract:** Only after `SELECT count(*) ... WHERE schema_version=1` reaches zero and soak completes, drop the `v1` shim and retire `v1` workers.</details>

---

## Key Takeaways

- **Never deploy bare images — deploy immutable manifests:** Bundle weights, tokenizer, chat template, system prompt, tool schemas, quantization config, and LoRA digests together.
- **Firewall side effects before shadow mirroring:** Default unclassified tools to `"write"`, stub mutations in shadow mode, and diff recorded tool-call intents against primary runs.
- **Canary by session, rollback by eval gate:** HTTP 200 misses silent quality drops; gate promotion on schema validity, tool errors, latency, cost, and automated judges.
- **Swap vector indexes via alias flips:** Dual-write, backfill with monotonic version guards, verify query/index embedder parity, and hold dual-write during soak for instant rollback.
- **Respect days-old agent checkpoints:** Upcast clean resting states (`waiting_hitl`) with pure transforms, pin risky `mid_tool` runs to draining workers, and never drop old readers until active run counts hit zero.

---

## Learning Resources

### YouTube (Search Terms)
- "Temporal worker versioning workflow migrations explained"
- "Zero downtime Elasticsearch OpenSearch vector index reindexing alias flip"
- "Shadow traffic dark launch microservices AI evaluation"
- "Event sourcing schema upcasters versioning"

### Books & Courses
- *Designing Data-Intensive Applications* (Schema evolution & forward/backward compatibility)
- *Release It!* (Deployment safety, expand-contract, zero-downtime patterns)

### Articles
- Temporal documentation: Worker Versioning & Workflow Replay Safety
- Qdrant / OpenSearch / Elasticsearch guides on Collection/Index Aliases & Zero-Downtime Reindexing
- Argo Rollouts documentation: Traffic Mirroring & AnalysisTemplate auto-rollback

---

[← Previous: Multi-Tenant Metering, Fairness & AI FinOps](../03-multi-tenant-metering-fairness-and-ai-finops/README.md) | [Next: Cascading Failures & Resilience Architecture →](../05-cascading-failures-and-resilience-architecture/README.md) | [Back to 04 - Fleet Ops, Reliability & FinOps Index](../README.md)
