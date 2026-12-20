# A2A Federation, Delegated Identity & Commerce

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [04-05 - Cascading Failures & Resilience Architecture](../../04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md), [Model Context Protocol](../../../AIEngineering/04-agents/06-model-context-protocol/README.md), [Multi-Agent Systems](../../../AIEngineering/04-agents/09-multi-agent-systems/README.md)

---

## What You'll Learn

- By the end you can design a **multi-vendor A2A task runtime** backed by durable async queues and replay-safe push notifications for tasks lasting hours or days.
- By the end you can distinguish **MCP, A2A, IBM's archived ACP, OpenAI/Stripe's ACP, and ANP** without conflating colliding acronyms or volatile specs.
- By the end you can architect **OAuth 2.1 Token Exchange (RFC 8693) / On-Behalf-Of (OBO)** chains that monotonically attenuate scopes and TTLs across hops `A -> B -> C`.
- By the end you can prevent **cross-vendor confused deputy attacks** using audience-bound JWTs, short lifetimes, and explicit `act` delegation chains.
- By the end you can structure **agentic payment mandates** with separate human-present vs human-not-present limits, idempotent checkout, and dispute-grade audit trails.

---

## Introduction

Think about how an international wire transfer works. Your retail bank does not mail your ATM card and PIN to a correspondent bank in Zurich so it can forward money to Tokyo; instead, each bank issues a **scoped, auditable instruction** for a narrower amount, tied to a specific recipient and a strict expiration window. When your agent calls a vendor's agent, which calls a subcontractor's agent, **cross-vendor federation and delegated identity** apply the exact same principle.

You already know MCP (`2026-07-28`), A2A Agent Cards, and Task states from [Model Context Protocol](../../../AIEngineering/04-agents/06-model-context-protocol/README.md) and [Multi-Agent Systems](../../../AIEngineering/04-agents/09-multi-agent-systems/README.md). This chapter skips those definitions and builds the production distributed-systems layer needed when agents cross company boundaries, run for days, and spend real money.

---

## The Problem It Solves

In-process multi-agent demos fail immediately once Agent A, Agent B, and Agent C live in different AWS accounts owned by different companies. Without federation infrastructure, teams hit five predictable outages and security breaches:

- **HTTP timeouts kill long tasks:** Keeping a synchronous HTTP or SSE socket open for a 6-hour procurement negotiation drops every time a load balancer recycles a connection or deploys a pod.
- **Unverified webhooks trigger double execution:** Polling burns vendor rate limits, while unsigned push notifications let attackers spoof `task.completed` or replay old payloads to fire refunds twice.
- **Root-token forwarding creates confused deputies:** Passing the user's bearer token straight from Agent A to Vendor B lets Vendor B (or a prompt-injected Agent C behind it) call billing or admin APIs the user never intended for that hop.
- **Colliding acronyms break architecture reviews:** Engineers confuse IBM's Agent Communication Protocol (merged into A2A) with Stripe/OpenAI's Agentic Commerce Protocol, picking the wrong standard for checkout vs messaging.
- **Unbounded card-on-file flows cause unresolvable chargebacks:** Giving an autonomous agent a raw credit card number leaves zero cryptographic proof that the human authorized that price, merchant, or timeframe.

---

## Core Concepts

### The Protocol Landscape (December 2026)

As a backend engineer, you already separate transport (HTTP/gRPC), auth (OAuth), and domain APIs (Stripe vs Slack). The agent ecosystem converged on a similar layered split, though exact extensions and adoption continue evolving as of December 2026.

| Protocol | Layer | Status (Dec 2026) | Best For |
|---|---|---|---|
| **MCP** (`2026-07-28`) | Agent-to-tool / context | Active standard | Connecting one agent to APIs, DBs, and local tools |
| **A2A** (Linux Foundation) | Agent-to-agent | Active, v1.0 stable milestone | Cross-vendor opaque task delegation, discovery, artifacts |
| **ACP (Agent Communication Protocol)** | Agent-to-agent (IBM) | Merged into A2A (Aug 2025), archived standalone | Legacy BeeAI migrations; use A2A for new builds |
| **ANP (Agent Network Protocol)** | Public decentralized network | Evolving open-source (W3C DIDs + JSON-LD) | Trustless open-web agent discovery across unknown orgs |
| **ACP (Agentic Commerce Protocol)** | Checkout / cart session (OpenAI + Stripe) | Active merchant integration spec, evolving | Conversational catalogs and instant checkout sessions |
| **AP2 (Agent Payments Protocol)** | Payment authorization mandate (Google-initiated coalition) | Evolving multi-rail framework | Cryptographic proof of user intent across cards, bank rails, x402 |

```mermaid
flowchart TD
  U["User + Wallet / Identity Provider"] -->|"OAuth 2.1 + Signed Mandate"| A["Agent A (Enterprise Concierge)"]
  A -->|"MCP (Agent-to-Tool)"| T["Internal DBs and SaaS APIs"]
  A -->|"A2A Task + RFC 8693 Token"| B["Agent B (Travel Vendor)"]
  B -->|"A2A Task + Attenuated Token"| C["Agent C (Seatmap Partner)"]
  B -.->|"Commerce ACP (Checkout Session)"| M["Merchant Storefront"]
  B -.->|"AP2 (Payment Mandate)"| P["Payment Network / Rail"]
  N["ANP (DID + JSON-LD)"] -.->|"Public Open Discovery"| B
```

![Diagram 1](./images/diagram-1.svg)


### Async Task Queues and Reliable Push Delivery

An A2A `tasks/send` call must behave like a **durable job submission**, not an RPC request that blocks a Node.js worker. Treat the HTTP ingress as a thin gatekeeper: validate auth and idempotency key, persist a task row in Postgres (`status = submitted`), enqueue a job on BullMQ or Kafka, and return `202` / task metadata within tens of milliseconds.

For callbacks over hours or days, **webhooks are distributed events** with the same delivery hazards as Stripe webhooks:

- **HMAC-SHA256 signing:** Sign `${timestamp}.${rawBody}` using a per-endpoint rotating secret so the receiver verifies integrity over exact bytes before JSON parsing.
- **Replay window:** Reject timestamps skewed beyond e.g. 5 minutes (`Math.abs(now - ts) > 300`).
- **Idempotency key:** Include a stable `event_id` (unique per state transition) backed by a unique DB constraint or Redis TTL set so retries never run downstream transitions twice.
- **Exponential backoff + jitter + DLQ:** Retry `5xx` and timeouts with capped jittered backoff; move permanently failing endpoints to a dead-letter queue and fall back to status polling.

### OAuth 2.1 Token Exchange (RFC 8693) and Delegation Attenuation

Never forward a raw user token across agent boundaries. Instead, use **OAuth 2.1 with RFC 8693 Token Exchange** (often called On-Behalf-Of, or OBO, in enterprise IdPs). At every hop, the calling agent exchanges the incoming `subject_token` plus its own workload identity (`actor_token` or mTLS client assertion) with a Security Token Service (STS).

Three invariants keep the chain safe:

1. **Audience binding (`aud`):** Every issued JWT targets exactly one downstream agent or resource server; Agent C cannot replay a token meant for Agent B.
2. **Monotonic scope attenuation:** The STS enforces `requested_scopes ⊆ parent_scopes` and drops unrelated scopes. Privileges only shrink across hops, never expand.
3. **TTL clamping and `act` chaining:** Expiration is clamped to `min(parent.exp, now + hopMaxTtl)` (often 60-300 s), and the `act` claim nests who acted on whose behalf so auditors see `agent-b -> agent-a -> user-42`.

```mermaid
sequenceDiagram
  participant U as "User"
  participant STS as "Auth Server (STS)"
  participant A as "Agent A (Concierge)"
  participant B as "Agent B (Travel Vendor)"
  participant C as "Agent C (Seatmap)"
  U->>STS: Login + consent (flight:*, admin:billing)
  STS-->>A: JWT aud=A, scope=[flight:read,flight:book,admin:billing], ttl=900s
  A->>STS: RFC 8693 Exchange (subject=JWT_A, target=B)
  STS-->>A: JWT aud=B, scope=[flight:read,flight:book], ttl=300s, act={sub:A}
  A->>B: A2A tasks/send (Bearer JWT_B, Idempotency-Key)
  B->>STS: RFC 8693 Exchange (subject=JWT_B, target=C)
  STS-->>B: JWT aud=C, scope=[flight:read], ttl=60s, act={sub:B,act:{sub:A}}
  B->>C: A2A tasks/send (Bearer JWT_C)
```

![Diagram 2](./images/diagram-2.svg)


Note that cross-vendor STS setups do not share one database. In practice, Vendor B runs its own STS that trusts Agent A's issuer via **federated OIDC/JWKS** (or workload identity federation) and issues Vendor B's internal tokens bounded by policy.

### Agentic Commerce and Cryptographic Spending Mandates

A traditional payment API asks *"is this card valid?"* An agentic payment API asks *"did user-42 cryptographically authorize agent-b to spend up to $420 on round-trip flights before Friday?"* Frameworks like AP2 model this via three distinct signed artifacts (usually verifiable credentials or signed JWT/JSON-LD payloads):

| Mandate Type | Mode | Contains | Purpose |
|---|---|---|---|
| **Intent Mandate** | Human-not-present (autonomous) | Budget cap, merchant category, SKU constraints, expiry | Pre-authorizes bounded shopping while user is offline |
| **Cart Mandate** | Human-present (confirm step) | Exact items, taxes, shipping, merchant ID, hash | Binds user click/biometric directly to exact checkout total |
| **Payment Mandate** | Network clearing | Reference to Intent/Cart hash + payment instrument token | Gives issuer/card network audit proof without exposing PAN |

**Human-present vs human-not-present limits** mirror PSD2/SCA and card-network risk rules: require step-up biometric or passkey approval for high-value carts or new merchants, while capping autonomous Intent Mandates tightly (low dollar ceiling, single-merchant lock, short expiry, kill-switch revocation).

---

## How It Works (Step by Step)

Here is the end-to-end lifecycle of a multi-vendor, payment-capable A2A booking task:

1. **Discovery and trust pinning:** Agent A fetches Vendor B's Agent Card, validates its signature/TLS identity, and confirms Vendor B is on the tenant's allowed-federation registry (never auto-federate arbitrary URLs).
2. **Token exchange at egress:** Before calling Vendor B, Agent A requests an RFC 8693 exchanged token with `aud = vendor-b`, narrowed scopes (`travel:quote`, `travel:book`), and a 5-minute TTL.
3. **Async task acceptance:** Agent A sends `POST` with an `Idempotency-Key`, callback URL, webhook signing-key reference, and (when purchasing) a signed Intent or Cart Mandate. Vendor B persists the task, pushes it onto its durable queue, and returns `taskId` with `state: "submitted"`.
4. **Sub-delegation:** Vendor B's worker invokes Partner C with a *second* exchanged token (`aud = partner-c`, scope `flight:read` only, 60-second TTL). If Partner C suffers prompt injection and tries to call `admin:billing` or `travel:book`, the authorization server rejects it immediately.
5. **Callback delivery with backoff:** When Partner C responds and Vendor B transitions `working -> input-required` or `completed`, an outbox relay signs the webhook payload with HMAC-SHA256 and delivers it. Failures enter exponential backoff and then a DLQ.
6. **Idempotent checkout and audit ledger:** Checkout sends the Cart/Intent Mandate hash plus an `idempotency_key` tied to `taskId + cartVersion` to the PSP, committing charge ID, mandate signature, full `act` chain, and raw artifact hashes to an append-only ledger for dispute resolution.

```mermaid
stateDiagram-v2
  [*] --> Submitted: Persist + enqueue (Idempotency-Key)
  Submitted --> Working: Worker claims lease
  Working --> InputRequired: Needs human Cart Mandate
  InputRequired --> Working: Signed approval received
  Working --> Completed: Artifact + ledger committed
  Working --> Failed: Non-retryable error or DLQ
  Working --> Canceled: Revoked mandate or caller cancel
  Completed --> [*]
  Failed --> [*]
  Canceled --> [*]
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable TypeScript example (Node.js 22.18+/24+/26+ natively; add `--experimental-strip-types` on older Node 22.x) implements two core control-plane primitives with zero external dependencies: **RFC 8693 hop-by-hop token attenuation** using Ed25519 JWTs, and an **HMAC-SHA256 webhook verifier** with replay and idempotency checks.

```ts
// Hop-by-hop OAuth 2.1 RFC 8693 token attenuation + signed webhook verifier (node demo1.ts)
import crypto from "node:crypto";

type ActClaim = { sub: string; act?: ActClaim };
type TokenClaims = { sub: string; aud: string; scope: string[]; exp: number; iat: number; jti: string; act?: ActClaim };

const { publicKey, privateKey } = crypto.generateKeyPairSync("ed25519");
const b64u = (buf: Buffer | string) => Buffer.from(buf).toString("base64url");

function signJwt(claims: TokenClaims): string {
  const h = b64u(JSON.stringify({ alg: "EdDSA", typ: "JWT" }));
  const p = b64u(JSON.stringify(claims));
  return `${h}.${p}.${b64u(crypto.sign(null, Buffer.from(`${h}.${p}`), privateKey))}`;
}

function verifyJwt(token: string, expectedAud: string, nowSec: number): TokenClaims {
  const [h, p, s] = token.split(".");
  if (!h || !p || !s) throw new Error("Malformed JWT");
  if (!crypto.verify(null, Buffer.from(`${h}.${p}`), publicKey, Buffer.from(s, "base64url"))) {
    throw new Error("Invalid signature");
  }
  const claims = JSON.parse(Buffer.from(p, "base64url").toString("utf8")) as TokenClaims;
  if (claims.aud !== expectedAud) throw new Error(`Audience mismatch: got ${claims.aud}, want ${expectedAud}`);
  if (claims.exp <= nowSec) throw new Error("Token expired");
  return claims;
}

// RFC 8693 token exchange with monotonic downscoping and TTL clamping
function exchangeToken(p: {
  subjectToken: string; callerId: string; targetAudience: string;
  requestedScopes: string[]; maxTtlSec: number; nowSec: number;
}): string {
  const parent = verifyJwt(p.subjectToken, p.callerId, p.nowSec);
  const parentScopes = new Set(parent.scope);
  for (const sc of p.requestedScopes) {
    if (!parentScopes.has(sc)) {
      throw new Error(`Privilege escalation blocked: "${sc}" not in parent scopes [${parent.scope.join(", ")}]`);
    }
  }
  const act: ActClaim = parent.act ? { sub: p.callerId, act: parent.act } : { sub: p.callerId };
  return signJwt({
    sub: parent.sub, aud: p.targetAudience, scope: p.requestedScopes, iat: p.nowSec,
    exp: Math.min(parent.exp, p.nowSec + p.maxTtlSec), jti: crypto.randomUUID().slice(0, 8), act,
  });
}

const signWebhook = (secret: string, tsSec: number, rawBody: string) =>
  crypto.createHmac("sha256", secret).update(`${tsSec}.${rawBody}`).digest("hex");

function verifyWebhook(
  secret: string, h: { ts: number; sig: string; eventId: string },
  rawBody: string, nowSec: number, seen: Set<string>, maxSkewSec = 300
): string {
  if (Math.abs(nowSec - h.ts) > maxSkewSec) return "REJECT: stale timestamp";
  if (seen.has(h.eventId)) return "REJECT: duplicate eventId (idempotent skip)";
  const exp = Buffer.from(signWebhook(secret, h.ts, rawBody), "hex");
  const got = Buffer.from(h.sig, "hex");
  if (exp.length !== got.length || !crypto.timingSafeEqual(exp, got)) return "REJECT: invalid HMAC signature";
  seen.add(h.eventId);
  return "ACCEPT: verified and queued";
}

const now = 1_766_150_400; // illustrative fixed Unix timestamp
const root = signJwt({
  sub: "user-42", aud: "agent-a-concierge", scope: ["flight:read", "flight:book", "admin:billing"],
  iat: now, exp: now + 900, jti: "root-001",
});
const hopB = exchangeToken({ subjectToken: root, callerId: "agent-a-concierge", targetAudience: "agent-b-travel", requestedScopes: ["flight:read", "flight:book"], maxTtlSec: 300, nowSec: now });
const hopC = exchangeToken({ subjectToken: hopB, callerId: "agent-b-travel", targetAudience: "agent-c-seatmap", requestedScopes: ["flight:read"], maxTtlSec: 60, nowSec: now });

const c = verifyJwt(hopC, "agent-c-seatmap", now);
console.log("Hop C claims:", JSON.stringify({ sub: c.sub, aud: c.aud, scope: c.scope, ttlSec: c.exp - now, act: c.act }));
try { exchangeToken({ subjectToken: hopC, callerId: "agent-c-seatmap", targetAudience: "agent-d-refund", requestedScopes: ["admin:billing"], maxTtlSec: 60, nowSec: now }); }
catch (err) { console.log("Escalation test:", (err as Error).message); }
try { verifyJwt(hopB, "agent-c-seatmap", now); }
catch (err) { console.log("Wrong-aud test:", (err as Error).message); }

const secret = "whsec_demo_only_not_a_real_key";
const body = JSON.stringify({ taskId: "tsk_88", state: "completed", artifactRef: "s3://out/88" });
const sig = signWebhook(secret, now, body);
const seen = new Set<string>();
console.log("Webhook 1 (valid):", verifyWebhook(secret, { ts: now, sig, eventId: "evt_1" }, body, now + 5, seen));
console.log("Webhook 2 (replay id):", verifyWebhook(secret, { ts: now, sig, eventId: "evt_1" }, body, now + 6, seen));
console.log("Webhook 3 (stale ts):", verifyWebhook(secret, { ts: now - 600, sig, eventId: "evt_2" }, body, now, seen));
console.log("Webhook 4 (tampered):", verifyWebhook(secret, { ts: now, sig, eventId: "evt_3" }, body + " ", now + 5, seen));
```

Verified output from running `node demo1.ts` locally:

```text
Hop C claims: {"sub":"user-42","aud":"agent-c-seatmap","scope":["flight:read"],"ttlSec":60,"act":{"sub":"agent-b-travel","act":{"sub":"agent-a-concierge"}}}
Escalation test: Privilege escalation blocked: "admin:billing" not in parent scopes [flight:read]
Wrong-aud test: Audience mismatch: got agent-b-travel, want agent-c-seatmap
Webhook 1 (valid): ACCEPT: verified and queued
Webhook 2 (replay id): REJECT: duplicate eventId (idempotent skip)
Webhook 3 (stale ts): REJECT: stale timestamp
Webhook 4 (tampered): REJECT: invalid HMAC signature
```

- **Outermost `act.sub` follows RFC 8693:** `agent-b-travel` is the most recent actor delegating to `agent-c-seatmap`, wrapping `agent-a-concierge` inside it, while `sub` stays `user-42`.
- **Two checks block confused deputies:** Scope subset verification stops Agent C from requesting `admin:billing`, and strict `aud` matching stops Agent C from replaying Agent B's token.
- **Verify HMAC on raw bytes with `timingSafeEqual`:** Even a single trailing space breaks the signature, and checking `seenEvents` *only after* verifying the signature prevents an attacker from burning real `eventId` values via forged requests.
- **Production hardening note:** Replace the in-memory `Set` with a Postgres unique index (or Redis `SET NX EX` keyed by `tenant_id + event_id`), authenticate `callerId` with mTLS or workload assertions (`actor_token`), and rotate Ed25519 keys via JWKS `kid`.

---

## Real-World Examples / In Practice

| Name | Category | Why It Matters |
|---|---|---|
| **A2A Protocol (Linux Foundation)** | Agent federation spec | Standardizes cross-vendor Task lifecycle, streaming, and Agent Cards; absorbed IBM's ACP |
| **Auth0 / Okta / Keycloak Token Exchange** | Enterprise IdP / STS | Implements RFC 8693 OBO flows and scoped agent tokens with policy guardrails |
| **SPIFFE / SPIRE** | Workload identity | Issues short-lived X.509/JWT SVIDs to prove which *agent service* is requesting an exchange |
| **Svix / Hookdeck / Outbox + BullMQ** | Webhook delivery infra | Handles HMAC signing, rotating secrets, jittered retries, endpoint circuit breaking, and DLQs |
| **Stripe / OpenAI ACP & Google AP2** | Agentic commerce | Separates checkout session bridging (ACP) from signed spending mandates (AP2) |

**Important nuance:** Payment and federation specs in December 2026 are still maturing unevenly across regions. Never couple your Postgres ledger or domain logic directly to one vendor's mandate JSON schema; wrap mandate verification behind an internal interface (`verifyMandate(payload) -> { principal, maxCents, currency, merchantSet, expiresAt, proofHash }`) so you can support cards, AP2 mandates, or ACP sessions interchangeably.

### Practical meaning for Node.js backend engineers

In Fastify or Express, **never run `express.json()` globally** before webhook HMAC verification, and write outgoing A2A state changes using the **transactional outbox pattern** so DB state and webhook dispatch never diverge.

```ts
// Pseudocode: atomic A2A task completion + outbox webhook enqueue (Postgres + pg)
async function completeA2aTask(client: any, taskId: string, artifactRef: string, endpointUrl: string) {
  await client.query("BEGIN");
  try {
    await client.query(
      `UPDATE a2a_tasks SET state = 'completed', artifact_ref = $2, updated_at = now()
       WHERE id = $1 AND state = 'working'`,
      [taskId, artifactRef]
    );
    await client.query(
      `INSERT INTO webhook_outbox (event_id, task_id, target_url, payload_json, next_attempt_at)
       VALUES (gen_random_uuid(), $1, $2, $3, now())`,
      [taskId, endpointUrl, JSON.stringify({ taskId, state: "completed", artifactRef })]
    );
    await client.query("COMMIT");
  } catch (err) {
    await client.query("ROLLBACK");
    throw err;
  }
}
```

- **State guard (`AND state = 'working'`)** prevents a retried worker from emitting duplicate `completed` outbox rows.
- **Separate relay worker** reads `webhook_outbox` with `FOR UPDATE SKIP LOCKED`, signs exact serialized `payload_json`, and applies exponential backoff on failure.
- **Idempotency at the PSP boundary** uses `taskId + cartHash` as Stripe's `Idempotency-Key` so retrying a timed-out checkout never double-charges the card.

---

## Trade-offs and When NOT to Use It

| Approach | Strength | Cost / Failure Mode | Use When |
|---|---|---|---|
| **In-process subagent calls** | Microsecond latency, shared memory | Zero vendor boundary, shared blast radius | All agents live in one repo and trust domain |
| **A2A + async queues + OBO** | Multi-vendor isolation, hours/days durability | Extra hops, STS latency, webhook ops | Crossing teams, orgs, clouds, or long-running jobs |
| **ANP (DID + JSON-LD)** | No central IdP required | Immature enterprise tooling, harder compliance | Open-internet discovery across untrusted peers |
| **Raw card token on file** | Minimal integration effort | No cryptographic intent proof, dispute risk | Internal corporate tooling with manual caps only |

Do **not** deploy full RFC 8693 multi-hop federation + webhook outboxes when one team owns all agents inside a single VPC. An internal orchestrator calling typed MCP tools or BullMQ jobs is simpler, faster, and far easier to debug. Save A2A federation for **true organizational or trust-boundary splits**.

---

## Failure Modes and Debugging

- **Stale token mid-task (hours-long A2A job):** A task starts with a 300 s JWT; by minute 6 the vendor worker loses authority to call downstream APIs. *Fix:* Decouple **task initiation auth** from **long-running execution authority** using an explicit scoped offline mandate / refreshable workload grant — never widen the access token TTL to 24 hours.
- **Webhook retry storm / thundering herd:** A customer's receiver goes down for 10 minutes; 5,000 queued callbacks retry simultaneously on recovery. *Fix:* Per-endpoint **token-bucket rate limiting**, jittered backoff, and a half-open circuit breaker that pauses delivery after N consecutive failures and surfaces a DLQ alert.
- **Silent JSON canonicalization mismatch:** Proxy or framework parses and re-serializes JSON, reordering keys or whitespace so HMAC fails on 100% of legitimate webhooks. *Fix:* Capture raw `Buffer` bytes pre-parse and log SHA-256 of the raw body on both sides for comparison.
- **Double-spend on ambiguous checkout timeout:** PSP charges the card but the TCP connection resets before returning `200 OK`. *Fix:* Never retry with a fresh idempotency key; query charge status with the *original* `Idempotency-Key` before compensating.
- **Cross-vendor `aud` confusion:** Two partners share a staging IdP with `aud = "*"` or skipped `aud` validation. *Fix:* CI integration test that asserts cross-audience replay always returns `401`.

---

## Common Misconceptions

- **"A2A replaces MCP."** False. MCP connects an agent vertically to **tools and data sources**; A2A connects opaque agents horizontally across **service and vendor boundaries**. Most production systems use both.
- **"JWTs are unreadable, so passing user tokens downstream is safe."** False. Standard JWS JWTs are Base64URL-encoded, not encrypted, and any downstream bearer holder can replay a broad-scoped token directly against your APIs until it expires.
- **"Webhook retries mean I can skip polling."** False. DNS outages, expired TLS certs, and firewall changes break push delivery silently; long-lived A2A clients must keep a low-frequency reconciliation poll (`GET /tasks/:id`) as a safety net.
- **"A signed Intent Mandate guarantees zero fraud."** False. Mandates prove authorization integrity and reduce dispute ambiguity, but they do not prevent a compromised user device, hallucinated SKU comparison, or dishonest merchant. Pair mandates with velocity limits, merchant allowlists, and anomaly alerts.

---

## Choosing Federation vs Direct MCP for Your Situation

1. **Do you own and deploy both caller and callee services?**
   - *Yes, same security boundary:* Expose typed tools over **MCP or internal gRPC/REST** with normal service auth.
   - *No, separate orgs or vendors:* Use **A2A** with opaque Agent Cards and RFC 8693 token exchange.
2. **How long does the remote work take?**
   - *Seconds (interactive request):* Synchronous HTTP or SSE streaming with tight deadlines.
   - *Minutes to days:* **Async queue-backed A2A task** with transactional outbox webhooks plus reconciliation polling.
3. **Is money moving autonomously while the user is offline?**
   - *No (user clicks confirm):* Bind approval to a **Cart Mandate** hash containing exact items, tax, and merchant.
   - *Yes (background purchasing):* Require a capped **Intent Mandate** with single-merchant/category rules, revocation endpoint, and hard daily ceiling.

---

## Interview Tips

Staff/Architect interviewers often ask: *"Design a travel-booking agent that delegates hotel, flight, and insurance tasks to three third-party AI vendors and can pay up to $1,000."*

- **Open with trust boundaries, not prompts:** Draw the three vendor boundaries immediately, explain why A2A fits vendor delegation while MCP fits internal inventory APIs, and note IBM's ACP merged into A2A (avoid confusing it with Stripe/OpenAI's commerce ACP).
- **Walk the token chain out loud:** Show RFC 8693 token exchange dropping scopes at each hop, strict `aud`, 60-300 s TTLs, and nested `act` claims — then contrast that with a longer-lived revocable mandate for multi-hour tasks.
- **Cover the unglamorous failure paths:** Transactional outbox webhooks, raw-body HMAC verification, `event_id` idempotency, reconciliation polling for dead webhooks, and PSP idempotency keys anchored to `taskId + cartHash`.
- **Differentiator insight:** Mention **dispute forensics** — storing the signed Intent/Cart Mandate hash, full `act` chain, and exact prompt-independent checkout payload lets you prove authorization to a card issuer weeks later.

---

## Exercises

1. **Easy — Scope Attenuation Matrix:** Agent A holds `[crm:read, crm:write, billing:read, billing:refund]`. It delegates a lead-enrichment job to Vendor B, which calls Partner C for company domain lookup. List the exact `aud`, `scope`, and `ttl` for Hop B and Hop C.
   <details><summary>Answer</summary>
   Hop B: `aud = "vendor-b"`, `scope = ["crm:read"]` (only if Vendor B fetches CRM records; otherwise omit CRM completely and pass payload directly), `ttl = 300s`. Hop C: `aud = "partner-c"`, `scope = []` or `["domain:lookup"]` (zero CRM scopes), `ttl = 60s`. Partner C never sees `crm:write`, `billing:read`, or `billing:refund`.
   </details>

2. **Medium — Acronym Audit:** A product manager asks you to adopt "ACP" for your new enterprise multi-agent mesh and instant checkout in one spec. Explain the mistake clearly.
   <details><summary>Answer</summary>
   Two unrelated specs share the acronym ACP: IBM's **Agent Communication Protocol** (messaging) merged into Linux Foundation **A2A** in August 2025, while OpenAI and Stripe's **Agentic Commerce Protocol** bridges merchant catalogs and conversational checkout sessions. You should use **A2A** for multi-agent messaging and evaluate commerce ACP (plus AP2-style mandates) separately for checkout.
   </details>

3. **Medium — Webhook Outage Recovery:** Extend `verifyWebhook` in your head to survive a 2-hour outage where Vendor B retries an event 6 hours after creation. Why does a 300-second timestamp check break legitimate retries, and how do you fix it?
   <details><summary>Answer</summary>
   The **sender must re-sign each retry attempt with a fresh `X-A2A-Timestamp`** at send time, while keeping `X-A2A-Event-Id` unchanged across retries. That way, the 300-second replay window protects the wire transfer of *that attempt*, while the receiver's `event_id` uniqueness table deduplicates the logical event across hours.
   </details>

4. **Hard — Split-Token Multi-Day Procurement:** A procurement task waits 36 hours for a supplier quote before booking a $900 order. Your access JWT expires in 5 minutes. Design the exact credential split so you neither widen JWT TTLs nor stall the task.
   <details><summary>Answer</summary>
   Separate **API session tokens** (5-min RFC 8693 JWTs issued on demand) from a **signed, revocable Intent Mandate** stored in Postgres (capped at $900, supplier allowlist, 48-hour expiry, single-use nonce). When the supplier webhook arrives at hour 36, the orchestrator re-checks the mandate's revocation flag and remaining budget atomically inside a DB transaction, authenticates its own workload via SPIFFE/mTLS to mint a fresh 60-second payment token, and passes both the fresh token and the original signed Intent Mandate hash to the checkout rail.
   </details>

5. **Hard — Dispute Audit Schema:** What five columns are mandatory in your `agent_payment_audit` append-only table to win an unauthorized-transaction dispute, and why must you store raw canonical payloads rather than parsed summaries?
   <details><summary>Answer</summary>
   Mandatory columns: (1) `mandate_raw_payload` + `mandate_sha256` (exact signed bytes, because signatures break if re-serialized), (2) `act_chain_json` (every agent hop that handled the request), (3) `psp_idempotency_key` + `charge_id`, (4) `auth_mode` (`human_present` vs `human_not_present` + step-up WebAuthn/passkey assertion ID), and (5) `created_at` with monotonic ledger hash-chain linking the prior row to detect tampering.
   </details>

---

## Key Takeaways

- **MCP is vertical, A2A is horizontal:** Keep MCP for tool access and A2A (which absorbed IBM's ACP) for cross-vendor agent delegation; never confuse IBM's ACP with OpenAI/Stripe's commerce ACP.
- **Back long-running A2A tasks with durable queues:** Persist state in Postgres, dispatch callbacks via transactional outbox, and pair push webhooks with low-frequency reconciliation polling.
- **Sign raw webhook bytes, never parsed JSON:** Combine HMAC-SHA256 over `${timestamp}.${rawBody}`, fresh timestamps per retry attempt, `timingSafeEqual`, and persistent `event_id` deduplication.
- **Never forward root user tokens across hops:** Use RFC 8693 token exchange with strict `aud` binding, monotonic scope attenuation, TTL clamping, and nested `act` delegation chains.
- **Separate session TTL from task authority:** Keep JWTs short-lived (60-300 s) and represent multi-day authorization with revocable, capped cryptographic mandates.
- **Anchor agentic commerce in verifiable intent:** Distinguish human-present Cart Mandates from capped human-not-present Intent Mandates, and persist immutable audit proofs for chargebacks.

---

## Learning Resources

### YouTube (Search Terms)
- `OAuth 2.0 Token Exchange RFC 8693 On-Behalf-Of explained`
- `Linux Foundation A2A protocol architecture tasks webhooks`
- `Google AP2 Agent Payments Protocol mandates x402`
- `Transactional outbox pattern webhook delivery Node.js`

### Books & Courses
- *OAuth 2 in Action* — Justin Richer & Antonio Sanso (delegation, audience restriction, token exchange fundamentals)
- *Designing Data-Intensive Applications* — Martin Kleppmann (idempotency, outbox, exactly-once myths)
- *Zero Trust Networks* — Evan Gilman & Doug Barth (workload identity and least-privilege hops)

### Articles
- RFC 8693: OAuth 2.0 Token Exchange (IETF specification)
- RFC 9700: Best Current Practice for OAuth 2.0 Security (IETF)
- Linux Foundation A2A specification and ACP merger announcement
- Standard Webhooks specification (HMAC headers, timestamp replay protection, rotating secrets)

---

[Next: Durable Execution & Sandbox Isolation Internals →](../02-durable-execution-and-sandbox-isolation-internals/README.md) | [Back to 05 - Agent Infra, Sandboxes & Realtime Index](../README.md)
