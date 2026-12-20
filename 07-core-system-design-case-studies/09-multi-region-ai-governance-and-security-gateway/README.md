# Multi-Region AI Governance & Security Gateway

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [06-02 - OWASP Agentic Top 10 & MITRE ATLAS Architecture](../../06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md), [06-03 - Enterprise AI Governance & Provenance Architecture](../../06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md), [04-03 - Multi-Tenant Metering, Fairness & AI FinOps](../../04-fleet-ops-reliability-and-finops/03-multi-tenant-metering-fairness-and-ai-finops/README.md)

---

## 1. Problem Statement & Requirements

An enterprise AI fleet without a central governance gateway looks like a bank where every branch prints its own loan forms, emails customer SSNs through personal Gmail, and keeps paper ledgers in desk drawers. Once teams wire up 12 LLM vendors, internal GPU clusters, and autonomous agents, **compliance becomes unenforceable unless every byte passes through one fast, residency-safe chokepoint**.

This case study designs a **Multi-Region AI Governance & Security Gateway** across **EU, US, and APAC** mediating **20,000 RPS** peak traffic across employee copilots, customer-facing APIs, and autonomous agents. We build directly on the governance, OWASP/ATLAS, and metering fundamentals from prerequisites — skipping basic RBAC or prompt-safety intros — to focus on the <25 ms inline vs async split, fail-closed residency routing, Merkle/WORM audit ledgers, and sub-second kill switches.

### Functional Requirements

- **Unified multi-provider mediation:** Proxy 12 external foundation-model providers plus self-hosted GPU clusters behind normalized streaming APIs (SSE/gRPC), managing upstream credentials centrally via Vault/KMS (apps never hold provider API keys).
- **Inline policy & PII vault tokenization:** Redact/tokenize PII (reversible per authorized tenant/session) and score prompt injection inline before prompts leave the trust boundary.
- **Async deep inspection:** Run expensive checks (LLM-as-judge DLP, OCR on uploaded images, cross-turn exfiltration drift, compliance drift) out of band on sampled + risk-flagged traffic without stalling TTFT.
- **Geo-pinned residency router:** Route EU/US/APAC payloads strictly within authorized residency zones — **no cross-border spill even during complete provider outages**.
- **Tamper-evident audit ledger:** Emit hash-chained Merkle-tree audit logs sealed into WORM object storage to satisfy **EU AI Act** high-risk logging duties and **ISO/IEC 42001** traceability.
- **Shadow-mode policy rollouts & tiered kill switches:** Evaluate new rules in observe-only mode before enforcement, and cut off compromised tenants, models, tools, or regions globally in **<1 second**.
- **Optional confidential-compute / GPU-TEE routing:** Flag ultra-sensitive prompts for attested GPU-TEE endpoints (covered as an optional extension in [09-05](../../09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md)).

### Non-Functional Requirements

| Dimension | Target | Architectural Consequence |
|---|---|---|
| Peak throughput | 20,000 RPS (US 45%, EU 35%, APAC 20%) | Stateless proxy pods; **120,000 open SSE streams** |
| Inline overhead | **<25 ms P95** (excluding upstream LLM TTFB) | Compiled in-memory policies; micro-batched small ONNX models |
| Residency isolation | **0** cross-border payload spills | Per-region isolated data planes & provider endpoint maps |
| Kill switch SLA | **<1 s P99** propagation globally | Push gRPC/PubSub control channel + atomic local epoch pointer |
| Audit immutability | 7-year regulated retention, cryptographically verifiable | Regional Merkle batches + S3 Object Lock Compliance mode |
| Availability | 99.99% gateway availability | Fail-closed for high-risk/PII; fail-open configurable for low-risk |

### Out of Scope

- Training foundation models, running enterprise endpoint EDR/MDM agents on laptops, or replacing upstream cloud KMS hardware root-of-trust.

---

## 2. Back-of-the-Envelope Estimation

Latency, scanner GPU density, and storage compression ratios below are **illustrative planning assumptions** (as of December 2026; exact numbers vary by model architecture, prompt length, and compliance regime). Let's verify every figure in Node.js.

```javascript
// Verified locally with Node.js: sizing 20,000 RPS multi-region governance gateway
const peakRps = 20_000;
const avgRps = peakRps * 0.40;
const reqsPerDay = avgRps * 86_400;
const regions = { US: 0.45, EU: 0.35, APAC: 0.20 };

// Little's Law for long-lived SSE LLM streams (avg 6 s stream duration)
const peakOpenStreams = peakRps * 6.0;
const activePods = Math.ceil(peakOpenStreams / 1500);
const podsWithHeadroom = Math.ceil(activePods * 1.5);

// Inline ML scanner fleet (PII NER + injection classifier): ~200 RPS/L4-class GPU + 30% headroom
const scannerGpus = {
  US: Math.ceil((peakRps * regions.US) / 200 * 1.3),
  EU: Math.ceil((peakRps * regions.EU) / 200 * 1.3),
  APAC: Math.ceil((peakRps * regions.APAC) / 200 * 1.3),
};

// Async deep inspection: 10% baseline + 15% risk-flagged = 25% of traffic
const asyncPeakRps = peakRps * 0.25;

// Audit ledger: 1.5 KB structured metadata/req + 30% high-risk encrypted 8 KB compressed payload
const metaTbDay = (reqsPerDay * 1.5 * 1024) / 1e12;
const payloadTbDay = (reqsPerDay * 0.30 * 8.0 * 1024) / 1e12;
const totalAuditTbDay = metaTbDay + payloadTbDay;
const sevenYearPb = (totalAuditTbDay * 365 * 7) / 1000;

// PII Vault: 25% of reqs have PII, avg 3 entities, 50% new/24h, ~250 B/row
const piiRowsDayM = (reqsPerDay * 0.25 * 3 * 0.50) / 1e6;
const piiGbDay = (piiRowsDayM * 1e6 * 250) / 1e9;

// Inline P95 latency budget (ms)
const inlineP95Ms = 2.0 + 2.5 + 8.0 + 9.0 + 1.5;

console.log({
  reqsPerDayM: (reqsPerDay / 1e6).toFixed(1),
  peakOpenStreams,
  activePods,
  podsWithHeadroom,
  scannerGpus,
  totalScannerGpus: scannerGpus.US + scannerGpus.EU + scannerGpus.APAC,
  asyncPeakRps,
  metaTbDay: metaTbDay.toFixed(2),
  payloadTbDay: payloadTbDay.toFixed(2),
  totalAuditTbDay: totalAuditTbDay.toFixed(2),
  sevenYearPb: sevenYearPb.toFixed(2),
  piiRowsDayM: piiRowsDayM.toFixed(1),
  piiGbDay: piiGbDay.toFixed(1),
  inlineP95Ms: inlineP95Ms.toFixed(1),
  peakIngressGbps: ((peakRps * 6 * 1024 * 8) / 1e9).toFixed(2),
  peakEgressGbps: ((peakRps * 10 * 1024 * 8) / 1e9).toFixed(2),
});
```

Executed output from Node.js:

```text
{
  reqsPerDayM: '691.2',
  peakOpenStreams: 120000,
  activePods: 80,
  podsWithHeadroom: 120,
  scannerGpus: { US: 59, EU: 46, APAC: 26 },
  totalScannerGpus: 131,
  asyncPeakRps: 5000,
  metaTbDay: '1.06',
  payloadTbDay: '1.70',
  totalAuditTbDay: '2.76',
  sevenYearPb: '7.05',
  piiRowsDayM: '259.2',
  piiGbDay: '64.8',
  inlineP95Ms: '23.0',
  peakIngressGbps: '0.98',
  peakEgressGbps: '1.64'
}
```

### Inline <25 ms P95 Latency Budget

| Stage | Budget (ms) | Execution Strategy |
|---|---:|---|
| TLS termination, mTLS/JWT auth, policy lookup | 2.0 | In-memory compiled CEL/Rego bundle (zero DB calls) |
| Residency assertion & quota/budget check | 2.5 | Regional Redis Lua atomic token bucket |
| PII regex/Aho-Corasick + ONNX NER + vault tokenize | 8.0 | Local CPU/gRPC batch to regional L4 scanner + Redis/PG vault |
| Prompt-injection & jailbreak classifier | 9.0 | Quantized ModernBERT/DeBERTa-class model (2 ms batch window) |
| Async audit ring-buffer emit & upstream dispatch | 1.5 | Non-blocking local disk/Kafka batching; zero sync S3 write |
| **Total Inline Overhead (P95)** | **23.0 ms** | **2.0 ms headroom below 25 ms SLA** |

Key insight: **Bandwidth is tiny (~2.6 Gbps combined)**, while **open SSE connections (120,000)** and **7.05 PB of 7-year regulated audit storage** dominate capacity planning. Never run an LLM-as-judge synchronously in a 23 ms path — you would blow the budget by 10x–40x.

---

## 3. Interface / API Design

Expose a **drop-in OpenAI/Anthropic-compatible proxy** enriched with mandatory governance headers, so migrating hundreds of internal microservices requires changing only `baseURL` and workload identity.

### Governed Inference Request (`POST /v1/chat/completions`)

Required headers: `X-Gov-Tenant`, `X-Gov-Workload-ID` (from SPIFFE/mTLS cert, not spoofable header alone), `X-Gov-Data-Class: regulated_pii | internal | public`, `X-Gov-Residency: eu | us | apac`, `X-Gov-Risk-Tier: high_eu_ai_act | standard`.

Optional extension header: `X-Gov-Compute: tee_attested` (routes strictly to confidential-compute GPU-TEE pool when available).

Response adds immutable governance headers:
- `X-Gov-Audit-ID: aud_eu_01j9k...`
- `X-Gov-Merkle-Batch: mb_eu_20261219_140912`
- `X-Gov-Provider-Actual: bedrock-eu-central-1` (or `selfhosted-eu-h200-pool`)
- `X-Gov-Policy-Version: pol_v42` (plus `X-Gov-Shadow-Hits` header for internal staging telemetry)
- `X-Gov-Tokenized-Count: 3` (number of PII spans masked before leaving trust boundary)

### Control-Plane Kill Switch & Policy Push (`gRPC ControlStream`)

```json
{
  "type": "KILL_SWITCH_SET",
  "epoch": 90412,
  "scope": "model_route",
  "target": "vendor_x:flagship-v4",
  "region": "ALL",
  "action": "BLOCK_OR_FALLBACK",
  "reason": "zero_day_jailbreak_exfil_ticket_4412",
  "issued_by": "secops-oncall",
  "signature_ed25519": "b64_sig..."
}
```

Every control frame is **Ed25519-signed** by the governance control plane and carries **zero customer PII** — allowing safe global broadcast across EU/US/APAC in <1 second without breaching residency walls.

---

## 4. Data Model

Keep **hot decision state** completely decoupled from **immutable audit archives**. PII mapping vaults and payload archives live strictly inside physically isolated regional clusters (`eu-central`, `us-east`, `ap-northeast`).

```mermaid
erDiagram
    POLICY_BUNDLE ||--o{ AUDIT_ENTRY : governs
    MERKLE_BATCH ||--o{ AUDIT_ENTRY : seals
    AUDIT_ENTRY ||--o| ENCRYPTED_PAYLOAD : references
    POLICY_BUNDLE {
        text policy_id PK
        int version
        text mode
        text residency_scope
        text cel_bytecode_hash
        timestamptz activated_at
    }
    MERKLE_BATCH {
        uuid batch_id PK
        text region
        bigint sequence_num
        char64 prev_batch_root
        char64 merkle_root
        text worm_object_uri
        text hsm_signature
        timestamptz sealed_at
    }
    AUDIT_ENTRY {
        uuid audit_id PK
        uuid batch_id FK
        text tenant_id
        text workload_id
        text risk_tier
        text provider_actual
        char64 prompt_sha256
        char64 response_sha256
        char64 leaf_hash
        text decision
        text policy_id FK
    }
    ENCRYPTED_PAYLOAD {
        uuid audit_id PK
        text kms_key_id
        text object_uri
        timestamptz retention_until
        boolean legal_hold
    }
```

![Diagram 1](./images/diagram-1.svg)


### PII Token Vault Schema (Regional Redis Hot + Regional Postgres/Dynamo Warm)

- **Key:** `(region, tenant_id, session_id, token_id)` -> `aes_gcm_ciphertext(original_value)` with DEK wrapped by regional tenant KMS key.
- **Format-preserving tokens:** Replace `alice.smith@bank.eu` with `tok_em_7f9a2c@masked.invalid` (maintains grammar so upstream LLM reasoning stays intact!).
- **Automatic TTL + GDPR crypto-shredding:** Default session token TTL of 24 hours; deleting a tenant's KMS key renders historic vault rows cryptographically unreadable while preserving **Merkle hash continuity** in the WORM audit ledger (proves an action occurred without retaining erased personal data!).

---

## 5. High-Level Architecture

Each residency region is a **self-contained, autonomous data plane** with zero runtime data dependencies on other regions. Only signed, PII-free control bundles (policies, kill switches, anonymized fleet metrics) replicate across borders.

```mermaid
flowchart LR
    subgraph GlobalCP["Global Control Plane (Zero PII)"]
        POL["Policy Compiler (Shadow/Enforce + Ed25519)"]
        KS["Kill-Switch Broadcaster (gRPC Push)"]
    end

    subgraph Region["Autonomous Regional Data Plane (EU / US / APAC)"]
        APPS["Employees / APIs / Agents (mTLS)"]
        GW["Gateway Proxy Fleet (120 Pods Global)"]
        SCAN["Inline Scanner GPUs (NER + Injection)"]
        VAULT["Regional PII Vault (KMS Tokenize)"]
        REDIS["Regional Redis (Quota Lua + Kill Epoch)"]
        ROUTER["Geo-Pinned Provider Router"]
        UP["12 Regional Provider Endpoints + Self-Hosted GPUs"]
        TEE["Optional GPU-TEE Pool (Extension)"]
        KAFKA["Regional Audit Bus (Kafka)"]
        MERKLE["Merkle Sealer (100 ms / 1 s Batches)"]
        WORM["WORM Object Lock (7 yr Archive)"]
        DEEP["Async Deep Inspector (Judge / OCR / Drift)"]
    end

    POL -->|"Signed Bundle"| GW
    KS -->|"Sub-1s Push"| GW
    APPS --> GW
    GW <--> REDIS
    GW <--> SCAN
    GW <--> VAULT
    GW --> ROUTER
    ROUTER -->|"Region-Locked Only"| UP
    ROUTER -.->|"Attested Sensitive"| TEE
    GW -->|"Non-blocking Emit"| KAFKA
    KAFKA --> MERKLE --> WORM
    KAFKA --> DEEP
    DEEP -.->|"Auto-Block / Alert"| KS
```

![Diagram 2](./images/diagram-2.svg)


Notice the **feedback loop** from `Async Deep Inspector` back to `Kill-Switch Broadcaster`: when async inspection catches a slow-burn multi-turn exfiltration campaign, it flags the workload or emits a signed quarantine switch that locks down all 120 gateway pods globally within a second.

---

## 6. Deep Dive into Core Components

### 6.1 Inline Fast Path vs Async Deep Inspection & Streaming Egress

Request inspection fits inside 23 ms because we combine **deterministic patterns first** (Aho-Corasick for known secrets, regex + Luhn checksums for cards/keys, <0.5 ms) with **small quantized ML classifiers** (micro-batched on L4-class GPUs). Expensive checks belong asynchronously on the 25% sampled/risk-flagged Kafka consumer fleet:

- **Inline (<25 ms):** Auth, quota Lua check, PII tokenization, prompt-injection binary/multi-label score, tool-schema allowlist check.
- **Response streaming egress:** Stream safe tokens immediately to preserve TTFT; buffer a **small sliding window** (e.g., 32–64 chars) only when regex/re-detokenization runs so a split secret (`sk-proj-` across two SSE chunks!) is never accidentally leaked or half-detokenized.
- **Async (2–30 s):** Full LLM-as-judge hallucination/policy eval, PDF/image OCR DLP, multi-turn crescendo jailbreak clustering, behavioral anomaly scoring per employee/agent.

### 6.2 Geo-Pinned Residency Router (Fail-Closed Across Failover)

Many teams accidentally break GDPR during outages: EU primary fails, so their "helpful" fallback list spills over to `us-east-1`. Eliminate that bug **structurally** by keying the provider fallback DAG by `residency_zone`.

```typescript
// TypeScript / Node.js 22+ illustrative fail-closed residency router
export type Residency = "EU" | "US" | "APAC";

export interface RouteEndpoint {
  id: string;
  residency: Residency;
  provider: string;
  supportsTee: boolean;
  healthy: boolean;
}

export function selectRegionalEndpoint(
  reqResidency: Residency,
  requireTee: boolean,
  endpoints: readonly RouteEndpoint[],
  killedIds: ReadonlySet<string>,
): RouteEndpoint {
  const candidates = endpoints.filter(
    (ep) =>
      ep.residency === reqResidency && // Hard residency invariant — never relax on outage
      (!requireTee || ep.supportsTee) &&
      ep.healthy &&
      !killedIds.has(ep.id),
  );
  if (candidates.length === 0) {
    // Fail closed with 503 instead of spilling payloads across borders
    throw new Error(`RESIDENCY_FAIL_CLOSED:${reqResidency}:tee=${requireTee}`);
  }
  return candidates[0];
}
```

- **Double-enforce at the network edge:** Pair application routing with **VPC egress firewall allowlists** per regional cluster so even a poisoned routing table physically cannot open TCP connections to cross-region endpoints.
- **EU/US failover inside the region:** Fail across multiple **intra-region** providers (e.g., EU Bedrock -> EU Azure OpenAI -> EU self-hosted H200 cluster), never outside the legal boundary.
- **TEE extension:** When `X-Gov-Compute: tee_attested` is set, validate remote attestation quote freshness inside the router before forwarding plaintext (details in [09-05](../../09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md)).

### 6.3 Tamper-Evident Merkle / WORM Audit Ledger

To defend an EU AI Act high-risk incident investigation or ISO/IEC 42001 audit, database rows alone aren't enough — an insider with DBA rights could alter a row silently.

```mermaid
sequenceDiagram
    participant GW as Gateway Pod (EU)
    participant K as Kafka (EU)
    participant Sealer as Merkle Sealer (EU)
    participant HSM as Regional HSM
    participant WORM as S3 Object Lock (EU)

    GW->>K: Emit AuditEntry (hashes only, zero raw PII)
    K->>Sealer: Drain batch (every 1 s or 5,000 events)
    Sealer->>Sealer: Compute SHA-256 leaf hashes + Merkle root
    Sealer->>Sealer: Chain prev_batch_root into header
    Sealer->>HSM: Sign (batch_id, merkle_root, prev_batch_root)
    Sealer->>WORM: Write Parquet + proof + sig (COMPLIANCE mode)
    Note over WORM: Cannot be deleted or overwritten even by root account
```

![Diagram 3](./images/diagram-3.svg)


- **Hash-chaining across batches:** Linking `prev_batch_root` makes deleting *an entire hour* of logs mathematically detectable; external auditors verify any single `audit_id` with an `O(log N)` Merkle inclusion proof (~13 hashes for 5,000 events!).
- **Dual-store design:** Store **structured redacted metadata** for fast SQL/ClickHouse search and **sealed Parquet + encrypted payload blobs** in S3 Object Lock (Compliance mode, 7-year retention) for cryptographic proof.
- **GDPR vs immutability reconciled:** Keep raw PII **out** of the immutable ledger leaf — hash a salted commitment (`HMAC-SHA256(pepper, payload)`) and store encrypted raw payload in a separate crypto-shreddable object key.

### 6.4 Shadow-Mode Policy Rollouts & Sub-Second Tiered Kill Switches

Shipping a strict injection rule straight to `BLOCK` at 20,000 RPS can halt customer checkout overnight due to false positives. Run a **3-stage policy pipeline** on every gateway pod:

1. **Shadow mode:** Evaluate `candidate_policy` in parallel (never blocks); log `would_block` delta, false-positive samples, and latency impact to ClickHouse.
2. **Canary enforce:** Enforce on 1% -> 10% -> 100% of low-risk internal workloads first, watching override/appeal tickets and false-positive rate.
3. **Instant rollback / kill switch:** Tiered scopes (`global`, `region`, `tenant`, `workload`, `model_route`, `mcp_tool`) propagate over persistent **gRPC server-streaming** connections with Redis Pub/Sub backup + **250 ms jittered fallback poll**.

```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> Shadow_Eval: "Compile CEL + Ed25519 sign"
    Shadow_Eval --> Canary_Enforce: "FP rate < 0.2% over 24h"
    Shadow_Eval --> Draft: High FP delta detected
    Canary_Enforce --> Active_Enforce: "2h clean @ 10% traffic"
    Active_Enforce --> Killed_Override: "Kill switch (<1 s push)"
    Canary_Enforce --> Draft: Rollback trigger
    Killed_Override --> Draft: Post-mortem + fix
```

![Diagram 4](./images/diagram-4.svg)


Inside each Node.js/Rust proxy pod, request handlers read a **zero-lock immutable snapshot reference** (`activeKillState`) atomically swapped when a newer `epoch` arrives — zero network RTT on the hot path!

---

## 7. Scaling

- **Stateless proxy pods:** Scale horizontally on **active SSE connection count + CPU** (~1,500 open streams per 4-vCPU pod; 120 pods globally). Tune Linux `ulimit -n`, TCP `SO_REUSEPORT`, and HTTP/2 upstream keep-alive pools to all 12 vendors.
- **Inline scanner GPUs:** Batch micro-requests over a **2 ms dynamic window** to saturate L4/T4 Tensor Cores cleanly; keep separate autoscaling pools per residency region so EU surges never pull US GPU capacity.
- **Audit ingestion:** Partition Kafka strictly by `region + tenant_hash` (e.g., 64 partitions/region) to handle 20,000 events/s peak with zero head-of-line lag. Seal Merkle batches every 1 second per shard (or combine shard roots into a regional super-root every 10 seconds to cap WORM PUTs!).
- **10x scale breakpoint table (200,000 RPS):**

| Component | Breaks First at 10x | Mitigation |
|---|---|---|
| Open SSE memory | 1.2M concurrent streams exhaust pod RAM/FDs | Shift hot proxy tier from Node.js to Rust/Envoy Wasm; zero-copy chunk forwarding |
| Scanner GPUs | 1,310 GPUs hit cost cliff | Cascade rules -> CPU distilled MiniLM/TinyBERT -> GPU classifier only on gray zone (cuts GPU need ~60%) |
| PII vault writes | 2.6B new rows/day crush Postgres WAL | Deterministic **stateless FPE/HMAC tokenization** for non-reversible flows; shard vault by session in Scylla/Dynamo |
| Kafka + WORM | 27.6 TB/day ingest & PUT storms | Zstd compression + regional hourly Parquet compaction with inner 1 s Merkle tree index |
| Kill-switch fan-out | 1,200+ pods overwhelm single control hub | 2-tier fanout tree (Control Hub -> Regional Relays -> Pods) |

---

## 8. Edge Cases & Failures

| Failure Mode | Symptom | Root Cause | Mitigation |
|---|---|---|---|
| **Control plane unreachable** | Pods cannot pull policy updates | Multi-region control network partition | **Last-known-good signed policy cache** on pod disk; refuse unsigned payloads; fail closed only if kill-switch heartbeat exceeds max-staleness policy for regulated tier |
| **Split-chunk secret leak** | `sk-live-...` leaks across 2 SSE chunks | Regex scanned single token chunk | Sliding 64-byte output overlap buffer before flushing SSE chunks to caller |
| **Cross-border outage spill** | EU requests appear in US logs | LB fell back to global pool | Fail-closed `selectRegionalEndpoint` + VPC egress firewall blocking non-EU CIDRs |
| **Audit Kafka backlog fills disk** | Gateway pods crash or drop logs | Downstream ClickHouse/WORM slowdown | Ring-buffer local NVMe spill; **shed low-risk payload bodies before dropping Merkle metadata**; alert loudly if regulated tier loses durability (optionally fail closed!) |
| **Kill-switch replay / downgrade** | Old `epoch` re-enables blocked model | Out-of-order network packet | Reject any control message with `epoch <= currentEpoch` + verify Ed25519 signature |
| **PII tokenizer breaks JSON tool args** | Upstream LLM returns invalid tool payload | Token string broke schema regex/length | **Format-preserving tokens** (email stays email-shaped, UUID stays UUID, digits stay digits) |
| **Noisy autonomous agent retry loop** | 1 agent eats 60% of regional scanner GPUs | Unbounded retries on `403 Blocked` | Dedicated tenant/agent rate limit (Redis Lua) + escalating backoff + `Retry-After` on policy blocks |

---

## 9. Monitoring & Alerting

| SLI | Target (SLO) | Alert Condition | Action |
|---|---|---|---|
| Inline overhead (P95) | <25 ms | >28 ms for 3 min | Check scanner GPU batch queue & Redis RTT; bypass non-critical gray-zone checks |
| Kill-switch propagation (P99) | <1.0 s | >1.5 s or any stale pod epoch >5 s | Page platform on-call; verify relay tree connectivity |
| Residency violation count | **0** events | >=1 egress mismatch | Sev-1 incident; sever offending provider route immediately |
| Audit loss / Merkle gap | **0** broken `prev_batch_root` | >=1 missing sequence or lag >30 s | Halt high-risk writes if durability compromised; verify Kafka/HSM health |
| Policy false-positive rate | <0.2% (regulated) | >1.0% appeals or spike in `would_block` | Roll back latest policy version to Shadow mode |
| Scanner availability | 99.99% | Circuit breaker open >10 s | High-risk tier fails closed (`503`); low-risk drops to regex-only fallback |

Separate **security telemetry** (SIEM alerts on repeated injection attempts, impossible-travel agent tokens) from **operational telemetry** (Prometheus/OTel histograms per hop) so noisy traffic anomalies never drown out gateway latency regressions.

---

## 10. Technology Choices

| Layer | Recommended Option | Alternative | Decision Rule |
|---|---|---|---|
| Proxy data plane | Envoy (ext_proc / Rust) or Fastify/Undici Node.js | Python FastAPI proxy | Node.js handles 20k RPS control logic well; shift to Envoy/Rust once crossing ~100k+ RPS or tight tail jitter |
| Policy engine | Compiled CEL or OPA/Wasm in-process | Remote OPA HTTP sidecar | Avoid extra network hop on a 25 ms budget — evaluate compiled policy bytes in memory |
| Inline ML scanners | ONNX Runtime / Triton on L4-class GPUs | Calling frontier LLM as guardrail | Frontier LLM blows latency (400 ms+) and cost; tiny specialized models stay <10 ms |
| Audit bus & store | Regional Kafka + ClickHouse + S3 Object Lock | Plain PostgreSQL audit table | PG alone hits bloat/cost walls at 2.76 TB/day and 7-year compliance lock |
| PII Vault | Regional KMS + Redis hot cache + PG/Dynamo | Stateless regex redaction only | Regex-only breaks workflows needing **reversible** round-trip detokenization |
| Kill-switch bus | gRPC push relays + Redis Pub/Sub + heartbeat | Polling Postgres every second | Push + monotonic epoch meets <1 s global SLA with near-zero idle load |

*Note: GPU scanner prices, WORM storage tiers, and managed provider compliance SLAs vary by region and contract volume as of December 2026.*

---

## 11. Interview Tips

- **Lead with the latency dichotomy:** Immediately draw the **<25 ms inline path** (compiled policies, Redis Lua, tiny ONNX models) vs the **2–30 s async path** (LLM-as-judge, OCR, multi-turn drift). Trying to put everything inline is the classic interview trap.
- **Nail the GDPR / EU AI Act tension:** Staff candidates explain how to satisfy **both** "never erase audit proof" and "right to be forgotten" using **salted hashes in the Merkle ledger + crypto-shreddable KMS keys** for separate payload blobs.
- **Stress fail-closed residency:** Explicitly say *"Even if EU region goes dark, we return 503 — never spill to US — and enforce it again at the VPC firewall."* That signals real regulated-enterprise scar tissue.
- **Walk through streaming edge cases:** Mention **sliding-window overlap checks** across SSE token boundaries so secrets split over two chunks don't bypass DLP.

---

## Key Takeaways

- **One gateway, strict split:** Mediate 20,000 RPS across 12 providers through a <25 ms inline path (auth, Lua quotas, PII tokenize, tiny classifier) while offloading LLM-as-judge and OCR to async workers.
- **Residency is physical, not logical:** Run autonomous EU/US/APAC data planes with fail-closed intra-region routing reinforced by VPC egress firewalls — replicate only signed, PII-free control bundles globally.
- **Make audits mathematically verifiable:** Batch leaf hashes into Merkle roots chained via `prev_batch_root`, HSM-sign them, and commit to WORM Object Lock; keep raw PII in separate crypto-shreddable storage to reconcile GDPR with 7-year immutability.
- **Never deploy blocking policies blind:** Enforce Shadow -> Canary -> Active rollouts with Ed25519-signed policy bundles compiled into in-process memory.
- **Propagate kill switches in <1 s:** Push monotonic `epoch`-stamped switch frames over gRPC/PubSub relays into lock-free local memory snapshots, rejecting downgrade replays.
- **Budget storage, not just bandwidth:** At ~2.6 Gbps combined traffic, 120k open SSE streams and 7.05 PB of 7-year regulated audit archives dominate infrastructure decisions.
- **Guard streaming seams:** Use format-preserving tokens for JSON compatibility and sliding chunk windows so secrets split across SSE frames never leak.

---

## Learning Resources

### YouTube (Search Terms)
- `Envoy ext_proc AI gateway rate limiting architecture`
- `Merkle tree tamper evident audit logs WORM storage`
- `EU AI Act high risk logging ISO 42001 engineering`

### Books & Courses
- *Security Engineering* — Ross Anderson (tamper evidence, HSMs, and threat economics)
- *Zero Trust Networks* — Evan Gilman & Doug Barth (mTLS, SPIFFE workload identity, fail-closed control planes)
- *Designing Data-Intensive Applications* — Martin Kleppmann (partitioning, replication, and log sealing)

### Articles
- Regulation (EU) 2024/1689 (EU AI Act) Article 12 record-keeping requirements & ISO/IEC 42001 overview
- Certificate Transparency (RFC 6962 / RFC 9162) Merkle tree design for verifiable append-only logs
- SPIFFE / SPIRE workload identity specifications for mTLS multi-region microservices

---

[← Previous: Deep Research & Autonomous Fleet Platform](../08-deep-research-and-autonomous-fleet-platform/README.md) | [Next: 08 - Silicon, Numerics & Data Foundations →](../../08-silicon-numerics-and-data-foundations/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
