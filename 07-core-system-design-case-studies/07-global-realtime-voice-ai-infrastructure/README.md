# Global Realtime Voice AI Infrastructure

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [05-03 - Full-Duplex Audio & Telephony Architecture](../../05-agent-infra-sandboxes-and-realtime/03-full-duplex-audio-and-telephony-architecture/README.md), [04-05 - Cascading Failures & Resilience Architecture](../../04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md), [Voice and Realtime Agents](../../../AIEngineering/04-agents/16-voice-and-realtime-agents/README.md)

---

## 1. Problem Statement & Requirements

Think of a synchronous voice call like a live orchestra playing without a score buffer: if one violinist stalls for 400 milliseconds, the entire room hears the awkward silence and starts playing over each other. Text APIs hide latency behind typing indicators; **voice AI exposes every single millisecond of tail latency directly to the human ear**.

This case study designs a multi-tenant, global voice AI infrastructure supporting **50,000 concurrent calls** across WebRTC clients (browser and mobile) and carrier PSTN/SIP trunks. We assume you already understand basic voice agents, WebRTC signaling, and full-duplex audio framing from the prerequisites, so we focus on hyperscale placement, failure isolation, telephony transfers, and compliance.

### Functional Requirements

- **Dual ingress:** Terminate WebRTC (Opus over SRTP/ICE) for browsers/apps and PSTN/SIP trunks (G.711 PCMU/PCMA, SIP TLS + SRTP) from telecom carriers.
- **Native full-duplex S2S primary with cascaded fallback:** Route eligible calls to a streaming speech-to-speech (S2S) model, and transparently fail over — or pin regulated tenants — to a cascaded **STT + LLM + TTS** pipeline.
- **Semantic turn-taking and barge-in:** Detect end-of-utterance (EOU) semantically instead of waiting on fixed silence timers, and truncate queued outbound audio within tens of milliseconds when the caller interrupts.
- **Real-time diarization and tool execution:** Stream speaker-labeled partial/final transcripts while invoking backend tools (CRM lookups, booking APIs) without freezing the conversational floor.
- **Telephony compliance flows:** Detect RFC 4733 DTMF tones (including PCI-DSS pause/resume recording for card entry) and perform **SIP REFER warm transfers** to human contact-center agents with live call context.
- **Consent and data residency:** Capture explicit recording consent before writing persistent audio, and pin audio streams, inference, transcripts, and recordings strictly inside EU or US residency boundaries.

### Non-Functional Requirements

| Dimension | Target | Architectural Consequence |
|---|---|---|
| Concurrent calls | 50,000 peak global (25k US, 15k EU, 10k APAC) | Multi-region active-active fleet; media plane is PPS-bound |
| Mouth-to-ear latency | **<350 ms P95** (S2S primary) | Edge SFU/SBC + regional GPU placement; no cross-ocean hops |
| Cascaded fallback latency | <650 ms P95 (degraded/compliance mode) | Streaming partial STT, speculative LLM chunking, streaming TTS |
| Availability | 99.99% call establishment, 99.95% active-call survival | Stateless control plane; graceful SIP/SFU drain and GPU failover |
| Residency & compliance | Hard EU/US pinning; zero-data PCI window | No cross-region spill; pause recording at media edge before storage |
| Barge-in truncation | <80 ms stop-speaking reaction at edge | Generation fencing tokens on every outbound audio frame |

### Out of Scope

- Training the base S2S audio model from scratch, building a custom WebRTC browser SDK codec, or acting as a licensed PSTN emergency-services (E911/112) carrier.

---

## 2. Back-of-the-Envelope Estimation

All hardware throughput figures, codec overhead budgets, and latency breakdowns below are **illustrative planning assumptions** (exact GPU concurrency and carrier bandwidth vary by model size, quantization, and packetization settings as of December 2026). Let's run the sizing math in Node.js 22+ to catch non-obvious bottlenecks before drawing a single box.

```javascript
// Verified locally with Node.js: back-of-the-envelope voice fleet sizing
const peakCalls = 50_000, avgCalls = peakCalls * 0.40, avgDurationSec = 240, ppsPerDir = 50;
const webrtcCalls = peakCalls * 0.65, pstnCalls = peakCalls * 0.35;
// Opus 32 kbps (80B) + headers (50B) = 130B; G.711 (160B) + headers (40B) = 200B
const opusKbpsDuplex = ((80 + 50) * 8 * ppsPerDir * 2) / 1000;
const g711KbpsDuplex = ((160 + 40) * 8 * ppsPerDir * 2) / 1000;
const pcm24kKbpsDuplex = (24_000 * 16 * 2) / 1000;
const edgeMpps = (peakCalls * ppsPerDir * 2) / 1e6;
const edgeGbps = (webrtcCalls * opusKbpsDuplex * 1.15 + pstnCalls * g711KbpsDuplex) / 1e6; // 15% TURN
const backboneOpusGbps = (peakCalls * opusKbpsDuplex) / 1e6;
const backbonePcmGbps = (peakCalls * pcm24kKbpsDuplex) / 1e6;
const callsPerDay = avgCalls * (86_400 / avgDurationSec);
const peakCps = peakCalls / avgDurationSec;
// 80% recorded, 64 kbps stereo Opus (32 kbps/speaker for diarized archive)
const recTbPerDay = (callsPerDay * 0.80 * (64_000 / 8) * avgDurationSec) / 1e12;
// Illustrative GPUs: 20 S2S streams/GPU + 25% headroom; warm fallback = 20% peak
const s2sGpusActive = Math.ceil(peakCalls / 20), s2sGpusTotal = Math.ceil(s2sGpusActive * 1.25);
const fb = peakCalls * 0.20;
const sttGpus = Math.ceil(fb / 250), ttsGpus = Math.ceil(fb / 120), llmGpus = Math.ceil((fb * 0.30 * 45) / 1800);
console.log({
  edgeMpps: edgeMpps.toFixed(2), edgeGbps: edgeGbps.toFixed(2),
  backboneOpusGbps: backboneOpusGbps.toFixed(2), backbonePcmGbps: backbonePcmGbps.toFixed(2),
  callsPerDay: Math.round(callsPerDay), peakCps: peakCps.toFixed(1),
  recTbPerDay: recTbPerDay.toFixed(2), s2sGpusActive, s2sGpusTotal,
  fallbackGpus: { sttGpus, llmGpus, ttsGpus, total: sttGpus + llmGpus + ttsGpus },
  s2sLatencyP95Ms: 40 + 45 + 50 + 145 + 55,
  cascadedLatencyP95Ms: 40 + 45 + 50 + 110 + 190 + 120 + 55,
});
```

Executed output from Node.js:

```text
{ edgeMpps: '5.00', edgeGbps: '6.69', backboneOpusGbps: '5.20', backbonePcmGbps: '38.40',
  callsPerDay: 7200000, peakCps: '208.3', recTbPerDay: '11.06',
  s2sGpusActive: 2500, s2sGpusTotal: 3125,
  fallbackGpus: { sttGpus: 40, llmGpus: 75, ttsGpus: 84, total: 199 },
  s2sLatencyP95Ms: 335, cascadedLatencyP95Ms: 610 }
```

### Summary & Latency Budget Breakdown

| Metric | Value | Architectural Implication |
|---|---|---|
| Edge media traffic | 6.69 Gbps, **5.00 Mpps** | NIC interrupts and kernel UDP overhead bite before bandwidth saturates |
| Edge-to-GPU backbone | 5.20 Gbps (Opus) vs 38.40 Gbps (PCM) | Never decode to raw 24 kHz PCM at the edge PoP; decode on the GPU host |
| Call setup rate | 208.3 CPS sustained (2,083 CPS 10x storm) | Carrier reconnect storms crush stateful SIP proxies without rate limits |
| Compliance audio archive | 11.06 TB/day (~332 TB/mo, ~4.04 PB/yr) | Dual-channel stereo Opus cuts storage vs WAV; tier cold audio after 30 days |
| GPU fleet (illustrative) | 3,125 S2S + 199 warm cascaded fallback | Warm fallback covers 20% instant burst while autoscale warms extra nodes |
| Diarization event bus | 25,000 events/s (1 event / 2 s / call) | Easily fits on a modest regional Kafka or NATS JetStream cluster |
| Audio KV cache (4 min call) | ~12,000 tokens (~750 MB at 64 KB/tok) | 20 streams consume ~15 GB KV/GPU — manageable on HBM, watch 30-min outliers |

**Latency budget (P95 mouth-to-ear, regional routing):**

| Hop | S2S Primary (ms) | Cascaded Fallback (ms) |
|---|---:|---:|
| Client capture, Opus frame, uplink jitter buffer | 40 | 40 |
| Edge SFU/SBC to regional GPU backbone | 45 | 45 |
| Streaming semantic EOU detection tail | 50 | 50 |
| Model inference (S2S TTFA vs STT 110 + LLM 190 + TTS 120) | 145 | 420 |
| Downlink relay, SFU fanout, client playout buffer | 55 | 55 |
| **Total P95** | **335 ms** | **610 ms** |

Notice the razor-thin **15 ms headroom** on the S2S path. That number immediately answers the core placement debate: **centralizing GPUs in one global region adds 80–160 ms of speed-of-light RTT** and guarantees you miss 350 ms for remote continents.

---

## 3. Interface / API Design

Voice infrastructure has three distinct planes: call control (HTTP/gRPC), realtime media/signaling (WebRTC/SIP), and server-to-server events (WebSocket/Webhooks). Treat them like separate connection pools in Node.js so a webhook retry storm never blocks RTP pacing.

### Control-Plane Session Minting (`POST /v1/calls/sessions`)

```json
{
  "tenant_id": "tn_01j9f8", "direction": "inbound", "residency_region": "eu-central",
  "pipeline_policy": { "primary": "s2s_native_v2", "fallback": "cascaded_eu_strict", "pci_dtmf_pause": true },
  "consent": { "mode": "explicit_prompt", "record_dual_channel": true },
  "transfer_targets": [{ "queue": "billing_tier2", "sip_uri": "sip:billing@pbx.eu.internal" }]
}
```

Response (`201 Created`) returns a short-lived signed `media_token`, the pinned regional `sfu_wss_url`, TURN credentials (HMAC ephemeral, 15-min TTL), and an immutable `call_id` + `fencing_epoch`.

### Realtime Orchestrator Event Envelope (Internal gRPC Stream / WebSocket)

Every frame and control event carries **`call_id`**, **`turn_id`**, and **`gen_seq`** (a monotonically increasing generation fencing token, similar to Raft/lock leases in distributed systems):

- `audio.in` — `{ gen_seq, ssrc, codec: "opus", seq, ts_ms, payload_b64 }`
- `audio.out` — `{ gen_seq, chunk_idx, codec: "opus", ts_ms, payload_b64 }`
- `turn.barge_in` — `{ call_id, cancelled_gen_seq, new_gen_seq, reason: "semantic_interrupt" }`
- `dtmf.masked` — `{ call_id, stream: "rfc4733", digit_class: "pci_masked", pci_pause_active: true }`
- `call.transfer.request` — `{ call_id, mode: "sip_refer_warm", target_uri, whisper_summary_ref }`

### Public SIP / Telephony Ingress

- **Inbound:** Carrier sends `INVITE` over SIP-TLS (5061) with SRTP SDP offer; SBC answers `200 OK` pinned to a regional media relay.
- **Warm transfer:** Orchestrator spawns a consultative leg via `INVITE` (B2BUA bridge), streams a 5-second whispered summary to the human agent, then issues **`SIP REFER`** (RFC 3515) with `Replaces` header and monitors `NOTIFY` (`200 OK` / `486 Busy`) before releasing the AI leg.

---

## 4. Data Model

Split state by **hotness and compliance boundary**. Active call routing lives in regional Redis; call metadata, consent proofs, and diarized transcripts live in region-pinned PostgreSQL (partitioned monthly); encrypted dual-channel Opus audio lives in S3-compatible object storage with bucket-level EU/US residency policies.

```mermaid
erDiagram
    CALL_SESSION ||--o{ TURN_SEGMENT : contains
    CALL_SESSION ||--o{ CONSENT_EVENT : proves
    CALL_SESSION ||--o{ TRANSFER_ATTEMPT : records
    CALL_SESSION {
        uuid call_id PK
        text tenant_id
        text residency_region
        text ingress_type
        text active_pipeline
        bigint fencing_epoch
        timestamptz started_at
        timestamptz ended_at
    }
    TURN_SEGMENT {
        uuid segment_id PK
        uuid call_id FK
        int gen_seq
        text speaker_role
        text transcript_redacted
        int start_ms
        int end_ms
        boolean pci_masked
    }
    CONSENT_EVENT {
        uuid event_id PK
        uuid call_id FK
        text policy_version
        text status
        timestamptz captured_at
        text audio_offset_ms
    }
    TRANSFER_ATTEMPT {
        uuid transfer_id PK
        uuid call_id FK
        text mode
        text target_sip_uri
        text sip_final_status
    }
```

![Diagram 1](./images/diagram-1.svg)


### Critical Storage Rules

- **Composite residency sharding:** Every PostgreSQL cluster is **physically regional** (`pg-eu-central`, `pg-us-east`, `pg-ap-northeast`). Cross-region queries fail at the IAM/network layer, never via a `WHERE region = ?` filter that an engineer can forget.
- **Hot session lease in Redis:** `call:{call_id}` hash stores `{ worker_id, gen_seq, recording_state, sfu_node, fencing_epoch }` with a 10-minute sliding TTL refreshed by heartbeat.
- **Zero-trace PCI window:** When `recording_state = 'PAUSED_PCI'`, the media edge **drops recording tee packets in memory** before they ever touch disk, Kafka, or STT buffers, and inserts only a timestamped marker row in `TURN_SEGMENT` with `pci_masked = true`.
- **Dual-channel audio keys:** `s3://voice-rec-{region}/{tenant_id}/{yyyy}/{mm}/{dd}/{call_id}.opus` encrypted with per-tenant KMS envelopes so GDPR erasure deletes both DB rows and the tenant crypto-key or object immediately.

---

## 5. High-Level Architecture

The winning topology separates **global edge media presence** (18 PoPs for minimal last-mile jitter and PSTN carrier peering) from **regional GPU inference cells** (pinned inside EU, US, and APAC residency zones).

```mermaid
flowchart LR
    subgraph Clients["Callers (Global)"]
        WRTC["WebRTC Client (Opus/SRTP)"]
        PSTN["PSTN Carrier (SIP-TLS/G.711)"]
    end

    subgraph Edge["Regional Edge PoP (18 PoPs)"]
        SFU["SFU + TURN Relay"]
        SBC["B2BUA SIP SBC + DTMF Gate"]
        RECG["Recording Tee + PCI Pause"]
    end

    subgraph Cell["Residency-Pinned Region (US / EU / APAC)"]
        GW["Voice Session Orchestrator (Node.js/Rust)"]
        S2S["S2S Full-Duplex GPU Pool"]
        CASC["Cascaded Fallback (STT + LLM + TTS)"]
        REDIS["Regional Redis (Call Leases + fencing)"]
        BUS["Kafka / NATS (Diarization + Tool Events)"]
        TOOLS["Tool & Agent Workers"]
        PG["Regional Postgres + Object Store"]
    end

    HUMAN["Human Contact Center (SIP REFER)"]

    WRTC -->|"UDP/ICE"| SFU
    PSTN -->|"SIP/SRTP"| SBC
    SFU -->|"Opus RTP"| RECG
    SBC -->|"Opus/G.711"| RECG
    RECG -->|"Dedicated Backbone"| GW
    RECG -.->|"Paused on DTMF"| PG
    GW --> REDIS
    GW -->|"Primary (<335 ms)"| S2S
    GW -->|"Failover / Strict"| CASC
    GW --> BUS
    BUS --> TOOLS
    BUS --> PG
    SBC -->|"Consult + REFER"| HUMAN
```

![Diagram 2](./images/diagram-2.svg)


**Why this split beats both extremes:**
- Running GPUs in all 18 edge PoPs destroys utilization and fragments expensive HBM capacity across small sites.
- Running a single centralized GPU cloud in `us-east-1` violates EU residency and blows the 350 ms budget for Europe and Asia.
- Regional inference cells paired with nearby edge PoPs keep edge-to-GPU RTT around **10–25 ms**, leaving room for inference while maintaining high GPU packing.

---

## 6. Deep Dive into Core Components

### 6.1 Edge SFU/TURN vs Regional GPU Placement

At 5.00 Mpps globally, media forwarding behaves like a high-frequency network router, not a Node.js Express server. Keep the **media plane** in C++/Rust/Go workers using kernel bypass or tuned UDP sockets (`SO_REUSEPORT`, batched `recvmmsg`/`sendmmsg`), and keep **Opus compressed** over the private backbone between edge PoP and GPU cell.

- **Consistent call pinning:** Once an `INVITE` or WebRTC ICE session lands on an edge PoP, route via Anycast/GeoDNS within the **caller's permitted residency zone** (an EU caller traveling in Tokyo still pins to EU storage/inference if tenant policy demands it).
- **TURN relay budget:** Roughly 15% of enterprise browser users sit behind symmetric NATs or UDP-blocking firewalls and require TCP/TLS TURN fallback. Isolate TURN pods on separate node groups so TCP head-of-line blocking never starves UDP SRTP pacing.
- **Keepalive jitter buffers:** Use adaptive jitter buffers capped at 40 ms on WebRTC (Opus FEC + PLC handles 2–5% packet loss cleanly without exploding latency).

### 6.2 Full-Duplex S2S Primary vs Cascaded Fallback

Model crashes, GPU HBM OOMs, or regulatory mandates (some EU finance tenants demand deterministic auditable text between STT and TTS) require **hot-swappable pipelines mid-call**.

```mermaid
stateDiagram-v2
    [*] --> S2S_Primary
    S2S_Primary --> Shadow_Transcript: Continuous text tap
    S2S_Primary --> Drain_And_Rehydrate: "TTFA > 250 ms x3 or GPU err"
    Drain_And_Rehydrate --> Cascaded_Fallback: Seed rolling transcript window
    Cascaded_Fallback --> S2S_Primary: Health green + turn boundary
    Cascaded_Fallback --> Human_Transfer: "2x pipeline fail or user asks"
    S2S_Primary --> Human_Transfer: Escalation tool call
    Human_Transfer --> [*]
```

![Diagram 3](./images/diagram-3.svg)


To make failover **nearly invisible** to the caller:
1. Run a lightweight streaming transcript mirror (either S2S text head or cheap parallel STT) into Redis as a rolling last-12-turns window.
2. Trip a per-call circuit breaker if 3 consecutive frames miss TTFA SLO or the S2S stream resets.
3. Rehydrate the cascaded LLM with the rolling summary at the next turn boundary (never mid-syllable) and play a brief natural filler only if total switch exceeds 300 ms.

### 6.3 Semantic Turn-Taking & Generation-Fenced Barge-In

Traditional silence-based VAD fails on natural pauses ("my account number is... 4-8-2"). Modern voice stacks pair a fast acoustic VAD with a **small semantic EOU classifier** (running on CPU/small GPU in <15 ms) predicting completion probability from partial prosody + streaming tokens.

The harder distributed bug is **stale outbound audio**: when the caller interrupts while 600 ms of synthesized TTS/S2S chunks are already in flight across GPU, orchestrator, and SFU buffers. Solve it with a **fencing token** (`gen_seq`) — identical in spirit to lease tokens guarding Postgres writes.

```typescript
// TypeScript / Node.js 22+ illustrative orchestrator barge-in gate (pseudocode for stream wiring)
export interface AudioFrame { callId: string; genSeq: number; pcmOrOpus: Uint8Array; }

export class CallAudioGate {
  private currentGenSeq = 1;
  private backpressureBytes = 0;
  private readonly maxQueuedBytes = 16_000; // ~4 s of 32 kbps Opus cap

  constructor(
    private readonly sendToSfu: (frame: AudioFrame) => void,
    private readonly sendTruncateControl: (callId: string, keepGenSeq: number) => void,
  ) {}

  onUserBargeIn(callId: string): number {
    this.currentGenSeq += 1;
    this.backpressureBytes = 0;
    this.sendTruncateControl(callId, this.currentGenSeq);
    return this.currentGenSeq;
  }

  onModelAudioChunk(frame: AudioFrame): boolean {
    if (frame.genSeq !== this.currentGenSeq) return false; // Drop stale cancelled turn
    if (this.backpressureBytes + frame.pcmOrOpus.byteLength > this.maxQueuedBytes) return false;
    this.backpressureBytes += frame.pcmOrOpus.byteLength;
    this.sendToSfu(frame);
    return true;
  }
}
```

- **Why this matters:** Checking `genSeq` at **both** the orchestrator and the edge SFU kills the race condition where a delayed packet crosses the cancel signal in transit.
- **Playout buffer flush:** For WebRTC, issue an out-of-band DataChannel `truncate(genSeq, playedMs)` so the browser stops speaking immediately and reports exactly what the caller actually heard (critical so the LLM's conversation history doesn't assume the user heard unread sentences!).
- **Backpressure cap:** Bound per-call queued bytes; dumping an unbounded queue into a Node.js event loop creates multi-second ghost audio.

### 6.4 Real-Time Diarization, DTMF/PCI Pause & SIP REFER Warm Transfer

```mermaid
sequenceDiagram
    participant Caller as Caller (PSTN)
    participant SBC as Edge B2BUA SBC
    participant Rec as Recording Tee
    participant Orch as Voice Orchestrator
    participant Agent as Human Agent

    Caller->>SBC: DTMF start (RFC 4733 event)
    SBC->>Rec: PAUSE_RECORDING (in-memory drop)
    SBC->>Orch: dtmf.masked (no raw digits logged)
    Caller->>SBC: Card digits (16x out-of-band)
    SBC-->>PaymentGW: Tokenize directly (out of AI path)
    SBC->>Rec: RESUME_RECORDING + pci_masked marker
    Orch->>SBC: Initiate warm transfer (consult INVITE)
    SBC->>Agent: INVITE + 5s whisper summary
    Agent-->>SBC: 200 OK (accepts)
    SBC->>Caller: SIP REFER (Replaces bridge)
    Caller-->>Agent: Direct media path established
    SBC->>Orch: BYE AI leg + archive metadata
```

![Diagram 4](./images/diagram-4.svg)


- **Speaker diarization:** Assign speaker tags directly from **channel separation** (inbound leg = caller, outbound leg = AI/human) whenever possible — it is 100% accurate and costs zero GPU cycles. Reserve acoustic clustering diarization only for multi-party caller audio (e.g., speakerphone with two people).
- **PCI-DSS scope reduction:** Intercept RFC 4733 DTMF digits **inside the SBC** before audio reaches the AI model, ASR, Kafka, or object storage. Pass masked events (`digit_received`) to the LLM so it can say "Got those last four digits" without touching PAN/CVV data.
- **SIP REFER failure fallback:** Carriers vary wildly on `REFER` support. Keep a B2BUA hairpinned fallback mode ready when a carrier returns `403`/`501`, trading minor media relay cost for reliable transfers.

---

## 7. Scaling

- **Edge media pods:** Scale on **PPS and NIC softirq CPU**, not memory or Gbps. Use stateless Kubernetes `hostNetwork` pods behind ECMP/Maglev load balancers so packets avoid double-NAT conntrack tables.
- **Voice orchestrators:** Scale horizontally on active call count (roughly 1,500–2,500 lightweight control sessions per Node.js/Rust pod — zero audio transcoding inside Node.js!). Place graceful drain timeouts equal to `max_call_duration` (or transfer live WebSocket pointers via Redis lease handoff between turns).
- **GPU inference pools:** Autoscale slowly (GPU cold-starts take 2–6 minutes with image + weight pull) so run **time-of-day predictive scheduling** plus a 25% warm headroom pool. Pack sessions by **KV budget and regional residency**, not naive round-robin.
- **10x scale breakpoint analysis (500,000 concurrent calls):**

| Component | What Breaks First at 10x | Mitigation |
|---|---|---|
| Edge SBC / UDP | Kernel conntrack exhaustion & 50 Mpps softirq lock | XDP/eBPF packet steering, DPDK/io_uring media workers |
| SIP setup storm | 20,830 CPS overwhelms Postgres session inserts | Buffer setups in Redis Streams, async batch write to Postgres |
| Recording egress | 110 TB/day saturates regional object-store PUT rate | Shard by hashed call prefix; buffer 60 s Opus segments in local NVMe |
| GPU fleet | 31,250 S2S GPUs hit single-AZ power/quota limits | Multi-AZ/multi-cloud spillover strictly inside residency zone |
| Tool webhooks | Fan-out retries stall Node orchestrators | Decouple via Kafka/BullMQ + strict 1.5 s per-tool timeouts |

---

## 8. Edge Cases & Failures

| Failure Mode | Symptom | Root Cause | Mitigation |
|---|---|---|---|
| **Echo / self-interruption loop** | AI barges in on its own voice | Missing browser AEC or speakerphone PSTN echo | Enable WebRTC AEC3; suppress barge-in during first 150 ms ramp; acoustic echo-gate correlation |
| **Ghost / stale audio replay** | Caller hears old sentence after interrupting | Stale chunk raced past cancel signal | Dual-side `gen_seq` fencing check + DataChannel `playedMs` truncation |
| **Cross-region silent failover** | EU call hits US GPU during outage | Global DNS/LB health check ignores residency | Hard region-affinity routing; fail closed or fall back to **local EU cascaded pool** |
| **PCI leak via spoken digits** | Caller speaks card instead of typing DTMF | Audio passed to STT/LLM/recording | Trigger instant PII classifier pause if voice card-read detected; instruct caller to use keypad + purge ring buffer |
| **One-way audio on PSTN** | Caller hears silence, AI hears caller | Asymmetric NAT / broken SDP media IP | Symmetric RTP latching at SBC + ICE/STUN keepalives + 3 s silent-media watchdog |
| **Tool call dead-air freeze** | 4 s silence during CRM lookup | Orchestrator awaits tool synchronously | Streaming filler/acknowledgement after 600 ms; async tool continuation with deadline cancel |
| **Carrier reconnect storm** | 2,000+ CPS floods control plane | Regional telecom trunk flap | Per-carrier token bucket (Redis Lua) + priority queue for emergency/retry-less calls |

---

## 9. Monitoring & Alerting

Standard HTTP 5xx dashboards miss 80% of voice outages — a call can return `200 OK` while sounding robotic, choppy, or 900 ms late. Track perceptual audio quality and per-hop latency continuously.

| SLI | Target (SLO) | Alert Condition | Action |
|---|---|---|---|
| Mouth-to-ear latency (P95) | <350 ms (S2S) | >380 ms for 3 min (regional) | Shed non-critical tenants to cascaded or drain hot GPU node |
| Barge-in stop latency (P95) | <80 ms | >120 ms for 5 min | Inspect SFU truncate queue & event-loop lag |
| MOS proxy / packet loss | Loss <1.5%, jitter <30 ms | Loss >3% in one PoP | Drain affected edge PoP / shift carrier route |
| S2S-to-cascaded fallback rate | <2% of calls | >5% in 5 min | Page inference on-call; check GPU OOM / thermal throttle |
| Call setup failure (SIP 5xx) | <0.1% | >0.5% for 2 min | Trip carrier circuit breaker; validate SBC health |
| PCI pause leak audit | **0** unmasked digits | >=1 detected in async DLP scan | Immediate severity-1 incident + quarantine object key |
| Residency assertion | **0** cross-border spans | >=1 tag mismatch in OTel trace | Hard block route table; alert compliance |

Emit distributed **OpenTelemetry spans per turn** (`call.turn`) tagging `poP`, `gpu_region`, `pipeline`, `gen_seq`, `eou_ms`, `ttfa_ms`, `played_ms`, and `interrupted` — never raw audio or unmasked transcripts.

---

## 10. Technology Choices

| Layer | Recommended Option | Alternative | Decision Rule |
|---|---|---|---|
| WebRTC SFU | LiveKit / Mediasoup (C++/Go, tuned cluster) | Custom libwebrtc C++ SFU | Self-host LiveKit/Go SFU unless you have a dedicated WebRTC media team |
| SIP / B2BUA SBC | Kamailio/OpenSIPS + RTPengine or FreeSWITCH | Cloud CPaaS (Twilio/Telnyx SIP) | Use managed CPaaS up to ~5k calls; own SBC peering at 50k to cut per-min margin & control PCI |
| Voice Orchestrator | Rust or Node.js 22+ (control/events only) | Python asyncio | Keep hot packet loops out of Python GIL and JS GC; use Python strictly on GPU inference |
| Primary Audio Plane | Native full-duplex S2S (streaming) | Cascaded Whisper/Conformer + LLM + TTS | S2S wins naturalness and <350 ms; keep cascaded for strict auditability & failover |
| Event Bus | NATS JetStream or Kafka | Redis Streams | NATS excels at low-jitter global fanout; Kafka wins durable replay for analytics/diarization |
| State & Leases | Regional Redis Cluster + Lua scripts | etcd / Postgres | Redis gives sub-ms fencing updates; Postgres stores durable call records and consent proof |

*Note: Vendor per-minute telecom, GPU cloud, and CPaaS rates vary substantially by contract volume and region as of December 2026 — benchmark with live carrier quotes and synthetic load tests.*

---

## 11. Interview Tips

- **Structure a 45-min answer:** 5 min clarifying residency/PSTN/latency, 7 min estimation (explicitly compute PPS + backbone Opus vs PCM!), 10 min architecture diagram, 15 min deep dive (barge-in `gen_seq`, S2S->cascaded failover, PCI DTMF pause), 8 min scaling + failure modes.
- **What separates Senior from Staff:** Seniors draw `User -> STT -> LLM -> TTS -> User`. Staff immediately break down **5.00 Mpps vs Gbps**, show why **335 ms S2S beats 610 ms cascaded**, insert a **fencing token (`gen_seq`)** for stale barge-in audio, and pin **failover inside the residency zone**.
- **Watch the follow-up trap:** *"What if the interviewer asks to cut latency by 100 ms?"* Attack in order: (1) semantic EOU instead of fixed VAD silence, (2) keep Opus to GPU edge and co-locate GPU in caller region, (3) speculative/streaming tool fill + smaller quantized S2S model. Don't waste time optimizing Node.js JSON parsing from 0.4 ms to 0.1 ms.
- **Own the trade-off on recording:** Dual-channel Opus recording costs ~11 TB/day, yet eliminates acoustic diarization errors and satisfies legal replay audits — call out consent gating before the first byte hits storage.

---

## Key Takeaways

- **Voice is latency- and PPS-bound:** At 50k concurrent calls, 5.00 Mpps edge media and a razor-thin 335 ms P95 budget dominate architecture before aggregate Gbps ever matters.
- **Keep codecs compressed over the backbone:** Carrying Opus (~5.2 Gbps) instead of decoded 24 kHz PCM (~38.4 Gbps) slashes inter-PoP bandwidth and tail jitter.
- **Separate media edge from GPU cells:** 18 edge SFU/SBC PoPs absorb jitter and NAT traversal; regional GPU cells protect utilization while honoring EU/US residency.
- **Fence every audio chunk with `gen_seq`:** Barge-in is a distributed race condition; validate generation tokens at both orchestrator and SFU/client playout buffer.
- **Maintain a hot cascaded fallback:** S2S hits <350 ms; a 20% warm STT+LLM+TTS pool absorbs GPU failures and serves strict-audit tenants without crossing borders.
- **Isolate PCI at the SBC edge:** Drop recording tee packets in memory on DTMF start and tokenize digits out of band so raw card numbers never enter AI logs or models.
- **Monitor perceptual SLIs, not HTTP 200s:** Track per-turn EOU, TTFA, barge-in stop latency, packet loss, and zero-tolerance PCI/residency assertions.

---

## Learning Resources

### YouTube (Search Terms)
- `WebRTC SFU architecture LiveKit scaling millions`
- `Building sub 300ms voice AI agents semantic turn detection`
- `SIP REFER warm transfer B2BUA Kamailio RTPengine`

### Books & Courses
- *Real-Time Communication with WebRTC* — Salvatore Loreto & Simon Pietro Romano
- *Designing Data-Intensive Applications* — Martin Kleppmann (fencing tokens, leases, and log ordering)
- *High Performance Browser Networking* — Ilya Grigorik (UDP, WebRTC, and latency physics)

### Articles
- RFC 3515 (SIP `REFER` Method) & RFC 4733 (RTP Payload for DTMF Digits)
- LiveKit engineering blog posts on edge SFU scaling and turn-detection models
- PCI Security Standards Council guidance on DTMF masking and scope reduction in contact centers

---

[← Previous: Enterprise Coding Agent Platform](../06-enterprise-coding-agent-platform/README.md) | [Next: Deep Research & Autonomous Fleet Platform →](../08-deep-research-and-autonomous-fleet-platform/README.md) | [Back to 07 - Core System Design Case Studies Index](../README.md)
