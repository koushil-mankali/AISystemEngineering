# Full-Duplex Audio & Telephony Architecture

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [04-05 - Cascading Failures & Resilience Architecture](../../04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md), [Voice and Realtime Agents](../../../AIEngineering/04-agents/16-voice-and-realtime-agents/README.md)

---

## What You'll Learn

- By the end you can weigh **cascaded (STT -> LLM -> TTS) vs native full-duplex speech-to-speech (S2S) vs hybrid** architectures across latency, tool calling, compliance, and failover.
- By the end you can specify **audio codecs and packetization** (PCM, Opus 20 ms frames, G.711 PSTN 8 kHz mu-law/A-law transcoding, and neural audio codecs / RVQ tokens).
- By the end you can architect global **WebRTC + SFU media relays** (ICE/STUN/TURN, edge PoPs near callers) alongside **SIP trunking / PSTN** integration (SBCs, DTMF, `SIP REFER` warm transfer, STIR/SHAKEN, recording consent forks).
- By the end you can budget a **<300-500 ms P95 mouth-to-ear latency pipeline** using semantic endpointing, jitter buffers with Packet Loss Concealment (PLC), speculative LLM prefill, and barge-in audio truncation sync.

---

## Introduction

Think of a global voice agent like a live television broadcast across continents, not an email thread. You cannot use TCP delivery guarantees that freeze the anchor's mouth for 600 ms to retransmit one dropped syllable; you drop the syllable, smoothly bridge the gap (**Packet Loss Concealment**), keep the relay studio close to the viewer (**edge SFU PoP**), and cut off the anchor the instant the guest starts speaking (**full-duplex barge-in**).

You already know basic STT -> LLM -> TTS wiring and barge-in concepts from [Voice and Realtime Agents](../../../AIEngineering/04-agents/16-voice-and-realtime-agents/README.md). This chapter skips single-demo wiring and builds the global media plane: codecs, WebRTC/SFU relays, SIP telephony, semantic turn-taking, jitter buffers, diarization, and tight P95 latency math.

---

## The Problem It Solves

A prototype speaking over one Node.js WebSocket in a quiet office falls apart the moment real callers dial in over LTE or landlines from another continent:

- **TCP head-of-line blocking causes robotic stalls:** WebSockets run over TCP; a single 3% cellular packet loss spikes latency by 200-500 ms while TCP waits to retransmit stale audio frames nobody cares about anymore.
- **PSTN audio breaks wideband models:** Telephone lines deliver 8 kHz G.711 mu-law/A-law audio, not 16/24 kHz linear PCM. Naive resampling or missing transcoding wrecks STT accuracy and adds clicks.
- **Energy VAD interrupts pauses and misses real turn ends:** Silence-threshold timers cut off callers thinking mid-sentence (*"my account number is... um... 4912"*) while waiting awkwardly long after *"yes, book it."*
- **Distant GPU media hops blow the 500 ms ceiling:** Routing Sydney callers straight to a US-East voice worker adds ~300 ms of round-trip physics *before* inference even starts.
- **Missing telephony controls stall enterprise launches:** Real contact centers demand DTMF keypad masking (PCI credit-card entry), warm transfers (`SIP REFER`), caller-ID attestation (STIR/SHAKEN), and dual-channel legal recording consent.

---

## Core Concepts

### Cascaded vs Native Full-Duplex S2S vs Hybrid

| Dimension | Cascaded (STT -> LLM -> TTS) | Native Full-Duplex S2S | Hybrid Fallback |
|---|---|---|---|
| **Typical turn-end P50 (edge PoP, varies)** | ~350-550 ms (with streaming + speculative prefill) | ~200-350 ms | S2S primary; cascaded for regulated/tool turns |
| **Prosody, laughter, overlap** | Lost at text bottleneck | Preserved end-to-end | High on chit-chat, deterministic on tools |
| **Audit logs & PII redaction** | Trivial (exact text before & after LLM) | Harder (requires parallel ASR transcript) | Text transcript enforced at boundary |
| **Deterministic tool calling & compliance** | Strong (mature text guardrails, pinned models) | Improving, harder to script exact wording | Strongest: route reads/writes through text LLM |
| **Vendor lock-in & unit cost** | Low (swap STT, LLM, TTS independently) | High (single-vendor stack, higher $/min) | Medium (two stacks to operate) |

```mermaid
flowchart LR
  C["Caller Audio (WebRTC / PSTN)"] --> SFU["Edge Media Node / SFU (nearest PoP)"]
  SFU -->|"Fast path: Native S2S"| S2S["Full-Duplex S2S Model (audio tokens in/out)"]
  SFU -->|"Regulated / tool path: Cascaded"| STT["Streaming STT + Semantic EOU"]
  STT --> LLM["LLM (speculative prefill)"]
  LLM --> TTS["Streaming TTS"]
  S2S --> OUT["Mix + Interrupt Gate -> SFU"]
  TTS --> OUT
  SFU -->|"Parallel fork"| REC["Recording + Diarization + Audit"]
```

![Diagram 1](./images/diagram-1.svg)


### Audio Codecs, Packetization & Neural RVQ Tokens

Choosing the right codec at each leg avoids double-transcoding distortion and cuts bandwidth:

| Codec | Sample Rate / Format | Frame Size | Typical Bitrate | Where It Lives |
|---|---|---|---|---|
| **Linear PCM (s16le)** | 16 kHz (ASR) / 24 kHz (TTS) uncompressed | 10-20 ms chunks | 256-384 kbps | In-memory inside media node & model API boundary |
| **Opus** | 48 kHz internal (adaptive 8-48 kHz) | **20 ms** standard | 16-64 kbps (FEC/DTX) | **WebRTC** browser/mobile edge with built-in PLC & in-band FEC |
| **G.711 (PCMU / PCMA)** | **8 kHz** 8-bit companded (mu-law US/JP, A-law EU) | **20 ms** (160 B payload) | 64 kbps | Legacy **PSTN / SIP** trunks (narrowband, no wideband consonants) |
| **Neural Codecs (e.g., EnCodec/Mimi-style RVQ)** | Discrete **Residual Vector Quantization** tokens | 12.5-80 Hz token frames | ~1-24 kbps | Native S2S model latent space (acoustic + semantic codebooks) |

Why **20 ms** frames? Smaller frames (10 ms) double packet header overhead (IP+UDP+RTP = ~40 bytes vs 40-160 bytes audio); larger frames (60 ms) add 40 ms of dead serialization delay *before* the packet even leaves the phone.

### WebRTC + SFU Media Relays vs SIP Trunking / PSTN

- **WebRTC + Selective Forwarding Unit (SFU):** Unlike P2P WebRTC (which breaks behind symmetric corporate NATs), an SFU (LiveKit/Pipecat-style edge media node) acts as a **smart RTP router**. Clients discover paths via **ICE** (gathering host, **STUN** server-reflexive, and **TURN** relay candidates), negotiate DTLS-SRTP encryption, and stream **Opus over UDP** to the nearest regional PoP — then traverse private cloud backbone fiber (not public internet) to the GPU region.
- **SIP trunking & PSTN integration:** Telecom carriers speak **SIP** (signaling, TCP/TLS) + **RTP/SRTP** (G.711 media, UDP) terminated by a **Session Border Controller (SBC)** that enforces firewalling, codec transcoding, and carrier failover. Production telephony requires:
  - **DTMF (`RFC 4733` telephone-event):** Captures keypad digits *out-of-band* for PCI-safe card/PIN entry so raw digits bypass STT and LLM logs.
  - **Warm transfer (`SIP REFER`):** Agent briefs a human specialist on a whisper leg, then bridges caller and human cleanly via `REFER` or B2BUA re-INVITE.
  - **STIR/SHAKEN:** Cryptographic caller-ID attestation (`A`/`B`/`C` levels) required on US PSTN outbound calls to avoid carrier spam blocking.
  - **Recording consent fork:** Fork dual-channel RTP (`inbound` caller track + `outbound` agent track) via **SIPREC** *after* consent prompt playback, avoiding mono speaker-bleed confusion.

### Semantic Endpointing, Diarization, Jitter Buffers & PLC

- **Semantic turn-taking (endpointing):** Classic energy VAD only measures decibels. Production voice stacks pair energy VAD with a **small streaming end-of-utterance (EOU) classifier** over audio + partial transcript tokens to separate a thinking pause (*"my zip code is..."* -> wait 800-1200 ms) from a completed turn (*"yes, send the link"* -> commit in ~90-150 ms) and backchannels (*"mm-hmm"*, *"yeah"* -> do not trigger barge-in!).
- **Adaptive jitter buffer + PLC:** Packets over cellular UDP arrive out of order and bunched up. A jitter buffer holds **40-80 ms** (2-4 Opus frames) so out-of-order packets reorder cleanly; if a packet is lost or arrives past its playout deadline (**late drop**), **Packet Loss Concealment (PLC)** extrapolates pitch/envelope for 1-3 frames instead of playing jarring zeroed silence.
- **Real-time speaker diarization:** On mono PSTN lines with two humans in the room (e.g., speakerphone), dual-channel splitting cannot separate them. Streaming speaker-embedding models (sliding 0.5-1.5 s windows) tag `speaker_0` vs `speaker_1` so the agent does not treat background TV or a bystander as the primary caller.

```mermaid
flowchart TD
  P["Caller Phone (Opus/UDP or PSTN G.711)"] -->|"ICE/STUN/TURN or SBC"| POP["Edge SFU / Media Node (30 ms away)"]
  POP -->|"Jitter Buffer (40-80 ms) + PLC"| DEC["Decode -> 16 kHz PCM + Denoise"]
  DEC --> EOU["VAD + Semantic EOU + Backchannel Filter"]
  DEC --> DIA["Streaming Diarization (if mono PSTN)"]
  EOU -->|"Partial transcript"| SPEC["Speculative LLM Prefill (cancel if revised)"]
  EOU -->|"EOU commit"| GEN["Final LLM / S2S Turn + Tool Gate"]
  GEN -->|"Chunked audio + playback cursor"| POP
  POP -->|"Opus/SRTP (20 ms frames)"| P
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

Here is the hop-by-hop **<500 ms P95 budget** from the caller finishing their last syllable to the first syllable of agent audio leaving the speaker, plus how **barge-in truncation sync** keeps conversation state honest:

1. **Edge ingress (UDP + jitter buffer):** Caller's 20 ms Opus packet rides ICE/UDP to the nearest regional SFU (~15-35 ms). Keep the SFU regional so network jitter stays tight.
2. **Semantic EOU + streaming STT tail:** Because STT decodes incrementally *while* the caller talks, waiting for finalization takes only ~40-60 ms once the semantic EOU classifier fires (~80-120 ms).
3. **Speculative LLM prefill:** Start warming the LLM KV cache on **stable partial transcripts** *before* EOU commits (cancel if the caller amends the sentence). This shaves 60-150 ms off TTFT at the cost of extra wasted prefill tokens — worth it on voice!
4. **First-clause TTS streaming:** Flush text to streaming TTS on the first prosodic phrase boundary (comma/clause, not waiting for a full paragraph), yielding TTFB ~60-100 ms.
5. **Playout + playback cursor tracking:** The SFU tracks exact **samples/milliseconds actually played** out to the caller.
6. **Barge-in truncation sync:** If the caller interrupts at 1.4 seconds while the TTS server already generated 4.5 seconds of audio, the SFU immediately flushes its outbound ring buffer, sends `response.cancel` to the LLM/TTS, and **truncates the assistant's message in conversation history at 1.4 s** so the LLM never believes the user heard words that were dropped!

```mermaid
sequenceDiagram
  participant Caller as "Caller (Phone / Browser)"
  participant SFU as "Edge SFU (Playback Cursor)"
  participant Pipe as "STT + EOU + LLM"
  participant TTS as "Streaming TTS"
  Caller->>SFU: Opus 20ms frames (user asks question)
  SFU->>Pipe: Streaming PCM + partial tokens
  Pipe-->>Pipe: Speculative KV prefill on partial transcript
  Pipe->>TTS: EOU commit -> clause 1 tokens
  TTS-->>SFU: Chunk 1..N (4.5s generated audio)
  SFU->>Caller: Plays 0.0s .. 1.4s
  Caller->>SFU: Barge-in speech (non-backchannel)
  SFU->>Caller: Flush outbound buffer immediately
  SFU->>Pipe: Cancel generation + truncate assistant text at 1.4s
  SFU->>TTS: Abort stream
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable Node.js/TypeScript script (Node 22.18+/24+/26+ natively) executes two core engineering checks: **(A)** a 10,000-turn Monte Carlo P50/P95/P99 latency-budget simulator comparing three architectures (illustrative placeholder stage medians, *not* vendor benchmarks), and **(B)** a 20 ms Opus frame **adaptive jitter buffer** demonstrating reordering, packet loss, late drops, and PLC.

```ts
// Voice latency-budget Monte Carlo simulator + jitter buffer / PLC (node demo3.ts)
function mulberry32(seed: number) {
  return () => {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const logNormal = (rand: () => number, medianMs: number, sigma: number) =>
  medianMs * Math.exp(sigma * Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-9))) * Math.cos(2 * Math.PI * rand()));

type Stage = { name: string; medianMs: number; sigma: number };
function simulatePipeline(label: string, stages: Stage[], runs = 10_000) {
  const rand = mulberry32(20261219);
  const totals = Array.from({ length: runs }, () => stages.reduce((s, st) => s + logNormal(rand, st.medianMs, st.sigma), 0)).sort((a, b) => a - b);
  const pct = (p: number) => Math.round(totals[Math.floor(p * (runs - 1))]);
  const under500 = ((totals.filter((t) => t <= 500).length / runs) * 100).toFixed(1);
  console.log(`${label.padEnd(36)} P50=${pct(0.5)}ms  P95=${pct(0.95)}ms  P99=${pct(0.99)}ms  <=500ms: ${under500}%`);
}

console.log("=== Voice Turn-End-to-First-Audio (Illustrative Parameters) ===");
simulatePipeline("Cascaded (distant GPU, WS/TCP)", [
  { name: "net_up_tcp_retrans", medianMs: 85, sigma: 0.45 }, { name: "endpointing_vad", medianMs: 280, sigma: 0.2 },
  { name: "stt_final", medianMs: 140, sigma: 0.25 }, { name: "llm_ttft", medianMs: 240, sigma: 0.3 },
  { name: "tts_ttfb", medianMs: 130, sigma: 0.25 }, { name: "net_down", medianMs: 85, sigma: 0.35 },
]);
simulatePipeline("Cascaded (edge PoP, WebRTC, spec)", [
  { name: "net_up_udp", medianMs: 25, sigma: 0.25 }, { name: "semantic_eou", medianMs: 90, sigma: 0.22 },
  { name: "stt_streaming_tail", medianMs: 45, sigma: 0.22 }, { name: "llm_ttft_prefilled", medianMs: 110, sigma: 0.22 },
  { name: "tts_ttfb", medianMs: 70, sigma: 0.2 }, { name: "net_down_plus_jb", medianMs: 45, sigma: 0.2 },
]);
simulatePipeline("Native S2S (edge PoP, WebRTC)", [
  { name: "net_up_udp", medianMs: 25, sigma: 0.25 }, { name: "eou_internal", medianMs: 60, sigma: 0.2 },
  { name: "s2s_model_ttfa", medianMs: 165, sigma: 0.24 }, { name: "net_down_plus_jb", medianMs: 45, sigma: 0.2 },
]);

// --- Part B: 20 ms Opus Frame Jitter Buffer + PLC ---
type Packet = { seq: number; arrivalMs: number };
const FRAME_MS = 20, PLAYOUT_DELAY_MS = 60; // 3-frame jitter buffer
const incoming: Packet[] = [
  { seq: 0, arrivalMs: 2 }, { seq: 2, arrivalMs: 44 }, { seq: 1, arrivalMs: 31 }, // 2 before 1
  { seq: 3, arrivalMs: 64 }, { seq: 5, arrivalMs: 105 }, // seq 4 dropped
  { seq: 6, arrivalMs: 195 }, { seq: 7, arrivalMs: 148 }, // seq 6 arrives after 180ms deadline
];
const buf = new Map<number, Packet>();
let played = 0, plc = 0, lateDrops = 0;
const log: string[] = [];
for (let playSeq = 0; playSeq < 8; playSeq++) {
  const playoutTimeMs = PLAYOUT_DELAY_MS + playSeq * FRAME_MS;
  for (const pkt of incoming) {
    if (pkt.arrivalMs <= playoutTimeMs && pkt.seq >= playSeq && !buf.has(pkt.seq)) buf.set(pkt.seq, pkt);
  }
  const ready = buf.get(playSeq);
  if (ready) {
    buf.delete(playSeq); played++;
    log.push(`seq=${playSeq} @${playoutTimeMs}ms -> PLAY (arrived ${ready.arrivalMs}ms)`);
  } else {
    const late = incoming.find((p) => p.seq === playSeq); plc++;
    if (late) { lateDrops++; log.push(`seq=${playSeq} @${playoutTimeMs}ms -> PLC (late drop: arrived ${late.arrivalMs}ms)`); }
    else log.push(`seq=${playSeq} @${playoutTimeMs}ms -> PLC (lost)`);
  }
}

console.log("\n=== Adaptive Jitter Buffer (frame=20ms, target_delay=60ms) ===");
for (const line of log) console.log(line);
console.log(`Summary: played=${played}, plc=${plc}, lateDrops=${lateDrops}`);
```

Verified output from running `node demo3.ts`:

```text
=== Voice Turn-End-to-First-Audio (Illustrative Parameters) ===
Cascaded (distant GPU, WS/TCP)       P50=992ms  P95=1211ms  P99=1326ms  <=500ms: 0.0%
Cascaded (edge PoP, WebRTC, spec)    P50=392ms  P95=461ms  P99=495ms  <=500ms: 99.2%
Native S2S (edge PoP, WebRTC)        P50=299ms  P95=384ms  P99=423ms  <=500ms: 100.0%

=== Adaptive Jitter Buffer (frame=20ms, target_delay=60ms) ===
seq=0 @60ms -> PLAY (arrived 2ms)
seq=1 @80ms -> PLAY (arrived 31ms)
seq=2 @100ms -> PLAY (arrived 44ms)
seq=3 @120ms -> PLAY (arrived 64ms)
seq=4 @140ms -> PLC (lost)
seq=5 @160ms -> PLAY (arrived 105ms)
seq=6 @180ms -> PLC (late drop: arrived 195ms)
seq=7 @200ms -> PLAY (arrived 148ms)
Summary: played=6, plc=2, lateDrops=1
```

- **Independent-stage caveat:** Real voice pipelines have *correlated* tail spikes (a congested region raises network + GPU queue latency together), so production P95/P99 sits noticeably higher than an independent Monte Carlo sum — always measure end-to-end audio-loopback timestamps in production.
- **Reordering worked seamlessly:** `seq=2` arrived 13 ms before `seq=1`, yet the 60 ms jitter buffer emitted `seq=1 @80ms` and `seq=2 @100ms` cleanly in order.
- **Late drops protect real-time latency:** `seq=6` actually arrived, but 15 ms past its 180 ms deadline; playing it late would stall every subsequent frame, so an audio stack triggers PLC and drops it. Real adaptive buffers (like WebRTC NetEQ) stretch/shrink target delay smoothly inside silence gaps rather than holding a fixed 60 ms.

---

## Real-World Examples / In Practice

| Name | Category | Why It Matters |
|---|---|---|
| **LiveKit / Daily / Pipecat** | WebRTC SFU & agent orchestration | Edge media PoPs, ICE/TURN, SIP bridges, semantic turn-detection plugins |
| **Twilio / Telnyx / Plivo + SBC** | SIP trunking / PSTN | G.711 termination, DTMF, `SIP REFER` transfers, STIR/SHAKEN, SIPREC recording |
| **WebRTC NetEQ** | Adaptive jitter buffer & PLC | Gold-standard open-source C++ buffer balancing jitter vs playout delay |
| **Deepgram / AssemblyAI / Whisper-streaming** | Streaming STT | Low-latency partial transcripts feeding speculative prefill |
| **Cartesia / ElevenLabs Flash / S2S APIs** | Streaming TTS & native S2S | Sub-100 ms TTFB neural TTS vs full-duplex native audio models (varies by region) |

**Important nuance:** Moving the *LLM* closer to users is rarely as practical as moving the **SFU / media relay + SBC** closer to users. Put LiveKit/TURN nodes in 6-15 global PoPs so lossy last-mile cellular UDP terminates inside 20-35 ms; haul clean jitter-buffered media across private backbone links to fewer regional GPU hubs.

### Practical meaning for Node.js backend engineers

Node.js belongs in the **control plane** (room tokens, SIP webhooks, tool execution, billing, DB state, recording consent state machines) — **not** decoding 1,000 concurrent Opus streams or running DSP on one JS event loop where a 40 ms GC pause ruins audio playout.

```ts
// Pseudocode: Node.js control plane handles barge-in truncation + SIP warm-transfer signaling
async function handleBargeIn(sessionId: string, playedMs: number, fullText: string, cps = 15) {
  const spokenChars = Math.max(0, Math.floor((playedMs / 1000) * cps));
  const truncatedText = fullText.slice(0, spokenChars).trimEnd();
  await db.saveMessageTruncation(sessionId, truncatedText, playedMs);
  await mediaControlPlane.send({ sessionId, cmd: "truncate_and_flush", playedMs });
}
```

- **Decouple media plane from JS GC:** Run C++/Rust/Go SFUs and DSP workers on dedicated CPU-pinned pods; let Node.js dispatch control messages over gRPC/NATS/Redis.
- **Keep `playedMs` authoritative from the media plane:** Estimate truncation from real TTS word/character timestamps when available (`cps` above is only a rough fallback).
- **Turn off HTTP/event-loop blocking on live calls:** Push call-end transcript summarization and CRM sync onto BullMQ *after* hangup.

---

## Trade-offs and When NOT to Use It

| Choice | Gain | Cost | Avoid When |
|---|---|---|---|
| **Native full-duplex S2S** | Lowest latency, natural laughter/overlap | High $/min, weaker audit/guardrail control | Regulated finance/health disclosures needing exact scripts |
| **Cascaded (edge PoP + spec)** | Cheap, swappable models, exact text logs | Extra hops, slightly higher P95, complex tuning | Companion apps where emotional prosody is the whole product |
| **WebRTC (UDP) + SFU** | Immune to TCP HoL stalls, native FEC/PLC | TURN relay egress bills, NAT/firewall complexity | Internal office tools over reliable fiber LAN |
| **Global PoP SFUs** | Cuts last-mile jitter & RTT drastically | Multi-region routing & SIP trunk ops | Small single-country deployment with 1 region of callers |

Do **not** deploy multi-region SFUs + SIPREC + speculative LLM prefill for an internal voicemail transcriber or async voice-note bot. A simple WebSocket upload + batch STT job costs 5x less and has zero jitter-buffer complexity.

---

## Failure Modes and Debugging

- **Ghost barge-in on caller speakerphone:** The agent hears its *own* voice echoing off the caller's kitchen wall and interrupts itself endlessly. *Fix:* Enable **Acoustic Echo Cancellation (AEC)** on WebRTC clients; on PSTN (where you lack client AEC), run server-side reference subtraction plus higher interrupt energy threshold while agent audio plays.
- **Stalled calls on corporate firewalls:** Strict enterprise networks block UDP ports entirely. *Fix:* Always deploy **TURN over TLS on TCP port 443** as the final ICE fallback — accept higher jitter only for users who truly cannot pass UDP.
- **Silent one-way audio (classic SIP bug):** Signaling succeeds (`200 OK`) but caller hears dead air because SDP advertises a private container IP (`10.x.x.x`) instead of the SBC's public IP. *Fix:* Verify SDP `c=`/`m=` lines and enable symmetric RTP / ICE on the SBC.
- **Speculative prefill storm:** Noisy cafes emit rapid partial transcripts every 100 ms, launching 10 parallel LLM prefills per utterance and spiking GPU costs. *Fix:* Debounce speculative prefill until partial tokens stabilize for e.g. 150-200 ms, and abort immediately via `AbortController` when the prefix diverges.
- **Truncated PCI digits leaking to logs:** Caller types a credit card via DTMF while STT stays active. *Fix:* Mute audio forwarding to STT during DTMF capture, ingest `RFC 4733` events strictly in a PCI-scoped handler, and mask audio recordings over the capture window.

---

## Common Misconceptions

- **"WebSockets are fast enough for global voice agents."** False. WebSockets inherit **TCP head-of-line blocking**; on mobile networks with 2-5% packet loss, retransmissions freeze real-time audio long after the frame's playout window expires. Use WebRTC/UDP for the last mile.
- **"Adding more CPU fixes P99 voice latency."** False. Physics dominates first: crossing an ocean over TCP adds hundreds of milliseconds no GPU upgrade can buy back. Move **media termination to regional edge PoPs** and fix endpointing before buying faster GPUs.
- **"Silence for 500 ms means the user finished speaking."** False. Humans pause 600-1,000 ms mid-number or while thinking. Semantic EOU models + backchannel detection dramatically outperform raw decibel timers.
- **"Mono call recordings are fine for compliance and analytics."** False. Overlapping speech during barge-ins blurs caller and agent together, ruining diarization, hallucination evals, and dispute evidence. Always fork **dual-channel (stereo)** recordings at the SFU/SBC.

---

## Choosing Cascaded vs Native S2S vs Hybrid for Your Situation

1. **Must every spoken promise pass strict word-for-word compliance or deterministic tool guardrails?**
   - *Yes (banking, healthcare intake, legal):* Use **cascaded** (or hybrid falling back to cascaded for regulated flows) so text guardrails gate TTS before sound plays.
   - *No (casual tutoring, companion, concierge):* **Native full-duplex S2S** shines on latency and natural turn overlap.
2. **Are your callers connecting from browsers/apps or dialing regular phone numbers?**
   - *Apps/browsers:* **WebRTC + Opus (20 ms) + SFU** for wideband clarity, AEC, and low loss sensitivity.
   - *PSTN/mobile dial-in:* Add a **SIP trunk + SBC** handling G.711 8 kHz transcoding, DTMF, `SIP REFER`, and STIR/SHAKEN.
3. **Is budget constrained on GPU spend vs tail latency?**
   - *Cost-sensitive:* Cascaded with swap-in cheap STT/TTS and debounced speculative prefill only on long queries.
   - *Sub-350 ms P50 UX mandatory:* Native S2S at edge PoPs, reserving dual-channel ASR strictly for async auditing.

---

## Interview Tips

When asked *"Design a global AI customer-support phone agent handling 10,000 concurrent calls under 450 ms latency"*:

- **Draw the two planes immediately:** Put **Node.js/control plane** (SIP webhooks, auth, tool calls, CRM sync) separate from the **media plane** (regional SFUs/SBCs handling Opus/G.711, AEC, jitter buffers, PLC).
- **Walk the millisecond budget out loud:** Add up `net_up (UDP/edge PoP) + semantic EOU + streaming STT tail + speculative LLM TTFT + clause-1 TTS TTFB + net_down/jitter buffer`, explicitly calling out TCP HoL blocking and correlated P99 spikes.
- **Name the telephony essentials:** PSTN **8 kHz G.711** transcoding, **DTMF (`RFC 4733`)** PCI isolation, **`SIP REFER`** warm transfer, **STIR/SHAKEN**, and **dual-channel SIPREC** recording consent forks.
- **Differentiator insight:** Explain **barge-in playback-cursor truncation** — tracking *exactly* how many ms the caller heard before interrupting, then mutating assistant conversation history so the model stays grounded in what was actually spoken.

---

## Exercises

1. **Easy — Codec Bitrate Calculation:** How many bytes of raw audio payload leave a phone per second for **G.711 8 kHz 8-bit** (`20 ms` frames) vs **Opus** at `32 kbps`, and how many packets/sec does each generate (excluding IP/UDP/RTP headers)?
   <details><summary>Answer</summary>
   Both `20 ms` frame rates produce **50 packets/sec**. G.711 payload: `8,000 samples/sec * 1 byte = 8,000 B/s` (`160 bytes/packet`, 64 kbps). Opus @ 32 kbps: `4,000 B/s` (`80 bytes/packet`) — half the payload with far wider audio bandwidth and built-in FEC/PLC.
   </details>

2. **Medium — Jitter Buffer Trade-off:** In the hands-on demo, `seq=6` arrived at `195 ms` against a `180 ms` playout deadline (`60 ms` target delay) and became a late drop. What target playout delay saves `seq=6`, and why shouldn't you hardcode that larger value for every caller?
   <details><summary>Answer</summary>
   Increasing target delay to **>=75 ms** (rounded to 4 frames = **80 ms**) makes `seq=6`'s deadline `80 + 6*20 = 200 ms`, rescuing it. You shouldn't hardcode 80-120 ms globally because every extra 20 ms adds directly to **mouth-to-ear latency** on healthy fiber connections; adaptive buffers expand only when measured jitter rises, then shrink during silence.
   </details>

3. **Medium — PSTN Compliance Checklist:** Your browser-based voice bot now gets an enterprise phone number. List four capabilities a WebRTC-only architecture does *not* automatically give you.
   <details><summary>Answer</summary>
   (1) **G.711 8 kHz mu-law/A-law transcoding** via SBC/SIP trunk, (2) **out-of-band DTMF (`RFC 4733`)** for PCI-safe keypad input, (3) **STIR/SHAKEN attestation** on outbound calls to prevent spam-flagging, and (4) **`SIP REFER` warm transfers** to hand callers seamlessly to human agents.
   </details>

4. **Hard — Barge-In State Race:** A caller speaks over an agent playing a refund confirmation (*"Your refund of $400 has been submitted and your confirmation code is..."*). They interrupt right before *"submitted"*. What two bugs happen if you skip playback-cursor truncation?
   <details><summary>Answer</summary>
   (1) **Conversational hallucination:** The LLM believes it already read the confirmation code and replies *"As I just gave you..."* when the caller never heard it. (2) **Side-effect ambiguity:** If the underlying refund API *did* execute before barge-in, the agent must keep the factual tool output in state while truncating only the *spoken assistant text* — never conflate *"words the user heard"* with *"DB mutations that committed."*
   </details>

5. **Hard — Regional Placement Math:** Users are in Tokyo, London, and Dallas, while your H200 S2S GPUs run only in Virginia (`us-east`). Explain why placing **SFU/SBC media PoPs** in Tokyo, London, and Dallas still helps even when the GPU remains in Virginia.
   <details><summary>Answer</summary>
   Lossy cellular/PSTN hops cause packet loss, reordering, and NAT failures; keeping SFU/TURN nodes regional terminates UDP within ~15-30 ms, runs Opus FEC/jitter smoothing early, and carries clean media over **managed cloud backbone fiber** with far lower packet-loss variance and fewer TCP/TLS handshake stalls than public-internet paths straight from Tokyo to Virginia.
   </details>

---

## Key Takeaways

- **Do not run real-time voice over global TCP/WebSockets:** Use **WebRTC + Opus (20 ms frames) + regional SFU PoPs** so cellular loss triggers PLC rather than head-of-line stalls.
- **Keep Node.js in the control plane:** Offload RTP forwarding, AEC, jitter buffers, and transcoding to dedicated C++/Rust/Go media workers isolated from JS garbage-collection pauses.
- **Design telephony from day one for PSTN:** Budget for G.711 8 kHz transcoding, SBC failover, `RFC 4733` DTMF masking, `SIP REFER` warm transfers, STIR/SHAKEN, and dual-channel recording forks.
- **Semantic endpointing beats silence timers:** Pair VAD with a semantic EOU classifier and backchannel filter, and warm LLM caches via debounced **speculative prefill**.
- **Track the playback cursor on barge-in:** Truncate *spoken assistant history* at exact played milliseconds while preserving committed tool-call state separately.
- **Hybridize cascaded and native S2S intentionally:** Native S2S wins natural overlap and latency; cascaded wins audit logs, deterministic guardrails, and vendor flexibility.

---

## Learning Resources

### YouTube (Search Terms)
- `WebRTC SFU ICE STUN TURN NetEQ jitter buffer explained`
- `LiveKit Pipecat voice AI architecture SIP trunking`
- `Semantic endpointing turn detection voice agents`
- `Cascaded vs speech-to-speech realtime AI latency budget`

### Books & Courses
- *WebRTC for the Curious* (open community book — ICE, DTLS-SRTP, RTP/RTCP, jitter buffers)
- *High Performance Browser Networking* — Ilya Grigorik (UDP, WebRTC, TCP head-of-line blocking)
- *Practical VoIP* / SIP RFC 3261 overview tutorials (SBC, RTP, DTMF RFC 4733, SIP REFER)

### Articles
- RFC 6716 (Opus codec), RFC 4733 (DTMF RTP events), RFC 7865 (SIPREC recording)
- WebRTC NetEQ design notes on adaptive jitter buffering and Packet Loss Concealment
- LiveKit / Daily engineering posts on global edge PoPs, TURN over TLS, and voice latency budgets
- STIR/SHAKEN FCC/ATIS caller-ID attestation primers

---

[← Previous: Durable Execution & Sandbox Isolation Internals](../02-durable-execution-and-sandbox-isolation-internals/README.md) | [Next: 06 - Statistical Evals, Security & Governance →](../../06-statistical-evals-security-and-governance/README.md) | [Back to 05 - Agent Infra, Sandboxes & Realtime Index](../README.md)
