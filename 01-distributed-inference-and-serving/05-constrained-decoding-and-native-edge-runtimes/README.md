# Constrained Decoding & Native Edge Runtimes

> **Track:** P0 — Core Architect | **Estimated Time:** 1.75 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [Structured Outputs](../../../AIEngineering/02-working-with-llms/08-structured-outputs/README.md), [Edge and In-Browser AI](../../../AIEngineering/07-production/12-edge-and-in-browser-ai/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Explain how **Outlines** and **XGrammar** compile JSON Schema / EBNF / CFG into FSM/PDA **vocabulary bitmasks** — handling multi-character token boundaries and zero-overhead CPU-GPU overlap.
- Use **jump-forward decoding** (compressed FSM) to bypass GPU forward passes for deterministic JSON syntax, and guard against catastrophic **grammar-compilation DoS**.
- Architect native edge deployments across **CoreML / MLX** (Apple Silicon unified memory), **ExecuTorch** (mobile/NPU delegates), and **ONNX Runtime / Qualcomm NPU / TensorRT edge**.
- Design **split / cascaded edge-cloud systems** handling privacy routing, thermal throttling, memory-pressure eviction, and delta-compressed OTA model updates.

---

## Introduction

Think of two different ways to make a form impossible to fill out wrong. On a server, you can validate the finished form after submission and yell "missing comma, retry!" — or you can gray out every invalid key on the keyboard *before* the user presses it. **Constrained decoding** grays out invalid vocabulary tokens at every decode step so malformed JSON becomes mathematically impossible.

Now ask the second question: why send that request over the ocean to an H100 cluster at all if the user's laptop or phone already has an NPU sitting idle? **Native edge and split edge-cloud runtimes** move lightweight inference onto local unified memory and NPUs, saving cloud dollars and protecting sensitive data while escalating hard prompts cleanly to the datacenter.

Basic JSON-schema API usage and WebGPU browser demos are already covered in [Structured Outputs](../../../AIEngineering/02-working-with-llms/08-structured-outputs/README.md) and [Edge and In-Browser AI](../../../AIEngineering/07-production/12-edge-and-in-browser-ai/README.md). This chapter focuses on the **engine internals** and **mobile/desktop production architectures**.

---

## The Problem It Solves

**Part A — Constrained Decoding Internals:**
- **Retry loops waste TTFT and cost:** Asking the LLM to "only output JSON" and retrying `JSON.parse()` failures doubles latency and still fails on nested schemas or tool calls.
- **Naive per-token regex checks stall the GPU:** Running a CPU regex across 128,256 vocabulary strings on every decode step takes milliseconds on Node/Python CPU threads — ruining decode ITL when the GPU step itself takes 15 ms!
- **Unbounded dynamic schemas are a DoS vector:** Compiling an untrusted user-supplied JSON Schema with deeply nested `oneOf` or massive `minLength/maxLength` regex quantifiers can blow up NFA→DFA state counts exponentially and freeze the serving worker.

**Part B — Native Edge & Split Runtimes:**
- **Cloud-only round trips break UX and privacy:** Network latency, offline airplanes, and regulated local records (on-device audio transcripts, private mail, photos) make cloud calls unacceptable for fast classification, summarization, and autocomplete.
- **Thermal & memory crashes:** Unlike server GPUs cooled by datacenter chillers, phones throttle clock speeds after 10–30 seconds of sustained NPU/GPU load and aggressively `SIGKILL` background apps exceeding OS RAM jetsam limits.

---

## Core Concepts

### Part A: FSM / PDA Compilation & Vocabulary Bitmasking

Regular grammars (fixed JSON objects, regexes, enums) compile into a **Finite State Machine (FSM / DFA)**. Recursive grammars (arbitrary nested JSON arrays/objects, SQL, Python ASTs) require a **Pushdown Automaton (PDA / Context-Free Grammar)** with a state stack.

For a vocabulary of size `V` (e.g., `128,256` tokens), checking validity at runtime reduces to a tiny **bitmask** of `ceil(V / 32)` `uint32` words (~16 KiB per state!):

- Before softmax, apply `logits[i] = -Infinity` wherever bit `i` is `0`.
- **Multi-character & Unicode token boundaries:** One BPE token like `{"ok":true` spans *multiple* grammar transitions, while a multi-byte UTF-8 emoji might split across two consecutive tokens. Compilers walk the raw byte/char trie so every partial transition lands in a valid intermediate DFA/byte state (and avoids naive string-boundary bugs or "token healing" splits).

| Engine / Technique | Grammar Class | Key Optimization | Trade-off |
|---|---|---|---|
| **Outlines** | Regex / JSON Schema (via FSM) | Precomputes state → allowed-token index once per schema | Fast runtime, but huge compile time on large/dynamic regexes |
| **XGrammar** | Full CFG / EBNF / JSON Schema (PDA) | **Adaptive token mask cache** splits vocab into context-independent (precomputed!) vs context-dependent tokens checked lazily | Sub-millisecond masking & fast compile; dominant in vLLM/SGLang |
| **SGLang Compressed FSM** | Regex / JSON | **Jump-forward decoding** merges linear single-transition chains into one literal string append | Skips GPU forward passes on fixed JSON syntax keys/punctuation |
| **llguidance** | Earley parser + byte trie | Extremely fast lazy on-the-fly Earley bitmask generation per step | Handles wildly dynamic per-request schemas with minimal upfront compile |

### CPU-GPU Overlap for Zero-Overhead Masking

Even a fast 100 µs bitmask lookup adds latency if executed *synchronously* between GPU decode steps. Production engines overlap them on separate threads/streams:

1. While the **GPU** runs forward pass for step `t`, a **CPU worker thread** advances the FSM/PDA using step `t-1`'s already-chosen token and builds step `t`'s 16 KiB `uint32` bitmask in pinned memory.
2. Copy the 16 KiB mask asynchronously over PCIe (`< 5 µs`) and fuse the `-Infinity` mask directly into the GPU sampling kernel.
3. Net visible overhead: **near zero** for schemas that compile in time.

### Catastrophic Grammar Compilation Traps (DoS Risk)

Certain valid JSON Schema constructs explode FSM/DFA compilation time or memory:
- Nested quantifiers (`^(a+)+$`) or huge bounded repetitions (`^[a-z]{50,500}$`).
- Giant enums (thousands of UUIDs/SKUs creating massive trie fan-out) — prefer **RAG/tool lookup** or prefix-trie constrained IDs lazily rather than baking 50,000 strings into a single regex!
- Deeply recursive `anyOf`/`oneOf` unions sent dynamically on every request (no cache hit).

**Rule:** Always **cache compiled grammars by canonical schema hash**, enforce a strict **compile timeout + max state/node budget**, and reject pathological dynamic schemas at the API gateway before they hit the GPU scheduler.

```mermaid
flowchart LR
  S["JSON Schema / EBNF"] --> G{"Cache Hit (schema_sha256)?"}
  G -->|"Yes"| M["Load Compiled FSM / PDA"]
  G -->|"No"| B["Budgeted Compile (timeout + state cap)"]
  B -->|"Exceeded"| Err["HTTP 400 schema_too_complex"]
  B --> M
  M --> O["CPU Thread: Build 16 KiB Bitmask (overlapped)"]
  O --> J{"Only 1 valid token chain?"}
  J -->|"Yes (Jump-Forward)"| App["Append Literal Directly (0 GPU steps)"]
  J -->|"No"| GPU["GPU Kernel: Apply -Inf Mask + Sample"]
```

![Diagram 1](./images/diagram-1.svg)


---

### Part B: Native Edge & Split Edge-Cloud Runtimes

Moving from WebGPU demos to shipping native desktop/mobile AI means targeting each platform's **hardware accelerator and unified memory pool** directly:

| Runtime | Target Hardware | Memory / Acceleration Strength | Ideal Role |
|---|---|---|---|
| **MLX** | Apple Silicon Macs (M-series) | Zero-copy unified memory across CPU/GPU; Python/Swift/C APIs | Local developer tools, desktop agents, privacy-first RAG |
| **CoreML** | iOS / macOS (ANE + GPU + CPU) | Targets **Apple Neural Engine** at ultra-low watts via stateful KV cache | Always-on summarization, intent routing, voice wakeup |
| **ExecuTorch** | iOS / Android (Vulkan, CoreML, Qualcomm QNN) | Tiny runtime footprint; pluggable **NPU delegates**; PyTorch export path | Cross-platform mobile SDKs shipping 1B–4B quantized models |
| **ONNX Runtime** | Windows/Linux/Android/Qualcomm Hexagon NPU | Broad execution providers (DirectML, QNN, TensorRT, OpenVINO) | Enterprise cross-OS apps & IoT/kiosk deployments |
| **TensorRT Edge / Jetson** | Embedded NVIDIA robotics & automotive | INT4/FP8 fused Tensor Core engines, deterministic latency | Robotics perception, real-time factory/vehicle edge |

*Actual tokens/sec and wattage vary dramatically by SoC generation, thermal envelope, and quantization format.*

### Mobile Constraints: Thermals, Memory Pressure, & OTA Deltas

- **Thermal throttling:** Sustained generation heats the chassis. Split bursts cleanly (prefill short prompts, cap `max_tokens`, stream UI early), and fall back to a smaller model or cloud when OS thermal state escalates (`ProcessInfo.thermalState` on iOS, `PowerManager.thermalStatus` on Android).
- **Memory-pressure eviction:** Mobile OSes kill apps ruthlessly if RAM spikes (leaving headroom for OS + camera/UI). Use **mmap'd quantized weights** (`4-bit` group-quantized) and **unload immediately** on background notifications — reloading from flash via `mmap` takes far less memory risk than pinning 3 GB in active RAM.
- **OTA quantized model delta updates:** Shipping a full 2.2 GB model update every sprint burns cellular bandwidth and user churn. Split **base weights** (immutable, rarely updated) from tiny **LoRA adapter packs (10–80 MB)** or **binary zstd/bsdiff patch deltas** verified with SHA-256 signatures before atomic swap.

### Split & Cascaded Edge-Cloud Architecture

The highest-leverage architecture keeps **both** tiers alive behind a single policy router:

1. **On-device triage / privacy gate:** A tiny local model (0.5B–3B) handles instant intents, redacts PII, or checks confidence/entropy locally. Sensitive offline records *never* leave the device.
2. **Complexity escalation (cascade):** If local perplexity/verifier confidence drops below threshold (or the prompt needs fresh web/enterprise RAG or multi-step tool reasoning), escalate only the **sanitized query** to the cloud cluster.
3. **Edge-draft / cloud-verify caveat:** In theory, an edge device drafts tokens and cloud verifies speculatively (Chapter 04). In practice, over mobile WAN (40–120 ms RTT), network round trips often wipe out drafting savings unless drafting large verified chunks (e.g., high-`alpha` code autocomplete over low-RTT corporate fiber/5G).

```mermaid
flowchart TD
  U["User Input on Device"] --> T{"Privacy / Offline Mode?"}
  T -->|"Local-only PII / Offline"| Local["ExecuTorch / CoreML / MLX (1B-4B INT4)"]
  T -->|"Cloud permitted"| Draft["Local Triage + PII Redaction"]
  Draft --> Conf{"Confidence High & Short Task?"}
  Conf -->|"Yes"| Local
  Conf -->|"No (Complex / RAG / Tools)"| Cloud["Cloud P/D Cluster + XGrammar"]
  Local --> Out["Instant On-Device Response"]
  Cloud --> Out
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

Tracing one **constrained JSON request** with XGrammar-style bitmasking and jump-forward decoding:

1. **Schema hash & lookup:** Gateway canonicalizes the JSON Schema, checks its LRU grammar cache, and compiles with a strict timeout/state limit on misses.
2. **Token classification:** Compiler precomputes a bitmask for **context-independent** vocabulary tokens (e.g., strings containing only letters/numbers inside a free-text field) and flags the small subset of **context-dependent** tokens (quotes, braces, escapes) that depend on parser stack depth.
3. **Jump-forward check:** At state `s`, if the DFA has a unique deterministic chain of fixed syntax characters (like `,"code":`), append those tokens directly to the KV/output buffer — **zero GPU forward pass** needed (just enqueue them in the next prefill/chunked step!).
4. **Overlapped bitmasking:** Otherwise, while the GPU computes step `t`, the CPU thread builds the 16 KiB bitmask for step `t` in pinned memory, handles any multi-byte UTF-8 continuation, and DMA-copies it to the GPU.
5. **Masked sampling:** Sampling kernel applies `-Infinity` to `0` bits and samples strictly from valid token IDs — guaranteeing 100% schema validity on the very first attempt.

```mermaid
sequenceDiagram
  participant App as Node.js Gateway
  participant CPU as CPU Grammar Thread
  participant GPU as GPU Decode Loop
  App->>CPU: Send canonical schema_sha256 + prompt
  CPU->>CPU: Cache hit -> load PDA / mask cache
  CPU->>GPU: Start prefill (step 0)
  par Overlapped Step t
    GPU->>GPU: Forward pass -> raw logits
  and
    CPU->>CPU: Advance PDA from token t-1 -> 16 KiB bitmask
  end
  CPU-->>GPU: Async DMA mask (< 5 us)
  GPU->>GPU: Apply -Inf mask & sample valid token t
  Note over CPU,GPU: Deterministic syntax (e.g. ,"code":) -> Jump-forward skips GPU pass
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

This runnable **TypeScript / Node.js 22+** script compiles a strict JSON format (`{"ok":(true|false),"code":<2-3 digits>}`) into a character-level DFA over a **toy multi-character token vocabulary**, precomputes 32-bit vocabulary bitmasks, blocks illegal high-logit tokens (`"oops"` and boundary-crossing `"true}"`), and **jump-forwards** deterministic syntax tokens without spending a GPU step.

```ts
// Constrained decoding FSM vocabulary bitmask & jump-forward demo (Node.js 22.18+/24+ TS)
const VOCAB = ['{"ok":', 'true', 'false', ',"code":', '2', '0', '20', '404', '}', 'true}', 'oops', '{"ok":true'] as const;
const dfa: Array<Map<string, number>> = Array.from({ length: 20 }, () => new Map());
const ACCEPT = 18;
function addLiteral(start: number, text: string, end: number) {
  let s = start;
  for (let i = 0; i < text.length; i++) {
    const next = i === text.length - 1 ? end : dfa.length;
    if (next === dfa.length) dfa.push(new Map());
    if (!dfa[s].has(text[i])) dfa[s].set(text[i], next);
    s = dfa[s].get(text[i])!;
  }
}
addLiteral(0, '{"ok":', 6); addLiteral(6, 'true', 10); addLiteral(6, 'false', 10); addLiteral(10, ',"code":', 14);
for (const d of '0123456789') { dfa[14].set(d, 15); dfa[15].set(d, 16); dfa[16].set(d, 17); }
dfa[16].set('}', ACCEPT); dfa[17].set('}', ACCEPT);

function walk(state: number, tok: string): number | null {
  let s = state;
  for (const ch of tok) { const next = dfa[s]?.get(ch); if (next === undefined) return null; s = next; }
  return s;
}
// Precompute bitmasks once (production: Uint32Array of ceil(V/32) words)
const stateMasks = new Map<number, number>(), stateNext = new Map<number, Map<number, number>>();
for (let s = 0; s < dfa.length; s++) {
  let mask = 0; const nextMap = new Map<number, number>();
  for (let tid = 0; tid < VOCAB.length; tid++) {
    const dest = walk(s, VOCAB[tid]);
    if (dest !== null) { mask |= 1 << tid; nextMap.set(tid, dest); }
  }
  if (mask !== 0) { stateMasks.set(s, mask); stateNext.set(s, nextMap); }
}
const baseLogits = [-1.0, 2.5, 1.0, 1.5, 0.2, 0.1, 1.8, 2.9, 0.5, 9.0, 10.0, 3.2]; // Prefers invalid 'oops' & 'true}'
let state = 0, output = "", gpuSteps = 0, jumpedTokens = 0;
console.log("=== Constrained Decoding Bitmask + Jump-Forward Trace ===");
while (state !== ACCEPT) {
  const mask = stateMasks.get(state) ?? 0;
  const allowedIds = VOCAB.map((_, tid) => tid).filter((tid) => (mask & (1 << tid)) !== 0);
  if (allowedIds.length === 1) {
    const tid = allowedIds[0];
    output += VOCAB[tid]; state = stateNext.get(state)!.get(tid)!; jumpedTokens++;
    console.log(`state=${String(state).padStart(2)} | JUMP  | emitted=${JSON.stringify(VOCAB[tid]).padEnd(13)} | mask=0b${mask.toString(2).padStart(12, "0")}`);
    continue;
  }
  let bestTid = -1, bestScore = -Infinity;
  for (const tid of allowedIds) if (baseLogits[tid] > bestScore) { bestScore = baseLogits[tid]; bestTid = tid; }
  output += VOCAB[bestTid]; state = stateNext.get(state)!.get(bestTid)!; gpuSteps++;
  console.log(`state=${String(state).padStart(2)} | GPU   | emitted=${JSON.stringify(VOCAB[bestTid]).padEnd(13)} | allowed=[${allowedIds.map((id) => VOCAB[id]).join(", ")}]`);
}
console.log(`\nFinal JSON: ${output}\nGPU forward steps: ${gpuSteps} | Jump-forward tokens skipped: ${jumpedTokens}`);
```

Verified output from running `node ch05-fsm-demo.ts`:

```text
=== Constrained Decoding Bitmask + Jump-Forward Trace ===
state=10 | GPU   | emitted="{\"ok\":true" | allowed=[{"ok":, {"ok":true]
state=14 | JUMP  | emitted=",\"code\":"  | mask=0b000000001000
state=17 | GPU   | emitted="404"         | allowed=[2, 0, 20, 404]
state=18 | JUMP  | emitted="}"           | mask=0b000100000000

Final JSON: {"ok":true,"code":404}
GPU forward steps: 2 | Jump-forward tokens skipped: 2
```

- **Multi-token shortcut:** At state 0, the model picks `{"ok":true` directly — jumping straight to state 10 (covering *two* logical JSON tokens in one forward pass), while invalid high-logit tokens `oops` and `true}` are masked to `-Infinity`.
- **Zero-step jumps:** Both `,"code":` and `}` had only 1 bit set in the mask — emitting them via **jump-forward** halved the GPU forward passes from 4 down to **2**!
- **Real production scale:** Replace the single `number` bitmask with a `Uint32Array(Math.ceil(128256 / 32))` (~16 KiB) — bitwise ops remain sub-millisecond.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| XGrammar | Constrained decoding library | Default fast CFG/JSON backend in vLLM & SGLang with adaptive mask caching and CPU-GPU overlap |
| Outlines / llguidance | Grammar compilers | Outlines popularized FSM masking; llguidance excels at fast dynamic Earley compilation |
| MLX / mlx-lm | Apple Silicon runtime | Unified memory, 4-bit quantization, Python/Swift bindings for local Mac inference |
| CoreML / ExecuTorch / ONNX Runtime | Mobile & edge NPU SDKs | Hardware delegates (ANE, Qualcomm Hexagon QNN, Vulkan, DirectML) with low power draw |

**Important nuance:** Strict syntax guarantees **valid JSON**, *not* **faithful semantics** or **accurate reasoning**. Research and production logs show that forcing strict JSON schema *before* a chain-of-thought step can **degrade reasoning accuracy** on hard math/classification tasks — put a `"reasoning"` field *first* (or emit unconstrained thought tags before constrained JSON extraction).

### Practical Meaning for Node.js Backend Engineers

Your Node.js API gateway sits in front of both **cloud constrained-decoding workers** (defending them against grammar DoS) and **edge/mobile clients** (controlling privacy routing and OTA adapter manifests).

```ts
// Illustrative Node.js 22+ schema canonicalization + DoS guard + split edge-cloud routing manifest
import { createHash } from "node:crypto";

export function validateAndHashSchema(schema: Record<string, unknown>, maxDepth = 6, maxEnum = 200): string {
  let nodes = 0;
  function inspect(obj: unknown, depth: number): void {
    if (++nodes > 400 || depth > maxDepth) throw new Error("schema_complexity_exceeded");
    if (!obj || typeof obj !== "object") return;
    const rec = obj as Record<string, unknown>;
    if (Array.isArray(rec.enum) && rec.enum.length > maxEnum) throw new Error("enum_too_large_use_rag");
    if (typeof rec.pattern === "string" && /\([^)]*[+*]\)[+*]/.test(rec.pattern)) {
      throw new Error("nested_regex_quantifier_blocked"); // Guard catastrophic backtracking/DFA blowup
    }
    for (const v of Object.values(rec)) {
      if (Array.isArray(v)) v.forEach((item) => inspect(item, depth + 1));
      else inspect(v, depth + 1);
    }
  }
  inspect(schema, 0);
  // Canonical sorted-key serialization maximizes XGrammar/Outlines cache hit rate
  const canonical = JSON.stringify(schema, (_, v) =>
    v && typeof v === "object" && !Array.isArray(v)
      ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, v[k]]))
      : v
  );
  return createHash("sha256").update(canonical).digest("hex").slice(0, 16);
}
```

- **Canonical sorted keys:** Two clients passing `{b, a}` and `{a, b}` share the exact same grammar hash and compiled cache entry.
- **Static DoS rejection:** Blocks huge enums, deep recursion, and nested regex quantifiers (`(a+)+`) at the HTTP boundary in microseconds before a GPU worker ever touches the schema.
- **OTA edge parity:** Reuse the same schema hash in mobile client manifests so ExecuTorch/CoreML devices and cloud fallbacks enforce identical output contracts.

---

## Trade-offs and When NOT to Use It

| Technique | Skip It When | Better Alternative |
|---|---|---|
| Hard constrained JSON on step 0 | Complex multi-step reasoning / math | Two-stage: free reasoning first, constrained JSON extraction second |
| Precompiled giant enums (10K+ SKUs) | Product catalogs changing hourly | Dynamic tool lookup / RAG search returning top-5 valid IDs |
| On-device 7B+ LLM on older phones | Devices with <6 GB free RAM or sustained 5-min sessions | 1B–3B INT4 local triage + cloud escalation |
| Edge-draft / cloud-verify speculation | Cellular/mobile WAN (>30 ms RTT) | Full local generation or direct cloud streaming |

---

## Failure Modes and Debugging

- **TTFT spike on first schema request (grammar compile stall):** *Symptom:* First call for a new user-defined tool schema hangs for 3–15 seconds before GPU prefill even begins. *Diagnose:* Log `grammar_compile_ms` separately from `queue_wait_ms` and `prefill_ms`. *Fix:* Move compilation off the scheduler thread onto a bounded CPU pool with hard timeout, switch to **XGrammar/llguidance**, and pre-warm top schemas on deploy.
- **Invalid/garbled token healing loops:** *Symptom:* Output repeats whitespace or stops early right before a quote or multibyte emoji. *Diagnose:* Check whether the grammar treats strings as **UTF-8 bytes** vs naive Unicode code points, and inspect `max_tokens` truncation (mid-JSON cutoff!). *Fix:* Ensure the engine runs byte-level FSM transitions, and keep `max_tokens` high enough for the closing brace (plus monitor `finish_reason === "length"`).
- **Mobile app OOM kill (`jetsam` / LMK) & thermal drop:** *Symptom:* Tokens/sec starts at 40 on a fresh phone, drops to 8 after 25 seconds, or crashes on devices with 4 GB RAM. *Diagnose:* Instrument OS thermal state callbacks and peak RSS (`vmmap` / Android Profiler). *Fix:* Step down to 4-bit quantized 1B–3B models, cap concurrent context length (`2K–4K`), unload KV/weights immediately on backgrounding, and escalate to cloud under severe thermal state.

---

## Common Misconceptions

**"Constrained decoding guarantees zero hallucinations."**
False. It guarantees **syntactic validity** (valid JSON keys and types), not **factual truth**. A constrained schema happily outputs `{"revenue_usd": 999999999, "citation": "doc_1"}` with completely invented numbers. Combine with grounding, verification, and evals.

**"Adding JSON key-order constraints slows the GPU down."**
Often the opposite with **jump-forward decoding**: fixed JSON keys (`"status":`, `"code":`, `{"id":`) become deterministic single-path transitions skipped completely on the GPU, making valid structured output *faster* than free-form prose!

**"A modern NPU runs any HuggingFace PyTorch model unmodified."**
No. NPUs (Apple Neural Engine, Qualcomm Hexagon) expect **static shapes, integer/FP16-friendly ops, and exported quantized graphs** (CoreML/ExecuTorch/QNN). Dynamic control flow or unsupported attention ops silently fall back to CPU, ruining both latency and battery life.

---

## Choosing Outlines/XGrammar vs Cloud vs On-Device Edge

1. **Do callers pass fixed known schemas or arbitrary dynamic per-request schemas?**
   - *Fixed schemas:* Precompile & cache **XGrammar** or **Outlines** masks at startup for zero TTFT hit.
   - *Arbitrary dynamic schemas:* Use **XGrammar/llguidance** with gateway DoS caps + compile timeouts.
2. **Does the task require private offline execution or sub-100 ms local UX (<3B model sufficient)?**
   - *Yes:* Run **CoreML/MLX** (Apple) or **ExecuTorch/ONNX** (Android/cross-OS) with thermal/RAM fallback.
   - *No (frontier reasoning, large private enterprise RAG, multi-step tools):* Route to your cloud P/D cluster with constrained decoding at the sampling step.

---

## Interview Tips

- **Part A angle:** Sketch how a 128K-token vocab becomes a **16 KiB `uint32` bitmask** applied before softmax, explain **XGrammar's context-independent mask cache** + **CPU-GPU overlap**, mention **jump-forward** skipping deterministic JSON tokens, and flag **dynamic schema regex DoS**.
- **Part B angle:** When asked *"How would you deploy an AI assistant inside a mobile app without burning cloud GPU spend?"*, lay out a **cascaded split architecture**: local 1B–3B INT4 NPU triage + PII redaction → confidence escalation → cloud P/D cluster, explicitly calling out **thermal throttling**, **RAM eviction**, **static NPU graph exports**, and **OTA LoRA/delta updates**.

---

## Exercises

1. **(Easy)** How many bytes does a single state's vocabulary bitmask occupy for a model with `V = 128,256` tokens?
   <details><summary>Answer</summary>`128,256 bits / 8 = 16,032 bytes` (`ceil(128256 / 32) = 4,008` `uint32` words = **~15.66 KiB**). Easily DMA-copied across PCIe in a few microseconds.</details>

2. **(Medium)** In the Hands-On trace, why was token #9 (`"true}"`) masked *out* at state 6 even though `"true}"` starts with valid characters `"true"`?
   <details><summary>Answer</summary>After `"true"`, the DFA reaches state 10, whose *only* valid next character is `','` (beginning `,"code":`). The closing `'}'` character in token `"true}"` has no transition from state 10, so `walk(6, "true}")` returns `null` — correctly preventing a boundary-crossing invalid JSON token.</details>

3. **(Medium)** Your team enforces a strict JSON schema containing `{ "summary": string, "answer": "yes"|"no"|"unknown", "reasoning": string }` and accuracy on hard legal questions suddenly drops 12%. What structural schema change fixes this while keeping constrained decoding?
   <details><summary>Answer</summary>Reorder the object keys so `"reasoning"` comes **first** (before `"answer"` and `"summary"`). Autoregressive models generate left-to-right; committing `"answer"` first forces the model to guess before thinking, then rationalize the wrong answer afterward.</details>

4. **(Hard)** Design an OTA model-update pipeline for 2M mobile devices running a 2.4 GB 4-bit ExecuTorch model + 40 MB domain LoRA adapter. How do you roll out weekly quality improvements without triggering 4.8 PB of downloads?
   <details><summary>Answer</summary>Decouple base weights from fast-changing adaptation: (1) freeze the 2.4 GB base checkpoint quarterly (shipping upgrades only on major architecture jumps, optionally via binary chunked `bsdiff`/zstd deltas); (2) ship weekly improvements as **signed 20–40 MB LoRA adapter packs** fetched over Wi-Fi-only background tasks; (3) store base + active adapter in immutable versioned directories, verify SHA-256 + run a tiny smoke-inference self-test before atomic symlink/pointer swap, and keep N-1 adapter for instant rollback on crash/accuracy spike.</details>

---

## Key Takeaways

- **Bitmasking makes malformed syntax impossible:** Precomputing `uint32` masks (`~16 KiB` for 128K vocab) lets constrained decoding enforce JSON/CFG schemas without retry loops.
- **Zero overhead requires CPU-GPU overlap:** XGrammar-style adaptive caches build step `t`'s mask while the GPU executes step `t-1`, and **jump-forward** skips fixed syntax tokens entirely.
- **Guard grammar compilation like untrusted regex:** Canonicalize keys, cache compiled FSM/PDAs, block nested quantifiers/huge enums, and enforce strict compile timeouts.
- **Reasoning order matters inside JSON:** Put chain-of-thought fields *before* classification/enum fields — syntactic validity does not guarantee semantic accuracy.
- **Edge runtimes are built around thermals and RAM:** Target unified memory and NPUs (MLX, CoreML, ExecuTorch, ONNX/QNN) with static quantized graphs, `mmap`, and aggressive background eviction.
- **Split edge-cloud wins overall:** Handle private, instant, low-complexity tasks on-device and escalate ambiguous or RAG-heavy queries to the cloud cluster.

---

## Learning Resources

### YouTube (Search Terms)
- "XGrammar flexible efficient structured generation explained"
- "Outlines FSM constrained decoding jump-forward SGLang"
- "ExecuTorch Qualcomm NPU CoreML on-device LLM deployment"

### Books & Courses
- *Designing Machine Learning Systems* (Chip Huyen) — edge constraints, quantization, and production trade-offs
- *Compilers: Principles, Techniques, and Tools* (reference chapters on NFA/DFA minimization and Earley/LR parsing)

### Articles
- "XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models" (MLSys 2025 paper)
- "Efficient Guided Generation for Large Language Models (Outlines)" (arXiv)
- "Apple MLX & CoreML Stateful KV-Cache Documentation" (official Apple docs)
- "PyTorch ExecuTorch Documentation & Backend Delegates" (official PyTorch docs)

---

[← Previous: Speculative Decoding & Parallel Drafting](../04-speculative-decoding-and-parallel-drafting/README.md) | [Next: 02 - Retrieval & Search at Scale →](../../02-retrieval-and-search-at-scale/README.md) | [Back to 01 - Distributed Inference & Serving Index](../README.md)
