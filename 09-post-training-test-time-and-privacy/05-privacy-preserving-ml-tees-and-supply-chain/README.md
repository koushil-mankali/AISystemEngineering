# Privacy-Preserving ML, TEEs & Supply Chain

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.75 hrs | **Difficulty:** Advanced
> **Prerequisites:** [06-02 - OWASP Agentic Top 10 & MITRE ATLAS Architecture](../../06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md), [Data Privacy and PII](../../../AIEngineering/08-security-safety-governance/04-data-privacy-and-pii/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Explain **DP-SGD** mechanics (per-sample clipping, Gaussian noise multiplier, Rényi DP `(ε, δ)` accounting) and quantify the **utility-vs-privacy cliff**.
- Design **cross-silo vs cross-device federated learning** loops with secure aggregation, non-IID mitigation, and Byzantine poisoning defenses.
- Architect **confidential GPU inference** combining CPU TEEs (**AMD SEV-SNP / Intel TDX**), **NVIDIA Confidential Computing**, remote attestation verification, and KMS key-release policies.
- Mitigate **embedding inversion** and **KV/semantic cache timing side channels** in multi-tenant inference clusters.
- Enforce **model supply-chain integrity** using `safetensors`, **Sigstore/Cosign** weight signing, **CycloneDX AI BOMs**, and backdoor scanning for third-party LoRAs.

---

## Introduction

Imagine outsourcing payroll processing for ten rival banks to a single glass-walled office building. Blacking out names on memos with a marker — basic PII regex redaction, covered in [Data Privacy and PII](../../../AIEngineering/08-security-safety-governance/04-data-privacy-and-pii/README.md) — does not stop a sharp observer from recognizing a CEO's bonus by silhouette, photographing the printer tray, or swapping a poisoned spreadsheet into the supply closet.

Privacy-preserving ML, hardware TEEs, and artifact signing lock down those three remaining layers: **the math inside gradients**, **the silicon executing inference**, and **the binaries landing on your GPU nodes**.

---

## The Problem It Solves

In regulated healthcare, banking, defense, and sovereign-cloud deployments, TLS plus RBAC plus PII regexes still leave massive blind spots:

- **Memorization in weights:** Without mathematical privacy bounds, models memorize rare records (medical diagnoses, secrets, keys) and regurgitate them under extraction attacks.
- **Data gravity & silos:** Hospitals and banks often cannot legally copy raw training rows into one central lakehouse.
- **Untrusted host infrastructure:** A compromised hypervisor, cloud admin, or physical attacker with PCIe access can dump plaintext prompts and model weights straight out of host RAM or bus traffic.
- **Side-channel leaks:** Shared embedding stores, shared KV prefix caches, and semantic caches leak tenant secrets via vector inversion or latency timing.
- **Weaponized model artifacts:** Third-party `.pt`/`.bin` checkpoints carry executable Python pickle payloads and trojaned LoRA adapters that pass smoke tests while firing on a secret trigger string.

---

## Core Concepts

### 1. Differential Privacy & DP-SGD

**Differential privacy (DP)** guarantees mathematically that adding or removing any single user's record barely changes the distribution of trained model weights: `P[M(D) ∈ S] ≤ e^ε · P[M(D') ∈ S] + δ`. Lower `ε` means stronger privacy (often `ε ∈ [1, 8]` for practical ML, with `δ << 1/N`, e.g. `1e-5` for `N=50,000`).

Standard SGD lets one outlier gradient dominate a batch. **DP-SGD** adds two surgical steps before every optimizer update:

1. **Per-sample L2 gradient clipping:** Clip each individual example's gradient `g_i` to maximum norm `C`: `g_i ← g_i / max(1, ||g_i||_2 / C)`. That bounds any single record's sensitivity.
2. **Calibrated Gaussian noise:** Sum clipped gradients and add `N(0, (σ · C)^2 · I)` before dividing by batch size `B`. Because noise scales with `σC` while signal averages over `B`, **huge logical batch sizes** (via gradient accumulation / virtual batching) preserve SNR.

```mermaid
flowchart LR
    MB["Micro-batch (B samples)"] --> PG["Per-sample gradients g_i"]
    PG --> Clip["L2 Clip each g_i to norm C"]
    Clip --> Sum["Sum clipped gradients"]
    Sum --> Noise["Add Gaussian N(0, sigma^2 * C^2 * I)"]
    Noise --> Step["Divide by B and optimizer step"]
    Step --> Acc["RDP / PRV Accountant"]
    Acc --> Budget["Cumulative (epsilon, delta) budget"]
```

![Diagram 1](./images/diagram-1.svg)


An **accountant** (Rényi DP / **RDP** or tighter **PRV** accountant) tracks cumulative privacy loss across every subsampled training step — far tighter than naive union bounds. Memory overhead matters in practice: computing per-sample gradients naively multiplies activation VRAM, so libraries like **Opacus** use **ghost clipping** to compute norms without materializing every sample's full weight gradient tensor.

**The utility-vs-privacy cliff:** Pushing `ε` below ~`1.0` on small datasets (`N < 100k`) forces large `σ`, drowning subtle tail-class gradients in noise. DP-SGD shines when **pre-training/public weights do the heavy lifting** and DP only guards the small private fine-tune (often via LoRA, reducing noisy coordinates drastically).

### 2. Federated Learning (FL)

When raw rows cannot leave the edge or customer premises, send the **model to the data** instead of the data to the model.

| Dimension | Cross-Device FL | Cross-Silo FL |
|---|---|---|
| **Participants** | Millions of phones / browsers | 5–50 hospitals, banks, or factories |
| **Availability** | Flaky, battery/Wi-Fi constrained | High uptime, datacenter bandwidth |
| **Bottleneck** | Client dropout & upload bandwidth | Legal governance, schema alignment, non-IID skew |
| **Typical algorithm** | **FedAvg** + heavy compression | **FedAvg / FedProx / SCAFFOLD** + DP/SecAgg |

Each round broadcasts global weights `w_t`, clients run local epochs, and return updates `Δw_i`. Three engineering hazards dominate production FL:

- **Non-IID client drift:** Hospital A treats pediatrics while Hospital B handles oncology; local epochs pull weights in opposing directions (`FedProx` adds a proximal anchor term; `SCAFFOLD` adds control variates).
- **Server-side snooping:** Plain `Δw_i` updates can leak client data via gradient inversion. **Secure Aggregation (SecAgg)** uses pairwise secret masks so the server learns *only the sum* `Σ Δw_i` (even handling partial client dropouts via Shamir secret sharing).
- **Byzantine / poisoning clients:** One compromised node sends `1000 × Δw` to hijack the global model. Mitigate with per-update **norm clipping**, cosine-similarity checks, or robust aggregators (**coordinate-wise trimmed mean / Krum**).

```mermaid
flowchart TD
    Global["Global Model w_t"] --> C1["Silo 1: local train + clip + mask"]
    Global --> C2["Silo 2: local train + clip + mask"]
    Global --> C3["Silo N: local train + clip + mask"]
    C1 --> Agg["Secure Aggregation (unmasks sum only)"]
    C2 --> Agg
    C3 --> Agg
    Agg --> Filter["Norm / Cosine / Poisoning Audit"]
    Filter --> Next["Updated Model w_(t+1)"]
```

![Diagram 2](./images/diagram-2.svg)


### 3. Confidential Computing & GPU TEEs

Software encryption stops disk theft, not a compromised root admin reading HBM or intercepting PCIe packets. **Hardware Trusted Execution Environments (TEEs)** close that gap by encrypting memory with silicon-managed keys invisible to the hypervisor.

A confidential GPU deployment pairs two TEEs:

1. **Host CPU TEE:** **AMD SEV-SNP** or **Intel TDX** isolates VM guest RAM, registers, and boot measurements from the cloud host OS.
2. **GPU TEE:** **NVIDIA Confidential Computing** (H100 / Blackwell-class CC mode) isolates GPU compute and HBM memory, forcing all CPU↔GPU traffic over **encrypted PCIe bounce buffers** (using AES-GCM-style authenticated encryption — exact modes/NVLink support vary by hardware generation, with newer Blackwell-class platforms expanding protected multi-GPU interconnects).

```mermaid
sequenceDiagram
    participant Client as Client App
    participant CVM as CPU TEE (SEV-SNP / TDX)
    participant GPU as GPU TEE (CC Mode)
    participant Verifier as Attestation Verifier
    participant KMS as KMS / HSM

    Client->>CVM: Request attestation challenge (nonce)
    CVM->>GPU: Collect signed GPU measurement + cert
    CVM-->>Client: Combined CPU + GPU Quote (signed)
    Client->>Verifier: Verify signatures vs vendor Root CA + pinned MRTD
    Verifier-->>Client: Quote valid (code & firmware match)
    Verifier->>KMS: Assert attestation policy + nonce
    KMS-->>CVM: Release decryption key for weights & prompt channel
    Client->>CVM: Send encrypted prompt over attested TLS
    CVM->>GPU: Encrypted PCIe bounce buffer transfer
    GPU-->>Client: Encrypted inference response
```

![Diagram 3](./images/diagram-3.svg)


**Why key-release policy binding matters:** Attestation without KMS binding is theater. Your KMS/HSM must refuse to release the decryption key for proprietary weights or customer envelopes unless the **fresh nonce-bound attestation quote** matches pinned firmware, kernel, container image, and GPU driver measurements.

**Performance reality (varies by workload):** Encrypting and decrypting every host↔GPU tensor copy via bounce buffers adds latency and cuts throughput hardest on **small-batch, PCIe-heavy, or CPU-offloaded workloads**. Large-batch, HBM-resident compute-bound LLM decode sees far smaller relative overhead (commonly single-digit percentages on Hopper-class single-GPU serving, varying by sequence length, batch, and TEE/multi-GPU mode).

### 4. Embedding Inversion & Cache-Timing Side Channels

- **Embedding inversion:** Teams routinely ship raw vectors to third-party vector DBs thinking "floats aren't PII." Wrong. Learned encoder/decoder inverters reconstruct surprisingly faithful original phrases — including names, codes, and diagnoses — directly from dense embeddings. Treat **embeddings as PII** with identical RBAC, encryption, and tenant isolation.
- **KV-cache & semantic cache timing side channels:** Shared prefix KV caching cuts TTFT dramatically, yet also acts as a **timing oracle**. If Tenant A submits `"Project Acquisition Target: "` and measures an instant TTFT (prefill skipped) vs a slow TTFT (prefill computed), Tenant A learns whether Tenant B queried that exact secret prefix moments earlier. Mitigate with **tenant-salted KV block hashes** (never share prefix blocks across trust boundaries unless content is public) and optional per-tenant semantic caches.

### 5. Model Supply-Chain Security

A downloaded open-weight checkpoint is **not passive data** — in legacy PyTorch formats it is executable software.

- **Why `.pt` / `.bin` pickle = RCE:** `torch.load()` deserializes Python `pickle`, which executes arbitrary `__reduce__` callables (`os.system`, reverse shells) *before returning a tensor*. Ban pickle formats across production loaders.
- **`safetensors` verification:** Stores pure tensor bytes plus a strict length-prefixed JSON header — zero code execution, zero-copy `mmap`, and strict bounds checks so offsets cannot overlap or exceed file size.
- **Sigstore / Cosign signing:** Bind each immutable SHA-256 weight digest to a keyless OIDC identity and tamper-evident **Rekor transparency log** entry, enforced by a Kubernetes admission controller before any pod schedules.
- **AI BOM (CycloneDX ML-BOM / SPDX AI):** Machine-readable bill of materials capturing base model digest, training dataset snapshot hash, LoRA/adapter lineage, license, eval scorecard, and red-team sign-off.
- **Backdoor & poisoning checks:** Before merging third-party LoRAs or public datasets, run **trigger-probing suites**, compare adapter weight-diff norms against clean baselines, and scan dataset shards for anomalous label/activation clusters (spectral signatures).

```mermaid
flowchart LR
    Src["External or Internal Model"] --> Format["Convert & Verify safetensors"]
    Format --> Scan["Backdoor, Trigger & Weight-Norm Scan"]
    Scan --> BOM["Generate CycloneDX AI BOM + SHA-256"]
    BOM --> Sign["Sign via Sigstore / Cosign"]
    Sign --> Gate["K8s Admission Controller"]
    Gate -->|"Signature + BOM valid"| Prod["GPU Serving Fleet"]
    Gate -->|"Unsigned or .pt pickle"| Block["Block Deployment"]
```

![Diagram 4](./images/diagram-4.svg)


---

## How It Works (Step by Step)

Walking through an **end-to-end confidential, supply-chain-verified inference request**:

1. **Build-time artifact admission:** CI exports weights strictly as `safetensors`, generates a CycloneDX AI BOM listing dataset and adapter digests, signs everything via Cosign, and pushes encrypted shards to object storage.
2. **Cluster boot & measurement:** Bare-metal hosts launch confidential VMs (SEV-SNP/TDX) attached to GPU CC instances. Hardware roots of trust record boot firmware, kernel, container digest, and GPU driver state into tamper-proof measurement registers.
3. **Key-release handshake:** Before serving starts, the VM presents a fresh nonce-bound CPU+GPU attestation quote to your verifier and KMS. Only on exact measurement match does KMS unwrap the model-encryption key directly inside the TEE.
4. **Runtime request path:** Clients verify the attestation endpoint, establish attested TLS directly into the CPU TEE (terminating outside the cloud proxy!), and send prompts.
5. **Isolated execution:** The serving engine validates tenant-salted KV-cache keys (preventing cross-tenant timing probes), shuttles tokens across encrypted PCIe bounce buffers into protected GPU HBM, and returns encrypted streamed chunks.

---

## Hands-On Example

This runnable Python 3.9+ script implements **exact integer-order Rényi Differential Privacy (RDP)** accounting for the Poisson-subsampled Gaussian mechanism (Mironov, Talwar, Zhang 2019), converting to `(ε, δ)`-DP to reveal the **utility-vs-privacy cliff** as noise multiplier `σ` varies.

```python
# Runnable on Python 3.9+: Exact integer-alpha RDP accountant for DP-SGD
import math

def log_sum_exp(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))

def rdp_sgm_int_alpha(q, sigma, alpha):
    # Mironov, Talwar, Zhang (2019) add/remove-one RDP for Poisson-subsampled Gaussian
    terms = []
    for k in range(alpha + 1):
        log_c = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        log_q = (alpha - k) * math.log(1.0 - q) + k * math.log(q)
        log_g = (k * (k - 1)) / (2.0 * sigma * sigma)
        terms.append(log_c + log_q + log_g)
    return log_sum_exp(terms) / (alpha - 1.0)

def compute_dp_epsilon(q, sigma, steps, delta):
    alphas = list(range(2, 65)) + [80, 100, 128, 200, 256]
    best_eps, best_alpha = float("inf"), None
    for a in alphas:
        eps = steps * rdp_sgm_int_alpha(q, sigma, a) + math.log(1.0 / delta) / (a - 1.0)
        if eps < best_eps:
            best_eps, best_alpha = eps, a
    return best_eps, best_alpha

N, B, epochs, delta, C = 50000, 500, 10, 1e-5, 1.0
q, steps = B / N, int(epochs * N / B)

print(f"DP-SGD: N={N}, B={B} (q={q}), epochs={epochs} ({steps} steps), delta={delta}")
for sigma in [0.5, 0.8, 1.0, 1.5, 2.5, 5.0]:
    eps, alpha = compute_dp_epsilon(q, sigma, steps, delta)
    avg_noise_std = (sigma * C) / B
    print(f"sigma={sigma:3.1f} -> eps={eps:6.2f} (alpha={alpha:3d}) | avg-grad noise std/coord={avg_noise_std:.5f}")
```

Actual verified output:

```text
DP-SGD: N=50000, B=500 (q=0.01), epochs=10 (1000 steps), delta=1e-5
sigma=0.5 -> eps= 16.86 (alpha=  2) | avg-grad noise std/coord=0.00100
sigma=0.8 -> eps=  4.35 (alpha=  5) | avg-grad noise std/coord=0.00160
sigma=1.0 -> eps=  2.54 (alpha=  8) | avg-grad noise std/coord=0.00200
sigma=1.5 -> eps=  1.24 (alpha= 18) | avg-grad noise std/coord=0.00300
sigma=2.5 -> eps=  0.66 (alpha= 35) | avg-grad noise std/coord=0.00500
sigma=5.0 -> eps=  0.31 (alpha= 80) | avg-grad noise std/coord=0.01000
```

- Notice the sharp **knee between `σ=0.5` (`ε=16.86`) and `σ=1.0` (`ε=2.54`)**: doubling `σ` slashes privacy loss by more than **6x** because subsampling amplification collapses when `σ` is too small.
- Pushing from `ε=1.24` (`σ=1.5`) down to `ε=0.31` (`σ=5.0`) multiplies per-coordinate noise std by **3.3x** — degrading small-model accuracy sharply unless you raise batch size `B` (keeping `avg_noise_std = σC / B` small while paying more compute per step).
- `math.lgamma` and `log_sum_exp` prevent factorial/exponent overflow at high `α`. Production libraries (Google `dp_accounting`, Meta `Opacus`) add fractional orders and tighter PRV/Balle-2020 conversions, yielding slightly lower `ε` for the exact same `σ`.

---

## Real-World Examples / In Practice

| Tool / Standard | Category | Why Teams Pick It |
|---|---|---|
| **Opacus / dp_accounting** | DP-SGD | Ghost clipping, PRV/RDP accountants for PyTorch and JAX training |
| **Flower / NVIDIA FLARE** | Federated Learning | Cross-silo orchestration with SecAgg plugins and healthcare/finance connectors |
| **AMD SEV-SNP + Intel TDX + NVIDIA CC** | Confidential Compute | Hardware-isolated host + GPU memory with remote attestation APIs |
| **Sigstore (Cosign + Rekor)** | Artifact Signing | Keyless OIDC model signing and immutable verification logs |
| **CycloneDX ML-BOM** | AI BOM | Standard JSON manifest linking base weights, datasets, adapters, and licenses |
| **ModelScan / Picklescan** | Supply-Chain Scanner | Catches unsafe pickle opcodes before CI promotes downloaded weights |

**Important nuance:** Confidential GPUs do **not** eliminate application-layer bugs or prompt injection, and DP-SGD does **not** protect data during *inference* if prompts hit an untrusted third-party API. Layer them deliberately: **TEE** protects data-in-use from the host operator; **DP-SGD** protects individuals in trained weights; **supply-chain signing** protects the binaries before they ever boot.

### Practical Meaning for Node.js Backend Engineers

Your Node.js deployment controller or artifact gateway should verify every model and LoRA bundle *before* a GPU node pulls it. This runnable Node.js 22+ ESM script rejects pickle extensions, parses the `safetensors` 8-byte little-endian header safely without deserializing arbitrary code, checks SHA-256 integrity, and validates Cosign status:

```javascript
// Runnable on Node.js 22+: AI BOM SHA-256 & safetensors header verifier
import { createHash } from "node:crypto";

const FORBIDDEN_EXT = /\.(pt|pth|bin|pkl|pickle)$/i;

function buildSampleSafetensors(metadata, tensorBytes) {
  const headerJson = Buffer.from(JSON.stringify(metadata), "utf8");
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(headerJson.length), 0);
  return Buffer.concat([lenBuf, headerJson, tensorBytes]);
}

function verifyArtifact(filename, buf, manifestEntry, maxHeaderBytes = 100 * 1024 * 1024) {
  const errors = [];
  if (FORBIDDEN_EXT.test(filename)) return { ok: false, errors: [`forbidden_pickle_format:${filename}`] };
  if (!filename.endsWith(".safetensors")) errors.push(`unexpected_extension:${filename}`);
  if (buf.length < 8) return { ok: false, errors: ["truncated_safetensors_header"] };

  const headerLen = Number(buf.readBigUInt64LE(0));
  if (headerLen <= 0 || headerLen > maxHeaderBytes || 8 + headerLen > buf.length) {
    return { ok: false, errors: [`invalid_header_length:${headerLen}`] };
  }
  let header;
  try { header = JSON.parse(buf.subarray(8, 8 + headerLen).toString("utf8")); }
  catch { return { ok: false, errors: ["corrupt_header_json"] }; }

  const digest = createHash("sha256").update(buf).digest("hex");
  if (digest !== manifestEntry.sha256) {
    errors.push(`sha256_mismatch:got=${digest.slice(0, 12)}..want=${manifestEntry.sha256.slice(0, 12)}..`);
  }
  if (!manifestEntry.cosignVerified) errors.push("unsigned_artifact");
  if (header.__metadata__?.format !== "pt" && !header.weight) errors.push("missing_expected_tensor_metadata");
  return { ok: errors.length === 0, sha256: digest.slice(0, 16) + "...", errors };
}

const validBytes = buildSampleSafetensors(
  { __metadata__: { format: "pt", base_model: "org/llama-8b-v2" }, weight: { dtype: "BF16", shape: [2, 2], data_offsets: [0, 8] } },
  Buffer.alloc(8, 0x01)
);
const validSha = createHash("sha256").update(validBytes).digest("hex");
const tamperedBytes = Buffer.from(validBytes);
tamperedBytes[tamperedBytes.length - 1] ^= 0xff;

console.log("valid_safetensors:", JSON.stringify(verifyArtifact("adapter.safetensors", validBytes, { sha256: validSha, cosignVerified: true })));
console.log("pickle_attempt:   ", JSON.stringify(verifyArtifact("adapter.pt", validBytes, { sha256: validSha, cosignVerified: true })));
console.log("bitflip_tampered: ", JSON.stringify(verifyArtifact("adapter.safetensors", tamperedBytes, { sha256: validSha, cosignVerified: true })));
```

Actual verified output:

```text
valid_safetensors: {"ok":true,"sha256":"0614203690a330d8...","errors":[]}
pickle_attempt:    {"ok":false,"errors":["forbidden_pickle_format:adapter.pt"]}
bitflip_tampered:  {"ok":false,"sha256":"68a8e9b493b664ff...","errors":["sha256_mismatch:got=68a8e9b493b6..want=0614203690a3.."]}
```

- In production, replace `Buffer` with a **Node.js streaming `createReadStream()` + `crypto.createHash()`** pipeline so 140 GB shards never touch V8 heap memory.
- Also validate that every tensor's `data_offsets` range is contiguous, sorted, non-overlapping, and matches `buf.length - 8 - headerLen`.
- Verify the Cosign signature and Rekor inclusion proof against a **pinned OIDC issuer + workflow subject** — never trust a boolean flag in the manifest itself.

---

## Trade-offs and When NOT to Use It

| Control | Overhead / Cost | Do NOT Use When |
|---|---|---|
| **DP-SGD** | Large batch compute, accuracy hit at low `ε`, per-sample grad RAM | Public data only, or when simple RAG/tenant isolation keeps private rows out of weights |
| **Federated Learning** | Complex networking, non-IID skew, SecAgg round latency | All data legally lives inside one encrypted cloud region already |
| **GPU TEEs (CC mode)** | Host/GPU attestation complexity + PCIe bounce-buffer penalty (varies) | Serving non-sensitive public content where raw throughput per dollar wins |
| **Sigstore + safetensors + AI BOM** | Negligible (seconds in CI) | **Never skip this** — overhead is tiny and pickle RCE risk is catastrophic |

---

## Failure Modes and Debugging

- **Symptom: DP-SGD training loss plateaus immediately at random-chance levels.** *Cause:* Noise scale `σC/B` dwarfs true gradient magnitude, or clip threshold `C` is wildly mis-scaled. *Fix:* Profile unclipped per-sample gradient norms on 100 steps first, set `C` near the median norm, and increase **logical batch size `B`** (keeping physical micro-batch small via accumulation).
- **Symptom: Cross-silo FL diverges or stalls after 10 rounds.** *Cause:* Severe non-IID drift across participants or one silo sending corrupted unit scaling. *Fix:* Log per-silo gradient norm and cosine distance to median update; switch to **FedProx/SCAFFOLD** and enforce server-side clipping.
- **Symptom: Confidential GPU attestation succeeds in staging, fails in prod after a minor driver patch.** *Cause:* KMS key-release policy pins an old GPU/firmware MRTD measurement hash. *Fix:* Maintain a rolling **approved-measurement allowlist** tied to signed vendor security advisories and automate canary quote checks before rollout.
- **Symptom: Inference latency jumps sharply after turning on GPU CC mode.** *Cause:* Frequent CPU↔GPU tensor transfers (e.g., offloading KV cache or running small tokenizers/samplers off-GPU) thrash encrypted PCIe bounce buffers. *Fix:* Keep KV cache and sampling resident inside GPU HBM, batch requests aggressively, and measure encrypted vs unencrypted TTFT/TPOT explicitly.
- **Symptom: `safetensors` admission passes, yet a LoRA adapter outputs phishing links on a rare keyword.** *Cause:* SHA-256 signing proves **provenance**, not benign *behavior*. *Fix:* Quarantine external adapters behind automated trigger/eval suites and check parameter-diff norms and activation anomalies before signing them internally.

---

## Common Misconceptions

- **"Once text is embedded into 1536 floats, it is anonymized."** — Dense embeddings preserve semantic and lexical detail; **embedding inversion** models recover sensitive phrases. Protect vector stores like primary databases.
- **"Adding noise after training is basically the same as DP-SGD."** — Without **per-sample norm clipping**, one outlier can shift weights arbitrarily far, forcing absurd noise levels afterward. Clipping + step-level accounting are both mandatory.
- **"A valid Cosign signature guarantees a Hugging Face LoRA has no backdoor."** — Signatures verify *who* built the artifact and that bytes didn't change in transit; **backdoor poisoning** requires behavioral/trigger scanning and dataset lineage audits.
- **"GPU TEEs mean we can turn off TLS and RBAC inside the VPC."** — TEEs protect against the host/hypervisor. Without **end-to-end attested TLS** and **tenant-salted KV caches**, network sniffers or neighboring tenants still extract secrets.

---

## Choosing DP-SGD vs Federated Learning vs GPU TEEs

1. **Can the raw training records legally cross organizational boundaries to one central GPU cluster?**
   - No -> **Federated Learning** (optionally combined with local DP and SecAgg).
   - Yes -> Go to 2.
2. **Are you protecting *training subjects* from weight memorization, or *inference prompts/weights* from the cloud host?**
   - Training subjects -> **DP-SGD** (or keep their text out of weights entirely via isolated RAG).
   - Runtime prompts/weights from cloud infra -> **CPU + GPU TEEs** with KMS-bound remote attestation.
   - Both -> Combine **TEE-protected DP-SGD** (and still keep raw signing + AI BOM mandatory).

---

## Interview Tips

When asked *"Design a HIPAA-compliant multi-hospital LLM fine-tuning and inference platform"*, cover all three planes instead of stopping at IAM and VPCs:

1. **Data/Training plane:** Explain **cross-silo FL + SecAgg** vs central **TEE-wrapped fine-tuning**, plus why **DP-SGD** on LoRA weights beats naive full-weight DP (fewer parameters, dramatically better utility-privacy frontier).
2. **Execution plane:** Draw the **AMD SEV-SNP/Intel TDX + NVIDIA CC** attestation handshake with **KMS key-release binding** to pinned MRTD measurements, and mention encrypted PCIe bounce-buffer overhead.
3. **Isolation & side channels:** Call out **tenant-salted KV caches** (blocking TTFT timing probes) and treating **embeddings as PII**.
4. **Supply chain:** Mandate `safetensors` (zero pickle RCE), **Sigstore/Cosign**, **CycloneDX AI BOM**, and adapter backdoor scanning.

---

## Exercises

1. **Easy:** Why is `torch.load("model.pt")` dangerous even when loaded inside a read-only container with no GPU?
   <details><summary>Answer</summary>PyTorch `.pt` archives use Python `pickle`, which executes arbitrary code during deserialization (`__reduce__`) — enabling secret exfiltration, lateral VPC movement, memory dumping, or supply-chain tampering via CPU alone.</details>
2. **Easy:** Using the DP-SGD script above, why does increasing batch size `B` (while holding `σ` and epochs constant) improve utility?
   <details><summary>Answer</summary>Noise added to the *sum* stays `σC`, so the noise standard deviation added to the *averaged* gradient shrinks as `σC / B`. You trade extra compute per step (and slightly higher `q`) for cleaner gradient signal; check the accountant because larger `q` slightly raises `ε` per step while reducing total steps.</details>
3. **Medium:** A multi-tenant SaaS LLM shares global KV prefix cache across all customers to save 30% GPU spend. Sketch a concrete timing attack Tenant A can run against Tenant B, and fix it.
   <details><summary>Answer</summary>Tenant A sends guesses like `"CONFIDENTIAL Q4 ACQUISITION: Acme"` and records TTFT. A sudden TTFT drop (prefill cache hit) confirms Tenant B recently processed that exact prefix. Fix by hashing `(tenant_id, trust_domain, token_prefix)` into KV block keys — sharing only public system prompts globally.</details>
4. **Medium:** In cross-silo FL with 10 banks using Secure Aggregation, why is **Byzantine poisoning harder to spot** than in vanilla FedAvg?
   <details><summary>Answer</summary>SecAgg hides every individual bank's update `Δw_i` and reveals only the sum `Σ Δw_i`. The server can no longer inspect single-client norm spikes or cosine outliers unless paired with **zero-knowledge norm proofs** or client-side attested TEE execution.</details>
5. **Hard:** Your KMS releases model decryption keys after validating an SEV-SNP + GPU CC quote, yet an attacker gets a pod scheduled with a malicious debug flag that dumps prompts to stdout. Which link in the trust chain broke, and how do you lock it down?
   <details><summary>Answer</summary>The **measurement policy** was too coarse: KMS attested the base VM/GPU firmware or image digest without pinning immutable container launch arguments/environment flags, or allowed a mutable config volume. Fix by measuring the full boot chain + container manifest + command args inside the attested quote (disable SSH/debug flags, enforce stdout scrubbing), and fail closed in KMS on any digest mismatch.</details>

---

## Key Takeaways

- **PII regexes are only layer zero:** Protect weights via **DP-SGD**, runtime silicon via **CPU+GPU TEEs**, and artifacts via **signing + AI BOMs**.
- **DP-SGD trades SNR for math:** Per-sample clipping + Gaussian noise + RDP/PRV accounting creates a sharp utility-privacy cliff; larger batches and LoRA keep signal alive.
- **Federated learning moves compute to data:** Pair cross-silo **FedAvg/FedProx** with **Secure Aggregation** and poisoning defenses, watching non-IID skew.
- **Attestation requires KMS binding:** Pair **AMD SEV-SNP/Intel TDX + NVIDIA CC** with pinned measurements so KMS releases keys only to verified silicon and code.
- **Defend side channels and vectors:** Treat **embeddings as PII** and salt **KV/semantic cache keys per tenant** to block TTFT timing oracles.
- **Ban pickle everywhere:** Enforce `safetensors`, **Sigstore/Cosign**, **CycloneDX AI BOMs**, and trigger/backdoor scans at CI and cluster admission.

---

## Learning Resources

### YouTube (Search Terms)
- `differential privacy DP-SGD RDP Opacus explained`
- `NVIDIA Confidential Computing H100 remote attestation architecture`
- `Sigstore Cosign safetensors ML supply chain security`

### Books & Courses
- *The Algorithmic Foundations of Differential Privacy* by Dwork & Roth
- *AI Security & Privacy* guides (NIST AI RMF / OWASP GenAI & ML Supply Chain guidance)

### Articles
- Mironov, Talwar, Zhang (2019), *"Rényi Differential Privacy of the Sampled Gaussian Mechanism"*
- Bonawitz et al., *"Practical Secure Aggregation for Privacy-Preserving Machine Learning"*
- CycloneDX ML-BOM Specification and Hugging Face `safetensors` design documentation

---

[← Previous: Continual Online Learning & Machine Unlearning](../04-continual-online-learning-and-machine-unlearning/README.md) | [Next: Case Study: Distributed RLVR Post-Training Platform →](../06-case-study-distributed-rlvr-post-training-platform/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
