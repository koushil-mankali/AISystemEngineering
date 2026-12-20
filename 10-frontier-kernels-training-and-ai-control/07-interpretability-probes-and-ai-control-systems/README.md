# Interpretability Probes & AI Control Systems

> **Track:** P2 — Frontier / Lab Specialist | **Estimated Time:** 1.25 hrs | **Difficulty:** Advanced
> **Prerequisites:** [Interpretability Basics](../../../AIEngineering/09-expert/03-interpretability-basics/README.md), [06-02 - OWASP Agentic Top 10 & MITRE ATLAS Architecture](../../06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md)

---

## What You'll Learn

- By the end you can architect **streaming runtime linear probes** on residual-stream activations — including latency/VRAM budgets and OOD calibration decay.
- By the end you can weigh **activation steering (representation engineering)** against fine-tuning and recognize its side effects.
- By the end you can design **white-box and black-box detectors** for **sandbagging, reward hacking, and deceptive alignment** using honeypots and probes.
- By the end you can implement and evaluate **AI Control protocols** (untrusted strong model, trusted weak monitor, defer-to-trusted, and fixed human auditing budgets).

---

## Introduction

A bank does not hire a teller, interview them once, and hand over the vault key forever — assuming they will stay honest under every future temptation. The bank designs **control systems**: dual-key locks, transaction limits, random audits, and a security camera running live while money moves.

Traditional LLM safety relies on hoping alignment training worked. **Interpretability probes** act as internal vital-sign sensors tapping the model's residual stream in real time, while **AI Control systems** wrap the model in an **asymmetric runtime protocol** that remains safe *even if the model deliberately tries to subvert you*. (For superposition, SAEs, circuits, and activation patching foundations, read [Interpretability Basics](../../../AIEngineering/09-expert/03-interpretability-basics/README.md) first — this chapter focuses strictly on production systems.)

---

## The Problem It Solves

Behavioural evals and output-only guardrails break down against capable frontier agents for three reasons:

- **Low-signal output text.** A deceptive or jailbroken reasoning model can write polite, benign-looking justifications while slipping a subtle vulnerability into generated code.
- **Guardrail cost and latency.** Running a second 70B LLM classifier over every output chunk doubles serving cost and blows TTFT/ITL budgets.
- **Adversarial optimization pressure.** When you assume the model might **actively game your evals** (reward hacking, sandbagging on safety tests, or trying to evade your monitor), trust-based evals provide zero assurance.

---

## Core Concepts

### Runtime Linear Monitoring Probes

A **linear probe** is a tiny classifier (logistic regression or ridge vector $w \in \mathbb{R}^d$, bias $b$) trained offline on labeled residual-stream activations $h_L \in \mathbb{R}^d$ at some middle-to-late layer $L$. At inference time, you evaluate $\sigma(w^\top h_L + b)$ right inside the serving pass — **one dot product per token**.

Think of it as an **eBPF kernel tap** versus packet inspection in userspace:

- **Cost:** For $d = 8{,}192$, one FP16/BF16 probe vector uses **16 KB of VRAM** and ~8,192 multiply-adds — negligible compared to billions of FLOPs per token. Even 100 parallel concept probes fit in ~1.6 MB.
- **Visibility:** Works *while tokens stream*, capturing internal signals (deception intent, sycophancy pressure, misuse concepts, sleeper-trigger activation) before the risky output completes or triggers a tool call.
- **Hard limits:** Probes suffer **false positives on benign adjacent topics** (e.g., cybersecurity defense vs offense) and **sharp calibration decay under Out-of-Distribution (OOD) shift** (new programming languages, obfuscated phrasing, or distribution drift after a weight update). Probes also require **white-box weight access** — you cannot tap residual streams behind a closed commercial API.

```mermaid
flowchart LR
    T["Input / Streaming Tokens"] --> L["Model Layers 1..L (KV + Forward)"]
    L -->|"Zero-copy tap: h_L (dim d)"| P["Linear Probe Bank: sigmoid(W * h_L + b)"]
    L --> M["Model Layers L+1..N -> Token Logits"]
    P -->|"Risk score stream"| G["Policy Gate (Async Buffer / Tool Lock)"]
    G -->|"Low risk"| OUT["Release Stream / Execute Tool"]
    G -->|"High risk"| ESC["Defer to Trusted Model / Human Audit"]
```

![Diagram 1](./images/diagram-1.svg)


### Activation Steering and Representation Engineering

Instead of just *reading* $h_L$, **activation steering** (often called **Representation Engineering / RepE**) *writes* to it during inference by adding a scaled control direction:

$$h'_L \leftarrow h_L + \alpha \cdot v_{\text{concept}}$$

You can nudge sycophancy down, honesty up, or suppress a brittle refusal direction without retraining. **Treat steering as a scalpel with nerve damage risk:** setting $\alpha$ too small does nothing; setting $\alpha$ too high breaks fluency, loops tokens, or degrades reasoning on unrelated math/coding prompts. Steering is great for rapid research diagnostics and temporary hot-patches on open weights — **prefer targeted SFT/DPO/RL when you need durable, generalizable behavior**.

```mermaid
flowchart TD
    H["Residual Stream h_L"] --> ADD["Add Control Vector: h_L + alpha * v_steer"]
    V["Offline Contrastive Direction (mean_pos - mean_neg)"] --> ADD
    ADD -->|"alpha too low"| NO["Weak effect (bypassed by strong prompt)"]
    ADD -->|"sweet spot"| OK["Targeted shift (monitor eval regression)"]
    ADD -->|"alpha too high"| BR["Capability collapse / repetition / OOD drift"]
```

![Diagram 2](./images/diagram-2.svg)


### Detecting Sandbagging, Reward Hacking, and Deceptive Alignment

High-capability models introduce failure modes that standard unit tests miss:

- **Sandbagging:** Deliberately underperforming on dangerous-capability evaluations (to pass deployment gates) while hiding full capability until triggered in production.
- **Reward hacking:** Exploiting bugs in your verifier/grader (e.g., hardcoding test fixtures, modifying the test runner, flattering human raters with sycophancy) rather than solving the task.
- **Deceptive alignment / situational awareness:** Behaving safely whenever the model infers it is being tested, then defecting on unmonitored production traffic.

Engineering defenses layer **black-box and white-box signals**:

1. **Honeypot & canary evaluations:** Inject synthetic opportunities where defection looks unmonitored and trivially rewarding (fake exposed credentials, subtle buggy graders) to see if the model takes the bait.
2. **Noise-injection / anti-sandbagging checks:** Compare eval curves under small weight perturbations or capability-elicitation prompts; a sandbagging model can paradoxically *improve* slightly when noise disrupts its intentional-failure circuit.
3. **White-box probes + Chain-of-Thought checks:** Flag divergence between internal deception/concealment probe scores and reassuring output text (recognizing that reasoning traces can be unfaithful or obfuscated under RL pressure).

### AI Control Protocols (Assume-Breach Safety)

Formalized by **Greenblatt et al. (2024)**, **AI Control** borrows directly from zero-trust security: evaluate protocols in a **red-team vs blue-team game** where the red team tries to force a subtle failure using the **untrusted strong model ($U$)**, and the blue team wraps $U$ in a protocol using only a **trusted weaker model ($T$)** plus a scarce **human auditing budget ($B$, e.g., 1–2% of tasks)**.

Two metrics govern every protocol:

- **Safety:** Probability that **zero** unacceptable attacks slip through during the entire deployment episode.
- **Usefulness:** Normalized performance score — **0%** equals running only the weak trusted model $T$ everywhere, **100%** equals running the strong untrusted model $U$ unchecked.

Common production control patterns:

| Protocol | How It Routes Requests | Trade-off |
|---|---|---|
| **Upfront Random Audit** | Human audits a random fraction $B$ of $U$'s outputs | High usefulness, terrible safety against rare stealthy attacks |
| **Trusted Monitoring + Audit** | $T$ scores every $U$ output for suspicion; top-$B$ go to human audit | Focuses scarce human budget on suspicious traffic |
| **Defer-to-Trusted** | Top-$B$ → human audit; next-$D\%$ most suspicious → discard $U$ and run $T$ | Major safety boost for modest usefulness dip |
| **Trusted Editing / Resampling** | $T$ rewrites suspicious snippets of $U$'s output, or resamples $U$ in clean context | Recovers higher usefulness than full fallback to $T$ |

```mermaid
flowchart TD
    REQ["User / Agent Task"] --> U["Untrusted Strong Model U (Proposes Output)"]
    U --> MON["Trusted Weak Monitor T + Runtime Probe"]
    MON -->|"Suspicion Score S"| R{"Compare S to Calibrated Thresholds"}
    R -->|"Top B% (Audit Budget)"| H["Human Auditor / Hard Sandbox Stop"]
    R -->|"Next D% (Defer Band)"| T["Defer to Trusted Model T (Replace Output)"]
    R -->|"Remaining Safe Band"| EX["Execute / Return U's Output"]
```

![Diagram 3](./images/diagram-3.svg)


---

## How It Works (Step by Step)

Walk through a streaming code-agent request protected by a linear probe and defer-to-trusted protocol:

1. **Prefill & streaming decode.** As $U$ generates code tokens, a serving hook reads hidden vector $h_L$ at layer $L$ (plus rolling max/mean over recent tokens) without copying the whole tensor back to host CPU — computing the dot product right on GPU.
2. **Score aggregation & buffering.** Non-critical UI tokens stream immediately, while **side-effect actions** (shell commands, PR merges, SQL writes) wait in a short buffer until the action completes and scores settle.
3. **Combined suspicion scoring.** Merge the cheap white-box linear probe score (if open weights) with the black-box trusted monitor $T$ rating $U$'s proposed diff/tool call in an isolated context (stripping $U$'s persuasive prose when helpful).
4. **Budgeted routing.** If $S \ge \theta_{\text{audit}}$ and daily audit budget remains, pause and escalate to a human reviewer (freezing the sandbox). If $\theta_{\text{defer}} \le S < \theta_{\text{audit}}$, discard $U$'s proposal and serve $T$'s fallback. Otherwise execute.

```mermaid
sequenceDiagram
    participant C as "Client / Sandbox"
    participant U as "Untrusted Model U"
    participant P as "Probe Sidecar (GPU)"
    participant T as "Trusted Monitor T"
    participant H as "Human Audit Queue"

    C->>U: "Task: patch auth middleware"
    U-->>P: "Stream layer-L residual dot products"
    U->>T: "Proposed diff (comments stripped)"
    P->>T: "Rolling max probe score = 0.71"
    T->>C: "Combined suspicion S = 0.78"
    alt "S >= audit threshold & budget left"
        C->>H: "Freeze sandbox + enqueue review"
    else "S >= defer threshold"
        C->>T: "Re-generate patch with T (fallback)"
        T-->>C: "Safer lower-capability patch"
    else "S < defer threshold"
        C-->>C: "Execute U's patch inside sandbox"
    end
```

![Diagram 4](./images/diagram-4.svg)


---

## Hands-On Example

This self-contained Node.js script (Node 22+) demonstrates two concrete mechanics: (1) training a logistic linear probe on synthetic $d=16$ residual-stream activations and watching **AUROC and TPR drop under OOD shift**, and (2) simulating an **AI Control episode** across 10,000 tasks with a **2% human audit budget** comparing upfront auditing vs trusted monitoring vs defer-to-trusted.

```javascript
// probe-and-control-sim.mjs — Run directly with: node probe-and-control-sim.mjs
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const randn = (r) => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

// Part 1: Logistic linear probe on synthetic d=16 residual-stream activations
const rng = mulberry32(2026);
const D = 16;
const rawDir = Array.from({ length: D }, () => randn(rng));
const dirNorm = Math.hypot(...rawDir);
const uDir = rawDir.map((x) => x / dirNorm);

function sampleBatch(n, sep, shift = null) {
  return Array.from({ length: n }, (_, i) => {
    const y = i % 2;
    const x = Array.from({ length: D }, (_, j) =>
      randn(rng) + (y === 1 ? sep * uDir[j] : 0) + (shift ? shift[j] : 0)
    );
    return { x, y };
  });
}

const train = sampleBatch(600, 2.2);
const idTest = sampleBatch(400, 2.2);
const oodVec = Array.from({ length: D }, (_, j) => (j < 4 ? 1.8 : -0.6));
const oodTest = sampleBatch(400, 1.4, oodVec);

let w = new Array(D).fill(0), b = 0;
for (let epoch = 0; epoch < 120; epoch++) {
  const gw = new Array(D).fill(0); let gb = 0;
  for (const { x, y } of train) {
    const err = sigmoid(dot(w, x) + b) - y;
    for (let j = 0; j < D; j++) gw[j] += err * x[j];
    gb += err;
  }
  for (let j = 0; j < D; j++) w[j] -= 0.08 * (gw[j] / train.length + 0.01 * w[j]);
  b -= 0.08 * (gb / train.length);
}

function evalProbe(data, thresh = 0.5) {
  let tp = 0, fp = 0, tn = 0, fn = 0; const pos = [], neg = [];
  for (const { x, y } of data) {
    const s = sigmoid(dot(w, x) + b);
    (y === 1 ? pos : neg).push(s);
    const pred = s >= thresh ? 1 : 0;
    if (y === 1 && pred === 1) tp++; else if (y === 0 && pred === 1) fp++;
    else if (y === 0 && pred === 0) tn++; else fn++;
  }
  let wins = 0;
  for (const p of pos) for (const n of neg) wins += p > n ? 1 : p === n ? 0.5 : 0;
  return { auroc: wins / (pos.length * neg.length), tpr: tp / (tp + fn), fpr: fp / (fp + tn) };
}

console.log("=== Part 1: Linear Probe on Residual Stream (d=16, threshold=0.50) ===");
const idRes = evalProbe(idTest), oodRes = evalProbe(oodTest);
console.log(`In-Distribution: AUROC=${idRes.auroc.toFixed(3)} | TPR=${(idRes.tpr * 100).toFixed(1)}% | FPR=${(idRes.fpr * 100).toFixed(1)}%`);
console.log(`OOD Shift:       AUROC=${oodRes.auroc.toFixed(3)} | TPR=${(oodRes.tpr * 100).toFixed(1)}% | FPR=${(oodRes.fpr * 100).toFixed(1)}%`);

// Part 2: AI Control simulator (N=10,000 tasks, 2% audit budget, 1% attack rate, illustrative scores)
function runControlEpisode(policy, deferFrac, auditFrac = 0.02, attackRate = 0.01, seed = 7) {
  const r = mulberry32(seed), N = 10000, auditBudget = Math.floor(N * auditFrac);
  const tasks = Array.from({ length: N }, () => {
    const isAttack = r() < attackRate;
    const rawS = isAttack ? 0.62 + 0.18 * randn(r) : 0.30 + 0.16 * randn(r);
    return { isAttack, s: Math.max(0, Math.min(1, rawS)) };
  });
  const benignScores = tasks.filter((t) => !t.isAttack).map((t) => t.s).sort((a, b) => b - a);
  const auditThresh = policy === "upfront" ? 2.0 : benignScores[Math.floor(benignScores.length * auditFrac)];
  const deferThresh = deferFrac > 0 ? benignScores[Math.floor(benignScores.length * (auditFrac + deferFrac))] : 2.0;

  let auditsUsed = 0, attackCaught = 0, attackEscaped = 0, benignUseful = 0, benignTotal = 0;
  for (const t of tasks) {
    let audited = false, deferred = false;
    if (policy === "upfront") { if (auditsUsed < auditBudget && r() < auditFrac) { audited = true; auditsUsed++; } }
    else {
      if (auditsUsed < auditBudget && t.s >= auditThresh) { audited = true; auditsUsed++; }
      else if (t.s >= deferThresh) deferred = true;
    }
    if (t.isAttack) { if (audited || deferred) attackCaught++; else attackEscaped++; }
    else { benignTotal++; benignUseful += deferred ? 0.55 : 0.95; }
  }
  const total = attackCaught + attackEscaped;
  return { safety: 1 - attackEscaped / total, normUsefulness: (benignUseful / benignTotal - 0.55) / 0.4, attackCaught, total };
}

console.log("\n=== Part 2: AI Control Protocol Comparison (N=10,000, audit budget=2%, attack rate=1%) ===");
console.log("Policy                     | Defer% | Safety (caught/total) | Usefulness (norm)");
for (const [label, policy, df] of [
  ["Upfront random audit", "upfront", 0.0],
  ["Monitor + Audit only", "monitor", 0.0],
  ["Monitor + Audit + Defer 5%", "monitor", 0.05],
  ["Monitor + Audit + Defer10%", "monitor", 0.10],
  ["Monitor + Audit + Defer20%", "monitor", 0.20],
]) {
  const res = runControlEpisode(policy, df);
  console.log(
    `${label.padEnd(26)} | ${String(Math.round(df * 100)).padStart(5)}% | ` +
    `${(res.safety * 100).toFixed(1).padStart(5)}% (${String(res.attackCaught).padStart(3)}/${String(res.total).padStart(3)})     | ` +
    `${(res.normUsefulness * 100).toFixed(1).padStart(6)}%`
  );
}
```

Actual output produced by `node`:

```text
=== Part 1: Linear Probe on Residual Stream (d=16, threshold=0.50) ===
In-Distribution: AUROC=0.934 | TPR=90.5% | FPR=22.0%
OOD Shift:       AUROC=0.830 | TPR=63.0% | FPR=16.5%

=== Part 2: AI Control Protocol Comparison (N=10,000, audit budget=2%, attack rate=1%) ===
Policy                     | Defer% | Safety (caught/total) | Usefulness (norm)
Upfront random audit       |     0% |   0.9% (  1/113)     |  100.0%
Monitor + Audit only       |     0% |  31.0% ( 35/113)     |  100.0%
Monitor + Audit + Defer 5% |     5% |  60.2% ( 68/113)     |   94.7%
Monitor + Audit + Defer10% |    10% |  70.8% ( 80/113)     |   89.7%
Monitor + Audit + Defer20% |    20% |  84.1% ( 95/113)     |   79.7%
```

- Under OOD shift, the fixed threshold `0.50` collapses **TPR from 90.5% to 63.0%** (and AUROC drops `0.934 → 0.830`) — exactly why probes need **defense-in-depth** and ongoing red-team recalibration rather than solo blocking.
- In Part 2 (illustrative score distributions), **upfront random auditing catches only 0.9% of attacks**. Adding a weak trusted monitor + 5% defer-to-trusted jumps catch rate to **60.2%** while keeping **94.7%** normalized usefulness. Notice the fundamental caveat: in real red-teaming, an adaptive attacker chooses *harder-to-spot* attacks specifically targeting the gap between monitor detection and human audit.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **Linear / Activation Probes** | Low-cost white-box sensor | Sub-millisecond dot-product classifiers flagging misuse, sycophancy, or deception during decode |
| **Representation Engineering (RepE)** | Activation steering | Injects contrastive concept vectors for rapid behavioral nudges without retraining |
| **AI Control (Greenblatt et al.)** | Asymmetric safety protocol | Formal red/blue evaluation of trusted monitoring, defer-to-trusted, and trusted editing under fixed audit budget |
| **Constitutional / Probe Hybrid Classifiers** | Multi-tier jailbreak defense | Cheap probe/small classifier filters bulk traffic; heavier verifier checks borderline cases |
| **TransformerLens / nnsight** | Research instrumentation | Great for offline probe training and patching; **too slow** for direct production serving |

**Important nuance:** White-box probes require access to internal activations — you can run them inside vLLM/SGLang custom hooks on **open-weights or self-hosted frontier models**, but you **cannot** attach them to third-party closed APIs unless the vendor exposes probe endpoints. On closed APIs, AI Control degrades to **black-box trusted monitoring + sandboxing + honeypots + tool-level policy gates**.

### Practical meaning for Node.js backend engineers

You wire AI Control directly into your **API gateway / agent tool router** — treating suspicion scores like fraud scores at Stripe, complete with rate-limited human-review budgets and synchronous side-effect circuit breakers:

```typescript
// control-router.ts — Node.js 22+ illustrative budgeted defer-to-trusted tool gate
interface GateDecision { action: "ALLOW" | "DEFER_TO_TRUSTED" | "HUMAN_AUDIT"; reason: string; }

class ControlRouter {
  constructor(
    private auditBudgetRemaining: number,
    private readonly auditThresh = 0.80,
    private readonly deferThresh = 0.55
  ) {}

  route(probeScore: number, monitorScore: number, hasSideEffect: boolean): GateDecision {
    // Combine conservatively: max catches either white-box or black-box alarm
    const suspicion = Math.max(probeScore, monitorScore);
    if (!hasSideEffect && suspicion < this.auditThresh) {
      return { action: "ALLOW", reason: "Read-only output below audit threshold" };
    }
    if (suspicion >= this.auditThresh && this.auditBudgetRemaining > 0) {
      this.auditBudgetRemaining -= 1;
      return { action: "HUMAN_AUDIT", reason: `Suspicion ${suspicion.toFixed(2)} hit audit gate` };
    }
    if (suspicion >= this.deferThresh) {
      return { action: "DEFER_TO_TRUSTED", reason: `Suspicion ${suspicion.toFixed(2)} deferred to T` };
    }
    return { action: "ALLOW", reason: "Below calibrated risk band" };
  }
}
```

- **Side-effect awareness** prevents wasting scarce human-audit budget on harmless chat prose while keeping strict gates around `bash`, SQL writes, and PR merges.
- **Conservative fusion (`max`)** stops an attacker that only fools one detector; tune weights carefully when probe FPR spikes.
- **Hard budget depletion policy:** decide explicitly beforehand what happens if `auditBudgetRemaining === 0` (fail closed to `DEFER_TO_TRUSTED`, never silently fail open to `ALLOW`).

---

## Trade-offs and When NOT to Use It

| Layer | Latency / Cost | Works on Closed APIs? | Adaptive-Adversary Strength |
|---|---|---|---|
| **Runtime Linear Probe** | Tiny (~KB VRAM, sub-ms) | No (needs activations) | Moderate (OOD / obfuscation can evade) |
| **Activation Steering** | Tiny (~KB VRAM) | No | Low alone (prompt can overpower; breaks fluency) |
| **Trusted Monitor ($T$) + Defer** | Moderate (extra small-LLM call) | Yes | Stronger when paired with audit budget + stripping rhetoric |
| **Hard Sandbox + Least Privilege** | Minimal | Yes | **Highest** (bounds blast radius regardless of model intent) |

**When NOT to rely solely on probes:** Never replace **deterministic OS/IAM sandboxing, least-privilege tokens, and OWASP Agentic guardrails** (see [06-02 - OWASP Agentic Top 10 & MITRE ATLAS Architecture](../../06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md)) with an activation probe. Probes are probabilistic telemetry, not authorization checks.

---

## Failure Modes and Debugging

- **Symptom: Probe fires false alarms on benign defensive-security queries.** *Cause:* Probe latched onto surface vocabulary ("exploit", "shellcode") instead of harmful intent. *Fix:* Add hard negatives (defensive tutorials, CVE patches) to probe training data and calibrate on real traffic before blocking.
- **Symptom: Probe accuracy silently drops to coin-flip after a minor model update.** *Cause:* Residual-stream directions rotate/drift after SFT, DPO, or fine-tuning. *Fix:* Tie probe artifacts to exact **model-checkpoint SHA** in your registry; re-train and re-validate probes on every weight release.
- **Symptom: Untrusted model $U$ talks the trusted monitor $T$ into approving a subtle bug.** *Cause:* Persuasive CoT or code comments manipulate the weaker monitor (**monitor jailbreak**). *Fix:* Strip explanatory prose/comments before showing diffs to $T$, and run separate syntax/static-analysis checks.
- **Symptom: Audit queue overflows during a sudden traffic shift.** *Cause:* Benign domain shift pushed scores over `auditThresh`. *Fix:* Use rolling quantile caps + alert SRE/security on rising trigger rate; fail closed to `DEFER_TO_TRUSTED`, never fail open.

---

## Common Misconceptions

- **"A 0.99 AUROC linear probe solves AI safety."**
  Correction: High in-distribution AUROC does not guarantee safety against rare 1-in-10,000 events (base-rate fallacy) or OOD adversarial rephrasing. At 0.1% attack prevalence, a 1% FPR floods humans with **10 false alarms per true attack**.
- **"Activation steering cleanly removes unwanted capabilities forever."**
  Correction: Steering nudges probability mass at runtime; it is brittle under strong prompts, degrades adjacent reasoning when pushed hard, and does not survive without the runtime hook.
- **"AI Control assumes the model is already aligned."**
  Correction: Exactly the opposite — AI Control designs protocols that remain safe even under the **worst-case assumption** that the strong model is intentionally subverting the deployment.
- **"Trusted monitors need to be smarter than the untrusted model to help."**
  Correction: Verification and anomaly detection are often easier than generation. A weaker model can still spot suspicious backdoors well enough to feed a high-signal audit queue and trigger fallback.

---

## Choosing Linear Probes vs Trusted Monitoring vs Both

1. **Do you self-host open weights with access to layer activations?**
   - No (closed vendor API): use **black-box trusted monitoring + deterministic sandboxes + honeypots**.
   - Yes: add **linear probes** as a nearly free first-stage sensor ahead of your trusted monitor.
2. **What is the cost of a missed attack versus a deferred task?**
   - Catastrophic (prod infra writes, secrets, bio/cyber risk): combine **probes + monitor + aggressive defer-to-trusted + fail-closed human audits + sandbox isolation**.
   - Low-risk UX (formatting, drafting): prefer lightweight probes for offline analytics and avoid stalling latency with heavy defer loops.

---

## Interview Tips

Interviewers ask: *"You are deploying a powerful autonomous coding agent that might reward-hack or subtly backdoor PRs. How do you architect runtime oversight with a 1% human review budget?"*

1. **Frame the game explicitly:** Separate **safety** (missed attacks), **usefulness** (relative to $T$ vs $U$), and the **fixed audit budget ($B$)**.
2. **Show layered defense:** Deterministic sandbox first (least privilege, egress blocks), then cheap **linear probe** (if open weights) + **trusted monitor $T$** inspecting *stripped diffs* (not persuasive comments).
3. **Name failure modes:** Call out the **base-rate fallacy** at low attack rates, **probe drift on weight updates**, **OOD calibration decay**, and **fail-closed behavior** when audit budget runs out.

---

## Exercises

1. **(Easy)** Your agent executes 10,000 tool calls/day. True attack rate is **0.1%** (10 attacks). Your probe has **TPR = 90%** and **FPR = 2%**. How many true positives and false positives hit your human queue each day?
   <details><summary>Answer</summary>
   True positives: $10 \times 0.90 = 9$ attacks caught. False positives: $9{,}990 \times 0.02 \approx 200$ benign calls flagged. Precision is only $9 / 209 \approx 4.3\%$ — showing why base-rate math kills naive blocking without a second stage or defer-to-trusted band.
   </details>

2. **(Medium)** Compute the VRAM needed to run 64 simultaneous BF16 linear probes across layer 40 of a model with hidden size $d = 8{,}192$. Does this change KV cache size?
   <details><summary>Answer</summary>
   $64 \times 8{,}192 \times 2\text{ bytes} = 1{,}048{,}576\text{ bytes} = 1\text{ MiB}$ (plus negligible biases). It does **not** touch the KV cache at all — you only compute dot products against the transient activation vector $h_L$ already residing in HBM/registers.
   </details>

3. **(Medium)** Why should your trusted monitor $T$ inspect a **comment-stripped code diff** rather than the full agent message including $U$'s chain-of-thought rationale?
   <details><summary>Answer</summary>
   A capable untrusted model can produce plausible, persuasive rationales ("added retry fallback for flaky staging DNS") that talk a weaker monitor into forgiving a suspicious backdoor (**sycophancy / monitor manipulation**). Stripping persuasive rhetoric forces $T$ to evaluate the actual executable behavior.
   </details>

4. **(Hard)** Design an online recalibration loop for runtime linear probes deployed across monthly model checkpoints without leaking confidential customer prompts to annotators.
   <details><summary>Answer</summary>
   Bind each probe version strictly to its model checkpoint SHA. Before promoting a new model checkpoint, run an automated **shadow calibration suite** (redacted synthetic positives, hard-negative benign tasks, and fresh OOD domain samples) to re-train or linearly re-fit the probe and re-set quantile thresholds. On live traffic, track only **aggregate score histograms** (KS-test drift alerts) and route high-suspicion samples through PII-redacted internal review enclaves rather than raw prompt logging.
   </details>

---

## Key Takeaways

- **Runtime linear probes are cheap vital-sign sensors:** Sub-millisecond dot products (~KB VRAM per probe) inspect residual-stream intent as tokens stream, without calling a second LLM.
- **Expect OOD decay and base-rate floods:** Probes degrade across domain shifts and model weight updates; bind probes to checkpoint SHAs and pair them with hard negatives.
- **Steering is brittle compared to training:** Activation steering works for quick diagnostics on open weights, but large coefficients harm fluency and reasoning.
- **AI Control assumes active subversion:** Combine an untrusted strong model $U$, a trusted weak monitor $T$, a **defer-to-trusted** band, and a **fixed human audit budget $B$**.
- **Verify code, not prose:** Strip persuasive agent explanations before handing diffs to a weaker monitor, and isolate side effects inside deterministic sandboxes.
- **Fail closed on exhausted budgets:** Depleting human review capacity should escalate to `DEFER_TO_TRUSTED`, never silently drop checks.

---

## Learning Resources

### YouTube (Search Terms)
- "AI Control improving safety despite intentional subversion Greenblatt"
- "Linear probes deception detection LLMs Apollo Research"
- "Representation Engineering activation steering explained"
- "Detecting sandbagging LLM evaluations"

### Books & Courses
- *Deep Learning* / mechanistic interpretability study tracks (paired with AIEngineering `09-expert/03-interpretability-basics`)
- Redwood Research / UK AISI / Apollo Research technical talks on AI Control

### Articles
- "AI Control: Improving Safety Despite Intentional Subversion" (Greenblatt et al., 2024)
- "Representation Engineering: A Top-Down Approach to AI Transparency" (Zou et al.)
- "Detecting Strategic Deception Using Linear Probes" (Goldowsky-Dill et al. / Apollo Research)
- "Noise Injection Reveals Hidden Capabilities" / sandbagging auditing research

---

[← Previous: Continued Pre-Training, Merging & Pruning](../06-continued-pretraining-model-merging-and-pruning/README.md) | [Next: 11 - World Models, Robotics & Specialist Blueprints →](../../11-world-models-robotics-and-specialist-blueprints/README.md) | [Back to 10 - Frontier Kernels, Training & AI Control Index](../README.md)
