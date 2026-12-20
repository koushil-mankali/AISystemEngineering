# Continual Online Learning & Machine Unlearning

> **Track:** P1 — Staff Depth | **Estimated Time:** 1.75 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [03-02 - Feature Stores & Point-in-Time Correctness](../../03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md), [08-03 - Lakehouse, Lineage & Dataset Versioning](../../08-silicon-numerics-and-data-foundations/03-lakehouse-lineage-and-dataset-versioning/README.md), [06-01 - Online Experimentation, Calibration & Fairness](../../06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Design **warm-start, replay-backed continual retraining pipelines** that adapt to shifting traffic without suffering catastrophic forgetting or delayed-label leakage.
- Detect **covariate, label, and concept drift** using statistical tests (PSI, KS, MMD) and wire them into automated **champion-challenger promotion gates** with instant rollback circuit breakers.
- Explain why **feedback-loop bias** makes naive online training corrupt its own predictions, and break the loop with exploration and propensity weighting.
- Architect **GDPR right-to-be-forgotten compliance** across ML systems by comparing **SISA exact unlearning**, approximate unlearning (DPO/NPO/gradient ascent), and **structural RAG/LoRA isolation**.
- Quantify expected SISA slice-retraining costs as deletion requests scale.

---

## Introduction

Think of maintaining a live PostgreSQL read replica that streams every WAL event into a materialized view — except one bad transaction silently alters the aggregation formula, starts feeding yesterday's corrupted totals back into tomorrow's business rules, and then a European regulator asks you to erase one customer's historical influence from the view without rebuilding the entire table.

Standard database deletes only touch rows. Production ML systems encode past events inside **floating-point parameters**. Updating those parameters continuously as the world moves is **continual online learning**; surgically removing specific training records from those parameters afterward is **machine unlearning**.

---

## The Problem It Solves

A static model trained once on last quarter's snapshot behaves like an outdated Redis cache with no TTL. Fraud rings rotate tactics within hours, LLM enterprise knowledge drifts every sprint, and recommendation catalogs turn over daily.

Teams that try to fix staleness with ad-hoc automation hit five predictable failure modes:

- **Catastrophic forgetting:** Fine-tuning exclusively on yesterday's logs overwrites rare, high-value patterns learned from last year's tail events.
- **Delayed-label corruption:** Treating pending fraud chargebacks or unclicked impressions as "negatives" poisons the model before real outcomes arrive.
- **Self-reinforcing drift:** Training only on items the model chose to approve or rank creates blind spots where the model grows increasingly confident about a shrinking slice of reality.
- **Silent bad promotions:** Pushing nightly checkpoints straight to production skips calibration checks, turning subtle feature-pipeline bugs into revenue outages.
- **Impossible deletion SLAs:** Dumping customer records directly into shared dense weights leaves you with no fast, provable answer when GDPR Article 17 deletion requests arrive with a 30-day deadline.

---

## Core Concepts

### 1. Update Cadence: Scratch vs Warm-Start vs Streaming

As a backend engineer, you already trade off batch ETL against CDC streams. Model updates follow the same spectrum:

| Strategy | Latency to Freshness | Optimizer State | Forgetting Risk | Best Fit |
|---|---|---|---|---|
| **Full scratch retrain** | Days to weeks | Cleanly initialized | None (full dataset) | Major architecture changes, quarterly compliance resets |
| **Warm-start batch** | Hours to daily | Stale Adam moments must be reset or warmed up | Moderate (needs replay) | Tabular rankers, fraud classifiers, LoRA refreshes |
| **Streaming SGD / Bandits** | Seconds to minutes | Per-step online updates | High without constraints | Ad CTR, dynamic pricing, bandit routing |

Warm-starting from yesterday's checkpoint sounds free until AdamW's moving averages (`m` and `v`) carry stale curvature from an old data regime. **Always re-warmup the learning rate** and verify whether resetting optimizer state improves validation calibration when feature distributions shift abruptly.

### 2. Delayed Labels and Feedback-Loop Bias

In payments fraud, a "clean" transaction today might trigger a chargeback 45 days later. If your online trainer snapshots labels at `T + 24 hours`, it systematically labels slow fraud as legitimate — a textbook **right-censoring bias**.

Even worse is **selection bias from your own policy**. A credit-risk model never observes whether rejected applicants would have repaid. A recommender only logs clicks on the top 10 items it displayed.

If you naively retrain on your own serving logs, errors compound into **feedback-loop drift**: the model narrows its recommendations, loses visibility on unseen cohorts, and becomes miscalibrated outside its narrow comfort zone. Breaking that loop requires holding out a tiny **exploration traffic slice** (for example, epsilon-greedy or Thompson sampling) and logging **propensity scores** (`p(action | context)`) so offline trainers can apply **Inverse Propensity Scoring (IPS)**.

### 3. Drift Taxonomy and Statistical Detectors

Not every distribution shift warrants retraining. Treat drift like production alerting — diagnose *what* shifted before waking up the GPU cluster:

| Drift Type | Formal Shift | Example | Primary Detector | Typical Fix |
|---|---|---|---|---|
| **Covariate drift** | `P(X)` changes, `P(Y\|X)` fixed | Mobile users surge vs desktop users | **PSI**, KS test, **MMD** on embeddings | Reweight samples, inspect upstream schema |
| **Label / prior drift** | `P(Y)` changes | Holiday fraud rate triples | Output-distribution PSI, rolling base-rate z-score | Recalibrate threshold / intercept bias |
| **Concept drift** | `P(Y\|X)` changes | Attackers spoof signals that used to mean "safe" | Delayed-label AUC/Brier drop, **CBPE** estimate | Trigger warm-start retrain with fresh labels |

- **Population Stability Index (PSI)** buckets a scalar feature or score into quantiles and measures symmetric KL-like divergence between reference (`E`) and live (`A`) shares. Industry rule of thumb: `< 0.10` stable, `0.10-0.25` investigate, `> 0.25` significant shift.
- **Kolmogorov-Smirnov (KS)** measures the maximum vertical gap between two empirical CDFs — sensitive to median/shape shifts without arbitrary binning, though noisy on huge `N` where tiny shifts hit `p < 0.001`.
- **Maximum Mean Discrepancy (MMD)** compares kernel-embedded distributions across high-dimensional vectors (such as prompt or image embeddings) where per-column PSI misses correlated shifts.

### 4. Replay Buffers and Catastrophic Forgetting

Think of a **replay buffer** like a WAL compaction policy that refuses to drop old golden snapshots. Instead of updating weights solely on the newest window `D_new`, each training batch mixes recent examples with stratified samples drawn from historical anchor sets `D_replay` (often 20%-50% replay depending on volatility).

For LLMs and foundation adapters, full parameter continual updates easily overwrite instruction-following behavior. Pair replay mixing with **low-rank adapters (LoRA)** or **L2/EWC regularization** anchored to the previous checkpoint, and maintain a fixed **regression benchmark suite** covering rare historical slices.

### 5. Champion-Challenger Gates and Bad-Update Circuit Breakers

Never let a cron job overwrite your production `champion` model alias directly. Route every newly trained `challenger` through an immutable registry with **fencing tokens** (monotonically increasing version IDs, just like distributed lock leases) so stale pipeline runs cannot clobber a newer rollback.

```mermaid
stateDiagram-v2
    [*] --> Candidate
    Candidate --> OfflineGate : "Run eval and calibration"
    OfflineGate --> Rejected : "Fail slice or Brier gate"
    OfflineGate --> ShadowEval : "Pass offline checks"
    ShadowEval --> Canary : "PSI and p99 SLO green"
    ShadowEval --> Quarantine : "Drift or error spike"
    Canary --> Champion : "A/B win with min samples"
    Canary --> RolledBack : "Circuit breaker tripped"
    Champion --> RolledBack : "Live SLO breach"
    Champion --> Retired : "Replaced by newer token"
    RolledBack --> [*]
    Rejected --> [*]
    Quarantine --> [*]
    Retired --> [*]
```

![Diagram 1](./images/diagram-1.svg)


### 6. Machine Unlearning: Exact vs Approximate vs Structural

Under **GDPR Article 17** (right to erasure) and enterprise data-retention contracts, deleting a user's row from PostgreSQL is straightforward. Removing that user's memorized influence from trained neural weights is fundamentally harder.

Three architectural patterns solve this with radically different guarantees:

1. **Exact Unlearning — SISA (Sharded, Isolated, Sliced, Aggregated):** Partition training data into `K` independent **shards** (each trains its own sub-model) and divide each shard into `R` sequential **slices**, checkpointing weights after every slice. When user `u` requests deletion, delete `u` from its single slice, restore the checkpoint *immediately before* that slice, and retrain only the remaining tail slices of that one shard. Inference aggregates predictions across the `K` sub-models (majority vote or logit average).
2. **Approximate Unlearning (DPO / NPO / Gradient Ascent / SCRUB):** Run short optimization passes on the "forget set" to push probability down while using KL/retain loss on a "retain set" to preserve utility. **Negative Preference Optimization (NPO)** replaces raw unbounded gradient ascent (which collapses fluency) with a bounded DPO-style lower loss against the reference model.
3. **Structural Isolation ("Unlearn by Deletion"):** Never bake per-user or per-tenant sensitive data into shared dense foundation weights. Store tenant facts in **per-tenant RAG/BM25 namespaces** or dedicated **per-tenant LoRA adapters**. Unlearning becomes an `O(1)` atomic operation: delete the index partition or adapter blob, purge semantic/KV caches, and emit an audit receipt.

```mermaid
flowchart TD
    Req["GDPR Forget Request (subject_id)"] --> Router{"Where does data live?"}
    Router -->|"RAG / Search index"| RagDel["Delete namespace or docs + purge KV/semantic cache"]
    Router -->|"Tenant LoRA adapter"| LoraDel["Delete adapter blob + invalidate GPU adapter cache"]
    Router -->|"Tabular / SISA model"| SisaRetrain["Drop row from slice j, reload ckpt j-1, retrain j..R"]
    Router -->|"Shared dense LLM weights"| DenseChoice{"Provable guarantee needed?"}
    DenseChoice -->|"Yes"| FullRetrain["Remove from Iceberg snapshot + full retrain"]
    DenseChoice -->|"Best-effort only"| NpoScrub["NPO / DPO scrub + adversarial probe audit"]
    RagDel --> Audit["Write immutable deletion receipt"]
    LoraDel --> Audit
    SisaRetrain --> Audit
    FullRetrain --> Audit
    NpoScrub --> Audit
```

![Diagram 2](./images/diagram-2.svg)


**Candid warning on approximate unlearning:** Benchmarks consistently show that approximate unlearning (gradient ascent, DPO/NPO, representation scrubbing) primarily suppresses *surface-level emission* rather than erasing underlying representations. Under **adversarial probing, jailbreaks, fine-tuning re-learning attacks, or membership inference**, scrubbed weights can leak memorized traces. Treat approximate unlearning as a defense-in-depth mitigation, never as a provable cryptographic or regulatory guarantee for high-risk PII.

---

## How It Works (Step by Step)

A production continual-learning loop mirrors a Kafka consumer-producer pipeline with a strict delayed-join barrier:

```mermaid
flowchart LR
    Live["Serving Traffic"] --> Logs["Inference Log Stream"]
    Live --> Actions["Exploration Slice (eps)"]
    Actions --> Outcomes["Delayed Labels (Kafka/CDC)"]
    Logs --> Joiner["Point-in-Time Label Joiner"]
    Outcomes --> Joiner
    Joiner --> Drift["Drift Monitor (PSI / KS / MMD)"]
    Joiner --> Lake["Lakehouse Snapshot (Iceberg)"]
    Replay["Historical Replay Buffer"] --> Trainer["Warm-Start Trainer"]
    Lake --> Trainer
    Drift -->|"Trigger if shift > gate"| Trainer
    Trainer --> Gate["Champion-Challenger Gate"]
    Gate -->|"Fencing token swap"| Live
    Gate -->|"SLO breach rollback"| Live
```

![Diagram 3](./images/diagram-3.svg)


1. **Log decision context at serve time:** Emit `request_id`, model `version_token`, exact feature vector snapshot (or point-in-time entity key), propensity `p(action)`, and predicted score.
2. **Join delayed outcomes asynchronously:** A Flink/Spark/Iceberg job waits for the maturity window (for example, 30 days for chargebacks, or explicit user confirmation) before emitting labeled rows — never turning immature rows into fake negatives.
3. **Score drift continuously:** Compare rolling feature/score windows against the training baseline using PSI, KS, and MMD. Alert immediately on pipeline breaks (null spike, unit mismatch) before spending GPU budget.
4. **Build versioned training batch:** Commit the new mature rows alongside stratified **replay buffer** slices into an immutable lakehouse snapshot. Filter out any `subject_id` present in the **deletion tombstone ledger** so unlearned records never sneak back in.
5. **Warm-start train & verify:** Train candidate weights with LR re-warmup and run offline slice evals, calibration (Brier/ECE), and unlearning regression tests.
6. **Shadow, canary, and fence-swap:** Replay live traffic asynchronously in shadow mode; advance to canary; promote via an atomic registry pointer swap guarded by a fencing token. Keep the prior champion hot for sub-second rollback.

For **SISA exact unlearning**, the internal layout keeps deletion blast radius tiny:

```mermaid
flowchart TD
    D["Versioned Dataset (N rows)"] --> S1["Shard 1 (S1)"]
    D --> S2["Shard 2 (S2)"]
    D --> SK["Shard K (SK)"]
    S1 --> SL1["Slice 1 -> ckpt 1"]
    SL1 --> SL2["Slice 2 -> ckpt 2"]
    SL2 --> SLR["Slice R -> Model 1"]
    S2 --> M2["Slices 1..R -> Model 2"]
    SK --> MK["Slices 1..R -> Model K"]
    SLR --> Agg["Aggregator (Vote / Avg Logits)"]
    M2 --> Agg
    MK --> Agg
```

![Diagram 4](./images/diagram-4.svg)


---

## Hands-On Example

This self-contained Python 3.9+ script runs two calculations you will use constantly: a **PSI drift detector** on bucketed production score histograms, and an **exact SISA expected retrain-cost calculator** measuring what fraction of total training work must be re-executed when `u` uniform deletions hit `K` shards and `R` slices.

```python
# Runnable on Python 3.9+: PSI drift detector + SISA expected retrain cost
import math

def compute_psi(expected_counts, actual_counts, eps=1e-6):
    total_e = sum(expected_counts)
    total_a = sum(actual_counts)
    psi = 0.0
    for e, a in zip(expected_counts, actual_counts):
        p_e = max(e / total_e, eps)
        p_a = max(a / total_a, eps)
        psi += (p_a - p_e) * math.log(p_a / p_e)
    return psi

baseline = [1200, 2800, 3500, 1800, 700]
stable   = [1180, 2840, 3460, 1820, 700]
moderate = [700,  1900, 3400, 2600, 1400]
severe   = [400,  1100, 2600, 3100, 2800]

print("=== PSI Drift Check ===")
for name, counts in [("stable", stable), ("moderate_shift", moderate), ("severe_shift", severe)]:
    val = compute_psi(baseline, counts)
    action = "OK" if val < 0.1 else ("WARN/RECHECK" if val < 0.25 else "ALERT/RETRAIN")
    print(f"{name:15s} PSI={val:.4f} -> {action}")

def sisa_expected_work_fraction(num_shards, num_slices, num_deletions):
    # Slice j (1..R) in a shard must be retrained iff >= 1 deletion lands in slices 1..j.
    total_slices = num_shards * num_slices
    exp_slices_per_shard = sum(
        1.0 - ((total_slices - j) / total_slices) ** num_deletions
        for j in range(1, num_slices + 1)
    )
    return (num_shards * exp_slices_per_shard) / total_slices

print("\n=== SISA Expected Retrain Work (vs 100% full retrain) ===")
for S, R in [(1, 1), (5, 4), (10, 5), (20, 5)]:
    row = [f"u={u}: {sisa_expected_work_fraction(S, R, u)*100:5.1f}%" for u in [1, 5, 25, 100]]
    print(f"S={S:2d}, R={R:2d} (M={S*R:3d}): " + " | ".join(row))
```

Actual verified output:

```text
=== PSI Drift Check ===
stable          PSI=0.0002 -> OK
moderate_shift  PSI=0.1401 -> WARN/RECHECK
severe_shift    PSI=0.6353 -> ALERT/RETRAIN

=== SISA Expected Retrain Work (vs 100% full retrain) ===
S= 1, R= 1 (M=  1): u=1: 100.0% | u=5: 100.0% | u=25: 100.0% | u=100: 100.0%
S= 5, R= 4 (M= 20): u=1:  12.5% | u=5:  46.6% | u=25:  90.7% | u=100:  99.9%
S=10, R= 5 (M= 50): u=1:   6.0% | u=5:  25.9% | u=25:  72.5% | u=100:  97.0%
S=20, R= 5 (M=100): u=1:   3.0% | u=5:  13.9% | u=25:  50.3% | u=100:  88.6%
```

- `eps=1e-6` clamps zero-count buckets so `log(0)` never blows up — important when rare categories vanish during an outage.
- Analytic cross-check for `u=1, S=10, R=5`: `(R + 1) / (2 * R * S) = 6 / 100 = 6.0%`, matching the formula output exactly.
- Notice the **batching cliff**: with `S=10, R=5`, a single unbatched deletion costs only `6.0%` of a full retrain, yet waiting until `u=100` deletions accumulate pushes expected work to `97.0%` — effectively a full retrain unless you delete per request or shard much more aggressively (which hurts accuracy per shard and adds `K`x inference memory).

---

## Real-World Examples / In Practice

| Tool / Pattern | Category | Why Teams Pick It |
|---|---|---|
| **River** | Online ML (Python) | Incremental trees, linear models, and drift detectors (ADWIN/DDM) for streaming tabular workloads |
| **Flink + Apache Iceberg** | Delayed-label joiner | Event-time watermarks join serving logs with late chargebacks/conversions reproducibly |
| **Evidently / WhyLogs / NannyML** | Drift & CBPE monitoring | Quantile profiles, PSI/KS/MMD alerts, and estimated performance before labels arrive |
| **SISA (Bourtoule et al.)** | Exact unlearning | Provable deletion for tabular/vision ensembles where `K` small models fit serving RAM |
| **NPO / DPO unlearning** | Approximate LLM scrub | Avoids catastrophic divergence of raw gradient ascent when suppressing targeted text |
| **Per-tenant RAG + LoRA** | Structural isolation | Enterprise gold standard: instant GDPR erasure via namespace or adapter deletion |

**Important nuance:** Most production LLM teams do **not** run online gradient updates on the live serving model every hour. They decouple **fast knowledge updates** (RAG/index writes in seconds) from **slow weight updates** (nightly or weekly offline LoRA/SFT runs gated by replay and held-out evals), because uncontrolled online LLM weight updates silently degrade safety and instruction compliance long before latency metrics move.

### Practical Meaning for Node.js Backend Engineers

Your Node.js control plane owns the **promotion gate, tombstone ledger, and rollback circuit breaker** — never leave promotion logic inside an unmonitored Python training notebook. This Node.js 22+ snippet implements a deterministic promotion gate check that pairs with a Redis Lua CAS swap on `model:champion:token`:

```javascript
// Runnable on Node.js 22+: Champion-challenger promotion gate & circuit breaker
function evaluatePromotionGate(metrics, policy) {
  const failures = [];
  if (metrics.shadowSamples < policy.minSamples) {
    failures.push(`insufficient_samples (${metrics.shadowSamples} < ${policy.minSamples})`);
  }
  if (metrics.psi > policy.maxPsi) {
    failures.push(`psi_drift_exceeded (${metrics.psi.toFixed(3)} > ${policy.maxPsi})`);
  }
  if (metrics.p99LatencyMs > policy.maxP99Ms) {
    failures.push(`p99_latency_exceeded (${metrics.p99LatencyMs}ms > ${policy.maxP99Ms}ms)`);
  }
  if (metrics.brierScore - metrics.championBrier > policy.maxBrierDelta) {
    failures.push(`calibration_regressed (+${(metrics.brierScore - metrics.championBrier).toFixed(4)})`);
  }
  if (metrics.errorRate > metrics.championErrorRate + policy.maxErrorDelta) {
    failures.push(`error_rate_spike (${(metrics.errorRate * 100).toFixed(2)}%)`);
  }
  return {
    decision: failures.length === 0 ? "PROMOTE" : "TRIP_CIRCUIT_BREAKER",
    fencingToken: metrics.expectedToken,
    failures,
  };
}

const policy = { minSamples: 5000, maxPsi: 0.20, maxP99Ms: 120, maxBrierDelta: 0.005, maxErrorDelta: 0.002 };
console.log("good:", JSON.stringify(evaluatePromotionGate({
  expectedToken: 42, shadowSamples: 12000, psi: 0.07, p99LatencyMs: 94,
  brierScore: 0.141, championBrier: 0.143, errorRate: 0.001, championErrorRate: 0.001
}, policy)));
console.log("bad:", JSON.stringify(evaluatePromotionGate({
  expectedToken: 43, shadowSamples: 12000, psi: 0.31, p99LatencyMs: 138,
  brierScore: 0.162, championBrier: 0.143, errorRate: 0.008, championErrorRate: 0.001
}, policy)));
```

Actual verified output:

```text
good: {"decision":"PROMOTE","fencingToken":42,"failures":[]}
bad: {"decision":"TRIP_CIRCUIT_BREAKER","fencingToken":43,"failures":["psi_drift_exceeded (0.310 > 0.2)","p99_latency_exceeded (138ms > 120ms)","calibration_regressed (+0.0190)","error_rate_spike (0.80%)"]}
```

- **Minimum sample floor** prevents noisy small-traffic promotions from gaming Brier or error gates.
- **Calibration delta (Brier)** catches overconfident drift even when top-1 accuracy looks unchanged.
- **Fencing token** binds the verdict to one exact training run; the registry swap rejects stale tokens with HTTP 409/conflict semantics.
- Pair every deletion workflow with a durable **tombstone table** in Postgres/Iceberg so tomorrow's warm-start replay job automatically excludes erased `subject_id`s.

---

## Trade-offs and When NOT to Use It

| Approach | Strength | Cost / Limit | Do NOT Use When |
|---|---|---|---|
| **Continuous online SGD** | Sub-minute reaction to flash trends | Fragile to poison bursts & delayed labels | Labels take >1 day, or outputs carry legal/safety liability |
| **Warm-start + replay** | Cheap daily freshness with memory retention | Stale optimizer moments, eventual drift debt | Base feature schema or model architecture changes |
| **SISA exact unlearning** | Exact provable deletion per slice | `K`x model storage/inference; accuracy drops if shards get tiny | Large shared 70B+ LLMs where `K=10` replicas are unaffordable |
| **Approximate unlearning (NPO)** | Fast targeted suppression on existing weights | Weak under adversarial probing; retains latent traces | Strict regulatory erasure of raw SSNs/PHI inside weights |
| **RAG / tenant LoRA isolation** | Instant `O(1)` deletion, zero weight risk | Slight adapter/retrieval routing overhead | Behavior truly requires cross-tenant shared representation learning |

---

## Failure Modes and Debugging

- **Symptom: PSI screams red every Monday morning, yet business KPIs look fine.** *Cause:* Benign covariate shift (weekend vs weekday mix) or a quantile bucket edge glitch. *Fix:* Segment PSI by cohort (platform/geo) and check calibration/delayed-label AUC before triggering a retrain.
- **Symptom: Online model accuracy looks incredible in offline logs, then craters in production.** *Cause:* Delayed-label leakage or training on immature negatives. *Fix:* Audit `event_timestamp <= label_available_at` in your feature/label joiner and enforce strict maturity watermarks.
- **Symptom: Model approves fewer and fewer borderline users each month.** *Cause:* Feedback-loop starvation on rejected cohorts. *Fix:* Restore a 1%-5% randomized exploration slice and reweight trainer batches with capped IPS (`min(1/p, w_max)`).
- **Symptom: Deleted customer reappears in suggestions two weeks after GDPR ticket closure.** *Cause:* Missing tombstone filter in the historical replay buffer or unpurged semantic/KV cache. *Fix:* Filter every training snapshot against an append-only tombstone table and wire cache invalidation into the deletion saga.
- **Symptom: Unlearned LLM refuses the exact phrasing but spills the secret under base64 or a continuation prompt.** *Cause:* Relying on approximate unlearning (DPO/NPO) to erase memorized weights. *Fix:* Run automated adversarial extraction probes after any scrub, and move sensitive customer text out of shared weights into deletable indexes.

---

## Common Misconceptions

- **"If we run nightly fine-tuning on yesterday's logs, we don't need a replay buffer."** — Training only on the freshest slice drives **catastrophic forgetting** within days. Mix in stratified historical anchor data and test rare slices before every promotion.
- **"Approximate unlearning deletes data from neural weights the same way `DELETE FROM` removes a row."** — Gradient ascent and NPO change conditional output probabilities; they do **not** guarantee zero retained information against weight inspection, re-learning attacks, or jailbreaks.
- **"Zero feature drift means zero model decay."** — Pure **concept drift** (`P(Y|X)` shifting while `P(X)` stays flat) leaves feature PSI near `0.00` while real-world precision collapses. Always pair input drift checks with delayed-label or proxy-label performance metrics.
- **"Deleting a user's prompt from Postgres completes GDPR unlearning."** — If that prompt fed a fine-tune, embedding index, LoRA adapter, replay buffer, or semantic cache, every copy must be purged or rebuilt — or structurally isolated in the first place.

---

## Choosing Exact Unlearning vs Structural Isolation vs Approximate Scrub

1. **Is the sensitive data factual text, documents, or per-tenant customization?**
   - Yes -> **Structural isolation** (per-tenant RAG namespace or LoRA adapter) for instant `O(1)` deletion.
   - No, it must improve a shared predictive model -> Go to 2.
2. **Is the model small enough to replicate `K` times (tabular, trees, <1B encoders)?**
   - Yes, and deletion volume between retrains is modest -> **SISA exact unlearning**.
   - No (shared large LLM) -> Go to 3.
3. **Do regulators or contracts mandate provable erasure from weights?**
   - Yes -> **Exclude PII from training before the run** (or commit to scheduled full retrains from clean snapshots).
   - Best-effort mitigation for public/already-trained models -> **Approximate unlearning (NPO)** paired with output filters, adversarial probes, and a planned clean retrain cycle.

---

## Interview Tips

When asked *"How would you handle GDPR right-to-be-forgotten in a continually trained ML platform?"*, structure your answer in four crisp layers:

1. **Prevention first:** Keep customer-specific secrets out of shared dense weights — use per-tenant RAG namespaces and per-tenant LoRA adapters so 95% of deletions are atomic index/blob deletes plus KV/semantic cache purges.
2. **Lineage and tombstones:** Point to immutable Iceberg/LakeFS dataset snapshots and a deletion tombstone ledger so future replay buffers never resurrect erased users.
3. **Exact vs approximate trade-off:** Show the **SISA** math (why `K` shards and `R` slices cut single-request cost to `(R+1)/(2RS)`, yet batching 100 random deletions degrades back toward a full retrain) and candidly warn why **approximate unlearning (DPO/NPO)** fails strict adversarial probes.
4. **Operational safety:** Close with automated champion-challenger gates, delayed-label watermarks, and rollback fencing tokens.

---

## Exercises

1. **Easy:** Compute PSI mentally/by script between baseline `[50%, 50%]` and live `[80%, 20%]`. Does it pass `0.25`?
   <details><summary>Answer</summary>`(0.8 - 0.5)*ln(0.8/0.5) + (0.2 - 0.5)*ln(0.2/0.5) = 0.3*0.4700 + (-0.3)*(-0.9163) = 0.1410 + 0.2749 = 0.4159`. Yes, well above `0.25` (severe shift).</details>
2. **Easy:** Give one real example each of covariate drift and concept drift in an e-commerce fraud model.
   <details><summary>Answer</summary>Covariate drift: a marketing campaign doubles mobile traffic share (`P(X)` shifts), while the true fraud rule per device remains unchanged. Concept drift: attackers start using legitimate residential proxies, flipping what "clean IP" predicts (`P(Y|X)` changes).</details>
3. **Medium:** Why does SISA **not** help much when you batch 50 random GDPR deletions together across `S=10, R=5`? What dataset ordering tweak reduces blast radius for cohorts?
   <details><summary>Answer</summary>With 50 uniform random deletions across `M=50` slices, almost every shard suffers at least one early-slice hit, forcing retraining of most tail slices (~90% of full cost). Grouping/sharding **by tenant or unlearning likelihood** (putting high-churn or EU users in the last slice `R` or isolated shards) keeps deletes localized to late slices.</details>
4. **Medium:** Explain why a credit-approval model trained solely on approved loans fails to detect rising default risk among rejected cohorts, and how to fix it safely.
   <details><summary>Answer</summary>Approved-only labels create severe selection/feedback-loop bias — rejected applicants have zero observed outcomes. Fix by allocating a small, risk-capped **exploration budget** (e.g., 1%-2% randomized approvals inside a safe score band) and applying **IPS weighting** during retraining.</details>
5. **Hard:** Design a GDPR deletion saga for an enterprise SaaS RAG + nightly-LoRA platform so no race condition resurrects deleted data during an active training run.
   <details><summary>Answer</summary>1) Write an immutable deletion tombstone with monotonic sequence ID `T_del` in Postgres. 2) Delete tenant vectors/BM25 docs, purge Redis semantic cache, and evict tenant LoRA from GPU VRAM + object store. 3) Record a snapshot ID + `T_del` watermark in the training job manifest; before promoting any candidate model, the promotion gate asserts `candidate.tombstone_watermark >= latest_required_tombstone` (blocking promotion of any training job that started before `T_del` unless the erased record wasn't in its snapshot). 4) Log a signed deletion receipt with timestamps across all stores.</details>

---

## Key Takeaways

- **Separate fast knowledge from slow weights:** Put mutable facts in RAG indexes and per-tenant adapters rather than running aggressive online SGD on dense LLMs.
- **Respect label maturity:** Never treat unmatured delayed outcomes as negatives; pair event-time join watermarks with a small exploration slice to break **feedback-loop bias**.
- **Diagnose drift before retraining:** Use **PSI/KS/MMD** to separate benign covariate shifts from **concept drift** (`P(Y|X)`) and upstream pipeline bugs.
- **Replay buffers prevent forgetting:** Anchor warm-start runs with historical stratified slices and reset or carefully re-warmup optimizer state.
- **Gate promotions atomically:** Combine shadow/canary evals, calibration deltas, rollback circuit breakers, and **fencing tokens** so stale jobs cannot overwrite newer rollbacks.
- **Engineer unlearning structurally first:** SISA gives exact deletion at `K`x serving cost and degrades under large batched deletes; **approximate unlearning (NPO/DPO)** mitigates surface emissions but does not guarantee erasure under adversarial probing.

---

## Learning Resources

### YouTube (Search Terms)
- `SISA machine unlearning Bourtoule lecture`
- `concept drift covariate shift PSI KS MMD production ML`
- `negative preference optimization NPO LLM unlearning`

### Books & Courses
- *Designing Machine Learning Systems* by Chip Huyen (continual learning, distribution shift, monitoring)
- *Reliable Machine Learning* by Cathy Chen et al. (retraining loops, canary rollouts, incident response)

### Articles
- Bourtoule et al., *"Machine Unlearning"* (SISA paper)
- Zhang et al., *"Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning"*
- Evidently AI / NannyML technical guides on PSI, MMD, and Confidence-Based Performance Estimation (CBPE)

---

[← Previous: Test-Time Compute & Search Serving](../03-test-time-compute-and-search-serving/README.md) | [Next: Privacy-Preserving ML, TEEs & Supply Chain →](../05-privacy-preserving-ml-tees-and-supply-chain/README.md) | [Back to 09 - Post-Training, Test-Time Compute & Privacy Index](../README.md)
