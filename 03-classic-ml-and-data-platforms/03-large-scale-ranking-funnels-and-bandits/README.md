# Large-Scale Ranking Funnels & Bandits

> **Track:** P0 — Core Architect | **Estimated Time:** 1.25 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [01 - Production Classic ML Architectures](../01-production-classic-ml-architectures/README.md), [02 - Feature Stores & Point-in-Time Correctness](../02-feature-stores-and-point-in-time-correctness/README.md), [02-03 - Distributed Search Engines & LTR](../../02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md)

---

## What You'll Learn

- By the end you can **design a 4-stage ranking funnel** (100M+ -> thousands -> hundreds -> dozens -> final slate) with explicit latency and model-complexity budgets.
- By the end you can **merge multi-source candidate generators using quotas and dedup** so one dominant source does not starve fresh or diverse items.
- By the end you can **combine calibrated multi-objective predictions** (`pCTR`, `pCVR`, dwell, hide/report penalties) without clickbait hijacking the feed.
- By the end you can **apply re-ranking constraints** (MMR/DPP diversity, brand caps, freshness, ads/compliance slots) and solve **cold-start** via explore buckets and priors.
- By the end you can **implement contextual bandits (Thompson Sampling, UCB, epsilon-greedy)** with **logged propensities** for delayed rewards and IPS offline evaluation.

---

## Introduction

Hiring a staff engineer does not start with flying 100,000 applicants onsite for a full-day panel. You run a cheap resume filter first, a 15-minute screen next, a technical loop for the shortlist, and a final calibration meeting that also considers team diversity, budget, and start date.

Large-scale recommendation and search systems use the exact same **cascading funnel** — extending the search/LTR foundations from [02-03 - Distributed Search Engines & LTR](../../02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md) with multi-objective calibration, business-rule re-ranking, and **bandit exploration** so brand-new candidates actually get a fair audition.

---

## The Problem It Solves

Throwing one giant model at 100 million items breaks latency and budget; conversely, greedily sorting by raw `pCTR` wrecks long-term retention within a week.

Teams without a disciplined funnel and bandit layer hit four recurring failures:

- **Latency collapse:** Running rich cross-features on thousands of items blows a 100 ms page budget.
- **Clickbait takeover:** Optimizing `pCTR` alone promotes outrage, misleading thumbnails, and high-bounce spam that destroy trust and D30 retention.
- **Filter bubbles & starvation:** Returning ten near-identical videos from the same creator or letting a single popular Two-Tower source crowd out new uploads kills catalog freshness.
- **Rich-get-richer feedback loops:** Deterministic greedy ranking never shows unproven items, so new products accumulate zero labels and never graduate — and **offline replay** becomes blind without logged randomization propensities.

---

## Core Concepts

### The Multi-Stage Ranking Funnel

Each stage trades **fewer candidates** for **richer features and heavier models**. Latency budgets below are illustrative for a ~150 ms end-to-end feed request (exact values vary by domain):

```mermaid
flowchart TD
    Corpus["Full Corpus (100M+ items)"] --> Ret["Stage 1: Retrieval / Candidate Gen (1,000-3,000 items | ~15-25 ms | Two-Tower, BM25, Graph, Fresh)"]
    Ret --> Pre["Stage 2: Pre-Ranking (200-500 items | ~10-15 ms | Lightweight Dot / Linear / Tiny MLP)"]
    Pre --> Heavy["Stage 3: Heavy Ranking (50-100 items | ~30-50 ms | Full DLRM / Sequence / GBDT + Full Features)"]
    Heavy --> Rerank["Stage 4: Re-Ranking & Blending (10-20 slate | ~5-15 ms | MMR/DPP, Caps, Ads, Compliance, Bandits)"]
```

![Diagram 1](./images/diagram-1.svg)


**Cascading recall ceiling:** A heavy ranker can only reorder what retrieval handed it. If Stage 1 drops a great item, Stage 3 has **zero chance** to rescue it — measure **stage-by-stage recall** separately (e.g., Recall@1000 for retrieval, NDCG@20 for heavy ranking).

### Multi-Source Candidate Merging & Quotas

Relying on a single Two-Tower index creates blind spots (exact product SKUs, breaking news, social graph follows). Production orchestrators fan out in parallel to multiple generators, deduplicate by item ID, and apply **quota allocation** so no noisy generator floods the pre-ranker:

```mermaid
flowchart LR
    TT["Two-Tower ANN (semantic)"] --> Dedup["Deduplicate + Eligibility Filter"]
    BM["BM25 / Lexical (exact)"] --> Dedup
    Soc["Social / Follow Graph"] --> Dedup
    Fr["Fresh / Explore Bucket"] --> Dedup
    Dedup --> Quota["Quota Mixer (e.g. 50% / 20% / 15% / 15%)"]
    Quota --> PreRank["Stage 2 Pre-Ranker"]
```

![Diagram 2](./images/diagram-2.svg)


Quotas also enforce hard safety and eligibility checks (geo blocks, out-of-stock, NSFW, blocked creators) *before* wasting GPU scoring cycles.

### Multi-Objective Scalarization & Calibration

Real products rarely optimize one metric. The heavy ranker outputs **separate prediction heads** (`pCTR`, `pCVR`, expected dwell seconds `E[dwell]`, `pHide`, `pReport`), then combines them into a single scalar score:

`score = w_ctr * pCTR + w_cvr * pCVR + w_dwell * E[dwell] - w_hide * pHide - w_report * pReport`

*(Teams also use multiplicative forms like `pCTR^a * E[dwell]^b` when conversion requires a click first.)*

**Calibration is mandatory before scalarization.** If model head `pCTR` outputs uncalibrated logits or systematically predicts `0.30` when actual CTR is `0.10`, every carefully tuned weight breaks on the next retrain. Apply **Platt scaling** or **isotonic regression** per head so predicted probabilities match observed frequencies, and tune weights along the **Pareto frontier** (tracking trade-offs like +1% GMV vs -0.5% hide rate) instead of guessing magic constants.

### Re-Ranking, Diversity, and Business Rules

The final slate is a **set optimization problem**, not independent item sorting. Stage 4 applies:

- **MMR (Maximal Marginal Relevance):** Greedily picks the item maximizing `lambda * relevance - (1 - lambda) * max_sim(item, already_selected)` to suppress near-duplicates.
- **DPP (Determinantal Point Processes):** Uses kernel determinants to balance item quality and pairwise slate diversity mathematically (more expressive than MMR, higher compute cost on large pools).
- **Hard constraints:** Creator/brand frequency caps (e.g., max 2 per screen), freshness boosts, sponsored/ad slot blending (using expected revenue vs organic value), and legal/compliance pins.

### Cold-Start & Contextual Bandits

A brand-new item has zero clicks. Solve **item cold-start** using three complementary layers: (1) **content/LLM zero-shot embeddings** mapped into the Two-Tower space, (2) **hierarchical popularity priors** (category or creator historical CTR), and (3) **dedicated explore slots** managed by a **contextual bandit**.

| Algorithm | Exploration Mechanism | Strength | Limitation |
|---|---|---|---|
| **Epsilon-Greedy** | Random arm with prob `epsilon`, else best mean | Trivial to implement, clean propensity logging | Wastes traffic uniformly on obviously bad arms |
| **UCB (Upper Confidence Bound)** | Deterministic bonus `mean + c * sqrt(ln(t) / n)` | Optimal logarithmic regret bounds in stationary setups | Deterministic (zero propensities hurt IPS eval); slower with delayed rewards |
| **Thompson Sampling** | Sample from each arm's posterior (`Beta(a,b)` or Bayesian linear/ridge) and pick max | Naturally adapts exploration to uncertainty; handles **delayed rewards** smoothly | Needs Monte Carlo approximation to log exact selection propensities |

```mermaid
sequenceDiagram
    participant User as User Request (context x)
    participant Policy as Bandit Policy (Node.js / Ranker)
    participant Log as Exposure Log (Kafka)
    participant Eval as Delayed Reward Join + IPS Eval

    User->>Policy: Request explore slot (arms + priors)
    Policy->>Policy: Sample posterior per arm, pick arm a
    Policy-->>User: Serve arm a
    Policy--)Log: Log (req_id, context x, arm a, propensity p(a|x))
    Note over Log,Eval: Attribution window waits minutes to days for clicks/conversions
    Eval->>Log: Join exposure with delayed reward r
    Eval->>Eval: Compute IPS reward estimate + update Beta/Ridge posterior
```

![Diagram 3](./images/diagram-3.svg)


**Why logged propensities matter:** Offline counterfactual evaluation uses **Inverse Propensity Scoring (IPS)**: re-weighting observed rewards by `pi_new(a|x) / p_logged(a|x)` (often clipped or upgraded to **Doubly Robust (DR)** estimation to tame variance). Without logging `p_logged(a|x)` **at serving time**, you cannot safely evaluate a new bandit policy offline — and deterministic policies with `p=0` violate common support.

---

## How It Works (Step by Step)

1. **Parallel retrieval with timeout isolation:** Fan out across Two-Tower, BM25, social graph, and fresh-explore indices. If one slow generator breaches 20 ms, drop it and proceed with the remaining generators rather than stalling the page.
2. **Dedup, filter, and quota mix:** Remove duplicates and ineligible items (sold out, blocked, already seen in the session bloom filter), then enforce per-source quotas.
3. **Pre-ranking:** Score ~2,000 items down to ~400 using cached features and cheap dot products/tiny MLPs.
4. **Heavy ranking + calibration:** Hydrate full features (Chapter 02), invoke the multi-head DLRM/sequence model, calibrate head probabilities, and scalarize.
5. **Constrained re-ranking + bandit slot injection:** Run MMR/brand caps, reserve `k` explore slots managed by Thompson Sampling (logging exact/MC propensities), and blend sponsored/ad slots using unified value auctions.
6. **Asynchronous attribution loop:** Join `exposure_id` with clicks, dwell, hides, and conversions after the attribution window expires, updating bandit posteriors and training sets.

---

## Hands-On Example

This self-contained **TypeScript** script runs directly under **Node.js 22+** (`node ch03_funnel_bandit.ts`). It executes the multi-stage funnel (quota merge -> calibrated scalarizer suppressing clickbait -> MMR diversity + brand cap) and benchmarks `greedy` vs `eps_greedy(0.15)` vs **`thompson`** under a **3-step delayed reward** with logged propensity **IPS evaluation**.

```typescript
// Multi-stage ranking funnel + Thompson Sampling bandit & IPS evaluator (Node.js 22+ TS)
type Source = "two_tower" | "lexical" | "fresh_explore";
interface Candidate {
  id: string; brand: string; source: Source; category: string;
  retrievalScore: number; pCTR: number; pCVR: number; dwellSec: number; pHide: number;
}

function mergeWithQuotas(cands: Candidate[], quotas: Record<Source, number>, limit: number): Candidate[] {
  const seen = new Set<string>(), b: Record<Source, Candidate[]> = { two_tower: [], lexical: [], fresh_explore: [] };
  for (const c of [...cands].sort((a, b) => b.retrievalScore - a.retrievalScore)) {
    if (b[c.source].length < quotas[c.source] && !seen.has(c.id)) { b[c.source].push(c); seen.add(c.id); }
  }
  return [...b.two_tower, ...b.lexical, ...b.fresh_explore].slice(0, limit);
}
const scalarize = (c: Candidate) => 1.0 * c.pCTR + 4.0 * c.pCVR + 0.015 * c.dwellSec - 6.0 * c.pHide;
function rerankDiverse(scored: Array<{ item: Candidate; score: number }>, topK: number, lambda: number, maxBrand: number) {
  const rem = [...scored], out: Array<{ item: Candidate; finalScore: number }> = [], counts = new Map<string, number>();
  while (out.length < topK && rem.length > 0) {
    let bestIdx = -1, bestVal = -Infinity;
    for (let i = 0; i < rem.length; i++) {
      const cand = rem[i];
      if ((counts.get(cand.item.brand) ?? 0) >= maxBrand) continue;
      const maxSim = out.reduce((m, s) => Math.max(m, s.item.category === cand.item.category ? 1 : 0), 0);
      const mmr = lambda * cand.score - (1 - lambda) * 0.12 * maxSim;
      if (mmr > bestVal) { bestVal = mmr; bestIdx = i; }
    }
    if (bestIdx === -1) break;
    const [picked] = rem.splice(bestIdx, 1);
    counts.set(picked.item.brand, (counts.get(picked.item.brand) ?? 0) + 1);
    out.push({ item: picked.item, finalScore: bestVal });
  }
  return out;
}
function makeRng(seed: number) {
  let s = seed >>> 0;
  return () => { s += 0x6d2b79f5; let t = Math.imul(s ^ (s >>> 15), 1 | s); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const randn = (r: () => number) => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
function gamma(k: number, r: () => number): number {
  if (k < 1) return gamma(k + 1, r) * Math.pow(Math.max(r(), 1e-12), 1 / k);
  const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) { const x = randn(r), v = Math.pow(1 + c * x, 3); if (v <= 0) continue; const u = r(); if (u < 1 - 0.0331 * x ** 4 || Math.log(Math.max(u, 1e-12)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v; }
}
const betaDraw = (a: number, b: number, r: () => number) => { const g1 = gamma(a, r); return g1 / (g1 + gamma(b, r)); };

const pool: Candidate[] = [
  { id: "c1", brand: "A", source: "two_tower", category: "shoes", retrievalScore: 0.96, pCTR: 0.14, pCVR: 0.05, dwellSec: 18, pHide: 0.01 },
  { id: "c2", brand: "A", source: "two_tower", category: "shoes", retrievalScore: 0.94, pCTR: 0.13, pCVR: 0.048, dwellSec: 17, pHide: 0.01 },
  { id: "c3", brand: "A", source: "two_tower", category: "shoes", retrievalScore: 0.91, pCTR: 0.15, pCVR: 0.02, dwellSec: 10, pHide: 0.06 },
  { id: "c4", brand: "B", source: "lexical", category: "jackets", retrievalScore: 0.89, pCTR: 0.10, pCVR: 0.045, dwellSec: 22, pHide: 0.005 },
  { id: "c5", brand: "C", source: "lexical", category: "boots", retrievalScore: 0.87, pCTR: 0.09, pCVR: 0.04, dwellSec: 19, pHide: 0.005 },
  { id: "c6", brand: "D", source: "fresh_explore", category: "bags", retrievalScore: 0.72, pCTR: 0.11, pCVR: 0.035, dwellSec: 15, pHide: 0.005 },
];

const finalFeed = rerankDiverse(
  mergeWithQuotas(pool, { two_tower: 3, lexical: 2, fresh_explore: 1 }, 6)
    .map((item) => ({ item, score: scalarize(item) }))
    .sort((a, b) => b.score - a.score),
  4, 0.85, 1
);
console.log("=== Multi-Stage Funnel (Quota Merge -> Scalarizer -> MMR + Brand Cap=1) ===");
for (const r of finalFeed) {
  console.log(`  ${r.item.id} (${r.item.source.padEnd(13)} brand=${r.item.brand} cat=${r.item.category.padEnd(7)}) | base=${scalarize(r.item).toFixed(3)} | mmr=${r.finalScore.toFixed(3)}`);
}
console.log(`  Note: c3 clickbait (pCTR=0.15, pHide=0.06) scored ${scalarize(pool[2]).toFixed(3)} and dropped below c1 (${scalarize(pool[0]).toFixed(3)}).`);

// Compare greedy vs eps_greedy vs thompson with 3-step delayed rewards & clipped IPS for arm 2
const trueCTRs = [0.04, 0.06, 0.14];
console.log("\n=== Cold-Start Bandit Comparison (2,000 imps, 3-step delayed reward, true=[0.04,0.06,0.14]) ===");
for (const [name, policy] of [["greedy", "g"], ["eps_greedy(0.15)", "e"], ["thompson", "t"]] as const) {
  const rng = makeRng(42), alpha = [1, 1, 1], beta = [1, 1, 1];
  const pending: Array<{ arm: number; reward: number; due: number; prop: number }> = [];
  let clicks = 0, ipsSum = 0, ipsN = 0;
  for (let t = 0; t < 2000; t++) {
    for (let i = pending.length - 1; i >= 0; i--) {
      if (pending[i].due <= t) {
        const ev = pending.splice(i, 1)[0];
        if (ev.reward) alpha[ev.arm]++; else beta[ev.arm]++;
        ipsSum += ((ev.arm === 2 ? 1 : 0) / Math.max(ev.prop, 0.05)) * ev.reward;
        ipsN++;
      }
    }
    const means = alpha.map((a, i) => a / (a + beta[i])), best = means.indexOf(Math.max(...means));
    let chosen = best, prop = 1.0;
    if (policy === "e") { chosen = rng() < 0.15 ? Math.floor(rng() * 3) : best; prop = chosen === best ? 0.85 + 0.15 / 3 : 0.15 / 3; }
    else if (policy === "t") {
      const draws = alpha.map((a, i) => betaDraw(a, beta[i], rng)); chosen = draws.indexOf(Math.max(...draws));
      let wins = 0; for (let k = 0; k < 64; k++) { const d = alpha.map((a, i) => betaDraw(a, beta[i], rng)); if (d.indexOf(Math.max(...d)) === chosen) wins++; }
      prop = Math.max(wins / 64, 0.02);
    }
    const reward = rng() < trueCTRs[chosen] ? 1 : 0;
    clicks += reward;
    pending.push({ arm: chosen, reward, due: t + 3, prop });
  }
  const pulls = alpha.map((a, i) => a + beta[i] - 2);
  console.log(`  ${name.padEnd(16)} | clicks=${String(clicks).padStart(3)} | pulls=${JSON.stringify(pulls).padEnd(16)} | IPS(arm2)=${(ipsSum / Math.max(ipsN, 1)).toFixed(3)}`);
}
```

Verified output (`node`):

```text
=== Multi-Stage Funnel (Quota Merge -> Scalarizer -> MMR + Brand Cap=1) ===
  c4 (lexical       brand=B cat=jackets) | base=0.580 | mmr=0.493
  c1 (two_tower     brand=A cat=shoes  ) | base=0.550 | mmr=0.468
  c5 (lexical       brand=C cat=boots  ) | base=0.505 | mmr=0.429
  c6 (fresh_explore brand=D cat=bags   ) | base=0.445 | mmr=0.378
  Note: c3 clickbait (pCTR=0.15, pHide=0.06) scored 0.020 and dropped below c1 (0.550).

=== Cold-Start Bandit Comparison (2,000 imps, 3-step delayed reward, true=[0.04,0.06,0.14]) ===
  greedy           | clicks=252 | pulls=[18,246,1733]    | IPS(arm2)=0.119
  eps_greedy(0.15) | clicks=250 | pulls=[102,134,1761]   | IPS(arm2)=0.136
  thompson         | clicks=283 | pulls=[50,104,1843]    | IPS(arm2)=0.149
```

- **Multi-objective suppression:** `c3` had the highest raw `pCTR` (`0.15`), yet `pHide=0.06` crushed its scalar score to `0.020`, letting high-dwell, low-hide `c4` lead.
- **Exact accounting:** `pulls` sum to `1,997` rather than `2,000` because 3 impressions remain in flight inside the 3-step delayed reward queue when the loop ends — just like real attribution pipelines.
- **Thompson Sampling advantage:** It earns **+31 clicks** over greedy (`283` vs `252`) and **+33** over `eps_greedy(0.15)` while wasting fewer pulls on arm 0 (`50` vs `102`).
- **Why IPS works (and when greedy breaks it):** Clipped IPS estimates arm 2's true CTR (`0.140`) cleanly for `eps_greedy` (`0.136`) and `thompson` (`0.149`). Deterministic `greedy` happened to pull arm 2 with this seed, yet violates positivity (`p=0` on unpicked arms) — under an unlucky early miss, greedy permanently locks onto a weak arm and yields `IPS=0.000`.

---

## Real-World Examples / In Practice

| Name | Category | Why |
|---|---|---|
| **Vespa / OpenSearch** | Phased search & ranking | Executes multi-phase retrieval -> first-phase cheap rank -> second-phase heavy rank directly inside shard nodes |
| **Vowpal Wabbit** | Contextual bandits & IPS | Ultra-fast online learning with built-in CB/IPS/DR counterfactual evaluation and action-dependent features |
| **Ray RLlib** | Distributed bandits & RL | Python orchestration for contextual bandits and offline RL policies when scaling beyond single-node stats |
| **Eppo / GrowthBook** | Experimentation + bandits | Managed feature flags, multi-metric guardrails, CUPED variance reduction, and multi-armed bandit traffic splitting |
| **Custom Node/Go Orchestrator** | Funnel glue layer | Handles parallel fan-out, quotas, circuit breakers, ad auctions, and compliance pins outside ML GPU services |

**Important nuance:** Most production feeds run **contextual bandits only inside a bounded slice** (e.g., 5–15% explore slots or creative/thumbnail selection), while keeping the main ranking backbone supervised (DLRM/sequence/GBDT). That limits exploration blast radius while guaranteeing continuous fresh training data.

### Practical Meaning for Node.js Backend Engineers

Your Node.js/TypeScript ranking orchestrator is the **air-traffic controller** of the funnel: fan out across candidate generators with `Promise.allSettled`, enforce partial-degradation timeouts, apply hard business rules, and log **every single exposure with `propensity`**.

```typescript
// Illustrative Node.js 22+ parallel candidate fan-out with partial-failure tolerance
interface GenResult { source: string; ids: string[]; }

async function fetchCandidates(
  generators: Array<{ name: string; quota: number; call: (sig: AbortSignal) => Promise<string[]> }>,
  budgetMs = 25
): Promise<GenResult[]> {
  const settled = await Promise.allSettled(
    generators.map(async (g) => {
      const ids = await g.call(AbortSignal.timeout(budgetMs));
      return { source: g.name, ids: ids.slice(0, g.quota) };
    })
  );
  // Drop slow/failing generators instead of turning a partial hiccup into a 500 error
  return settled
    .filter((r): r is PromiseFulfilledResult<GenResult> => r.status === "fulfilled")
    .map((r) => r.value);
}
```

- **Use `Promise.allSettled`, never `Promise.all`:** One dead social-graph shard should reduce diversity by 15%, not render a blank homepage.
- **Deduplicate *after* quotas or reserve backup depth:** Request slightly over quota (e.g., `1.3x`) so duplicate removal across Two-Tower and BM25 leaves enough candidates.
- **Guarantee exposure-log delivery:** Send `(exposure_id, item_id, slot, policy_version, propensity)` to Kafka/outbox — never compute IPS offline from guessed probabilities.

---

## Trade-offs and When NOT to Use It

- **Skip a 4-stage funnel** when your catalog is under ~10k items — one scoring stage + business rules is simpler and avoids cascading recall loss.
- **Skip contextual bandits** when exploration mistakes carry unacceptable cost (e.g., clinical triage, high-dollar credit approvals, hard legal compliance). Use controlled A/B tests and conservative offline replay instead.
- **Skip heavy DPP** when candidate slates exceed a few hundred items and latency is tight — greedy **MMR** gives ~90% of the diversity benefit in a fraction of the compute.
- **Beware full Offline RL:** Unless sequential multi-step trajectories genuinely dominate (e.g., multi-turn bidding/session budgets), calibrated multi-objective rankers + contextual bandits are vastly easier to debug and far less prone to off-policy divergence.

---

## Failure Modes and Debugging

- **Recall starvation at Stage 1:** Heavy ranker AUC improves offline yet online engagement is flat. *Diagnose:* compute fraction of clicked/purchased items that never survived retrieval (`Recall@1000`). *Fix:* widen quotas, fix `logQ`/freshness gaps, or add lexical/cold-start generators.
- **Calibration drift breaking scalar weights:** After a seasonal shift or retrain, `pCVR` shifts by `2x`, silently overwhelming `pCTR`. *Diagnose:* plot reliability diagrams (predicted vs actual deciles) and Expected Calibration Error (ECE) per head. *Fix:* automate post-training isotonic/Platt recalibration gates.
- **Extreme IPS variance (exploding weights):** One rare arm drawn at `p=0.001` gets a click and contributes `1000x` weight, skewing offline evaluation. *Diagnose:* inspect effective sample size (ESS) of importance weights. *Fix:* apply **weight clipping** (`max(p, 0.05)`) or **Doubly Robust (DR)** estimation, and enforce minimum exploration floors.
- **Delayed-reward bias (short-window overfitting):** Fast clicks update bandit posteriors in seconds while refunds/hides arrive 3 days later, temporarily boosting scammy items. *Diagnose:* plot arm pull share vs long-term refund/hide curve. *Fix:* add an explicit negative signal (bounce/hide within 30s) or delay reward weighting via conversion-delay models.
- **Seen-item repetition:** Users swipe past the same cached slate twice. *Diagnose:* inspect duplicate impression ratio per user session. *Fix:* check a Redis/Bloom seen-item filter inside Stage 1/2 before re-ranking.

---

## Common Misconceptions

**"Sorting purely by `pCTR` maximizes revenue and engagement."**
Wrong. `pCTR` ignores clickbait bounces, conversion rate, hides, complaints, and ads — leading to high short-term clicks and collapsing retention. Multi-objective calibrated scalarization aligns ranking with durable business value.

**"You can drop raw uncalibrated model scores into a weighted sum."**
Wrong. Uncalibrated tree margins or shifted neural logits change scale between retrains, turning fixed business weights (`w_ctr`, `w_hide`) into silent regressions. Calibrate each head first.

**"Thompson Sampling needs zero logging because it explores automatically."**
Wrong if you want offline evaluation. Without recording the **logged propensity `p(a|x)`** at serving time (estimated via Monte Carlo draws or closed-form approximation), every offline counterfactual eval (IPS/DR) is mathematically invalid.

**"Brand caps and diversity rules belong inside the neural model loss."**
Usually brittle. Putting exact hard caps ("max 2 items from Brand A on page 1") inside a trainable loss fails under distribution shift; enforce hard product/legal invariants deterministically in Stage 4 re-ranking.

---

## Choosing Epsilon-Greedy vs UCB vs Thompson Sampling

1. **Do you have strict delayed rewards (minutes to days) and noisy click feedback?**
   - Yes -> **Thompson Sampling** (stochastic sampling keeps exploring gracefully before delayed updates arrive).
   - No (instant reward + stationary arms) -> **UCB** or **Thompson Sampling**.
2. **Is exact closed-form propensity logging for IPS your top priority?**
   - Yes -> **Epsilon-Greedy** (trivial closed-form `p(a|x)`) or **Thompson Sampling with fixed MC propensity estimation** (e.g., 64–256 draws).
   - Avoid **pure deterministic UCB** if IPS offline replay is mandatory, unless you add randomization smoothing.

---

## Interview Tips

Interviewers ask: *"You ranked a social feed with a great CTR model, but user retention dropped 4% and new creators quit posting. Redesign it."*

- **Diagnose the two root causes immediately:** (1) single-objective clickbait (`pCTR` lacks `pHide`, `pReport`, `E[dwell]`, calibration), and (2) cold-start starvation (deterministic greedy ranking gives zero impressions to new creators).
- **Lay out the 4-stage funnel clearly:** Cite approximate counts and latency budgets (`100M -> ~2,000 -> ~400 -> ~80 -> 20` inside ~150 ms) plus `Promise.allSettled` partial degradation.
- **Name concrete fixes:** Calibrated multi-objective scalarization, Stage 4 MMR/creator caps, fresh-explore quota + **Thompson Sampling** with **logged propensities & clipped IPS**, and explicit mention of delayed-reward attribution.

---

## Exercises

1. **Easy:** Why can Stage 3 (heavy ranker) never fix a bug where Stage 1 (retrieval) excludes every newly uploaded item from the past hour?
   <details><summary>Answer</summary>
   Ranking funnels have a strict **cascading recall ceiling**: downstream stages can only reorder candidates passed to them. If Stage 1 filters out fresh items, Stage 3 never evaluates them, leaving fresh-item recall at 0%. Fix it in Stage 1 via a streaming upsert index or a dedicated fresh-item quota generator.
   </details>

2. **Medium:** A ranker logs `pCTR = 0.08`, `pCVR = 0.02`, `dwellSec = 25`, `pHide = 0.03`. Using the scalarizer from the hands-on code (`1.0*pCTR + 4.0*pCVR + 0.015*dwell - 6.0*pHide`), compute its score. Then explain what happens if `pCTR` drifts to `2x` uncalibrated (`0.16`).
   <details><summary>Answer</summary>
   Base score = `1.0(0.08) + 4.0(0.02) + 0.015(25) - 6.0(0.03) = 0.08 + 0.08 + 0.375 - 0.18 = 0.355`. If `pCTR` becomes `2x` uncalibrated (`0.16`), the score jumps to `0.435` without any real CTR gain, inflating clickbait items relative to conversion/dwell/hide penalties.
   </details>

3. **Medium:** An arm was served by a logging policy with `p_logged = 0.01` and got a click (`r = 1`), while the new target policy selects it with `pi_new = 0.8`. Compute the raw IPS contribution vs IPS clipped at `p_min = 0.05`.
   <details><summary>Answer</summary>
   Raw IPS = `(0.8 / 0.01) * 1 = 80.0` (massive variance from one lucky click). Clipped at `p_min = 0.05`: `(0.8 / 0.05) * 1 = 16.0` (introduces small bias in exchange for dramatically lower variance and more stable offline evaluation).
   </details>

4. **Hard:** Design a cold-start graduation path for a marketplace adding 50,000 new SKUs daily, specifying retrieval, exploration policy, negative-feedback protection, and offline evaluation.
   <details><summary>Answer</summary>
   Ingest new SKUs via async LLM/VLM semantic embeddings into a fresh-item ANN index (Stage 1 explore quota of 10–15%). Score initially with hierarchical category/seller priors. Allocate 1–2 Stage 4 explore slots via **Thompson Sampling** initialized with informative Beta priors (not uniform `Beta(1,1)`), logging MC selection propensities and enforcing a max-impression cap per SKU until delayed conversions/returns settle. Protect quality with immediate negative signals (quick bounce/report triggers early pause). Evaluate offline using clipped **Doubly Robust (DR)** estimators against the logged propensities before promoting winning SKUs into the main Two-Tower/DLRM pool.
   </details>

---

## Key Takeaways

- **Bound compute with a 4-stage funnel:** Narrow `100M+ -> ~2,000 -> ~400 -> ~80 -> 20` inside strict per-stage latency budgets, monitoring recall at every gate.
- **Diversify candidate generation with quotas:** Parallel fan-out (`Promise.allSettled`) + deduplication + explicit quotas prevent one source from starving fresh or exact-match items.
- **Calibrate before scalarizing:** Platt/isotonic calibration keeps multi-objective weights (`pCTR`, `pCVR`, dwell, `-pHide`) stable across retrains and prevents clickbait takeovers.
- **Treat the slate as a set:** Enforce **MMR/DPP diversity**, creator/brand caps, ads, and compliance pins deterministically in Stage 4 re-ranking.
- **Explore systematically with Thompson Sampling:** Pair fresh-item priors with contextual bandits that gracefully tolerate **delayed rewards**.
- **Always log propensities:** Record `p_logged(a|x)` at serving time so **IPS / Doubly Robust** offline evaluation stays mathematically valid; clip tiny propensities to control variance.

---

## Learning Resources

### YouTube (Search Terms)
- `Multi stage recommendation system candidate generation ranking reranking`
- `Contextual bandits Thompson sampling vs UCB delayed rewards`
- `Inverse propensity scoring doubly robust offline evaluation bandits`
- `MMR DPP diversity reranking recommendation systems`

### Books & Courses
- *Bandit Algorithms* — Tor Lattimore & Csaba Szepesvári (theoretical depth on UCB, TS, regret)
- *Machine Learning System Design Interview* — Ali Aminian & Alex Xu (feed & video ranking funnels)
- *Building Recommendation Systems in Python and JAX* — Bryan Bischof & Hector Yee

### Articles
- Chapelle & Li (2011), *"An Empirical Evaluation of Thompson Sampling"*
- Dudík et al. (2011), *"Doubly Robust Policy Evaluation and Learning"*
- Carbonell & Goldstein (1998), *"The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries"*

---

[← Previous: Feature Stores & Point-in-Time Correctness](../02-feature-stores-and-point-in-time-correctness/README.md) | [Next: Enterprise Multimodal ETL & ACL Sync →](../04-enterprise-multimodal-etl-and-acl-sync/README.md) | [Back to 03 - Classic ML & Data Platforms Index](../README.md)
