# Online Experimentation, Calibration & Fairness

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Intermediate
> **Prerequisites:** [03-03 - Large-Scale Ranking Funnels & Bandits](../../03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md), [Online Evals](../../../AIEngineering/05-evals-and-quality/09-online-evals-and-feedback/README.md), [Model Evaluation Metrics](../../../AIEngineering/01-ml-foundations/02-model-evaluation-metrics/README.md)

---

## What You'll Learn

By the end of this chapter you can:

- Design a statistically valid **production A/B experiment** — choosing the right randomization unit, sizing traffic with MDE/power math, catching **Sample Ratio Mismatch (SRM)** automatically, and shrinking variance with **CUPED**.
- Replace slow parallel ranking A/B tests with **Team-Draft Interleaving** when inter-query variance hides real ranking gains.
- Audit and repair probability outputs using **reliability diagrams**, **ECE**, **Brier score**, and **Platt scaling / temperature scaling / isotonic regression** so downstream expected-value math does not burn money.
- Operationalize **slice-based fairness auditing** in CI/CD, explain the **calibration-vs-parity impossibility**, and wire automated rollback gates on worst-group metrics.

---

## Introduction

Suppose you run a chain of coffee shops and want to know whether a new espresso blend beats the old one. If you serve the new blend on Monday and the old blend on Tuesday, weather and payday foot traffic drown the signal. If you assign each barista randomly to one blend, you measure barista speed rather than bean flavor. The sharpest test gives regular customers both blends blind in swapped order and records which cup they actually finish first.

In production AI systems, offline metrics tell you a model can play in practice; **online experimentation, probability calibration, and slice fairness** prove whether it wins in traffic, whether its confidence numbers represent true odds, and whether aggregate gains hide harm to a minority subgroup. This chapter builds on the feedback loops and confusion matrices you already saw in [Online Evals](../../../AIEngineering/05-evals-and-quality/09-online-evals-and-feedback/README.md) and [Model Evaluation Metrics](../../../AIEngineering/01-ml-foundations/02-model-evaluation-metrics/README.md) — skipping thumbs-up/down widgets, LLM-as-a-judge basics, and golden sets entirely.

---

## The Problem It Solves

Shipping a model straight from an offline benchmark or a casual canary deploy fails silently in ways standard SRE health checks (HTTP 500s, p99 latency) never catch:

- **Underpowered "flat" launches:** You run a 50/50 test for three days, see `+0.3%` conversion at `p = 0.28`, declare victory or kill a winning model, never realizing a 2% relative lift needed over a million users.
- **Corrupted randomization (SRM):** A client-side retry bug or bot filter drops 1.6% more events from treatment than control. Every downstream lift metric is now mathematically meaningless, yet dashboards look "about 50/50."
- **Peeking inflation:** Refreshing a p-value dashboard every morning and stopping the moment `p < 0.05` drives your true false-positive rate far above 5% (often 20–30% over repeated looks).
- **Uncalibrated scores in EV formulas:** A ranking model with great AUC outputs `0.40` when the true click or fraud probability is `0.12`. Any ad auction, router threshold, or fraud cost matrix multiplying `score * dollar_value` systematically misallocates budget.
- **Simpson's paradox on protected slices:** Overall approval or recall improves by `+1.8%` while degrading by `-9%` for mobile-web users in one language or a protected demographic group.

---

## Core Concepts

### 1. Randomization Units, Interference & Guardrails

The **randomization unit** is the atomic entity assigned to control or treatment — analogous to a consistent-hash shard key in a distributed cache. Picking the wrong shard key causes cross-contamination (interference), just like splitting one user's session across two cache nodes with different schemas.

| Unit | Use When | Failure Mode |
|---|---|---|
| **User ID / Org ID** | Multi-turn agents, personalization, retention, billing | Smaller sample size; slower power convergence |
| **Session ID** | Stateless shopping flows, single-visit checkout | Repeat users see both UIs (novelty/confusion) |
| **Query / Request ID** | Search ranking diagnostics, stateless classifiers | Zero carryover measurement; user sees inconsistent ranking across retries |
| **Cluster / Geo / Market** | Marketplaces, two-sided matching, social graphs | Very few clusters (wide confidence intervals); network spillover stays local |

Two-sided marketplaces and feed recommenders violate **SUTVA (Stable Unit Treatment Value Assumption)**: treating rider A consumes the driver that control rider B would have matched with. Cluster randomization (by city or bipartite graph cut) or **switchback tests** (alternating treatment across time windows) contain that spillover.

Every experiment pairs one **North Star / OEC (Overall Evaluation Criterion)** with hard **guardrail metrics** that act like circuit breakers: p99 latency, error rate, cost per request, guardrail refusal rate, unsubscribe rate, and SRM p-value.

### 2. Sample Ratio Mismatch (SRM), Peeking & CUPED

**SRM** asks a blunt sanity check before you read any metric: did the observed user counts match your configured split? A chi-square goodness-of-fit test (`df = 1`) flags mismatches at a strict threshold such as **`p < 0.001`**. Even a `50.8% vs 49.2%` split on 100,000 users yields `p = 2.15e-07` — almost certainly a telemetry drop, timeout skew, bot filter asymmetry, or cache-key bug.

**Peeking** breaks fixed-horizon null-hypothesis testing because a classic z-test assumes you look *once* at the pre-committed sample size `N`. To monitor safely in real time, either freeze decisions until `N` arrives or use **sequential testing** — **group-sequential alpha spending** (e.g., O'Brien-Fleming boundaries) or **always-valid confidence sequences (mSPRT)** — which pay a modest sample-size tax in exchange for stopping early on genuine wins or regressions.

**CUPED (Controlled-experiment Using Pre-Experiment Data)** is variance reduction without new traffic. Just as HTTP caching strips redundant work using prior state, CUPED subtracts a correlated pre-experiment covariate `X` (e.g., the same user's spend in the prior 14 days):

$$Y_{\text{cuped}} = Y - \theta (X - \bar{X}), \quad \theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$$

Because `X` is measured *before* randomization, `E[X_treat] = E[X_control]`, so CUPED leaves the treatment effect unbiased while reducing variance by a factor of $1 - \rho^2$ (where $\rho$ is the correlation between `X` and `Y`). With $\rho = 0.72$, you cut variance roughly in half — effectively doubling traffic for free.

### 3. Power, MDE & Team-Draft Interleaving

Statistical power (`1 - beta`, typically `0.80`) is the probability of detecting a real effect of size **MDE (Minimum Detectable Effect)** at significance level `alpha` (typically `0.05`). For a two-proportion z-test, required sample size scales with **$1 / \text{MDE}^2$**: halving the MDE you want to detect *quadruples* the traffic and runtime you must wait for.

For search and ranking systems, parallel A/B tests suffer from massive **inter-query variance** (easy brand queries vs hard ambiguous queries). **Team-Draft Interleaving** fixes this by blending top-K results from ranker A and ranker B into one list shown to the *same user on the same query*, flipping a fair coin each round to decide which ranker drafts the next unseen item.

```mermaid
flowchart LR
    Q["Query arrives"] --> RA["Ranker A: d1, d2, d3, d4, d5"]
    Q --> RB["Ranker B: d1, d2, d5, d3, d4"]
    RA --> D["Team-Draft Mixer (coin flip per round)"]
    RB --> D
    D --> L["Merged List: d1(A), d2(B), d5(B), d3(A), d4(A)"]
    L --> U["User clicks d5"]
    U --> W["Credit Team B (+1 win, paired on identical query)"]
```

![Diagram 1](./images/diagram-1.svg)


Because both rankers compete on the exact same query, context, and user mood, inter-query noise cancels out. Industry deployments at search engines routinely report **10–50x higher statistical sensitivity** (exact factor varies with query variance and click model) than parallel A/B tests. **Probabilistic interleaving** generalizes this with softmax sampling probabilities over both rankings, letting you compare more than two rankers and compute unbiased credit even when rankers share overlapping documents. Interleaving only measures *short-term ranking preference* — you still confirm revenue, latency, and retention with a final A/B test.

### 4. Probability Calibration (ECE, Brier, Platt, Temperature, Isotonic)

Ranking metrics like AUC and NDCG only check **ordering** (`score(positive) > score(negative)`). Modern AI pipelines need **calibrated probabilities**: when your model predicts `p = 0.70`, roughly 70% of those items must actually be positive. Class-weighted loss, focal loss, GBDT leaf shrinkage, and RLHF/softmax temperature all push raw scores out of calibration.

- **Reliability diagram:** Bin predictions into `M` buckets (e.g., `[0.0, 0.1), ..., [0.9, 1.0]`) and plot average predicted confidence vs actual empirical accuracy. Perfect calibration sits on the diagonal `y = x`.
- **ECE (Expected Calibration Error):** Weighted average gap across bins: $\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$. Lower is better (sensitive to bin count and empty-bin skew; pair with adaptive equal-mass binning for rare classes).
- **Brier score:** Proper scoring rule $\frac{1}{N}\sum (p_i - y_i)^2$, capturing both calibration and sharpness (MSE for probabilities).

| Calibrator | Formula / Mechanism | Parameters | Best When |
|---|---|---|---|
| **Temperature scaling** | `softmax(logits / T)` | 1 scalar `T > 0` | Multi-class neural nets / LLM confidence logits; preserves argmax |
| **Platt scaling** | `sigmoid(a * z + b)` | 2 scalars `(a, b)` | Binary scores with sigmoid-shaped distortion; small calibration sets (~500–5k rows) |
| **Isotonic regression** | Piecewise-constant non-decreasing fit | Non-parametric | Large calibration sets (10k+ rows) with non-monotonic or asymmetric bias; can overfit small slices |

Always fit calibrators on a **held-out calibration split** disjoint from training data — fitting on training residuals teaches the calibrator to worship overfitting.

### 5. Slice-Based Auditing & Fairness Impossibility

Aggregate AUC hides localized failures. **Slice-based auditing** evaluates metrics across intersectional cohorts (device, geography, language, tenure, protected class proxies where legally permitted — note that under laws such as the EU AI Act Digital Omnibus amendments of 2026, narrowly scoped processing of special-category data is explicitly permitted strictly for bias detection and correction, subject to safeguards).

Three classic group fairness definitions govern binary decisions $\hat{Y} \in \{0,1\}$ across groups $A \in \{0,1\}$:

- **Demographic parity (statistical parity):** Equal positive prediction rate across groups: $P(\hat{Y}=1 \mid A=0) = P(\hat{Y}=1 \mid A=1)$.
- **Equal opportunity:** Equal **true positive rate (recall)** among qualified positives: $P(\hat{Y}=1 \mid Y=1, A=0) = P(\hat{Y}=1 \mid Y=1, A=1)$.
- **Equalized odds:** Equal TPR *and* equal FPR across groups.

Here is the core mathematical constraint every architect must know (**Chouldechova / Kleinberg-Mullainathan-Raghavan impossibility theorem**): unless base rates $P(Y=1 \mid A)$ are identical across groups *or* your predictor is 100% perfect, you **cannot simultaneously satisfy** calibration within groups, equal FPR, and equal FNR (equalized odds). Picking a fairness metric is therefore a **product and policy trade-off**, not a bug to engineer away with a bigger GPU.

```mermaid
flowchart TD
    S["Candidate Model Build"] --> G1["Slice Eval Suite (overall + worst-group)"]
    G1 --> C1{"Worst-group TPR gap <= delta AND ECE <= 0.03?"}
    C1 -->|No| B["Block CI promotion + page owner"]
    C1 -->|Yes| I["Team-Draft Interleaving (if ranking)"]
    I --> A["A/B Ramp (1% -> 10% -> 50%)"]
    A --> M["Automated SRM + Guardrail + Drift Monitor"]
    M --> R{"SRM p < 0.001 OR Guardrail breached?"}
    R -->|Yes| RB["Auto-rollback flag + quarantine telemetry"]
    R -->|No| SH["Ship after fixed N or valid sequential boundary"]
```

![Diagram 2](./images/diagram-2.svg)


---

## How It Works (Step by Step)

A production experimentation and calibration gate executes as a strict pipeline — no step is allowed to jump ahead of an earlier failed invariant:

1. **Pre-register hypothesis and power:** Record the randomization unit, single OEC, guardrail list, relative MDE, `alpha = 0.05`, `power = 0.80`, and exact stopping rule (fixed horizon `N` or sequential alpha spending). Compute `N` before launching traffic.
2. **Hash-assign deterministically at the edge:** Compute `hash(experiment_salt + ":" + unit_id) % 10000` in your API gateway or edge proxy. Never reuse a salt across simultaneous experiments (prevents bucket correlation).
3. **Log exposure *before* downstream outcome:** Emit an immutable exposure event (`experiment_id, variant, unit_id, timestamp`) at the exact branch point where behavior diverges — never only when the user converts.
4. **Run SRM & invariant checks hourly:** Compare exposed counts against configured weights via chi-square. If `p < 0.001`, halt analysis immediately and debug logging, caching, or client retries.
5. **Apply CUPED & interleaving credit:** Join pre-experiment covariate `X` onto user-level outcomes for CUPED; aggregate coin-flip-balanced team wins for interleaved ranking queries.
6. **Verify calibration on shadow/holdout outcomes:** Recompute ECE, Brier score, and worst-slice calibration drift across post-launch traffic; refit Platt/temperature parameters on a sliding holdout window if distribution shift pushes ECE past budget.
7. **Decide with sequential or fixed-horizon boundary:** Ship only when the OEC clears significance *and* every guardrail and worst-slice fairness bound stays green.

```mermaid
sequenceDiagram
    participant U as Client
    participant GW as Experiment Gate (Node.js)
    participant EXP as Exposure Log (Kafka)
    participant R as Ranker A / B + Calibrator
    participant AN as Stats & SRM Job

    U->>GW: Request (userId, query)
    GW->>GW: SHA-256(salt + userId) -> bucket
    GW->>EXP: Emit exposure (unit, variant, ts)
    GW->>R: Score candidates (+ Platt calibrate p)
    R-->>GW: Ranked list / EV-thresholded action
    GW-->>U: Response (experiment token)
    U->>EXP: Click / conversion / label event
    AN->>EXP: Hourly SRM chi2, CUPED, ECE, slice audit
    AN-->>GW: Auto-halt flag if SRM p < 0.001 or guardrail breach
```

![Diagram 3](./images/diagram-3.svg)


---

## Hands-On Example

The following **self-contained Python 3.9+ stdlib script** (no external packages needed) runs all four core calculators: two-proportion sample size, SRM chi-square detection, CUPED variance reduction, Team-Draft interleaving vs parallel A/B under realistic inter-query difficulty variance, and Platt scaling tied to a fraud expected-value decision (`$18` manual review vs `$180` missed chargeback — illustrative synthetic numbers, optimal threshold `p >= 0.10`).

```python
# Runnable power, SRM, CUPED, Team-Draft interleaving, and Platt calibration lab (Python 3.9+ stdlib)
import math
import random

def normal_cdf(x: float) -> float: return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
def sample_size_two_prop(p0: float, rel_mde: float) -> int:
    z_a, z_b, p1 = 1.959963984540054, 0.8416212335729143, p0 * (1.0 + rel_mde)
    p_bar = 0.5 * (p0 + p1)
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return math.ceil(num / ((p1 - p0) ** 2))
def srm_pvalue(n_c: int, n_t: int, ratio: float = 0.5) -> tuple:
    tot = n_c + n_t; e_c, e_t = tot * ratio, tot * (1.0 - ratio)
    chi2 = ((n_c - e_c) ** 2) / e_c + ((n_t - e_t) ** 2) / e_t
    return chi2, math.erfc(math.sqrt(chi2 / 2.0))  # df=1 survival fn
def cuped_demo(n: int = 20000, rho: float = 0.72, seed: int = 42) -> tuple:
    rng = random.Random(seed)
    xs = [rng.gauss(10.0, 4.0) for _ in range(n)]
    ys = [rho * (x - 10.0) + 10.2 + rng.gauss(0.0, 4.0 * math.sqrt(1 - rho ** 2)) for x in xs]
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)
    var_x = sum((x - mx) ** 2 for x in xs) / (n - 1)
    var_y = sum((y - my) ** 2 for y in ys) / (n - 1)
    theta = cov / var_x
    yc = [y - theta * (x - mx) for x, y in zip(xs, ys)]
    my_c = sum(yc) / n; var_c = sum((v - my_c) ** 2 for v in yc) / (n - 1)
    return var_y, var_c, theta, 1.0 - (var_c / var_y)
def team_draft_interleave(ra: list, rb: list, k: int, rng: random.Random):
    ta, tb, comb, seen, ia, ib = set(), set(), [], set(), 0, 0
    while len(comb) < k and (ia < len(ra) or ib < len(rb)):
        for side, r in ([("A", ra), ("B", rb)] if rng.random() < 0.5 else [("B", rb), ("A", ra)]):
            if len(comb) >= k: break
            idx = ia if side == "A" else ib
            while idx < len(r) and r[idx] in seen: idx += 1
            if idx < len(r):
                seen.add(r[idx]); comb.append(r[idx]); (ta if side == "A" else tb).add(r[idx]); idx += 1
            if side == "A": ia = idx
            else: ib = idx
    return comb, ta, tb
def interleaving_vs_ab_sim(n_queries: int = 12000, seed: int = 7):
    rng = random.Random(seed)
    ra = ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10"]
    rb = ["d1", "d2", "d5", "d3", "d4", "d6", "d7", "d8", "d9", "d10"]
    rel = {"d1": 0.30, "d2": 0.22, "d5": 0.20, "d3": 0.14, "d4": 0.11, "d6": 0.07, "d7": 0.05, "d8": 0.04, "d9": 0.03, "d10": 0.02}
    pbias = [1.0 / math.log2(i + 2) for i in range(5)]
    wa = wb = ties = 0
    for _ in range(n_queries):
        qm = rng.uniform(0.15, 2.2)  # inter-query difficulty variance
        comb, ta, tb = team_draft_interleave(ra, rb, 5, rng)
        ca = cb = 0
        for pos, d in enumerate(comb):
            if rng.random() < min(0.95, rel[d] * qm * pbias[pos]):
                ca += (d in ta); cb += (d in tb)
        if ca > cb: wa += 1
        elif cb > ca: wb += 1
        else: ties += 1
    dec = wa + wb; z_il = (wb - wa) / math.sqrt(dec)
    n_arm, c_a, c_b = n_queries // 2, 0, 0
    for _ in range(n_arm):
        qa, qb = rng.uniform(0.15, 2.2), rng.uniform(0.15, 2.2)
        c_a += any(rng.random() < min(0.95, rel[ra[i]] * qa * pbias[i]) for i in range(5))
        c_b += any(rng.random() < min(0.95, rel[rb[i]] * qb * pbias[i]) for i in range(5))
    pa, pb = c_a / n_arm, c_b / n_arm; pp = (c_a + c_b) / (2 * n_arm)
    z_ab = (pb - pa) / math.sqrt(2 * pp * (1 - pp) / n_arm)
    return (wa, wb, ties, (wb - wa) / dec, z_il, 2 * (1 - normal_cdf(abs(z_il)))), (pa, pb, z_ab, 2 * (1 - normal_cdf(abs(z_ab))))
def sigmoid(z: float) -> float: return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
def logit(p: float) -> float: p = min(max(p, 1e-6), 1.0 - 1e-6); return math.log(p / (1.0 - p))
def ece_and_brier(probs: list, labels: list, bins: int = 10) -> tuple:
    n = len(probs); brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / n; ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bk = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi or (b == bins - 1 and p == 1.0))]
        if bk: ece += (len(bk) / n) * abs(sum(p for p, _ in bk) / len(bk) - sum(y for _, y in bk) / len(bk))
    return ece, brier
def fit_platt(zs: list, ys: list, lr: float = 0.1, steps: int = 1200) -> tuple:
    a, b, n = 1.0, 0.0, len(zs)
    for _ in range(steps):
        a -= lr * sum((sigmoid(a * z + b) - y) * z for z, y in zip(zs, ys)) / n
        b -= lr * sum(sigmoid(a * z + b) - y for z, y in zip(zs, ys)) / n
    return a, b
def calibration_demo(n: int = 6000, seed: int = 19):
    rng = random.Random(seed); uncal, ys = [], []
    for _ in range(n):
        zt = rng.gauss(-1.4, 1.3); ys.append(1 if rng.random() < sigmoid(zt) else 0)
        uncal.append(sigmoid(2.1 * zt + 0.9))
    sp = n // 2; zs = [logit(p) for p in uncal]; a, b = fit_platt(zs[:sp], ys[:sp])
    cal = [sigmoid(a * z + b) for z in zs[sp:]]
    ev = lambda ps, ls: sum(-18.0 if p >= 0.10 else (-180.0 if y == 1 else 0.0) for p, y in zip(ps, ls))
    return a, b, *ece_and_brier(uncal[sp:], ys[sp:]), *ece_and_brier(cal, ys[sp:]), ev(uncal[sp:], ys[sp:]), ev(cal, ys[sp:])

if __name__ == "__main__":
    for mde in (0.02, 0.05, 0.10): print(f"rel_mde={mde*100:.0f}% -> {sample_size_two_prop(0.05, mde):,} / arm")
    chi2, pval = srm_pvalue(50820, 49180); print(f"SRM: chi2={chi2:.2f}, p={pval:.2e}")
    vy, vc, th, red = cuped_demo(); print(f"CUPED: var_raw={vy:.3f}, var_cuped={vc:.3f}, theta={th:.3f}, reduction={red*100:.1f}%")
    il, ab = interleaving_vs_ab_sim()
    print(f"Interleaving: wins_A={il[0]}, wins_B={il[1]}, ties={il[2]}, delta={il[3]:+.3f}, z={il[4]:.2f}, p={il[5]:.4e}")
    print(f"Parallel A/B: ctr_A={ab[0]:.4f}, ctr_B={ab[1]:.4f}, z={ab[2]:.2f}, p={ab[3]:.4e}")
    a, b, eb, bb, ea, ba, lb, la = calibration_demo()
    print(f"Platt: a={a:.3f}, b={b:.3f} | uncal ECE={eb:.4f} Brier={bb:.4f} loss=${lb:,.0f} | cal ECE={ea:.4f} Brier={ba:.4f} loss=${la:,.0f} (saved ${la-lb:,.0f})")
```

Verified output (`python3 ch01_stats.py`, Python 3.9.6):

```text
rel_mde=2% -> 752,703 / arm | rel_mde=5% -> 122,124 / arm | rel_mde=10% -> 31,234 / arm
SRM (50,820 vs 49,180): chi2=26.90, p=2.15e-07 (alert if p < 1e-3)
CUPED (rho=0.72, n=20,000): var_raw=16.086, var_cuped=7.727, theta=0.724, reduction=52.0%
Interleaving (12,000 q): wins_A=2467, wins_B=2818, ties=6715, delta=+0.066, z=4.83, p=1.3778e-06
Parallel A/B (6,000/arm): ctr_A=0.5400, ctr_B=0.5445, z=0.49, p=6.2080e-01
Platt (holdout n=3,000): a=0.471, b=-0.430 (true inverse ~a=0.476, b=-0.429)
Uncalibrated: ECE=0.0955, Brier=0.1645, net_loss=$-54,828
Platt-scaled: ECE=0.0194, Brier=0.1514, net_loss=$-48,708 (saved $6,120)
```

- **SRM catches "tiny" splits:** `50,820 vs 49,180` looks harmless (`50.8% / 49.2%`), yet yields `chi2=26.90` and `p=2.15e-07` — a textbook broken experiment.
- **CUPED matches theory:** With `rho=0.72`, theoretical variance reduction is `0.72^2 = 51.8%`; the empirical run hits `52.0%`.
- **Interleaving destroys query noise:** On the exact same 12,000-query budget, Team-Draft interleaving reaches `p=1.38e-06` (`z=4.83`), while parallel A/B drowns in query-difficulty variance (`z=0.49, p=0.62`).
- **Calibration moves dollars, not just plots:** Fitting Platt parameters recovers the inverse transform (`a=0.471` vs `1/2.1=0.476`), slashing ECE nearly 5x and saving `$6,120` on 3,000 synthetic transactions solely by fixing the `p >= 0.10` decision boundary.

---

## Real-World Examples / In Practice

| Tool / Platform | Category | Why Architects Adopt It |
|---|---|---|
| **GrowthBook / Statsig / Eppo** | Warehouse-native experimentation | Built-in CUPED, SRM alerts, sequential testing (mSPRT / group-sequential), joins directly to Snowflake/BigQuery |
| **Netflix XP / XP-style Interleaving** | Ranking experimentation | Runs interleaving for candidate rankers first to prune weak models 10–50x faster before full A/B |
| **scikit-learn `CalibratedClassifierCV`** | Probability calibration | Reference Platt (`sigmoid`) and `isotonic` cross-validated wrappers for tabular/GBDT pipelines |
| **Fairlearn / Aequitas / Evidently** | Slice & fairness auditing | Standardized demographic parity, equalized odds, and worst-slice CI gates in CI/CD |

**Important nuance:** Never run interleaving and expect it to protect **latency, revenue, or user retention**. Mixing rankers can double tail latency if both rankers execute serially on every query (run them in parallel with strict timeouts!) and hides portfolio-level effects like cannibalizing paid placements.

### Practical meaning for Node.js backend engineers

Control-plane assignment and real-time SRM guards belong in your TypeScript gateway, not inside Python notebooks discovered two weeks later.

```typescript
// Deterministic experiment bucketing + real-time SRM guard (Node.js 22+ TypeScript, illustrative)
import { createHash } from "node:crypto";

export function assignVariant(salt: string, unitId: string, splitPct = 50): "control" | "treatment" {
  const digest = createHash("sha256").update(`${salt}:${unitId}`).digest();
  const bucket = digest.readUInt32BE(0) % 10_000;
  return bucket < splitPct * 100 ? "treatment" : "control";
}

export function isSrmBroken(nControl: number, nTreatment: number, expectedTreatRatio = 0.5): boolean {
  const total = nControl + nTreatment;
  if (total < 1000) return false;
  const ec = total * (1 - expectedTreatRatio);
  const et = total * expectedTreatRatio;
  const chi2 = (nControl - ec) ** 2 / ec + (nTreatment - et) ** 2 / et;
  // chi2 > 10.828 corresponds to p < 0.001 for df = 1
  return chi2 > 10.828;
}
```

- **Zero sticky-session state:** SHA-256 bucketing works identically across every stateless Kubernetes pod — no Redis lookup on the hot path.
- **Orthogonal hashing:** Including a unique `salt` per experiment guarantees uncorrelated assignments across concurrent tests, just like independent hash seeds prevent Bloom-filter correlation.
- **Fast automated kill switch:** `chi2 > 10.828` (`p < 0.001`, `df = 1`) requires zero math libraries and can fire straight from a Prometheus alert or periodic cron worker.

---

## Trade-offs and When NOT to Use It

| Technique | Benefit | Cost / Limit | Skip When |
|---|---|---|---|
| **Full A/B test** | Measures causal business OEC & guardrails | Slow at small MDE (`1/MDE^2`) | Traffic is < 2k conversions/month (use qualitative/bayesian pilots or bigger changes) |
| **Interleaving** | 10–50x faster sensitivity for ranking | Blind to long-term retention, ads revenue, diversity fatigue | Comparing two totally different UX layouts or non-list LLM prose |
| **CUPED** | Up to ~50%+ variance reduction with free pre-period data | Cold-start users lack covariate `X`; requires strict pre-randomization cutoff | High fraction of brand-new anonymous visitors (`rho < 0.2`) |
| **Isotonic calibration** | Captures arbitrary monotonic distortions | Overfits aggressively on < 10k samples | Low-volume fraud or medical cohorts (use Platt or temperature scaling) |

---

## Failure Modes and Debugging

- **Symptom: SRM alert fires 2 hours after launch (`p < 0.001`).** *Diagnose:* Slice exposed counts by client OS, browser, latency bucket, and HTTP status. *Fix:* Nine times out of ten, treatment times out slightly more often (dropping post-render beacons), redirects differently, or trips a bot filter; emit exposures server-side at routing time.
- **Symptom: Novelty/primacy effect — Day 1 lift is `+4%`, Day 14 lift is `+0.1%`.** *Diagnose:* Plot cumulative treatment effect segmented by *new users* vs *tenured users*. *Fix:* Require at least 1–2 full weekly cycles and check whether tenured users decay toward zero once curiosity fades.
- **Symptom: Overall ECE looks tiny (`0.015`), but high-value fraud queue misses targets.** *Diagnose:* Equal-width bins place 95% of traffic inside `[0.0, 0.1)` where error is near zero, hiding huge miscalibration in `[0.5, 0.9]`. *Fix:* Report **adaptive equal-mass ECE** and slice ECE specifically inside the operational decision band (`p` near your EV threshold).
- **Symptom: Fairness CI gate flaps wildly on small slices.** *Diagnose:* Slice `n = 80` gives binomial standard errors of ~5pp. *Fix:* Gate on the **lower confidence bound** (or bootstrap CI) exceeding the threshold, and aggregate across sliding windows instead of failing builds on single-run noise.

---

## Common Misconceptions

- **"My split is 50.8% vs 49.2% — close enough to 50/50."** False. On 100,000 samples, random chance almost never deviates by 1.6 percentage points (`p = 2.15e-07`). The missing 1,640 users are non-random bias — usually the exact slow or failing requests you care about.
- **"High AUC means my scores are ready for a threshold or dollar EV formula."** False. AUC is strictly rank-invariant: multiplying every score by `0.5` or squaring it leaves AUC identical while wrecking every cost-sensitive cutoff and auction bid.
- **"If we stop the test early only once when p < 0.05, it's fine."** False. Even a handful of peeks inflates false positives meaningfully; commit to `N` up front or use a sequential boundary designed for continuous monitoring.
- **"Fairness means making every metric equal across groups."** False. Under differing base rates, calibration, equal FPR, and equal FNR are mathematically incompatible — governance requires explicitly documenting *which* parity criterion aligns with domain harm and legal mandate.

---

## Choosing Interleaving vs Parallel A/B for Your Situation

1. **What are you changing?**
   - Re-ranking, retrieval weights, or embedding models returning an ordered list -> **Interleaving first** to narrow 10 candidates down to 1 winner.
   - Entire UX redesign, pricing, latency-sensitive model swap, or agentic workflow -> **Parallel A/B** directly.
2. **What metric decides launch?**
   - Short-term click/relevance preference -> **Interleaving** delivers rapid signal.
   - 28-day retention, revenue per user, or support deflection -> **Parallel A/B** (confirm the interleaving winner here before 100% rollout).

---

## Interview Tips

- **Common prompt:** *"Your search team gets a new reranker every week, but an A/B test takes 4 weeks to reach significance. Redesign the experimentation platform."*
- **What separates Staff answers:** Combine a **two-stage funnel** (Team-Draft or Probabilistic interleaving to prune 80% of candidates in 48 hours -> parallel A/B with **CUPED** for the finalist), add **server-side exposure logging + automated SRM (`p < 0.001`) kill switches**, and mention **latency isolation** (run candidate rankers concurrently with hedged timeouts).
- **Sample structure:** (1) clarify randomization unit & interference, (2) quantify sample size (`1/MDE^2`), (3) propose CUPED + interleaving, (4) define guardrails/calibration/fairness slices, (5) address peeking and novelty effects.

---

## Exercises

1. *(Easy)* A checkout page has a `4%` baseline conversion rate and you want to detect a `5%` relative lift (`4.0% -> 4.2%`). Modify `sample_size_two_prop` to calculate total users needed. How many weeks does it take at `20,000` users/day?
   <details><summary>Answer</summary>Roughly `153k` users per arm (`~306k` total), using `p0=0.04, p1=0.042, z_alpha=1.96, z_beta=0.84`. At `20,000` users/day, that is `~15.3` days (round up to 3 full weeks to capture weekly seasonality and novelty decay).</details>

2. *(Medium)* You run an A/B test comparing two RAG prompt templates and observe `101,100` control exposures vs `98,900` treatment exposures. Run `srm_pvalue` mentally or in Python. Should you ship the `+2.1%` lift in treatment?
   <details><summary>Answer</summary>`e = 100,000`, so `chi2 = 2 * (1100^2 / 100000) = 24.2`, giving `p < 1e-6`. **Do not ship.** Halt the test, inspect why ~2,200 treatment exposures vanished (likely longer prompt latency causing client aborts or timeout drops), fix the bug, and re-run from scratch.</details>

3. *(Medium)* Explain why calibrating a binary classifier with Platt scaling will never change its ROC-AUC, yet can dramatically reduce expected monetary loss in fraud review.
   <details><summary>Answer</summary>Platt scaling applies a strictly increasing monotonic map `sigmoid(a * z + b)` (`a > 0`), so item ordering — and therefore ROC-AUC — stays identical. Expected-value decisions (`P(fraud) * chargeback > review_cost`) compare probabilities to a cardinal dollar cutoff; shifting miscalibrated logits back onto true odds removes systematic false blocks or missed fraud.</details>

4. *(Hard)* Suppose Group A has a `30%` true fraud base rate and Group B has a `10%` true fraud base rate. Your model is perfectly calibrated within both groups. Can it simultaneously have equal false-positive rates (FPR) and equal false-negative rates (FNR) across A and B? Why?
   <details><summary>Answer</summary>No — by the **Chouldechova / Kleinberg impossibility theorem**, whenever base rates differ and the classifier is imperfect, calibration within groups forces at least one of FPR or FNR to differ (specifically, the group with the higher base rate will typically experience a higher FPR or lower FNR depending on precision/threshold alignment). You must explicitly choose and document which error disparity is least harmful for the domain.</details>

5. *(Hard)* Extend the Python Team-Draft interleaving script to simulate a **zero-improvement null test** (`rank_b == rank_a` except ties swapped) over 200 seeds. What fraction of runs falsely cross `p < 0.05`? Now break the coin flip so ranker A always drafts first — quantify the induced false-positive rate.
   <details><summary>Answer</summary>With a fair coin flip, ~5% of null runs cross `p < 0.05` (properly calibrated Type I error). When ranker A always drafts first, A consistently gets the higher-biased position slot (`1/log2(pos+2)`), driving false "A wins" rates wildly above 5% — proving why unbiased draft order (or Probabilistic Interleaving) is mandatory.</details>

---

## Key Takeaways

- **Sample size scales as `1/MDE^2`:** Small relative lifts demand huge traffic; size tests before launching, not after peeking.
- **SRM (`p < 0.001`) invalidates everything:** A `50.8 / 49.2` split on 100k users is almost always a broken pipeline, never "close enough."
- **CUPED and interleaving buy speed without cheating:** CUPED cuts variance by `1 - rho^2` using pre-experiment data; Team-Draft interleaving cancels inter-query noise for 10–50x ranking sensitivity.
- **Ordering != probability:** Uncalibrated logits silently corrupt expected-value routing, fraud thresholds, and ad auctions even at high AUC.
- **Fit calibrators out-of-sample:** Use temperature scaling for multi-class neural nets, Platt scaling for small binary sets, and isotonic regression only with abundant holdout data.
- **Fairness has mathematical ceilings:** Calibration, equal FPR, and equal FNR conflict when base rates differ — turn slice metrics into explicit, CI-gated policy decisions.

---
## Learning Resources
**YouTube:** "Trustworthy Online Controlled Experiments Kohavi SRM CUPED", "Netflix interleaving ranking experiments Team Draft", "Expected Calibration Error temperature scaling Guo et al", "Fairness impossibility theorem Chouldechova explained".
**Books & Articles:** *Trustworthy Online Controlled Experiments* (Kohavi, Tang & Xu); *Fairness and Machine Learning* (Barocas, Hardt & Narayanan); Guo et al. ICML 2017 (neural calibration); Radlinski et al. CIKM 2008 (Team-Draft interleaving); Deng et al. WSDM 2013 (CUPED).

---

[Next: OWASP Agentic Top 10 & MITRE ATLAS Architecture →](../02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md) | [Back to 06 - Statistical Evals, Security & Governance Index](../README.md)
