# 06 - Statistical Evals, Security & Governance

> For Staff architects who must prove quality statistically, model agentic threats rigorously, and engineer verifiable compliance. (**P0 — Core Architect** | 3 topics | ~4.5 hrs)

![06 - Statistical Evals, Security & Governance Cheatsheet](../cheatsheet-06-statistical-evals-security-and-governance.svg)

---

## Why This Section Matters

Offline golden sets and basic guardrails get an app launched. At architect scope, you are accountable for proof: did ranking really improve in an A/B or interleaving test, is a fraud score calibrated to real probability, and is an automated decision fair across slices?

You also own the enterprise security and regulatory surface beyond prompt injection: the OWASP Top 10 for Agentic Applications (ASI01–ASI10), MITRE ATLAS threat modeling, and concrete technical controls for ISO/IEC 42001, EU AI Act high-risk logging, NIST AI RMF, and C2PA cryptographic provenance.

---

## All 3 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Online Experimentation, Calibration & Fairness](./01-online-experimentation-calibration-and-fairness/README.md) | A/B & interleaving, power math, ECE/Platt/isotonic calibration, slice audits, fairness metrics | 1.5 hrs | Intermediate |
| 02 | [OWASP Agentic Top 10 & MITRE ATLAS Architecture](./02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md) | ASI01-ASI10 & MITRE ATLAS threat modeling, supply-chain/memory/cascade defense-in-depth | 1.5 hrs | Advanced |
| 03 | [Enterprise AI Governance & Provenance Architecture](./03-enterprise-ai-governance-and-provenance-architecture/README.md) | ISO/IEC 42001, EU AI Act high-risk logs, NIST AI RMF, C2PA provenance, immutable audit, residency | 1.5 hrs | Intermediate |

---

## How to Use This Section

1. Run the interleaving, ECE calibration, and statistical power scripts in Python to see real variance firsthand.
2. Map chapter 02's ASI01–ASI10 controls directly onto the sandbox and identity layers from Section 05.
3. Use chapter 03's architecture checklist when auditing any regulated system design in Section 07.

---

## Prerequisites

You should be comfortable with:

- [05 - Agent Infra, Sandboxes & Realtime](../05-agent-infra-sandboxes-and-realtime/README.md)
- [Online Evals](../../AIEngineering/05-evals-and-quality/09-online-evals-and-feedback/README.md), [Agent Security](../../AIEngineering/08-security-safety-governance/05-agent-security/README.md), [Regulation and Compliance](../../AIEngineering/08-security-safety-governance/08-regulation-and-compliance/README.md)

You do NOT need to know:

- Re-reading OWASP LLM Top 10 basics or basic PII regex redaction
- Formal legal advice (these are engineering architectures, not counsel)

---

[Start with Topic 1 →](./01-online-experimentation-calibration-and-fairness/README.md) | [Next Section: 07 - Core System Design Case Studies →](../07-core-system-design-case-studies/README.md) | [Back to Root Index](../README.md)
