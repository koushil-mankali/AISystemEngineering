# 04 - Fleet Ops, Reliability & FinOps

> For backend engineers turning GPU clusters and stateful AI services into predictable, cost-controlled, resilient platforms. (**P0 — Core Architect** | 5 topics | ~7.5 hrs)

![04 - Fleet Ops, Reliability & FinOps Cheatsheet](../cheatsheet-04-fleet-ops-reliability-and-finops.svg)

---

## Why This Section Matters

Your Node.js backend instincts shine brightest here — with a twist. GPUs fail silently, cost orders of magnitude more per idle minute, take minutes to cold-start weights, and require gang scheduling across fast network topologies. Autoscaling on CPU utilisation is useless when KV cache saturation is what kills tail latency.

Meanwhile, AI introduces new failure cascades: retry storms multiply token bills, preemption thrash collapses throughput, embedding upgrades skew live indexes, and rolling back a bad deployment breaks mid-flight stateful agents.

This section equips you to orchestrate Kubernetes/Kueue/Ray/Slurm GPU fleets, slash cold starts, enforce multi-tenant FinOps fairness, ship zero-downtime stateful rollouts, and survive non-deterministic outages.

---

## All 5 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [GPU Cluster Orchestration & Scheduling](./01-gpu-cluster-orchestration-and-scheduling/README.md) | K8s + Kueue, Volcano, Ray, Slurm; gang scheduling, topology placement, MIG/MPS/time-slicing | 1.75 hrs | Advanced |
| 02 | [Autoscaling, Cold Starts & Multi-Region Fleets](./02-autoscaling-cold-starts-and-multi-region-fleets/README.md) | KV/queue autoscaling, RDMA/NVMe streaming weight load, spot failover, multi-cloud arbitrage | 1.5 hrs | Advanced |
| 03 | [Multi-Tenant Metering, Fairness & AI FinOps](./03-multi-tenant-metering-fairness-and-ai-finops/README.md) | Token/GPU-sec chargeback, noisy-neighbor WFQ, reserved/spot break-even, self-host economics | 1.25 hrs | Intermediate |
| 04 | [Zero-Downtime Model & Stateful Agent Rollouts](./04-zero-downtime-model-and-stateful-agent-rollouts/README.md) | Shadow/canary/interleaving, skew-free index/LoRA rollouts, durable checkpoint migrations | 1.5 hrs | Intermediate |
| 05 | [Cascading Failures & Resilience Architecture](./05-cascading-failures-and-resilience-architecture/README.md) | Retry storms, KV thrash, agent deadlocks, alias drift; bulkheads, adaptive concurrency, kill switch | 1.5 hrs | Intermediate |

---

## How to Use This Section

1. Read chapters 01 and 02 together to connect scheduling placement with autoscaling and cold-start latency.
2. Run the FinOps break-even and weighted-fair-queue simulators in Node.js to test your own traffic profiles.
3. Write a mental runbook for each failure cascade in chapter 05 before moving to agent infrastructure.

---

## Prerequisites

You should be comfortable with:

- [01 - Distributed Inference & Serving](../01-distributed-inference-and-serving/README.md)
- [Scaling and Background Jobs](../../AIEngineering/07-production/05-scaling-and-background-jobs/README.md), [Cost Optimisation](../../AIEngineering/07-production/03-cost-optimisation/README.md), [Monitoring and Incident Response](../../AIEngineering/07-production/08-monitoring-and-incident-response/README.md)

You do NOT need to know:

- Deep Linux kernel module development
- Pre-training cluster SDC/elastic training recovery (covered in Section 10)

---

[Start with Topic 1 →](./01-gpu-cluster-orchestration-and-scheduling/README.md) | [Next Section: 05 - Agent Infra, Sandboxes & Realtime →](../05-agent-infra-sandboxes-and-realtime/README.md) | [Back to Root Index](../README.md)
