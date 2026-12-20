# 05 - Agent Infra, Sandboxes & Realtime

> For engineers building the distributed runtime layer underneath federated agents, untrusted code execution, and global voice systems. (**P0 — Core Architect** | 3 topics | ~4.75 hrs)

![05 - Agent Infra, Sandboxes & Realtime Cheatsheet](../cheatsheet-05-agent-infra-sandboxes-and-realtime.svg)

---

## Why This Section Matters

AIEngineering already taught you MCP (`2026-07-28`), agent loops, harnesses, and voice app wiring. What it did not build is the heavy infrastructure underneath when agents cross vendor boundaries, run hostile code for thousands of tenants, or stream full-duplex voice across continents inside a 350 ms budget.

These three chapters cover that infrastructure: multi-vendor A2A federation and OAuth 2.1 delegated identity, kernel-level isolation with Firecracker/gVisor/Kata/WASM plus replay-safe durable execution, and SFU/WebRTC + SIP telephony media pipelines.

---

## All 3 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [A2A Federation, Delegated Identity & Commerce](./01-a2a-delegated-identity-and-agent-internet/README.md) | Multi-vendor A2A queues/webhooks, ACP/ANP, OAuth 2.1 token exchange/OBO, agentic payment auth | 1.5 hrs | Advanced |
| 02 | [Durable Execution & Sandbox Isolation Internals](./02-durable-execution-and-sandbox-isolation-internals/README.md) | Firecracker/gVisor/Kata/WASM, warm snapshot pools, egress proxies, secret injection, replay engines | 1.75 hrs | Advanced |
| 03 | [Full-Duplex Audio & Telephony Architecture](./03-full-duplex-audio-and-telephony-architecture/README.md) | S2S & cascaded media infra, codecs, SFU/WebRTC, SIP trunking, endpointing, diarization, jitter | 1.5 hrs | Advanced |

---

## How to Use This Section

1. Skip straight past MCP/A2A intro definitions — verify you know those from AIEngineering before starting chapter 01.
2. Compare isolation boundaries in chapter 02 using the threat model: shared kernel vs syscall proxy vs microVM vs WASM.
3. Add up every millisecond hop in chapter 03's full-duplex budget diagram until you can draw it cold.

---

## Prerequisites

You should be comfortable with:

- [04 - Fleet Ops, Reliability & FinOps](../04-fleet-ops-reliability-and-finops/README.md)
- [Model Context Protocol](../../AIEngineering/04-agents/06-model-context-protocol/README.md), [Multi-Agent Systems](../../AIEngineering/04-agents/09-multi-agent-systems/README.md), [Coding Agents and Sandboxes](../../AIEngineering/04-agents/12-coding-agents-and-sandboxes/README.md), [Voice and Realtime Agents](../../AIEngineering/04-agents/16-voice-and-realtime-agents/README.md)

You do NOT need to know:

- Basic prompt/tool design or single-machine Docker tutorials
- Hardware audio DSP chip design

---

[Start with Topic 1 →](./01-a2a-delegated-identity-and-agent-internet/README.md) | [Next Section: 06 - Statistical Evals, Security & Governance →](../06-statistical-evals-security-and-governance/README.md) | [Back to Root Index](../README.md)
