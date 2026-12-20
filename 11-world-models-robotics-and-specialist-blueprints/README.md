# 11 - World Models, Robotics & Specialist Blueprints

> Track 3 (optional completeness): video/3D/world-model serving, Vision-Language-Action robotics, and two end-to-end specialist system designs. (**P2 — Frontier / Lab Specialist** | 4 topics | ~6.25 hrs)

![11 - World Models, Robotics & Specialist Blueprints Cheatsheet](../cheatsheet-11-world-models-robotics-and-specialist-blueprints.svg)

---

## Why This Section Matters

Modern AI systems extend beyond text and APIs into interactive video, 3D spatial scenes, physics-aware world models, and physical robotics. If you work in generative media, simulation, gaming, autonomous vehicles, or embodied robotics, these are your core systems.

If you stay in backend SaaS and enterprise AI, treat this section as architectural literacy — knowing how dual-system slow-VLM + fast-motor robotics and video sequence-parallel DiT queues work rounds out your mastery of the entire AI landscape.

---

## All 4 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Video, 3D & World Model Serving Systems](./01-video-3d-and-world-model-serving-systems/README.md) | Video DiT/flow-matching clusters, seq parallelism, world models, NeRF/3DGS, audio/music serving | 1.5 hrs | Advanced |
| 02 | [VLA Models & Embodied Robotics Architecture](./02-vla-models-and-embodied-robotics-architecture/README.md) | RT-2/OpenVLA/pi0, dual-system VLM + motor policy, action chunking, sim-to-real, safety envelopes | 1.5 hrs | Advanced |
| 03 | [Case Study: Image, Video & World Model Studio](./03-case-study-image-video-and-world-model-studio/README.md) | Async DiT/flow queues, step distillation, spot failover, C2PA watermarking, moderation, CDN | 1.5 hrs | Advanced |
| 04 | [Case Study: Embodied Robotics VLA Platform](./04-case-study-embodied-robotics-vla-platform/README.md) | On-robot fast policy + cloud/edge VLM planner, telemetry flywheel, sim-to-real, OTA & safety | 1.75 hrs | Advanced |

---

## How to Use This Section

1. Read chapters 01 and 02 first, then test your understanding against the matching case studies in 03 and 04.

---

## Prerequisites

You should be comfortable with:

- [10-03 - Diffusion, Flow Matching & Diffusion LLMs](../10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md)
- [04 - Fleet Ops, Reliability & FinOps](../04-fleet-ops-reliability-and-finops/README.md)
- [Generative Media Models](../../AIEngineering/06-model-customisation/10-generative-media-models/README.md)

You do NOT need to know:

- Mechanical engineering or ROS2 firmware experience

---

[Start with Topic 1 →](./01-video-3d-and-world-model-serving-systems/README.md) | [Back to Root Index](../README.md)
