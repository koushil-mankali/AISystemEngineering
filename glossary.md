# Glossary

> 119 AI System Design terms, each linked to the chapter that teaches it. For application-layer AI terms (prompting, basic RAG, MCP basics, OWASP LLM Top 10), see [AIEngineering Glossary](../AIEngineering/glossary.md).

---

## A

- **A2A Federation** - Cross-vendor Agent-to-Agent task routing backed by durable queues, signed webhooks, and delegated identity. ([A2A Federation, Delegated Identity & Commerce](./05-agent-infra-sandboxes-and-realtime/01-a2a-delegated-identity-and-agent-internet/README.md))
- **Action Chunking** - Predicting a horizon of k future robot actions per inference pass to hide VLM latency and smooth trajectories. ([VLA Models & Embodied Robotics Architecture](./11-world-models-robotics-and-specialist-blueprints/02-vla-models-and-embodied-robotics-architecture/README.md))
- **Activation Steering** - Adding or subtracting learned feature directions in the residual stream at inference time to steer behavior. ([Interpretability Probes & AI Control Systems](./10-frontier-kernels-training-and-ai-control/07-interpretability-probes-and-ai-control-systems/README.md))
- **Adaptive Concurrency Limit** - Dynamic in-flight cap (Little's law / Gradient2) that shrinks as tail latency rises to prevent queue collapse. ([Cascading Failures & Resilience Architecture](./04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md))
- **Agentic Commerce Protocol (ACP / AP2)** - Protocols using cryptographic intent/cart/payment mandates to bound autonomous agent spending. ([A2A Federation, Delegated Identity & Commerce](./05-agent-infra-sandboxes-and-realtime/01-a2a-delegated-identity-and-agent-internet/README.md))
- **AI BOM (Bill of Materials)** - Machine-readable inventory (e.g., CycloneDX) recording model weights, datasets, adapters, licenses, and hashes. ([Privacy-Preserving ML, TEEs & Supply Chain](./09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md))
- **AI Control** - Safety protocol pairing an untrusted strong model with a trusted weaker monitor, editing, and audit budget. ([Interpretability Probes & AI Control Systems](./10-frontier-kernels-training-and-ai-control/07-interpretability-probes-and-ai-control-systems/README.md))
- **All-to-All Collective** - NCCL collective where every GPU sends distinct slices to every other GPU, used by MoE Expert Parallelism and Ulysses. ([Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md))
- **AllGather / ReduceScatter** - Pair of collectives used by FSDP and Sequence Parallelism to assemble sharded tensors and scatter reduced gradients. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **Arithmetic Intensity** - Ratio of FLOPs executed per byte transferred from memory, determining whether a kernel is memory- or compute-bound. ([Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md))
- **As-Of Join (Point-in-Time Join)** - Temporal join matching each label timestamp to the latest feature value known before that timestamp without leakage. ([Feature Stores & Point-in-Time Correctness](./03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md))
- **ASI01–ASI10 (OWASP Agentic Top 10)** - OWASP security taxonomy for autonomous agents covering goal hijack, tool misuse, privilege abuse, poisoning, and cascades. ([OWASP Agentic Top 10 & MITRE ATLAS Architecture](./06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md))
- **Auxiliary-Loss-Free Load Balancing** - MoE routing technique that adjusts per-expert bias terms dynamically instead of adding a perplexity-hurting auxiliary loss. ([Architecture Impact of Attention & MoE](./00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md))

## B

- **Block-Max WAND** - Inverted-index query optimization that skips posting blocks whose upper-bound score cannot enter the top-k. ([Distributed Search Engines & LTR](./02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md))
- **Brier Score** - Proper scoring rule measuring mean squared error between predicted probabilities and binary outcomes. ([Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md))

## C

- **C2PA (Content Credentials)** - Open standard embedding cryptographically signed JUMBF/COSE provenance manifests and soft bindings into media. ([Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md))
- **Calibration (Platt / Isotonic / ECE)** - Aligning model confidence scores with empirical frequencies so expected-value thresholds hold in production. ([Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md))
- **Candidate Generation Funnel** - Multi-stage narrowing from 100M+ items through retrieval, pre-ranking, heavy ranking, and business re-ranking. ([Large-Scale Ranking Funnels & Bandits](./03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md))
- **Capacity Factor (MoE)** - Multiplier capping how many tokens each MoE expert buffer accepts per step before dropping or overflowing tokens. ([Architecture Impact of Attention & MoE](./00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md))
- **CDC (Change Data Capture)** - Streaming database WAL/outbox changes incrementally to keep vector indexes and ACL graphs fresh. ([Multi-Tenant RAG Isolation & CDC Freshness](./02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md))
- **ColBERT / MaxSim** - Late-interaction retrieval scoring query-token to doc-token maximum similarities instead of a single pooled vector. ([Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md))
- **ColPali / ColQwen (Visual RAG)** - Multimodal retrieval that embeds rendered document pages directly as multi-vector image patches, bypassing brittle OCR. ([Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md))
- **Context Parallelism (CP)** - Sharding long token sequences across GPUs using Ring Attention or Ulysses to fit activations in HBM. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **Contextual Bandit (Thompson / UCB)** - Online decision policy balancing exploration and exploitation using context features and uncertainty estimates. ([Large-Scale Ranking Funnels & Bandits](./03-classic-ml-and-data-platforms/03-large-scale-ranking-funnels-and-bandits/README.md))
- **Continued Pre-Training (CPT)** - Resuming next-token training on domain corpora with replay buffers and LR schedules to adapt base capabilities. ([Continued Pre-Training, Merging & Pruning](./10-frontier-kernels-training-and-ai-control/06-continued-pretraining-model-merging-and-pruning/README.md))
- **Crypto-Shredding** - Enforcing GDPR erasure in immutable audit logs by destroying the tenant's per-subject encryption key. ([Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md))
- **CUPED** - Variance-reduction technique using pre-experiment covariates to shrink A/B test sample size and runtime. ([Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md))

## D

- **DAPO / Dr.GRPO** - GRPO refinements removing length/std biases and adding dynamic sampling and clip-higher for reasoning RL. ([Reasoning Post-Training: GRPO & RLVR Systems](./09-post-training-test-time-and-privacy/02-reasoning-post-training-grpo-and-rlvr-systems/README.md))
- **DARE / TIES-Merging** - Weight-space merging methods that drop/rescale or trim/elect task-vector signs to combine fine-tunes without retraining. ([Continued Pre-Training, Merging & Pruning](./10-frontier-kernels-training-and-ai-control/06-continued-pretraining-model-merging-and-pruning/README.md))
- **Deficit Round Robin (DRR)** - Weighted fair scheduling algorithm isolating interactive tenants from large-prompt noisy neighbors. ([Multi-Tenant Metering, Fairness & AI FinOps](./04-fleet-ops-reliability-and-finops/03-multi-tenant-metering-fairness-and-ai-finops/README.md))
- **Delay Hit (KV Cache)** - Latency stall when concurrent requests miss and recompute the same prefix instead of coalescing via singleflight. ([Hierarchical KV Caching & Cluster Routing](./01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md))
- **Differential Privacy (DP-SGD)** - Training with per-sample gradient clipping and calibrated Gaussian noise to bound individual data leakage (epsilon, delta). ([Privacy-Preserving ML, TEEs & Supply Chain](./09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md))
- **Diffusion LLM (dLLM)** - Non-autoregressive text/code model that iteratively denoises or unmasks blocks of tokens in parallel. ([Diffusion, Flow Matching & Diffusion LLMs](./10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md))
- **Disaggregated Prefill-Decode (P/D)** - Separating compute-bound prefill and bandwidth-bound decode onto distinct GPU pools connected via RDMA KV transfer. ([Disaggregated Prefill-Decode Architecture](./01-distributed-inference-and-serving/01-disaggregated-prefill-decode-architecture/README.md))
- **DiskANN / Vamana** - SSD-resident proximity graph storing compressed PQ codes in RAM and full vectors + neighbor lists in 4 KB NVMe pages. ([Distributed ANN, DiskANN & Filtered Search](./02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md))
- **DiT (Diffusion Transformer)** - Transformer backbone operating on patchified latent tokens for image and video generation. ([Diffusion, Flow Matching & Diffusion LLMs](./10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md))
- **DLRM (Deep Learning Recommendation Model)** - Hybrid architecture pairing massive sparse categorical embedding tables with dense MLP feature-interaction layers. ([Production Classic ML Architectures](./03-classic-ml-and-data-platforms/01-production-classic-ml-architectures/README.md))
- **Dual-System Robotics (System 1 / 2)** - Pairing a slow 1–5 Hz VLM semantic planner with a fast 50–100+ Hz onboard motor policy. ([VLA Models & Embodied Robotics Architecture](./11-world-models-robotics-and-specialist-blueprints/02-vla-models-and-embodied-robotics-architecture/README.md))

## E

- **EAGLE / EAGLE-3** - Feature-level speculative decoding that predicts draft tokens from target hidden states using a lightweight tree head. ([Speculative Decoding & Parallel Drafting](./01-distributed-inference-and-serving/04-speculative-decoding-and-parallel-drafting/README.md))
- **EU AI Act (Digital Omnibus 2026/1744)** - EU regulation mandating Art. 50 transparency, immutable high-risk logging, human oversight, and phased Annex III/I timelines. ([Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md))
- **ExecuTorch / CoreML / MLX** - Native on-device runtimes targeting mobile NPUs and Apple Silicon unified memory for low-latency local inference. ([Constrained Decoding & Native Edge Runtimes](./01-distributed-inference-and-serving/05-constrained-decoding-and-native-edge-runtimes/README.md))
- **Expert Parallelism (EP)** - Placing distinct MoE experts on separate GPUs and dispatching/combining tokens via All-to-All collectives. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))

## F

- **Feature Store** - Dual offline/online storage and single-definition transformation layer preventing training-serving skew and leakage. ([Feature Stores & Point-in-Time Correctness](./03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md))
- **Federated Learning (FedAvg)** - Distributed training where clients keep raw data local and send only encrypted or securely aggregated gradient updates. ([Privacy-Preserving ML, TEEs & Supply Chain](./09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md))
- **Fencing Token** - Monotonically increasing lease token checked by downstream stores to reject stale writes from zombie agent workers. ([AI Storage & State Architecture](./00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md))
- **Filtered ANN Selectivity Cliff** - Recall collapse when post-filtering or naive pre-filtering meets selective metadata predicates (<1–5% match rate). ([Distributed ANN, DiskANN & Filtered Search](./02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md))
- **Firecracker MicroVM** - Lightweight KVM virtual machine providing hardware-isolated guest kernels and sub-200 ms snapshot restore for agent code. ([Durable Execution & Sandbox Isolation Internals](./05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md))
- **FlashAttention (FA-1/2/3/4)** - IO-aware tiled attention kernel using SRAM tiling and online softmax to avoid materializing O(N^2) matrices in HBM. ([FlashAttention & Kernel-Level Transformers](./10-frontier-kernels-training-and-ai-control/01-flash-attention-and-kernel-level-transformers/README.md))
- **Flow Matching / Rectified Flow** - Training generative velocity fields along straight noise-to-data ODE paths to cut inference steps to 15–30 NFEs. ([Diffusion, Flow Matching & Diffusion LLMs](./10-frontier-kernels-training-and-ai-control/03-diffusion-flow-matching-and-diffusion-llms/README.md))
- **FP4 / MXFP4 / NVFP4** - Sub-byte 4-bit floating-point formats using fine-grained microscaling (16- or 32-element shared scales) on modern Tensor Cores. ([Low-Precision Numerics & Scaling Math](./08-silicon-numerics-and-data-foundations/02-low-precision-numerics-and-scaling-math/README.md))
- **FSDP2 (DTensor)** - PyTorch per-parameter sharding API enabling composable 5D meshes without flat-buffer copy overhead. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **Full-Duplex Speech-to-Speech (S2S)** - End-to-end audio model handling simultaneous listening, semantic turn-taking, and barge-in without STT/TTS hops. ([Full-Duplex Audio & Telephony Architecture](./05-agent-infra-sandboxes-and-realtime/03-full-duplex-audio-and-telephony-architecture/README.md))

## G

- **Gang Scheduling** - All-or-nothing pod placement (Kueue/Volcano) preventing multi-GPU jobs from deadlocking while holding partial resources. ([GPU Cluster Orchestration & Scheduling](./04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md))
- **Goodput** - Requests or tokens per second that meet both TTFT and TPOT/ITL SLOs (or useful training time divided by wall time). ([AI Capacity Estimation & SLA Engineering](./00-systems-math-and-storage/02-ai-capacity-estimation-and-sla-engineering/README.md))
- **GPU TEE (Confidential Computing)** - Hardware-encrypted GPU/CPU memory with remote attestation so cloud operators cannot inspect weights or user prompts. ([Privacy-Preserving ML, TEEs & Supply Chain](./09-post-training-test-time-and-privacy/05-privacy-preserving-ml-tees-and-supply-chain/README.md))
- **GRPO (Group Relative Policy Optimization)** - Critic-free RL algorithm that scores each sampled rollout relative to the prompt's group mean reward. ([Reasoning Post-Training: GRPO & RLVR Systems](./09-post-training-test-time-and-privacy/02-reasoning-post-training-grpo-and-rlvr-systems/README.md))
- **gVisor / Kata Containers** - Sandbox runtimes isolating untrusted code via a Go user-space kernel sentry (gVisor) or lightweight VM per pod (Kata). ([Durable Execution & Sandbox Isolation Internals](./05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md))

## H

- **H2O / SnapKV / StreamingLLM** - KV-cache eviction and compression policies preserving attention sinks and heavy-hitter tokens under tight VRAM budgets. ([Hierarchical KV Caching & Cluster Routing](./01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md))
- **HBM (High Bandwidth Memory)** - Stacked DRAM tightly coupled to GPU/TPU dies providing multi-TB/s bandwidth that bounds autoregressive decode. ([Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md))
- **Hierarchical KV Caching** - Tiering KV prefix blocks across GPU HBM, host DRAM, local NVMe, and distributed pools (e.g., LMCache, Mooncake Store). ([Hierarchical KV Caching & Cluster Routing](./01-distributed-inference-and-serving/02-hierarchical-kv-caching-and-cluster-routing/README.md))
- **Hybrid SSM-Transformer** - Architecture interleaving linear-time Mamba/SSM layers with periodic attention layers to balance memory and recall. ([SSM, Mamba, Hybrid & TTT Architectures](./10-frontier-kernels-training-and-ai-control/02-ssm-mamba-hybrid-and-ttt-architectures/README.md))

## I

- **Iceberg / Delta Lake / LakeFS** - Open table and Git-like object-store branching formats providing ACID snapshots and time travel for ML datasets. ([Lakehouse, Lineage & Dataset Versioning](./08-silicon-numerics-and-data-foundations/03-lakehouse-lineage-and-dataset-versioning/README.md))
- **Interleaving (Team-Draft)** - Online ranking evaluation blending two rankers into one result list, delivering 10–50x higher sensitivity than A/B tests. ([Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md))
- **ISO/IEC 42001** - International AI Management System (AIMS) standard requiring inventory, risk gates, and continuous lifecycle audits. ([Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md))

## J

- **Jitter Buffer & PLC** - Adaptive packet-reordering buffer and packet-loss concealment smoothing real-time WebRTC/SIP audio frames. ([Full-Duplex Audio & Telephony Architecture](./05-agent-infra-sandboxes-and-realtime/03-full-duplex-audio-and-telephony-architecture/README.md))

## K

- **Kueue / Volcano / Ray / Slurm** - Cluster schedulers managing GPU queues, gang scheduling, topology placement, and heterogeneous actor pools. ([GPU Cluster Orchestration & Scheduling](./04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md))

## L

- **LambdaMART** - Gradient-boosted tree listwise Learning-to-Rank algorithm directly optimizing NDCG. ([Distributed Search Engines & LTR](./02-retrieval-and-search-at-scale/03-distributed-search-engines-and-ltr/README.md))
- **Linear Monitoring Probe** - Lightweight classifier over residual-stream activations flagging deception, sycophancy, or jailbreaks during streaming. ([Interpretability Probes & AI Control Systems](./10-frontier-kernels-training-and-ai-control/07-interpretability-probes-and-ai-control-systems/README.md))
- **Lookahead / Medusa Decoding** - Draft-model-free parallel drafting schemes using Jacobi iteration or extra output heads to predict multiple tokens. ([Speculative Decoding & Parallel Drafting](./01-distributed-inference-and-serving/04-speculative-decoding-and-parallel-drafting/README.md))
- **LPU / Wafer-Scale ASIC** - SRAM-first inference silicon (e.g., Groq, Cerebras) trading off-chip HBM capacity for ultra-low single-stream latency. ([Accelerators & AI Silicon Architecture](./08-silicon-numerics-and-data-foundations/01-accelerators-and-ai-silicon-architecture/README.md))

## M

- **Mamba / Mamba-2 (SSM)** - Selective State Space Models achieving O(1) per-token decode state and linear-time training via State Space Duality. ([SSM, Mamba, Hybrid & TTT Architectures](./10-frontier-kernels-training-and-ai-control/02-ssm-mamba-hybrid-and-ttt-architectures/README.md))
- **Matryoshka Embeddings (MRL)** - Nested embeddings trained so leading prefixes (64d, 256d) enable fast coarse retrieval before full-dimension rescoring. ([Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md))
- **Metastable Collapse (KV Thrash)** - Positive-feedback outage where KV preemptions and retries keep HBM saturated even after traffic drops. ([Cascading Failures & Resilience Architecture](./04-fleet-ops-reliability-and-finops/05-cascading-failures-and-resilience-architecture/README.md))
- **MIG vs MPS vs Time-Slicing** - GPU sharing modes trading hardware SM/memory isolation (MIG) against shared-fault concurrency (MPS) or context switching. ([GPU Cluster Orchestration & Scheduling](./04-fleet-ops-reliability-and-finops/01-gpu-cluster-orchestration-and-scheduling/README.md))
- **MinHash / LSH Deduplication** - Probabilistic hashing and banding pipeline removing near-duplicate documents across terabyte-to-petabyte corpora. ([Web-Scale Pre-Training Data Curation](./08-silicon-numerics-and-data-foundations/04-web-scale-pretraining-data-curation/README.md))
- **MITRE ATLAS** - Adversarial Threat Landscape for Artificial-Intelligence Systems knowledge base mapping AI attack tactics and techniques. ([OWASP Agentic Top 10 & MITRE ATLAS Architecture](./06-statistical-evals-security-and-governance/02-owasp-agentic-top-10-and-mitre-atlas-architecture/README.md))
- **MLA (Multi-head Latent Attention)** - Attention architecture projecting K and V into a shared low-rank latent vector, slashing KV-cache size and RDMA transfer. ([Architecture Impact of Attention & MoE](./00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md))
- **Multi-LoRA Serving (S-LoRA / Punica)** - Serving hundreds of tenant-specific LoRA adapters over one shared frozen base model using batched SGMV kernels. ([Production Quantization & Multi-LoRA](./01-distributed-inference-and-serving/03-production-quantization-and-multi-lora/README.md))
- **Multi-Token Prediction (MTP)** - Auxiliary heads trained natively with the base model that double as high-acceptance speculative drafters at inference. ([Speculative Decoding & Parallel Drafting](./01-distributed-inference-and-serving/04-speculative-decoding-and-parallel-drafting/README.md))
- **Muon Optimizer** - Matrix-orthogonalizing optimizer (via Newton-Schulz iterations) reducing optimizer-state overhead relative to AdamW. ([Pre-Training Cluster Ops & Fault Tolerance](./10-frontier-kernels-training-and-ai-control/05-pretraining-cluster-ops-and-fault-tolerance/README.md))

## N

- **Native Sparse Attention (NSA)** - Hardware-aligned sparse attention combining compressed coarse blocks, selected fine blocks, and sliding windows. ([Architecture Impact of Attention & MoE](./00-systems-math-and-storage/04-architecture-impact-of-attention-and-moe/README.md))
- **NeRF (Neural Radiance Fields)** - Implicit MLP volumetric 3D scene representation trading slower ray-marching render latency for compact storage. ([Video, 3D & World Model Serving Systems](./11-world-models-robotics-and-specialist-blueprints/01-video-3d-and-world-model-serving-systems/README.md))
- **NIST AI RMF** - Risk management framework (Govern, Map, Measure, Manage) operationalized through CI/CD eval gates and telemetry. ([Enterprise AI Governance & Provenance Architecture](./06-statistical-evals-security-and-governance/03-enterprise-ai-governance-and-provenance-architecture/README.md))
- **NVLink / InfiniBand / RoCEv2** - High-speed intra-node (NVLink/NVSwitch) and inter-node RDMA (InfiniBand, RoCEv2) fabrics carrying TP, EP, and KV traffic. ([Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md))

## O

- **OAuth 2.1 Token Exchange (RFC 8693)** - Cryptographic On-Behalf-Of delegation attenuating scopes, audience, and TTL at every agent-to-agent hop. ([A2A Federation, Delegated Identity & Commerce](./05-agent-infra-sandboxes-and-realtime/01-a2a-delegated-identity-and-agent-internet/README.md))
- **Online Softmax** - Single-pass streaming softmax rescaling running maxima so FlashAttention tiles never write full attention matrices to HBM. ([FlashAttention & Kernel-Level Transformers](./10-frontier-kernels-training-and-ai-control/01-flash-attention-and-kernel-level-transformers/README.md))
- **Out-of-Prompt Secret Injection** - Injecting API credentials inside a host-side TLS egress proxy so sandboxed agents never see raw secrets. ([Durable Execution & Sandbox Isolation Internals](./05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md))

## P

- **PLAID Compression** - Centroid + 1–2 bit residual compression shrinking ColBERT token-level indexes by roughly an order of magnitude. ([Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md))
- **Process Reward Model (PRM)** - Verifier scoring intermediate reasoning steps to guide Best-of-N, beam search, or MCTS test-time compute. ([Test-Time Compute & Search Serving](./09-post-training-test-time-and-privacy/03-test-time-compute-and-search-serving/README.md))
- **PSI (Population Stability Index)** - Distribution-shift metric quantifying covariate or score drift between training baselines and live production traffic. ([Continual Online Learning & Machine Unlearning](./09-post-training-test-time-and-privacy/04-continual-online-learning-and-machine-unlearning/README.md))

## R

- **ReBAC (Zanzibar / Zookies)** - Relationship-based access control using consistency tokens (zookies) to prevent stale-ACL leaks after permission revocation. ([Multi-Tenant RAG Isolation & CDC Freshness](./02-retrieval-and-search-at-scale/04-multi-tenant-rag-isolation-and-cdc-freshness/README.md))
- **Ring Attention** - Context-parallel attention passing K/V blocks around a GPU ring while overlapping P2P transfers with FlashAttention compute. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **RLVR (RL with Verifiable Rewards)** - Reinforcement learning anchored by deterministic programmatic verifiers (unit tests, compilers, math/Lean/Z3 checkers). ([Reasoning Post-Training: GRPO & RLVR Systems](./09-post-training-test-time-and-privacy/02-reasoning-post-training-grpo-and-rlvr-systems/README.md))
- **Roofline Model** - Performance ceiling chart plotting attainable FLOP/s against arithmetic intensity, split at the hardware ridge point. ([Memory Hierarchy, Roofline & Interconnects](./00-systems-math-and-storage/01-memory-hierarchy-roofline-and-interconnects/README.md))
- **RoPE / YaRN / ALiBi / NoPE** - Positional encoding schemes with distinct long-context extrapolation and KV-cache prefix-sharing implications. ([FlashAttention & Kernel-Level Transformers](./10-frontier-kernels-training-and-ai-control/01-flash-attention-and-kernel-level-transformers/README.md))

## S

- **Sample Ratio Mismatch (SRM)** - Chi-squared test catching biased A/B traffic splits (bot leakage, logging drops, bucketing bugs) before reading metrics. ([Online Experimentation, Calibration & Fairness](./06-statistical-evals-security-and-governance/01-online-experimentation-calibration-and-fairness/README.md))
- **ScaNN** - Google's anisotropic vector-quantization library optimizing inner-product error along high-magnitude components. ([Distributed ANN, DiskANN & Filtered Search](./02-retrieval-and-search-at-scale/01-distributed-ann-diskann-and-filtered-search/README.md))
- **Silent Data Corruption (SDC)** - Undetected hardware bit-flips in large GPU fleets that poison gradients without throwing ECC or XID errors. ([Pre-Training Cluster Ops & Fault Tolerance](./10-frontier-kernels-training-and-ai-control/05-pretraining-cluster-ops-and-fault-tolerance/README.md))
- **Sim-to-Real** - Transferring robot policies trained in domain-randomized physics simulators onto physical hardware safely. ([VLA Models & Embodied Robotics Architecture](./11-world-models-robotics-and-specialist-blueprints/02-vla-models-and-embodied-robotics-architecture/README.md))
- **SIP Trunking & SIP REFER** - PSTN carrier interconnection and call-transfer signaling used for voice AI escalation to human agents. ([Full-Duplex Audio & Telephony Architecture](./05-agent-infra-sandboxes-and-realtime/03-full-duplex-audio-and-telephony-architecture/README.md))
- **SISA Unlearning** - Exact machine unlearning by sharding data across isolated sub-models so deletion only retrains affected shards. ([Continual Online Learning & Machine Unlearning](./09-post-training-test-time-and-privacy/04-continual-online-learning-and-machine-unlearning/README.md))
- **SmoothQuant** - Pre-serving transform migrating activation outlier scale into weights to enable accurate W8A8/FP8 matrix multiplies. ([Production Quantization & Multi-LoRA](./01-distributed-inference-and-serving/03-production-quantization-and-multi-lora/README.md))
- **SPLADE** - Learned sparse encoder projecting text into weighted vocabulary expansions searchable by standard inverted indexes. ([Late Interaction, SPLADE & Visual RAG](./02-retrieval-and-search-at-scale/02-late-interaction-splade-and-visual-rag/README.md))
- **Stochastic Rounding** - Probabilistic rounding preventing small gradient updates from vanishing to zero in BF16/FP8/FP4 training. ([Low-Precision Numerics & Scaling Math](./08-silicon-numerics-and-data-foundations/02-low-precision-numerics-and-scaling-math/README.md))
- **Structured Pruning** - Removing whole attention heads, MLP channels, or layers (e.g., Minitron-style) so Tensor Cores see real wall-clock speedups. ([Continued Pre-Training, Merging & Pruning](./10-frontier-kernels-training-and-ai-control/06-continued-pretraining-model-merging-and-pruning/README.md))

## T

- **Tensor Parallelism (TP) & Sequence Parallelism (SP)** - Intra-node NVLink sharding of layer weights (TP) and layernorm/dropout activations (SP). ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **Test-Time Training (TTT)** - Sequence modeling where the hidden state itself is a small neural model updated by gradient steps during inference. ([SSM, Mamba, Hybrid & TTT Architectures](./10-frontier-kernels-training-and-ai-control/02-ssm-mamba-hybrid-and-ttt-architectures/README.md))
- **Training-Serving Skew** - Silent accuracy divergence caused by differences between offline training feature pipelines and online inference code. ([Feature Stores & Point-in-Time Correctness](./03-classic-ml-and-data-platforms/02-feature-stores-and-point-in-time-correctness/README.md))
- **Transactional Outbox** - Committing domain writes and outbox events in one ACID Postgres transaction so vector/cache consumers never miss updates. ([AI Storage & State Architecture](./00-systems-math-and-storage/03-ai-storage-and-state-architecture/README.md))
- **Two-Tower Retrieval** - Decoupled user and item neural encoders enabling sub-20 ms ANN candidate generation over 100M+ items. ([Production Classic ML Architectures](./03-classic-ml-and-data-platforms/01-production-classic-ml-architectures/README.md))

## U

- **Ulysses (DeepSpeed)** - Context parallelism using All-to-All to transpose sequence sharding into attention-head sharding. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))

## V

- **VLA (Vision-Language-Action)** - Embodied models (RT-2, OpenVLA, pi0) mapping camera images and instructions directly to robot control actions. ([VLA Models & Embodied Robotics Architecture](./11-world-models-robotics-and-specialist-blueprints/02-vla-models-and-embodied-robotics-architecture/README.md))

## W

- **Warm Snapshot Pool (Firecracker)** - Pre-booted microVM memory + CoW rootfs snapshots restored via userfaultfd in <200–300 ms with RNG reseeding. ([Durable Execution & Sandbox Isolation Internals](./05-agent-infra-sandboxes-and-realtime/02-durable-execution-and-sandbox-isolation-internals/README.md))
- **World Model** - Action-conditioned predictive video/physics simulator generating consistent future visual states in real time. ([Video, 3D & World Model Serving Systems](./11-world-models-robotics-and-specialist-blueprints/01-video-3d-and-world-model-serving-systems/README.md))

## X

- **XGrammar / Outlines** - Constrained-decoding engines precomputing vocabulary token bitmasks from FSMs/CFGs overlapped with GPU decode. ([Constrained Decoding & Native Edge Runtimes](./01-distributed-inference-and-serving/05-constrained-decoding-and-native-edge-runtimes/README.md))

## Y

- **Young-Daly Formula** - Closed-form estimate `sqrt(2 * C * MTBF)` balancing checkpoint overhead against lost progress on large clusters. ([Pre-Training Cluster Ops & Fault Tolerance](./10-frontier-kernels-training-and-ai-control/05-pretraining-cluster-ops-and-fault-tolerance/README.md))

## Z

- **Zero-Bubble Pipeline Parallelism** - Splitting backward into activation (`B_input`) and weight (`B_weight`) passes to fill idle pipeline bubble slots. ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))

## #

- **1F1B (One-Forward-One-Backward)** - Pipeline parallelism schedule that alternates forward and backward microbatches to cap activation memory at O(PP). ([Distributed Training & 5D Parallelism](./10-frontier-kernels-training-and-ai-control/04-distributed-training-and-5d-parallelism/README.md))
- **3D Gaussian Splatting (3DGS)** - Explicit 3D scene representation using anisotropic Gaussians for real-time differentiable rasterization. ([Video, 3D & World Model Serving Systems](./11-world-models-robotics-and-specialist-blueprints/01-video-3d-and-world-model-serving-systems/README.md))
