# 08 - Silicon, Numerics & Data Foundations

> Track 2 (Staff depth): understanding custom AI accelerators, FP4/MXFP4 floating-point mechanics, ML lakehouses, and PB-scale curation. (**P1 — Staff Depth** | 4 topics | ~5.75 hrs)

![08 - Silicon, Numerics & Data Foundations Cheatsheet](../cheatsheet-08-silicon-numerics-and-data-foundations.svg)

---

## Why This Section Matters

You do not need Track 2 to ship great production AI architectures, which is why it comes after Track 1. It pays off when you step into Staff/Principal reviews: evaluating AWS Trainium vs TPU vs Blackwell vs Groq/Cerebras bids, debugging FP8/NVFP4 accuracy drops, architecting reproducible Iceberg/LakeFS ML lakehouses, or adapting MinHash/LSH deduplication to massive enterprise corpora.

Four tightly scoped chapters give you clear vocabulary and quantitative trade-offs without drifting into research trivia.

---

## All 4 Topics

| # | Topic | Description | Time | Difficulty |
|---|---|---|---|---|
| 01 | [Accelerators & AI Silicon Architecture](./01-accelerators-and-ai-silicon-architecture/README.md) | GPUs (SMs/Tensor Cores), TPUs (systolic), LPUs/wafer-scale ASICs (Groq, Cerebras, Trainium, MI350+) | 1.5 hrs | Intermediate |
| 02 | [Low-Precision Numerics & Scaling Math](./02-low-precision-numerics-and-scaling-math/README.md) | TF32/BF16/FP8/FP6/FP4/MXFP4/NVFP4, dynamic scaling, stochastic rounding, over-training math | 1.5 hrs | Intermediate |
| 03 | [Lakehouse, Lineage & Dataset Versioning](./03-lakehouse-lineage-and-dataset-versioning/README.md) | Medallion lakehouse, Iceberg/Delta time travel, DVC/LakeFS snapshots, dataset cards, lineage | 1.25 hrs | Intermediate |
| 04 | [Web-Scale Pre-Training Data Curation](./04-web-scale-pretraining-data-curation/README.md) | Crawling/extraction, language ID, MinHash/LSH & semantic dedup, quality filters, decontamination | 1.5 hrs | Advanced |

---

## How to Use This Section

1. Read selectively when a vendor evaluation, precision regression, or data-lake architecture hits your desk.
2. Run the bit-format and MinHash/LSH Python labs to cement intuition for quantization noise and near-duplicate scaling.

---

## Prerequisites

You should be comfortable with:

- [00 - Systems Math, Roofline & AI Storage](../00-systems-math-and-storage/README.md)
- [03 - Classic ML & Data Platforms](../03-classic-ml-and-data-platforms/README.md)

You do NOT need to know:

- VLSI circuit design or compiler backend engineering

---

[Start with Topic 1 →](./01-accelerators-and-ai-silicon-architecture/README.md) | [Next Section: 09 - Post-Training, Test-Time Compute & Privacy →](../09-post-training-test-time-and-privacy/README.md) | [Back to Root Index](../README.md)
