# Late Interaction, SPLADE & Visual RAG

> **Track:** P0 — Core Architect | **Estimated Time:** 1.5 hrs | **Difficulty:** Advanced
> **Prerequisites:** [01 - Distributed ANN, DiskANN & Filtered Search](../01-distributed-ann-diskann-and-filtered-search/README.md), [Hybrid Search](../../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md), [Reranking](../../../AIEngineering/03-retrieval-and-rag/08-reranking/README.md)

---

## What You'll Learn

By the end of this chapter, you can:

- Explain why **ColBERT / MaxSim late interaction** captures fine-grained lexical and technical matches that single-vector mean pooling loses, and how **PLAID** compresses token-level indexes dramatically.
- Design a **Matryoshka Representation Learning (MRL)** multi-stage funnel (64d binary → 256d int8 → full-dim rescore) and quantify compute and RAM reductions.
- Articulate how **SPLADE** performs learned sparse lexical expansion over existing inverted indexes while preventing posting-list blowup.
- Architect **Visual RAG (ColPali / ColQwen)** pipelines that embed PDF pages directly as image patch multi-vectors, including exact storage math and hybrid fallbacks for SKUs and numeric tables.

---

## Introduction

Imagine summarizing a 400-page Kubernetes troubleshooting manual into a single 3-sentence elevator pitch, then answering specific incident questions using only that pitch. Details like `ImagePullBackOff` or `fsGroup` vanish into an average blur. You can still pass the entire manual to an expensive reviewer (a cross-encoder), but that is far too slow to run on ten million documents.

Single-vector bi-encoders make that exact compression compromise. If you already know dense vs BM25 hybrid retrieval, RRF, and cross-encoder reranking from [Hybrid Search](../../../AIEngineering/03-retrieval-and-rag/07-hybrid-search/README.md) and [Reranking](../../../AIEngineering/03-retrieval-and-rag/08-reranking/README.md), this chapter shows you the middle ground that dominates modern production retrieval: **late interaction (ColBERT/PLAID), Matryoshka funnels, learned sparse retrieval (SPLADE), and visual page indexing (ColPali/ColQwen)**.

---

## The Problem It Solves

Standard RAG pipelines hit three structural walls when corpora become long, jargon-heavy, or visually complex:

- **Information bottleneck in single vectors:** Compressing 512 tokens of dense API specs, error codes, and caveats into one fixed vector washes out rare, decisive terms whenever the rest of the chunk discusses generic background.
- **Brittle OCR and layout parsing:** PDFs with nested financial tables, multi-column layouts, CAD annotations, and charts break classical text extractors (`pdfplumber`, OCR heuristics) before embeddings even run — garbage in, hallucinated RAG out.
- **Compute vs recall dilemma:** Cross-encoders deliver top accuracy because every query token attends to every document token, yet running full transformer inference across 10,000 candidates adds seconds per query. Meanwhile, naive single-vector retrieval drops recall on exact part numbers, chemical formulas, and acronyms.

---

## Core Concepts

### ColBERT & MaxSim Late Interaction

**ColBERT** keeps *one compact embedding per token* (typically 128 dims instead of 768–1536) for both the query and the document, computing documents completely **offline** at indexing time. At query time, it executes **MaxSim** — a cheap matrix-dot-product operator: for every query token `q_i`, find its maximum cosine/dot similarity across all document tokens `d_j`, then sum those maxima.

```text
MaxSim(Q, D) = sum_{i in Q}  max_{j in D} (q_i . d_j)
```

Think of MaxSim as a structured highlighter check: *"Did this document contain a crisp match for 'p99', AND a crisp match for 'postgres', AND a crisp match for 'pool'?"* Unrelated filler paragraphs contribute zero because `max` picks the best matching token per query term and ignores distracting background tokens.

```mermaid
flowchart LR
    subgraph Offline["Offline Document Indexing"]
        D["Doc Tokens (N tokens)"] --> ENC["ColBERT Encoder"]
        ENC --> VEC["Multi-Vector Matrix (N x 128d)"]
    end
    subgraph Online["Online Query (MaxSim)"]
        Q["Query Tokens (M tokens)"] --> QENC["Encoder (M x 128d)"]
        QENC --> DOT["All-Pairs Dot Product (M x N)"]
        VEC --> DOT
        DOT --> MAX["Row-wise Max (best doc token per query token)"]
        MAX --> SUM["Sum = Final Score"]
    end
```

![Diagram 1](./images/diagram-1.svg)


### PLAID Compression (Making Multi-Vector Practical)

Raw ColBERT explodes storage: 120 tokens x 128 dims x 2 bytes (FP16) = **30.7 KB per chunk** — roughly 5x larger than a single 1536d FP32 vector (6 KB), and 10x–40x larger than quantized single vectors.

**PLAID** (Performance-optimized Late Interaction Driver) solves both RAM footprint and search latency without re-reading raw tensors:

1. **Cluster centroids:** Run k-means offline to quantize all token embeddings into a shared codebook of `K` centroids (e.g., 16k–262k centroids for large corpora).
2. **Residual compression:** Instead of storing full 128-dim FP16 vectors, store only the integer centroid ID plus a **1-bit or 2-bit quantized residual** (`token - centroid`). That shrinks 256 bytes/token down to ~20–36 bytes/token (~7x–13x smaller than FP16).
3. **Centroid interaction pruning:** At query time, score the query tokens against the centroid table *first*, keeping only candidate documents holding high-scoring centroids, and decompress full residual vectors only for the surviving shortlist.

### Matryoshka Representation Learning (MRL) Funnels

Like Russian nesting dolls, **Matryoshka Representation Learning (MRL)** trains an embedding model with nested losses at multiple prefix dimensions — for example, 64, 128, 256, 512, and 1536. The earliest dimensions carry the coarsest high-level semantics; later dimensions sharpen fine-grained distinctions.

Instead of storing or scanning full 1536-dim FP32 vectors across every document, MRL unlocks a **hardware-friendly 3-stage funnel**:

- **L1 (Candidate sweep):** Truncate to 64 dims, binarize to 1-bit sign bits (**8 bytes per vector!**), and scan millions of vectors using CPU `XOR + POPCNT` instructions (or HNSW over binary codes).
- **L2 (Mid rescore):** Re-rank the top 5,000 candidates using 256-dim `int8` vectors (~256 bytes each, often memory-mapped or fetched from RAM).
- **L3 (Exact rescore):** Re-rank only the top 200 candidates with full 1536-dim FP16/FP32 vectors (or hand off to ColBERT/cross-encoder).

```mermaid
flowchart LR
    C["10M Vectors"] --> L1["L1: 64d Binary (8 B/vec, XOR+POPCNT)"]
    L1 -->|"Top 5,000"| L2["L2: 256d int8 (256 B/vec, dot product)"]
    L2 -->|"Top 200"| L3["L3: 1536d FP16 (3 KB/vec) or Cross-Encoder"]
    L3 -->|"Top 10"| R["Final Results"]
```

![Diagram 2](./images/diagram-2.svg)


### SPLADE (Learned Sparse Lexical Expansion)

Classic BM25 suffers from **vocabulary mismatch**: if a user searches `"container OOM"` and the runbook says `"cgroup memory kill exit code 137"`, BM25 misses it. Dense embeddings catch the semantics but can fumble exact rare identifiers.

**SPLADE** uses a masked-language-model head to project a query or document into a **sparse vector over the full tokenizer vocabulary (~30k–100k terms)**, assigning learned positive weights (ReLU + log saturation) to *both* present tokens and semantically implied synonyms. Because the output is sparse, it drops straight into a **standard Lucene / Vespa / OpenSearch inverted index** — zero custom ANN graph required.

The catch is **posting-list blowup**. If a model lazily expands every document with common words like `"system"`, `"data"`, or `"time"`, those terms suddenly sit in millions of posting lists, slowing inverted-index intersections dramatically. Production SPLADE enforces:

- **L1 / FLOPS regularization** during training to penalize activating high-frequency tokens.
- **Top-k term pruning** at indexing time (keep only the highest-weighted ~64–200 tokens per chunk; even stricter pruning for queries).
- **Quantized integer weights** so inverted-index engines can apply Block-Max WAND pruning cleanly (covered in Chapter 03).

### Visual RAG — ColPali & ColQwen

Why run fragile OCR, layout-detection models, and markdown table converters when a Vision-Language Model (VLM) already understands charts, footnotes, multi-column invoices, and scanned PDFs visually?

**ColPali** (and newer **ColQwen**-family encoders) renders each PDF page into an image, feeds it through a Vision Transformer + language backbone, and emits **one 128-dim embedding per visual patch** (for example, ~1,024–1,030 patches per page for a typical grid plus prompt tokens). At query time, the text query is embedded into token vectors and scored against page patches using the exact same **MaxSim** operator as ColBERT.

```mermaid
flowchart TD
    PDF["PDF Document (Charts, Tables, Scans)"] --> IMG["Render Page Images (e.g. 150-200 DPI)"]
    IMG --> VLM["ColPali / ColQwen VLM Encoder"]
    VLM --> PATCH["Patch Multi-Vectors (~1030 x 128d / page)"]
    PATCH --> BIN["Binary / PLAID Quantization (16 KB/page vs 263 KB FP16)"]
    Q["User Text Query"] --> QTOK["Token Multi-Vectors"]
    QTOK --> MS["MaxSim Search -> Top-K Page Images"]
    MS --> GEN["Send Actual Page Images to Multimodal LLM"]
    PDF -.->|"Parallel OCR / Native Text"| LEX["BM25 / Exact SKU Fallback Index"]
    Q -.-> LEX
```

![Diagram 3](./images/diagram-3.svg)


The operational payoff is huge: **you skip the entire OCR/table-chunking failure surface** and pass the retrieved high-res page PNG directly to the generator VLM. The trade-off is storage and exact-string edge cases — ColPali can retrieve the right invoice page visually while occasionally confusing dense 14-digit SKU strings or tiny serial numbers, which is why serious enterprise deployments keep a **parallel lexical/BM25 fallback index** (extracted from native PDF text layers or fast OCR) for exact code lookups.

---

## How It Works (Step by Step)

Here is how a production multi-stage hybrid + late-interaction + visual RAG query executes:

1. **Query classification & dual encoding:** The router inspects the query for exact identifiers (regex for SKUs, UUIDs, CVE IDs). In parallel, it generates the query's MRL/dense vector, SPLADE sparse term map, and token-level multi-vectors (ColBERT or ColQwen).
2. **Parallel L1 candidate recall (top 500–2,000):** Run MRL 64d binary sweep (or DiskANN) alongside SPLADE/BM25 over the inverted index. For visual corpora, score query tokens against PLAID/binary-quantized patch centroids.
3. **Fusion & dedup:** Merge candidate doc/page IDs into a unified shortlist (preserving provenance tags such as `text_chunk` vs `pdf_page`).
4. **L2 MaxSim / MRL rescore (top 50–200):** Fetch compressed token/patch residuals from SSD or RAM, decompress only the shortlist candidates, and compute exact MaxSim (or MRL 1536d FP16) scores.
5. **Context hydration:** For text hits, fetch canonical chunk text; for visual hits, pull the signed object-storage page image (cached via CDN/NVMe) and pass both directly into the multimodal LLM.

---

## Hands-On Example

This self-contained Node.js script (`late-interaction.mjs`) proves why MaxSim separates fine-grained matches that mean-pooling destroys, prints exact **10M-item storage math** across dense, MRL, ColBERT/PLAID, and ColPali, and computes the theoretical **3-stage MRL compute speedup**.

```javascript
// late-interaction.mjs — ColBERT MaxSim vs mean-pool + MRL funnel & ColPali storage math
// Run: node late-interaction.mjs
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const norm = (a) => {
  const m = Math.sqrt(dot(a, a)) || 1;
  return a.map((x) => x / m);
};
function meanPool(tokens) {
  const out = new Array(tokens[0].length).fill(0);
  for (const t of tokens) for (let i = 0; i < out.length; i++) out[i] += t[i] / tokens.length;
  return norm(out);
}
function maxSim(queryTokens, docTokens) {
  let total = 0;
  for (const q of queryTokens) {
    let best = -Infinity;
    for (const d of docTokens) best = Math.max(best, dot(q, d));
    total += best;
  }
  return total;
}

// 4 synthetic semantic axes: [latency/perf, postgres/db, pool/conn, marketing/filler]
const tok = {
  p99: norm([0.95, 0.05, 0.1, 0.0]),
  postgres: norm([0.05, 0.96, 0.15, 0.0]),
  pool: norm([0.1, 0.2, 0.95, 0.0]),
  sqlGeneric: norm([0.45, 0.55, 0.1, 0.2]),
  filler: norm([0.0, 0.0, 0.0, 1.0]),
};
const query = [tok.p99, tok.postgres, tok.pool];
const docExactBuried = [tok.p99, tok.postgres, tok.pool, tok.filler, tok.filler, tok.filler];
const docGenericFocused = [tok.sqlGeneric, tok.sqlGeneric, tok.sqlGeneric];

console.log('=== Single-Vector Mean-Pool vs ColBERT MaxSim ===');
console.log('Mean-pool cosine (Exact buried):   ', dot(meanPool(query), meanPool(docExactBuried)).toFixed(3));
console.log('Mean-pool cosine (Generic focused):', dot(meanPool(query), meanPool(docGenericFocused)).toFixed(3));
console.log('MaxSim score (Exact buried):       ', maxSim(query, docExactBuried).toFixed(3), '(max = 3.000)');
console.log('MaxSim score (Generic focused):    ', maxSim(query, docGenericFocused).toFixed(3), '(max = 3.000)');

const N = 10_000_000, GB = 1024 ** 3, TB = 1024 ** 4;
console.log('\n=== Index Storage Math for 10M Items ===');
const rows = [
  ['Single dense 1536d FP32', N * 1536 * 4],
  ['Single MRL 64d binary (1-bit)', (N * 64) / 8],
  ['Single MRL 256d int8', N * 256],
  ['ColBERT 120 tok x 128d FP16 (raw)', N * 120 * 128 * 2],
  ['ColBERT PLAID 2-bit residual (~7.1x)', N * 120 * ((128 * 2) / 8 + 4)],
  ['ColPali 1030 patches x 128d FP16', N * 1030 * 128 * 2],
  ['ColPali 1030 patches x 128d binary (1-bit)', (N * 1030 * 128) / 8],
];
for (const [label, bytes] of rows) {
  const unit = bytes >= TB ? `${(bytes / TB).toFixed(2)} TB` : `${(bytes / GB).toFixed(2)} GB`;
  console.log(`${label.padEnd(44)} ${unit.padStart(10)}`);
}

const l1Ops = N * 1; // 64-bit XOR + popcount = 1 word op/vector
const l2Ops = 5000 * 256;
const l3Ops = 200 * 1536;
const bruteOps = N * 1536;
console.log('\n=== MRL 3-Stage Funnel Ops per Query (10M vectors) ===');
console.log(`Brute-force 1536d FP32 mul-adds: ${bruteOps.toLocaleString()}`);
console.log(`L1 (64b popcnt) + L2 (5k x 256) + L3 (200 x 1536): ${(l1Ops + l2Ops + l3Ops).toLocaleString()} ops`);
console.log(`Theoretical compute reduction: ${(bruteOps / (l1Ops + l2Ops + l3Ops)).toFixed(0)}x`);
```

Verified output (`node late-interaction.mjs` — note: PLAID label updated from `~10x` to exact `~7.1x vs FP16` because `256 / 36 = 7.11`):

```text
=== Single-Vector Mean-Pool vs ColBERT MaxSim ===
Mean-pool cosine (Exact buried):    0.572
Mean-pool cosine (Generic focused): 0.849
MaxSim score (Exact buried):        3.000 (max = 3.000)
MaxSim score (Generic focused):     1.777 (max = 3.000)

=== Index Storage Math for 10M Items ===
Single dense 1536d FP32                        57.22 GB
Single MRL 64d binary (1-bit)                   0.07 GB
Single MRL 256d int8                            2.38 GB
ColBERT 120 tok x 128d FP16 (raw)             286.10 GB
ColBERT PLAID 2-bit residual (~7.1x)           40.23 GB
ColPali 1030 patches x 128d FP16                2.40 TB
ColPali 1030 patches x 128d binary (1-bit)    153.48 GB

=== MRL 3-Stage Funnel Ops per Query (10M vectors) ===
Brute-force 1536d FP32 mul-adds: 15,360,000,000
L1 (64b popcnt) + L2 (5k x 256) + L3 (200 x 1536): 11,587,200 ops
Theoretical compute reduction: 1326x
```

- **Mean pooling fails silently on long chunks:** Even though `docExactBuried` contains exact matches for *all three* query tokens, three filler tokens dilute its mean vector down to `0.572`, letting the generic SQL doc (`0.849`) beat it. **MaxSim scores it a perfect `3.000` vs `1.777`.**
- **Binary & residual quantization turn multi-vector from impossible to affordable:** Raw ColPali on 10M PDF pages needs **2.40 TB** (FP16), whereas 1-bit binary patch quantization drops it 16x to **153.48 GB** (and PLAID 1-bit residual shrinks ColBERT ~12.8x vs FP16, or ~25x vs FP32).
- **MRL keeps L1 in CPU cache:** 10M 64-dim binary vectors occupy just **70 MB (0.07 GB)** — fitting completely inside modern server L3 CPU cache / tiny RAM slices, slashing raw ops per query by over three orders of magnitude before L2/L3 even run.

---

## Real-World Examples / In Practice

| Tool / Engine | Representation | Production Strength |
|---|---|---|
| **Vespa** | Native multi-vector tensors + MaxSim + phased rank | First-class ColBERT, ColPali, and SPLADE in one sharded engine |
| **Qdrant** | Multi-vector (`Comparator.MAX_SIM`) + MUVERA/binary | Easy binary quantization + HNSW + late-interaction rerank |
| **Answer.AI RAGatouille / ColBERTv2** | PLAID centroid + 1/2-bit residual | Best Python reference for fast offline PLAID indexing |
| **OpenSearch / Elasticsearch** | `rank_features` / sparse vectors (SPLADE / ELSER) | Drop-in learned sparse expansion inside existing Lucene clusters |
| **Byaldi / ColPali / ColQwen** | VLM image-patch multi-vectors | Skips brittle OCR for slide decks, engineering schematics, and PDF tables |

**Important nuance:** Never treat ColPali or ColBERT as an *either-or* replacement for BM25. Multi-vector models excel on nuanced prose, multi-hop terminology, and layout-heavy visuals, yet **binary quantization degrades subtle exact-token margins**. Production RAG stacks typically pair binary multi-vector L1 retrieval with either **FP16/int8 MaxSim rescoring** on the top 100–200 candidates or a lightweight BM25 exact-match branch (boosting exact SKU, invoice ID, or legal clause hits).

### Practical Meaning for Node.js Backend Engineers

Your Node.js retrieval service orchestrates the **multi-stage funnel** — holding tiny L1 binary indices or querying Vespa/Qdrant for L1, bounding L2/L3 payload fetches, and merging visual page hits with exact lexical matches. Here is an illustrative Node.js 22+ snippet showing a fast 64-bit Hamming-distance L1 scorer (using `BigInt64Array` / 32-bit lookup popcount) feeding an async L3 rescorer:

```typescript
// mrl-funnel.ts — Illustrative Node.js 22+ MRL L1 binary Hamming filter + L3 rescore orchestration
function popcount32(x: number): number {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function l1HammingTopK(
  queryBits: Uint32Array, // length 2 = 64 bits
  corpusBits: Uint32Array, // flat N * 2 array (zero GC allocation per doc!)
  docCount: number,
  k: number
): number[] {
  const scored: Array<{ id: number; dist: number }> = new Array(docCount);
  const q0 = queryBits[0], q1 = queryBits[1];
  for (let i = 0; i < docCount; i++) {
    const off = i << 1;
    const dist = popcount32(q0 ^ corpusBits[off]) + popcount32(q1 ^ corpusBits[off + 1]);
    scored[i] = { id: i, dist };
  }
  scored.sort((a, b) => a.dist - b.dist);
  return scored.slice(0, k).map((s) => s.id);
}

// Note: At >100k docs, run in a worker_thread or delegate to Rust/C++ N-API / vector DB
// so sorting never stalls the main Node.js HTTP event loop.
```

- Packing 64-dim binary codes into a flat `Uint32Array` eliminates per-document JS object overhead and keeps hot loops cache-friendly.
- Use a bounded min-heap of size `k` instead of sorting the entire array in production — sorting 10M entries spikes GC and latency.
- Delegate CPU-heavy sweeps past ~100k vectors to a `worker_thread`, N-API Rust addon, or Vespa/Qdrant so HTTP I/O stays non-blocking.
- For **ColPali**, cache rendered page PNGs in object storage with immutable content hashes (`sha256`) so the LLM step never re-renders PDFs at query time.

---

## Trade-offs and When NOT to Use It

| Approach | Strength | Weakness | Skip It When |
|---|---|---|---|
| **ColBERT / PLAID** | Best lexical + semantic recall without slow cross-encoder | 5x–10x storage & RAM vs quantized single vector | Short, clean FAQs where dense + BM25 already hits >95% Recall@10 |
| **MRL 3-Stage Funnel** | Huge RAM/CPU cut with single embedding model | Requires MRL-trained model (truncating non-MRL vectors destroys quality) | Your embedding API/model was not explicitly trained with Matryoshka loss |
| **SPLADE** | Zero ANN infra; fixes synonym mismatch inside Lucene | Slow query latency if postings explode; heavier indexing GPU cost | Queries are mostly exact IDs/filters where tuned BM25 already wins |
| **ColPali / ColQwen** | Eliminates OCR/layout breakage on charts, scans, tables | Huge patch footprint (~16 KB+/page binary); GPU-heavy ingest; weak on tiny text | Corpus is clean Markdown/HTML/JSON with no visual layout signal |

**Never truncate arbitrary embeddings to 64 dimensions** and call it MRL. Standard encoders spread semantic energy across all dimensions evenly — slicing the first 64 dims of a non-MRL model yields garbage recall.

---

## Failure Modes and Debugging

- **Symptom: SPLADE query latency explodes 10x after a model upgrade.** Inspect average posting-list length and active terms per document (`tokens_per_doc`). If unpruned rare/generic expansions leaked into every chunk, tighten top-k indexing pruning (e.g., max 96–128 terms/doc) and re-check FLOPS regularization.
- **Symptom: ColPali returns visually similar blank template pages instead of the right invoice.** Many corporate PDFs share 80% identical headers, logos, and borders. Apply **patch pooling / token deduplication** or hybrid-blend ColPali MaxSim with a BM25 index over invoice number/vendor/date so unique identifiers dominate the tie-break.
- **Symptom: MRL L1 recall drops steeply at 64d binary.** Verify whether vectors were **centered / mean-normalized** before sign-bit binarization (uncentered dims cluster on one side of 0, wasting bits) and raise L1 candidate budget from 500 to 5,000 before tuning L2/L3.
- **Symptom: Disk/SSD bloat from multi-vector ingestion.** Check whether raw FP32/FP16 patch embeddings are accidentally persisted alongside binary/PLAID residuals on hot serving nodes. Keep raw FP16 tensors solely for optional cold re-indexing in object storage.

---

## Common Misconceptions

**"Late interaction (ColBERT) is just a faster cross-encoder."**
Wrong. A cross-encoder lets query and document tokens cross-attend *inside* deep transformer layers (rich non-linear interactions like negation or multi-clause reasoning). ColBERT encodes query and document independently and interacts *only at the final MaxSim dot product* — orders of magnitude faster, slightly weaker on complex logical negation, which is why top systems sometimes follow MaxSim with a tiny cross-encoder on the top 20.

**"ColPali replaces all text extraction pipelines."**
Wrong. Visual RAG eliminates brittle layout parsing for *retrieval* and passes images to a multimodal LLM, yet exact regex/audit compliance, PII redaction, DLP scanning, and exact 16-digit serial lookups still benefit from a parallel text layer (or structured metadata extraction).

**"Binarizing 64-dim MRL destroys too much signal to be useful."**
Wrong. As an **L1 recall filter** (not the final ranker!), 64-dim binary codes only need to place the true answer inside the top 1,000–5,000 out of 10M. L2 (`256d int8`) and L3 (`1536d FP16`) immediately restore near-exact ranking quality.

---

## Choosing ColBERT vs SPLADE vs ColPali

1. **What is the primary modality and failure mode of your corpus?**
   - Text/HTML/code where synonyms and rare terms are missed by dense vectors: Compare **SPLADE** (reuse Lucene) vs **ColBERT/PLAID** (higher fine-grained precision).
   - Complex PDFs, slide decks, financial filings, diagrams, scanned tables: **ColPali / ColQwen** paired with a BM25/SKU fallback.
2. **Do you already operate Elasticsearch/OpenSearch with strict zero-new-infra constraints?**
   - Yes: Start with **SPLADE** (learned sparse fits existing inverted indexes) + MRL binary dense vectors.
   - No (greenfield or Vespa/Qdrant stack): **ColBERT/PLAID** or **MRL + MaxSim** delivers higher accuracy per latency millisecond.

---

## Interview Tips

When asked "How would you improve RAG recall on complex technical manuals or financial PDFs without blowing latency?":

- Diagnose *which* stage failed before proposing models: **chunking/OCR loss** (ColPali), **vocabulary mismatch** (SPLADE), **mean-pooling dilution on long chunks** (ColBERT MaxSim), or **RAM ceiling** (MRL 64d binary → 256d → FP16 funnel).
- Write down the **ColPali storage calculation** on the spot (`pages * ~1,030 patches * 128 dims * 2 bytes ≈ 264 KB/page FP16`, or `~16 KB/page` at 1-bit binary) — interviewers love candidates who spot multi-vector storage explosions immediately.
- Highlight the **hybrid SKU/exact-code fallback** and **multimodal LLM token cost** (sending 5 full page images costs far more tokens than 5 text chunks, so compress page DPI or crop/cap `k`).

---

## Exercises

1. **Easy — ColBERT Storage Ratio:** Compare a single 768d FP32 vector against a 100-token x 128d FP16 ColBERT document representation. What is the exact storage multiplier?
<details><summary>Answer</summary>
Single vector: `768 * 4 = 3,072` bytes. Raw ColBERT FP16: `100 * 128 * 2 = 25,600` bytes. Ratio: `25,600 / 3,072 ≈ 8.33x` larger before PLAID residual quantization.
</details>

2. **Easy — MaxSim Upper Bound:** If query and document token vectors are L2-normalized (`||v|| = 1`), what is the maximum possible MaxSim score for a 7-token query?
<details><summary>Answer</summary>
Each dot product is bounded in `[-1, 1]`, so each query token's max is at most `1.0`. Summing across 7 query tokens yields an upper bound of `7.0`. Note that you cannot compare raw MaxSim scores across queries of different lengths without dividing by `|Q|` (query length).
</details>

3. **Medium — ColPali Cluster Sizing:** You index 2M scanned PDF pages with ColPali (`1,030 patches x 128d`, **1-bit binary** for L1 + **raw FP16** only on NVMe for L2 rescore of top 100). Calculate total L1 RAM and L2 NVMe SSD bytes (ignore index overhead).
<details><summary>Answer</summary>
L1 binary per page: `1,030 * 128 / 8 = 16,480 bytes` -> `2M * 16,480 ≈ 30.7 GB` RAM (very manageable on a single 64 GB node!). L2 FP16 per page: `1,030 * 128 * 2 = 263,680 bytes` -> `2M * 263,680 ≈ 491.1 GB` NVMe SSD.
</details>

4. **Medium — SPLADE Posting-List Diagnosis:** A developer enables SPLADE on 5M enterprise docs and notices `avg_posting_len` jumped 12x while Recall@10 only rose 1%. What two changes should you make first?
<details><summary>Answer</summary>
(1) Apply stricter **top-k document term pruning** (e.g., cap to top 64–128 highest-weighted terms) and drop ultra-common stop/boilerplate expansions whose IDF is tiny. (2) Increase FLOPS/L1 sparsity penalty during training (or query-side pruning) so only discriminative synonym expansions enter the inverted index.
</details>

5. **Hard — MRL Funnel Failure:** You add an MRL funnel (`64d binary` → `256d int8` → `1536d FP16`) with L1 fetching `top 100` for final `top 10`. End-to-end Recall@10 drops from 94% to 71%, even though every stage uses a true MRL model. Explain why and how to fix it without dropping the funnel.
<details><summary>Answer</summary>
`top 100` at L1 is far too narrow for 64-dim **1-bit** Hamming ranking! Binary compression discards amplitude and fine angular differences, so relevant hits easily land at ranks 200–2,000 in L1. Fix by (a) widening the L1 → L2 candidate beam (e.g., `top 2,000–5,000`), (b) mean-centering dimensions before binarizing (so sign bits maximize entropy), or (c) bumping L1 to 128d binary / 64d int8, and always validate stage-wise recall (`Recall@5000` at L1 >= 99%).
</details>

---

## Key Takeaways

- **ColBERT MaxSim beats mean-pooling on long or jargon-dense chunks** because every query token matches its single best document token independently, preventing filler words from drowning key signals.
- **PLAID turns multi-vector storage from bloated to tractable** by storing shared centroid IDs plus 1-bit or 2-bit residuals instead of raw FP16 matrices (~7x–13x compression vs FP16).
- **MRL funnels require explicit Matryoshka-trained models** and wide L1 candidate beams (`top 2k–5k`), shrinking 10M-vector sweeps by >1,000x in compute ops.
- **SPLADE bridges synonym gaps inside classic inverted indexes**, provided you prune low-weight expansions aggressively to stop posting-list blowup.
- **ColPali / ColQwen visual RAG bypasses fragile OCR/table parsers**, but demands binary quantization (~16 KB/page vs ~264 KB FP16) plus a parallel BM25 fallback for exact SKU and audit lookups.
- **Measure stage-wise recall (`L1`, `L2`, `L3`) separately** — fixing L3 never recovers a document that L1 dropped.

---

## Learning Resources

### YouTube (Search Terms)
- "ColBERT late interaction PLAID compression Omar Khattab"
- "Matryoshka Representation Learning binary quantization funnel"
- "SPLADE learned sparse retrieval FLOPS regularization"
- "ColPali ColQwen vision language model RAG PDF"

### Books & Courses
- Vespa documentation & blog series on phased ranking and multi-vector MaxSim tensors
- *Information Retrieval* (Manning, Raghavan, Schütze) — sparse weighting & inverted-index pruning foundations

### Articles & Papers
- Khattab & Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* (SIGIR 2020)
- Santhanam et al., *PLAID: An Efficient Engine for Late Interaction Retrieval* (CIKM 2022)
- Kusupati et al., *Matryoshka Representation Learning* (NeurIPS 2022)
- Formal et al., *SPLADE v2: Sparse Lexical and Expansion Model for Information Retrieval*
- Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* (2024/2025)

---

[← Previous: Distributed ANN, DiskANN & Filtered Search](../01-distributed-ann-diskann-and-filtered-search/README.md) | [Next: Distributed Search Engines & LTR →](../03-distributed-search-engines-and-ltr/README.md) | [Back to 02 - Retrieval & Search at Scale Index](../README.md)
