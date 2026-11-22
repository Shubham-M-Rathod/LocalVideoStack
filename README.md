# System Specification & Technical Architecture

**Project:** Disaggregated Object-First Multimodal Vector & LSM Storage Engine (`VeloSlab`)  
**Target Environment:** Local 8 GB RAM Workstation (CPU-Only) + AWS Emulator (v1.x)  
**Target Timeline:** 14-Day MVP Delivery  
**Role Perspective:** Technical Architect & Systems Analyst

---

## 1. Executive Summary & Scope

### 1.1 Problem Statement

Traditional RAG and vector search architectures rely on memory-hungry in-RAM indices (e.g., HNSW in dedicated clusters) or execute chatty point-lookups over object storage, causing severe network round-trip amplification (15–30 RTTs $\approx 500\text{ ms+}$) and high infrastructure overhead. Simultaneously, multimodal search on edge/CPU hardware fails when using generative Vision-Language captioning models (e.g., LLaVA/Qwen-VL) due to multi-gigabyte memory footprints and multi-second per-frame latency.

### 1.2 Solution Overview

This system implements an **Object-First, LSM-Backed Vector & Payload Storage Engine** in **Java 21+** layered over **AWS Emulator** (S3, DynamoDB, SQS), paired with a dual-encoder neural embedding pipeline (**MobileCLIP2-S0** via ONNX Runtime). Rather than traversing distributed pointer graphs over the network, vectors are clustered via global IVF centroids, compressed via percentile-calibrated **SQ8 (`int8`) quantization**, and compacted into immutable, Zstd-compressed binary **S3 Slabs**—enabling **1–2 round-trip coalesced HTTP `Range` searches** with SIMD-accelerated re-ranking.

### 1.3 Scope Boundaries

| In Scope (v1.0 MVP)                                                 | Out of Scope (v2.0 Backlog)                                 |
| :------------------------------------------------------------------ | :---------------------------------------------------------- |
| Pre-extracted video keyframe & image indexing (offline FFmpeg)      | Real-time live video stream decoding inside JVM             |
| Dual-encoder visual/text search (`MobileCLIP2-S0` ONNX)             | Burned-in subtitle / comic bubble OCR (PaddleOCR/Tesseract) |
| DynamoDB WAL + Batched SQS + Two-Level LSM (`L0 -> L1`) S3 Slabs    | Multi-node distributed consensus / Raft replication         |
| Off-heap `MemorySegment` L1 Cache + Java Vector API (`FloatVector`) | GPU/CUDA inference acceleration                             |
| Deterministic WAN Latency & Bandwidth Simulation Adapter            | Production IAM / KMS multi-tenant authentication            |

---

## 2. Operating Envelope & Platform Constraints

All architectural choices are governed by the **8 GB physical RAM ceiling** and **AWS Emulator v1.x operational limits**.

### 2.1 Memory Budget (8 GB Laptop Target)

| Component                                        | Allocation Ceiling | Enforcement Mechanism                            |
| :----------------------------------------------- | :----------------- | :----------------------------------------------- |
| Host OS + IDE + Terminal                         | ~3.50 GB           | External baseline                                |
| AWS Emulator Container                           | **1.00 GB**        | `docker run --memory=1g`                         |
| JVM Heap (App, Spring Web, SDK)                  | **512 MB**         | `-Xmx512m -Xms256m`                              |
| JVM Off-Heap Direct (`MemorySegment` L1 Cache)   | **384 MB**         | `-XX:MaxDirectMemorySize=384m`                   |
| ONNX Runtime Native C++ Arena (`MobileCLIP2-S0`) | **~220 MB**        | Single shared `OrtEnvironment` + 2 `OrtSession`s |
| **Total Application + Emulator Footprint**       | **~2.12 GB**       | Leaves ~2.3 GB headroom against swap thrashing   |

### 2.2 AWS Emulator v1.x Constraints & Architectural Mitigations

| Emulator Constraint                 | Impact if Ignored                                 | Required Architectural Mitigation                                          |
| :---------------------------------- | :------------------------------------------------ | :------------------------------------------------------------------------- |
| **64 MiB cap per S3 bucket**        | Compaction fails once slab history exceeds 64 MiB | Consistent-hash sharding across **16 S3 buckets** (`slab-bucket-00`..`15`) |
| **1,000 message cap per SQS queue** | 1 message/frame bursts fail at frame #1,001       | Emit **1 SQS job per WAL flush batch** (e.g., 100 frames / 256 KB)         |
| **100% Ephemeral In-Memory State**  | All tables/buckets wipe on emulator restart       | Idempotent `@PostConstruct` schema & bucket bootstrapper                   |
| **Virtual-Host URL Rejection**      | `localhost` SDK rewriting breaks S3 requests      | Use `https://127.0.0.1:9297` + `.forcePathStyle(true)`                     |
| **Loopback `<1 ms` Latency**        | Benchmarks hide real cloud I/O & bandwidth wins   | `LatencyInjectedStorageAdapter` modeling RTT + transfer speed              |

---

## 3. Functional Requirements (FR)

### FR-01: Idempotent Cloud Infrastructure Bootstrapper

- **Priority:** Critical (P0)
- **Description:** On application startup, the engine shall verify and provision all required emulated AWS resources if absent (16 sharded S3 buckets, DynamoDB tables `WalLog`, `GlobalCalibration`, `ClusterManifest`, and SQS queue `compaction-queue`).
- **Acceptance Criteria:** Cold-starting against a freshly wiped AWS Emulator succeeds with zero manual CLI steps and is safely re-entrant across restarts.

### FR-02: Offline Multimodal Embedding & Python-Parity Verification

- **Priority:** Critical (P0)
- **Description:** The engine shall load `MobileCLIP2-S0` (`vision_model.onnx` and `text_model.onnx`) and `tokenizer.json` natively in Java via ONNX Runtime and DJL HuggingFace Tokenizers. Images must be resized to `256×256` RGB scaled to `[0.0, 1.0]` (no ImageNet mean/std subtraction), and both vision and text `float[512]` outputs must be strictly L2-normalized.
- **Acceptance Criteria:** Automated JUnit parity test verifies cosine similarity `> 0.9999` between Java embeddings and a golden Python `open_clip` reference output for sample image/text pairs.

### FR-03: Global IVF Centroid & Percentile-Clipped SQ8 Calibration

- **Priority:** Critical (P0)
- **Description:** Before bulk compaction, a calibration routine over an initial sample ($N \ge 2,000$ normalized vectors) shall compute $K$ global IVF centroids (e.g., $K = 64$) and per-dimension SQ8 quantization bounds using **`p0.5` and `p99.5` percentile clipping** across all 512 dimensions to prevent outlier compression distortion.
- **Acceptance Criteria:** Calibration outputs `centroids[K][512]`, `scale[512]`, and `offset[512]`, persists them to `GlobalCalibration` in DynamoDB, and loads them into the L1 off-heap cache on startup.

### FR-04: DynamoDB Write-Ahead Log (WAL) & Batched Ingestion

- **Priority:** Critical (P0)
- **Description:** Incoming frame records (`frame_id`, `video_uri`, `timestamp_ms`, `sq8_vector[512]`, optional `thumbnail_jpeg <= 10 KB`) shall be assigned to a global `cluster_id`, written as compact items (`< 15 KB`, well under DynamoDB's 400 KB limit) to `WalLog`, and trigger **at most 1 SQS compaction message per batch** (every 100 entries or 256 KB accumulated per cluster). Raw uncompressed RGB tensors must never be persisted.
- **Acceptance Criteria:** Burst ingestion of 5,000 frames emits $\le 60$ SQS messages (never exceeding the 1,000-message queue cap) and returns durable write acknowledgments.

### FR-05: Two-Level LSM Compaction (`L0 -> L1`) & MVCC Garbage Collection

- **Priority:** Critical (P0)
- **Description:**
  1. **L0 Flush:** SQS consumer workers read WAL batches, encode entries into an immutable ~256 KB binary **L0 Slab** (Zstd-compressed), upload to the sharded S3 bucket `slab-bucket-{cluster_id % 16}`, append the slab pointer to `ClusterManifest` in DynamoDB, and prune flushed WAL rows.
  2. **L1 Merge-Compaction:** When any cluster accumulates $\ge 4$ L0 slabs, a background compactor downloads them, merges and sorts records by `timestamp_ms`, writes a single contiguous **~1–4 MB L1 Slab**, and atomically swaps the `ClusterManifest` via DynamoDB `ConditionExpression` (`version = :expected_version`).
  3. **Grace-Period GC:** Superseded L0 slab keys must be moved to a `retired_slabs` list with `delete_after = now + 30s` and deleted asynchronously only after the grace window expires.
- **Acceptance Criteria:** Clusters stay bounded to $\le 1$ L1 slab + $\le 3$ L0 slabs; concurrent readers never encounter `404 NoSuchKey` during active L1 merge swaps.

### FR-06: Coalesced Single-Round-Trip Vector Search & SIMD Re-Ranking

- **Priority:** Critical (P0)
- **Description:** Given a natural-language query string and `topK`, the engine shall:
  1. Encode and L2-normalize the query text via `text_model.onnx`.
  2. Scan the off-heap L1 centroid table to select the top-$P$ (`nprobe`, e.g., `P = 2..4`) nearest clusters.
  3. Read `ClusterManifest` (cached in off-heap L1 RAM with TTL/version check) to locate active L0/L1 slab keys and byte offsets.
  4. On off-heap cache miss, issue **parallel Virtual-Thread HTTP `Range` requests** to S3 to fetch _only_ the vector index + payload slices needed.
  5. Dequantize SQ8 vectors and compute exact dot-product/cosine scores using Java `jdk.incubator.vector.FloatVector` FMA instructions, returning the top-$K$ `(video_uri, timestamp_ms, score)` results.
- **Acceptance Criteria:** Cold-cache search over 50,000 indexed frames executes in $\le 4$ parallel S3 `Range` calls per query (compared to $20+$ calls in naive point-lookup baselines).

### FR-07: Deterministic Cloud Latency & Bandwidth Simulation Adapter

- **Priority:** High (P1)
- **Description:** A toggleable storage decorator (`LatencyInjectedStorageAdapter`) shall wrap S3 and DynamoDB SDK calls, injecting realistic cloud latency via Virtual-Thread-friendly `Thread.sleep`:
  $$\text{delay}_{\text{S3}} = 25\text{ ms} + \left(\frac{\text{bytesTransferred}}{100\text{ MB/s}} \times 1000\right) + \text{jitter}_{p99}$$
  $$\text{delay}_{\text{DDB}} = 5\text{ ms} + \text{jitter}_{p99}$$
- **Acceptance Criteria:** Switching simulation mode between `OFF` and `CLOUD_WAN` produces deterministic, reproducible p50/p95/p99 latency curves across all OS platforms without requiring root `tc netem` privileges.

### FR-08: Automated Benchmarking & Ablation Harness

- **Priority:** High (P1)
- **Description:** Provide a CLI/REST benchmark runner executing standardized query traces across 4 configurations: (1) _Naive Baseline_ (unbatched DDB + individual S3 `GetObject`), (2) _Slab + Coalesced Range Reads_, (3) _+ Off-Heap L1 Cache_, and (4) _+ SQ8 SIMD Vectorization_, exporting CSV/JSON metrics.
- **Acceptance Criteria:** Outputs separated metrics for **Encoder Time (ms)**, **Storage Retrieval Time (ms)**, **S3 API Calls/Query**, **Bytes Transferred/Query**, **Peak RAM (MB)**, and **Recall@10** vs. brute-force `float32` baseline.

---

## 4. Non-Functional Requirements (NFR)

| ID         | Category                      | Requirement & Target Metric                                                                                                                                                   | Verification Method                                    |
| :--------- | :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------- |
| **NFR-01** | **Memory Efficiency**         | Combined JVM Heap (`<= 512 MB`), Direct Memory (`<= 384 MB`), and ONNX Native (`<= 250 MB`) must not exceed **1.2 GB**, ensuring zero OS swap thrashing on an 8 GB host.      | `jcmd` NMT + Docker stats under 50k-frame stress test  |
| **NFR-02** | **Storage Latency (WAN Sim)** | Under simulated cloud WAN (`25 ms` S3 RTT), warm-cache p99 storage retrieval $\le 10\text{ ms}$; cold-cache coalesced slab p95 retrieval $\le 65\text{ ms}$.                  | Ablation benchmark harness (1,000-query trace)         |
| **NFR-03** | **Network Amplification**     | $\ge 80\%$ reduction in bytes transferred over wire and $\ge 5\times$ reduction in S3 API calls/query compared to naive uncompacted object retrieval.                         | `LatencyInjectedStorageAdapter` byte/call counters     |
| **NFR-04** | **Search Recall**             | Percentile-clipped SQ8 (`int8`) + IVF (`nprobe=4`) must achieve **$\ge 90\%$ Recall@10** relative to exact `float32` brute-force search on the same `MobileCLIP2-S0` vectors. | Recall evaluation suite over 500 queries               |
| **NFR-05** | **Concurrency Safety**        | Read paths must be lock-free on cache hits; concurrent ingestion + L1 compaction + search must yield **0% `404` errors** and **0% manifest corruption**.                      | Multi-threaded chaos test (readers + active L1 merges) |
| **NFR-06** | **Metric Isolation**          | All telemetry must strictly decouple `encoder_latency_ms` (neural inference) from `storage_retrieval_ms` (network + decompression + SIMD).                                    | Structured JSON trace logs per query                   |
| **NFR-07** | **Portability & Build**       | Pure Java 21+ / Maven build runnable on Linux/macOS/Windows against Dockerized AWS Emulator with zero external database dependencies.                                         | Clean-environment reproducible `README` runbook        |

---

## 5. Technical Architecture

### 5.1 System Container & Data Flow Diagram

```mermaid
flowchart TB
    subgraph Offline["Offline Prep (One-Time Setup)"]
        VID["Video Files"] -->|FFmpeg 0.5 fps| FRAMES["Keyframes (JPEG)"]
        PY["Python Parity Script"] -->|Export| ONNX["MobileCLIP2-S0 ONNX + tokenizer.json"]
    end

    subgraph JVM["Java 21+ Engine (-Xmx512m, -XX:MaxDirectMemorySize=384m, Virtual Threads)"]
        API["Minimal Spring Web API"]
        ENC["MobileCLIP2 ONNX Engine<br/>(Vision / Text + L2 Norm)"]
        QUANT["Percentile SQ8 Quantizer &<br/>FloatVector SIMD Re-Ranker"]
        CACHE["Off-Heap MemorySegment L1 Cache<br/>(Centroids + Hot Slabs, 384 MB)"]
        ING["WAL Writer & Batcher"]
        COMP["Virtual-Thread SQS Compactor<br/>(L0 Flush -> L1 Merge + 30s GC)"]
        ADAPT["LatencyInjectedStorageAdapter<br/>(RTT + 100 MB/s Bandwidth Model)"]
    end

    subgraph EMU["AWS Emulator (Docker 1 GB RAM, 127.0.0.1:9297, --auth off)"]
        DDB[("DynamoDB<br/>WalLog | GlobalCalibration<br/>ClusterManifest")]
        SQS[["SQS<br/>compaction-queue<br/>(Batched Jobs <= 1000)"]]
        S3[("16 Sharded S3 Buckets<br/>slab-bucket-00 .. 15<br/>(L0 256KB / L1 4MB Slabs)")]
    end

    FRAMES --> API
    API -->|Ingest| ENC --> QUANT --> ING
    ING -->|PutItem < 15KB| ADAPT
    ING -->|1 msg / 100 frames| ADAPT
    ADAPT --> DDB
    ADAPT --> SQS
    SQS -->|Poll Batch| COMP
    COMP -->|L0/L1 PutObject & GC Delete| ADAPT
    COMP -->|Conditional Swap| ADAPT
    ADAPT --> S3

    API -->|Search Query| ENC
    ENC -->|Query float512| QUANT
    QUANT -->|Probe Centroids| CACHE
    CACHE -->|Miss: Parallel HTTP Range| ADAPT
    QUANT -->|Return Top-K Timestamps| API
```

### 5.2 Write, L0/L1 Compaction & MVCC Read-Safe Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant Engine as Ingestion / Search Service
    participant DDB as DynamoDB (WAL & Manifest)
    participant SQS as SQS (compaction-queue)
    participant Compactor as L0/L1 Compactor + GC
    participant S3 as S3 Sharded Buckets

    Note over Client,S3: Write Path (Batched)
    Client->>Engine: Ingest 100 Keyframes
    Engine->>Engine: Vision ONNX -> L2 Norm -> SQ8 int8[512]
    Engine->>DDB: BatchWriteItem to WalLog (< 15 KB/item)
    Engine->>SQS: SendMessage (1 batch job for cluster_id)
    Engine-->>Client: 202 Accepted

    Note over Compactor,S3: L0 Flush & L1 Merge-Compaction
    SQS->>Compactor: ReceiveMessage (cluster_id batch)
    Compactor->>DDB: Query WalLog items for batch
    Compactor->>S3: PutObject L0_slab_N (Zstd compressed, ~256 KB)
    Compactor->>DDB: Update ClusterManifest (append L0_slab_N, version++)
    Compactor->>DDB: Delete flushed WalLog items

    alt L0 Slab Count >= 4 for cluster_id
        Compactor->>S3: Parallel GetObject L0_slab_1..4
        Compactor->>Compactor: Merge & Sort by timestamp_ms
        Compactor->>S3: PutObject L1_slab_M (~1-4 MB)
        Compactor->>DDB: UpdateItem ClusterManifest (Condition: version == expected)<br/>Swap L0_1..4 -> L1_M & push L0_1..4 to retired_slabs (now + 30s)
    end

    Note over Compactor,S3: Async Grace-Period GC (Prevents 404 Read Races)
    Compactor->>DDB: Scan retired_slabs where delete_after < now
    Compactor->>S3: DeleteObject superseded L0_1..4
```

### 5.3 Binary S3 Slab Format Specification (`.vslab`)

Designed for **zero-copy footer parsing** and **coalesced HTTP `Range` fetching**:

```text
+-----------------------------------------------------------------------+
| HEADER (32 Bytes Fixed)                                               |
| [Magic: 4B "VSLB"] [Version: 2B] [Flags/Codec: 2B (Zstd=1)]           |
| [ClusterID: 4B] [RecordCount: 4B] [DirectoryOffset: 8B] [CRC32C: 8B]  |
+-----------------------------------------------------------------------+
| VECTOR SECTION (Contiguous for SIMD Sequential Scan)                  |
| Record 0..N-1: int8[512] quantized vectors (512 bytes * N)            |
| (Optionally Zstd-compressed as fixed-size sub-blocks of 256 vectors)  |
+-----------------------------------------------------------------------+
| METADATA & PAYLOAD SECTION (Zstd Compressed Block)                    |
| [Record 0: frame_id(16B), video_id(8B), timestamp_ms(8B), uri_len(2B),|
|            video_uri(UTF-8), optional_thumb_len(4B), thumb_jpeg]      |
| ...                                                                   |
+-----------------------------------------------------------------------+
| RECORD OFFSET DIRECTORY (Fixed Stride: 16B * N)                       |
| Entry i: [VectorOffset: 4B] [PayloadOffset: 4B] [PayloadLength: 4B]   |
|          [TimestampMs_Lo: 4B]                                         |
+-----------------------------------------------------------------------+
```

- **Optimization Rationale:** By separating the **Contiguous Vector Section** from the **Metadata/Thumbnail Section**, a cold query reads _only_ the Header + Vector Section via one `Range` request, runs SIMD `FloatVector` scoring in RAM, and fetches _only_ the top-$K$ metadata offsets (or skips fetching thumbnails entirely during pure timestamp search).

### 5.4 DynamoDB Table Schemas

1. **`GlobalCalibration` (Singleton Config Table)**
   - **PK:** `model_id` (`"mobileclip2-s0"`)
   - **Attributes:** `k_clusters` (Number), `centroids_blob` (`Binary`, `K * 512 * 4` bytes = ~128 KB for `K=64`), `sq8_scale_blob` (`Binary`, 2 KB), `sq8_offset_blob` (`Binary`, 2 KB), `calibrated_at` (Number).
2. **`WalLog` (Hot Ingestion Buffer)**
   - **PK:** `cluster_id` (Number) | **SK:** `seq_id` (String, ULID/timestamp)
   - **Attributes:** `frame_id` (String), `video_uri` (String), `timestamp_ms` (Number), `sq8_vec` (`Binary`, 512 bytes), `thumb_jpeg` (`Binary`, optional $\le 10\text{ KB}$).
3. **`ClusterManifest` (Atomic LSM Metadata Catalog)**
   - **PK:** `cluster_id` (Number)
   - **Attributes:**
     - `version` (Number — used for `ConditionExpression` optimistic locking)
     - `active_l1_slabs` (List of `{bucket, key, min_ts, max_ts, record_count, vec_section_end_byte}`)
     - `active_l0_slabs` (List of `{bucket, key, record_count, vec_section_end_byte}`)
     - `retired_slabs` (List of `{bucket, key, delete_after_epoch_ms}`)

### 5.5 Quantization & Java Vector API Math

1. **Calibration (`p0.5`–`p99.5` Clipping):**
   For each dimension $d \in [0, 511]$ over calibration sample $X$:
   $$\text{lo}_d = P_{0.5}(X_{:,d}), \quad \text{hi}_d = P_{99.5}(X_{:,d})$$
   $$\text{scale}_d = \frac{\text{hi}_d - \text{lo}_d}{255.0}, \quad \text{offset}_d = \text{lo}_d + 128.0 \cdot \text{scale}_d$$
2. **Quantization (Ingestion):**
   $$q_d = \text{clamp}\left(\text{round}\left(\frac{x_d - \text{offset}_d}{\text{scale}_d}\right), -128, 127\right) \in \text{int8}$$
3. **SIMD Re-Ranking (`FloatVector` FMA):**
   Since both query $y$ and original vectors are L2-normalized, cosine similarity equals the dot product $\sum_{d=0}^{511} y_d \cdot (q_d \cdot \text{scale}_d + \text{offset}_d)$, evaluated across 8-lane/16-lane AVX2/NEON registers using `FloatVector.fma(...)`.

### 5.6 Runtime & SDK Configuration Blueprint

- **AWS Emulator Launch:**
  ```bash
  docker run -d --name aws-emulator --memory=1g -p 9297:9297 \
    -v ~/.aws/emulator:/root/.aws/emulator \
    public.ecr.aws/aws-emulator/aws-emulator:latest --auth off
  ```
- **JVM Launch Flags:**
  ```bash
  java -Xmx512m -Xms256m -XX:MaxDirectMemorySize=384m \
    --add-modules jdk.incubator.vector \
    -Djavax.net.ssl.trustStore=$HOME/.aws/emulator/9297/truststore.p12 \
    -Djavax.net.ssl.trustStorePassword=changeit \
    -Dspring.threads.virtual.enabled=true \
    -jar veloslab-engine.jar
  ```
- **AWS SDK v2 Client Overrides (S3, DynamoDB, SQS):**
  - `endpointOverride(URI.create("https://127.0.0.1:9297"))`
  - S3 specific: `.serviceConfiguration(S3Configuration.builder().pathStyleAccessEnabled(true).build())`
  - Region: `Region.US_EAST_1`, Credentials: `StaticCredentialsProvider` (dummy keys when `--auth off`).

---

## 6. Risk Register & 14-Day Delivery Plan

### 6.1 Key Technical Risks

| Risk                                                       | Likelihood | Impact | Mitigation                                                                      |
| :--------------------------------------------------------- | :--------- | :----- | :------------------------------------------------------------------------------ |
| ONNX input tensor name/dtype mismatch (`int32` vs `int64`) | High       | Medium | Inspect `session.getInputInfo()` on Day 1; lock behind JUnit parity test        |
| Java vs. Python embedding mismatch (normalization/BPE)     | High       | High   | Verify `cosine_similarity > 0.9999` against golden Python vectors before ingest |
| AWS Emulator 64 MiB bucket saturation during repeat runs   | Medium     | Low    | Consistent hash across 16 buckets + test-suite cleanup helper                   |
| OOM from loading too many slabs into off-heap cache        | Medium     | High   | Strict 384 MB ring/FIFO eviction ceiling in `MemorySegment` allocator           |

### 6.2 14-Day Phased Execution Plan

- **Days 1–2 (Foundation & Parity):** Stand up AWS Emulator (`truststore.p12`, `--auth off`), Spring Boot Web skeleton, `LatencyInjectedStorageAdapter`, and Python script exporting `MobileCLIP2-S0` ONNX + `tokenizer.json` + golden parity vectors.
- **Days 3–5 (Storage Core & Calibration):** Implement `.vslab` binary serializer/deserializer (Zstd), `p0.5–p99.5` SQ8 calibration + global IVF k-means, and DynamoDB `WalLog` + batched SQS trigger.
- **Days 6–8 (LSM Compaction & SIMD Search):** Build Virtual-Thread L0/L1 compactor with `ConditionExpression` manifest swap + 30s MVCC GC, off-heap `MemorySegment` L1 cache, and `FloatVector` SIMD search path.
- **Days 9–10 (Storage-Only Benchmarks):** Run full ablation benchmarks on 50,000 pre-computed vectors to verify recall ($\ge 90\%$), API call reduction, and WAN p50/p95/p99 latency curves _before_ video ingestion.
- **Days 11–12 (Multimodal Integration):** Extract keyframes from test videos via `ffmpeg -vf fps=0.5`, wire live Java ONNX ingestion + text-to-frame search API, and verify end-to-end visual relevance.
- **Days 13–14 (Hardening & Documentation):** Execute Read-While-Compact chaos concurrency test, capture final benchmark charts (separating Encoder ms vs. Storage ms), and finalize repository `README.md`.
