# VeloSlab REST API Documentation

Base URL: `http://localhost:8080`  
Postman Collection: [veloslab.postman_collection.json](./veloslab.postman_collection.json)

---

## 0. Health Check
**`GET /actuator/health`**  
Checks whether the Spring Boot application is up and ready.

* **Parameters:** None
* **Response:** `{ "status": "UP" }`

---

## 1. Bootstrap Calibration
**`POST /api/v1/calibrate/bootstrap`**  
Fits K-means IVF centroids and `p0.5`–`p99.5` SQ8 quantization bounds (`scale`, `offset`), saves them to DynamoDB (`GlobalCalibration`), and loads them into memory. *(Auto-runs on first ingest if skipped.)*

| Parameter | Location | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `samples` | Query | `int` | `2000` | Number of sample 512-dim vectors used to calibrate SQ8 bounds and centroids. |
| `clusters` | Query | `int` | `16` | Number of IVF cluster partitions (`K`) to create. |

---

## 2. Ingest Frame Batch (JSON)
**`POST /api/v1/ingest`**  
Accepts a JSON array of pre-extracted frames, quantizes each 512-dim embedding to `int8[512]` SQ8, assigns an IVF cluster ID, and buffers them in DynamoDB `WalLog`.

**Request Body (`application/json` array of objects):**

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `videoUri` | `string` | Yes | Logical video identifier/URI returned in search results. |
| `timestampMs` | `long` | Yes | Frame timestamp in milliseconds. |
| `frameId` | `string` | No | Optional UUID; auto-generated if omitted. |
| `vector` | `float[512]` | No | Pre-computed 512-dim embedding (skips ONNX encoding if provided). |
| `imageBase64` | `string` | No | Base64-encoded JPEG/PNG image embedded via `vision_model.onnx`. |
| `captionHint` | `string` | No | Text fallback embedded when neither `vector` nor `imageBase64` is supplied. |
| `thumbnailBase64` | `string` | No | Optional Base64 JPEG thumbnail (`<= 10 KB`) stored in the `.vslab` payload. |

---

## 2b. Upload Video (`.mp4`)
**`POST /api/v1/ingest/video`** (`multipart/form-data`)  
Decodes an uploaded `.mp4`/`.mov` video in a single pass, skips static frames, runs micro-batched `MobileCLIP` ONNX vision inference (`batch=8`), and writes to WAL/S3.

| Parameter | Location | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | Form-Data | `file` | Required | Video file (`.mp4` / `.mov`, up to `1GB`). |
| `fps` | Form-Data | `double` | `0.5` | Keyframe sampling rate (`0.5` = 1 frame every 2 seconds). |
| `maxFrames` | Form-Data | `int` | `120` | Maximum number of kept keyframes to index from the video. |
| `minDiffRatio` | Form-Data | `double` | `0.025` | Minimum `16×16` pixel-diff ratio (`0.025` = 2.5%) to keep a frame; skips static frames. |
| `includeThumbnails` | Form-Data | `boolean` | `false` | Set `true` to JPEG-encode and store thumbnails inside the `.vslab` file. |
| `autoFlush` | Form-Data | `boolean` | `true` | If `true`, immediately flushes WAL → S3 `.vslab` so frames are searchable immediately. |

---

## 2c. Upload Single Frame (`.jpg` / `.png`)
**`POST /api/v1/ingest/frame`** (`multipart/form-data`)  
Embeds and indexes a single image file as a video frame.

| Parameter | Location | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | Form-Data | `file` | Required | Image file (`.jpg` / `.png`). |
| `videoUri` | Form-Data | `string` | `s3://videos/sample.mp4` | Logical video URI returned in search results. |
| `timestampMs` | Form-Data | `long` | `0` | Frame timestamp in milliseconds. |
| `captionHint` | Form-Data | `string` | `null` | Optional text fallback used only if ONNX vision model is unavailable. |
| `autoFlush` | Form-Data | `boolean` | `true` | If `true`, immediately flushes WAL → S3 `.vslab`. |

---

## 3. Flush WAL & Compact
**`POST /api/v1/flush`**  
Forces buffered WAL entries to DynamoDB, drains SQS `compaction-queue` to write Zstd-compressed L0 `.vslab` files to S3, merges `>= 4` L0 slabs into a sorted L1 slab, and runs grace-period GC on retired slabs.

* **Parameters:** None

---

## 4. Search Vectors
**`GET /api/v1/search`**  
Encodes the query text via `text_model.onnx`, probes the top `nprobe` IVF clusters, reads active slabs from off-heap `MemorySegment` cache or S3, dequantizes SQ8 vectors, and ranks with SIMD `FloatVector`.

| Parameter | Location | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `q` | Query | `string` | Required | Natural-language search query text. |
| `topK` | Query | `int` | `10` | Maximum number of ranked results to return. |
| `nprobe` | Query | `int` | `4` | Number of nearest IVF clusters to scan (higher = better recall, more slabs read). |

---

## 5. Engine Stats
**`GET /api/v1/stats`**  
Returns live engine telemetry (`calibrated`, `walBufferedRecords`, `offHeapCacheBytes`, `totalAwsApiCalls`, `totalBytesTransferred`).

* **Parameters:** None

---

## 6. Clear PoC Data
**`DELETE /api/v1/reset`**  
Deletes all S3 `.vslab` objects, clears `ClusterManifest` items in DynamoDB, evicts the off-heap `MemorySegment` cache, and resets API counters.

| Parameter | Location | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `maxClusters` | Query | `int` | `64` | Upper bound of cluster IDs (`0..maxClusters-1`) to scan and delete. |
