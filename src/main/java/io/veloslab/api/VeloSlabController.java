package io.veloslab.api;

import io.veloslab.cache.OffHeapSlabCache;
import io.veloslab.embedding.EmbeddingEngine;
import io.veloslab.lsm.DynamoDbManifestRepository;
import io.veloslab.lsm.DynamoDbWalWriter;
import io.veloslab.lsm.LsmCompactorService;
import io.veloslab.model.CalibrationData;
import io.veloslab.model.ClusterManifest;
import io.veloslab.model.FrameRecord;
import io.veloslab.model.RetiredSlab;
import io.veloslab.model.SlabPointer;
import io.veloslab.quantization.Sq8Quantizer;
import io.veloslab.repository.CalibrationRepository;
import io.veloslab.search.VectorSearchService;
import io.veloslab.storage.StorageAdapter;
import io.veloslab.video.VideoFrameExtractor;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.UUID;

import io.veloslab.repository.TranscriptRepository;
import io.veloslab.video.AudioTranscriber;
import java.util.LinkedHashMap;

/**
 * REST API exposing calibration, WAL ingestion, LSM flush/compaction,
 * vector search, and live engine telemetry.
 */
@RestController
@RequestMapping("/api/v1")
public class VeloSlabController {

    private static final int DIM = 512;

    private final Sq8Quantizer quantizer;
    private final CalibrationRepository calibrationRepo;
    private final EmbeddingEngine embeddingEngine;
    private final DynamoDbWalWriter walWriter;
    private final LsmCompactorService compactor;
    private final VectorSearchService searchService;
    private final OffHeapSlabCache slabCache;
    private final StorageAdapter storage;
    private final VideoFrameExtractor videoExtractor;
    private final DynamoDbManifestRepository manifestRepo;

    private final AudioTranscriber audioTranscriber;
    private final TranscriptRepository transcriptRepo;
    private static final Logger log = LoggerFactory.getLogger(VeloSlabController.class);

    public VeloSlabController(Sq8Quantizer quantizer,
                              CalibrationRepository calibrationRepo,
                              EmbeddingEngine embeddingEngine,
                              DynamoDbWalWriter walWriter,
                              LsmCompactorService compactor,
                              VectorSearchService searchService,
                              OffHeapSlabCache slabCache,
                              StorageAdapter storage,
                              VideoFrameExtractor videoExtractor,
                              DynamoDbManifestRepository manifestRepo,
                              AudioTranscriber audioTranscriber,
                              TranscriptRepository transcriptRepo) {
        this.quantizer = quantizer;
        this.calibrationRepo = calibrationRepo;
        this.embeddingEngine = embeddingEngine;
        this.walWriter = walWriter;
        this.compactor = compactor;
        this.searchService = searchService;
        this.slabCache = slabCache;
        this.storage = storage;
        this.videoExtractor = videoExtractor;
        this.manifestRepo = manifestRepo;
        this.audioTranscriber = audioTranscriber;
        this.transcriptRepo = transcriptRepo;
    }

    @PostMapping("/calibrate/bootstrap")
    public ResponseEntity<Map<String, Object>> bootstrapCalibration(
            @RequestParam(defaultValue = "2000") int samples,
            @RequestParam(defaultValue = "16") int clusters) {
        Random rng = new Random(42);
        List<float[]> sampleVectors = new ArrayList<>(samples);
        for (int i = 0; i < samples; i++) {
            float[] v = new float[DIM];
            double norm = 0.0;
            for (int d = 0; d < DIM; d++) {
                float g = (float) rng.nextGaussian();
                v[d] = g;
                norm += g * g;
            }
            float inv = (float) (1.0 / Math.sqrt(norm));
            for (int d = 0; d < DIM; d++) v[d] *= inv;
            sampleVectors.add(v);
        }

        CalibrationData cal = quantizer.calibrate(sampleVectors, clusters);
        calibrationRepo.save(cal);
        quantizer.loadCalibration(cal);

        return ResponseEntity.ok(Map.of(
                "status", "calibrated",
                "kClusters", cal.kClusters(),
                "sampleCount", samples
        ));
    }

    @PostMapping("/ingest")
    public ResponseEntity<Map<String, Object>> ingest(@RequestBody List<IngestRequest> requests) {
        if (!quantizer.isCalibrated()) {
            bootstrapCalibration(2000, 16);
        }

        int ingested = 0;
        for (IngestRequest req : requests) {
            float[] embedding = resolveEmbedding(req);
            int clusterId = quantizer.assignCluster(embedding);
            byte[] sq8 = quantizer.quantize(embedding);
            byte[] thumb = (req.thumbnailBase64() != null && !req.thumbnailBase64().isBlank())
                    ? Base64.getDecoder().decode(req.thumbnailBase64())
                    : null;

            String frameId = (req.frameId() != null && !req.frameId().isBlank())
                    ? req.frameId()
                    : UUID.randomUUID().toString();

            walWriter.ingest(new FrameRecord(
                    frameId,
                    req.videoUri(),
                    req.timestampMs(),
                    clusterId,
                    sq8,
                    thumb
            ));
            ingested++;
        }

        return ResponseEntity.accepted().body(Map.of(
                "accepted", ingested,
                "bufferedInWal", walWriter.bufferedCount()
        ));
    }

    @PostMapping(value = "/ingest/video", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<Map<String, Object>> ingestVideo(
            @RequestParam("file") MultipartFile file,
            @RequestParam(defaultValue = "0.5") double fps,
            @RequestParam(defaultValue = "300") int maxFrames,
            @RequestParam(defaultValue = "0.025") double minDiffRatio,
            @RequestParam(defaultValue = "false") boolean includeThumbnails,
            @RequestParam(defaultValue = "true") boolean autoFlush,
            @RequestParam(defaultValue = "false") boolean recalibrate) throws IOException {

        String originalName = file.getOriginalFilename() != null ? file.getOriginalFilename() : "upload.mp4";
        String videoUri = "s3://videos/" + originalName;
        Path tempVideo = Files.createTempFile("veloslab-", "-" + originalName.replaceAll("[^a-zA-Z0-9._-]", "_"));
        boolean asrDispatched = false;

        try {
            file.transferTo(tempVideo);

            long t0 = System.nanoTime();
            VideoFrameExtractor.ExtractionResult extracted =
                    videoExtractor.extractForInference(tempVideo, fps, maxFrames, includeThumbnails, minDiffRatio);
            List<VideoFrameExtractor.ExtractedFrame> frames = extracted.frames();
            long extractMs = (System.nanoTime() - t0) / 1_000_000L;

            long t1 = System.nanoTime();
            List<BufferedImage> images = frames.stream()
                    .map(VideoFrameExtractor.ExtractedFrame::resizedImage)
                    .toList();
            List<float[]> embeddings = embeddingEngine.embedImages(images);
            List<float[]> realEmbeddings = embeddings.stream()
                    .filter(VeloSlabController::isNonZero)
                    .toList();

            if ((!quantizer.isCalibrated() || recalibrate) && !realEmbeddings.isEmpty()) {
                int k = Math.min(16, Math.max(1, realEmbeddings.size() / 8));
                CalibrationData cal = quantizer.calibrate(realEmbeddings, k);
                calibrationRepo.save(cal);
                quantizer.loadCalibration(cal);
            } else if (!quantizer.isCalibrated()) {
                bootstrapCalibration(2000, 16);
            }
            long embedMs = (System.nanoTime() - t1) / 1_000_000L;

            long t2 = System.nanoTime();
            List<Long> timestamps = new ArrayList<>(frames.size());
            boolean usedOnnx = false;

            for (int i = 0; i < frames.size(); i++) {
                VideoFrameExtractor.ExtractedFrame frame = frames.get(i);
                float[] emb = embeddings.get(i);
                if (isNonZero(emb)) {
                    usedOnnx = true;
                } else {
                    emb = fallbackImageEmbedding(frame.jpegBytes());
                }
                int clusterId = quantizer.assignCluster(emb);
                byte[] sq8 = quantizer.quantize(emb);
                walWriter.ingest(new FrameRecord(
                        UUID.randomUUID().toString(),
                        videoUri,
                        frame.timestampMs(),
                        clusterId,
                        sq8,
                        frame.jpegBytes()
                ));
                timestamps.add(frame.timestampMs());
            }

            int jobsProcessed = 0;
            if (autoFlush && !frames.isEmpty()) {
                walWriter.flush();
                jobsProcessed = compactor.drainCompactionQueue();
            }
            long storageMs = (System.nanoTime() - t2) / 1_000_000L;

            String asrStatus = "SKIPPED_UNAVAILABLE";
            if (audioTranscriber.isAvailable()) {
                Path videoForAsr = tempVideo;
                Thread.ofVirtual().name("asr-" + originalName).start(() -> {
                    long tAsr = System.nanoTime();
                    try {
                        List<AudioTranscriber.TranscriptSegment> segments = audioTranscriber.transcribe(videoForAsr);
                        int saved = transcriptRepo.saveSegments(videoUri, segments);
                        long asrMs = (System.nanoTime() - tAsr) / 1_000_000L;
                        log.info("Async ASR finished for '{}' – saved {} segments in {} ms", videoUri, saved, asrMs);
                    } catch (Exception e) {
                        log.error("Async ASR failed for '{}': {}", videoUri, e.getMessage());
                    } finally {
                        try {
                            Files.deleteIfExists(videoForAsr);
                        } catch (IOException ignored) {
                        }
                    }
                });
                asrDispatched = true;
                asrStatus = "PROCESSING_ASYNC";
            }

            Map<String, Object> response = new LinkedHashMap<>();
            response.put("videoUri", videoUri);
            response.put("framesExtracted", frames.size());
            response.put("skippedStaticFrames", extracted.skippedStaticFrames());
            response.put("asrStatus", asrStatus);
            response.put("compactionJobsProcessed", jobsProcessed);
            response.put("embeddingMode", usedOnnx ? "ONNX_MOBILECLIP" : "PIXEL_FALLBACK_NO_ONNX_MODELS");
            response.put("extractMs", extractMs);
            response.put("embedMs", embedMs);
            response.put("storageMs", storageMs);
            response.put("timestampsMs", timestamps);
            return ResponseEntity.ok(response);
        } finally {
            if (!asrDispatched) {
                Files.deleteIfExists(tempVideo);
            }
        }
    }

    @DeleteMapping("/reset")
    public ResponseEntity<Map<String, Object>> resetAllPocData(
            @RequestParam(defaultValue = "64") int maxClusters) {
        int slabsDeleted = 0;
        int clustersCleared = 0;
        for (int cid = 0; cid < maxClusters; cid++) {
            ClusterManifest m = manifestRepo.loadOrEmpty(cid);
            if (m.version() == 0 && m.activeL0Slabs().isEmpty() && m.activeL1Slabs().isEmpty() && m.retiredSlabs().isEmpty()) {
                continue;
            }
            for (SlabPointer p : m.activeL0Slabs()) {
                storage.deleteObject(p.bucket(), p.key());
                slabCache.evict(p.bucket() + "/" + p.key());
                slabsDeleted++;
            }
            for (SlabPointer p : m.activeL1Slabs()) {
                storage.deleteObject(p.bucket(), p.key());
                slabCache.evict(p.bucket() + "/" + p.key());
                slabsDeleted++;
            }
            for (RetiredSlab r : m.retiredSlabs()) {
                storage.deleteObject(r.bucket(), r.key());
                slabCache.evict(r.bucket() + "/" + r.key());
                slabsDeleted++;
            }
            storage.deleteItem(DynamoDbManifestRepository.TABLE_NAME,
                    Map.of("cluster_id", software.amazon.awssdk.services.dynamodb.model.AttributeValue.builder()
                            .n(String.valueOf(cid)).build()));
            clustersCleared++;
        }
        int transcriptsDeleted = transcriptRepo.deleteAll();
        storage.resetMetrics();
        return ResponseEntity.ok(Map.of(
                "status", "cleared",
                "clustersCleared", clustersCleared,
                "s3SlabsDeleted", slabsDeleted,
                "transcriptsDeleted", transcriptsDeleted
        ));
    }

    @PostMapping(value = "/ingest/frame", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<Map<String, Object>> ingestFrame(
            @RequestParam("file") MultipartFile file,
            @RequestParam(defaultValue = "s3://videos/sample.mp4") String videoUri,
            @RequestParam(defaultValue = "0") long timestampMs,
            @RequestParam(required = false) String captionHint,
            @RequestParam(defaultValue = "true") boolean autoFlush) throws IOException {
        if (!quantizer.isCalibrated()) {
            bootstrapCalibration(2000, 16);
        }

        byte[] imgBytes = file.getBytes();
        float[] emb = embeddingEngine.embedImage(imgBytes);
        boolean usedOnnx = isNonZero(emb);
        if (!usedOnnx) {
            emb = (captionHint != null && !captionHint.isBlank())
                    ? searchService.encodeTextOrFallback(captionHint)
                    : fallbackImageEmbedding(imgBytes);
        }

        int clusterId = quantizer.assignCluster(emb);
        walWriter.ingest(new FrameRecord(
                UUID.randomUUID().toString(),
                videoUri,
                timestampMs,
                clusterId,
                quantizer.quantize(emb),
                imgBytes
        ));

        int jobsProcessed = 0;
        if (autoFlush) {
            walWriter.flush();
            jobsProcessed = compactor.drainCompactionQueue();
        }

        return ResponseEntity.ok(Map.of(
                "videoUri", videoUri,
                "timestampMs", timestampMs,
                "compactionJobsProcessed", jobsProcessed,
                "embeddingMode", usedOnnx ? "ONNX_MOBILECLIP" : "FALLBACK_NO_ONNX_MODELS"
        ));
    }

    @PostMapping("/flush")
    public ResponseEntity<Map<String, Object>> flushAndCompact() {
        walWriter.flush();
        int jobsProcessed = compactor.drainCompactionQueue();
        int gcDeleted = compactor.runGarbageCollection();
        return ResponseEntity.ok(Map.of(
                "walFlushed", true,
                "compactionJobsProcessed", jobsProcessed,
                "gcDeletedSlabs", gcDeleted
        ));
    }

    @GetMapping("/search")
    public VectorSearchService.SearchResponse search(
            @RequestParam String q,
            @RequestParam(defaultValue = "10") int topK,
            @RequestParam(defaultValue = "16") int nprobe) {
        return searchService.searchByText(q, topK, nprobe);
    }

    @GetMapping("/stats")
    public Map<String, Object> stats() {
        return Map.of(
                "calibrated", quantizer.isCalibrated(),
                "walBufferedRecords", walWriter.bufferedCount(),
                "offHeapCacheBytes", slabCache.usedBytes(),
                "totalAwsApiCalls", storage.apiCallCount(),
                "totalBytesTransferred", storage.bytesTransferred()
        );
    }

    private float[] resolveEmbedding(IngestRequest req) {
        if (req.vector() != null && req.vector().length == DIM) {
            return req.vector();
        }
        if (req.imageBase64() != null && !req.imageBase64().isBlank()) {
            byte[] imgBytes = Base64.getDecoder().decode(req.imageBase64());
            float[] imgVec = embeddingEngine.embedImage(imgBytes);
            boolean nonZero = false;
            for (float x : imgVec) {
                if (x != 0f) { nonZero = true; break; }
            }
            if (nonZero) return imgVec;
        }
        return searchService.encodeTextOrFallback(req.captionHint() != null ? req.captionHint() : req.videoUri());
    }

    private static boolean isNonZero(float[] v) {
        for (float x : v) {
            if (x != 0f) return true;
        }
        return false;
    }

    private static float[] fallbackImageEmbedding(byte[] jpegBytes) {
        float[] vec = new float[DIM];
        try {
            BufferedImage img = ImageIO.read(new ByteArrayInputStream(jpegBytes));
            if (img != null) {
                int w = img.getWidth();
                int h = img.getHeight();
                for (int y = 0; y < h; y += 8) {
                    for (int x = 0; x < w; x += 8) {
                        int rgb = img.getRGB(x, y);
                        int r = (rgb >> 16) & 0xFF;
                        int g = (rgb >> 8) & 0xFF;
                        int b = rgb & 0xFF;
                        vec[(r >> 2) % 170] += 1.0f;
                        vec[170 + ((g >> 2) % 170)] += 1.0f;
                        vec[340 + ((b >> 2) % 172)] += 1.0f;
                    }
                }
                return EmbeddingEngine.l2Normalize(vec);
            }
        } catch (IOException ignored) {
        }
        vec[0] = 1.0f;
        return vec;
    }

    public record IngestRequest(
            String frameId,
            String videoUri,
            long timestampMs,
            float[] vector,
            String captionHint,
            String imageBase64,
            String thumbnailBase64
    ) {}
}
