package io.veloslab.search;

import io.veloslab.cache.OffHeapSlabCache;
import io.veloslab.embedding.EmbeddingEngine;
import io.veloslab.lsm.DynamoDbManifestRepository;
import io.veloslab.model.ClusterManifest;
import io.veloslab.model.FrameRecord;
import io.veloslab.model.SearchResult;
import io.veloslab.model.SlabPointer;
import io.veloslab.quantization.SimdReranker;
import io.veloslab.quantization.Sq8Quantizer;
import io.veloslab.slab.SlabSerializer;
import io.veloslab.storage.StorageAdapter;
import org.springframework.stereotype.Service;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

import io.veloslab.repository.TranscriptRepository;
import io.veloslab.repository.TranscriptRepository.TranscriptHit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * FR-06: Coalesced vector search over off-heap L1 cache and sharded S3 {@code .vslab} objects,
 * ranked with {@link SimdReranker} ({@code jdk.incubator.vector.FloatVector}).
 */
@Service
public class VectorSearchService {

    private static final int DIM = 512;

    private final EmbeddingEngine embeddingEngine;
    private final Sq8Quantizer quantizer;
    private final DynamoDbManifestRepository manifestRepo;
    private final OffHeapSlabCache slabCache;
    private final StorageAdapter storage;
    private final SlabSerializer slabSerializer;
    private final SimdReranker reranker;
    private static final long TEMPORAL_WINDOW_MS = 3_000L;

    private static final Logger log = LoggerFactory.getLogger(VectorSearchService.class);
    private static final int RRF_K = 30;
    private static final float TRANSCRIPT_WEIGHT = 0.6f;
    private static final float MAX_ASR_COSINE_BOOST = 0.05f;
    private static final float MIN_ASR_BOOST_SCORE = 0.65f;
    private static final float MIN_ASR_STANDALONE_SCORE = 0.85f;

    private final TranscriptRepository transcriptRepo;

    public VectorSearchService(EmbeddingEngine embeddingEngine,
                               Sq8Quantizer quantizer,
                               DynamoDbManifestRepository manifestRepo,
                               OffHeapSlabCache slabCache,
                               StorageAdapter storage,
                               SlabSerializer slabSerializer,
                               SimdReranker reranker,
                               TranscriptRepository transcriptRepo) {
        this.embeddingEngine = embeddingEngine;
        this.quantizer = quantizer;
        this.manifestRepo = manifestRepo;
        this.slabCache = slabCache;
        this.storage = storage;
        this.slabSerializer = slabSerializer;
        this.reranker = reranker;
        this.transcriptRepo = transcriptRepo;
    }

    public SearchResponse searchByText(String queryText, int topK, int nprobe) {
        long t0 = System.nanoTime();
        float[] queryVec = encodeTextOrFallback(queryText);
        long encoderMs = (System.nanoTime() - t0) / 1_000_000L;
        return executeSearch(queryVec, queryText, topK, nprobe, encoderMs);
    }

    public SearchResponse searchByVector(float[] queryVec, int topK, int nprobe) {
        return executeSearch(l2Normalize(queryVec), null, topK, nprobe, 0L);
    }

    /**
     * Uses ONNX text encoder if loaded; falls back to a deterministic L2-normalized
     * character-trigram projection when ONNX weights are not yet present.
     */
    public float[] encodeTextOrFallback(String text) {
        float[] onnxVec = embeddingEngine.embedText(text);
        if (!isZeroVector(onnxVec)) {
            return onnxVec;
        }
        return deterministicTextEmbedding(text);
    }

    public static float[] deterministicTextEmbedding(String text) {
        float[] vec = new float[DIM];
        if (text == null || text.isBlank()) {
            vec[0] = 1.0f;
            return vec;
        }
        String norm = text.toLowerCase().trim();
        byte[] bytes = norm.getBytes(StandardCharsets.UTF_8);
        for (int i = 0; i < bytes.length; i++) {
            int h1 = (bytes[i] & 0xFF) * 31 + i * 17;
            int h2 = (i + 1 < bytes.length) ? ((bytes[i] & 0xFF) * 131 + (bytes[i + 1] & 0xFF)) : h1;
            vec[Math.floorMod(h1, DIM)] += 1.0f;
            vec[Math.floorMod(h2, DIM)] += 0.5f;
        }
        return l2Normalize(vec);
    }

     private SearchResponse executeSearch(float[] queryVec, String queryText, int topK, int nprobe, long encoderMs) {
        long callsBefore = storage.apiCallCount();
        long bytesBefore = storage.bytesTransferred();
        long tStorageStart = System.nanoTime();

        int[] clusters = quantizer.topNClusters(queryVec, nprobe);
        List<SlabPointer> slabsToFetch = new ArrayList<>();
        for (int cid : clusters) {
            ClusterManifest m = manifestRepo.loadOrEmpty(cid);
            slabsToFetch.addAll(m.activeL1Slabs());
            slabsToFetch.addAll(m.activeL0Slabs());
        }

        AtomicInteger cacheHits = new AtomicInteger(0);
        AtomicInteger cacheMisses = new AtomicInteger(0);

        List<FrameRecord> candidates = fetchCandidatesParallel(slabsToFetch, cacheHits, cacheMisses);
        List<TranscriptHit> transcriptHits = (queryText != null && !queryText.isBlank())
                ? transcriptRepo.search(queryText, topK * 3)
                : List.of();

        int visualPool = transcriptHits.isEmpty() ? topK : Math.max(topK * 3, 20);
        List<SearchResult> visualResults = rankCandidates(queryVec, candidates, visualPool);
        List<SearchResult> results = transcriptHits.isEmpty()
                ? visualResults
                : fuseWithRrf(visualResults, transcriptHits, topK);

        long storageMs = (System.nanoTime() - tStorageStart) / 1_000_000L;
        long apiCalls = storage.apiCallCount() - callsBefore;
        long bytesXfer = storage.bytesTransferred() - bytesBefore;

        return new SearchResponse(
                results,
                encoderMs,
                storageMs,
                apiCalls,
                bytesXfer,
                cacheHits.get(),
                cacheMisses.get(),
                candidates.size()
        );
    }

    private List<FrameRecord> fetchCandidatesParallel(List<SlabPointer> slabs,
                                                      AtomicInteger cacheHits,
                                                      AtomicInteger cacheMisses) {
        if (slabs.isEmpty()) {
            return List.of();
        }
        try (ExecutorService exec = Executors.newVirtualThreadPerTaskExecutor()) {
            List<Future<List<FrameRecord>>> futures = new ArrayList<>(slabs.size());
            for (SlabPointer p : slabs) {
                futures.add(exec.submit(() -> {
                    String cacheKey = p.bucket() + "/" + p.key();
                    Optional<byte[]> cached = slabCache.get(cacheKey);
                    byte[] slabBytes;
                    if (cached.isPresent()) {
                        cacheHits.incrementAndGet();
                        slabBytes = cached.get();
                    } else {
                        cacheMisses.incrementAndGet();
                        slabBytes = storage.getObject(p.bucket(), p.key());
                        slabCache.put(cacheKey, slabBytes);
                    }
                    return slabSerializer.deserialize(slabBytes);
                }));
            }
            List<FrameRecord> all = new ArrayList<>();
            for (Future<List<FrameRecord>> f : futures) {
                all.addAll(f.get());
            }
            return all;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Search interrupted", e);
        } catch (ExecutionException e) {
            throw new RuntimeException("Failed fetching slabs during search", e.getCause());
        }
    }

    private List<SearchResult> rankCandidates(float[] queryVec, List<FrameRecord> candidates, int topK) {
        if (candidates.isEmpty() || topK <= 0) {
            return List.of();
        }

        int n = candidates.size();
        float[] rawScores = new float[n];
        Map<String, List<Integer>> byVideo = new HashMap<>();

        for (int i = 0; i < n; i++) {
            FrameRecord r = candidates.get(i);
            rawScores[i] = reranker.dotProduct(queryVec, quantizer.dequantize(r.sq8Vector()));
            byVideo.computeIfAbsent(r.videoUri(), k -> new ArrayList<>()).add(i);
        }

        // 1. Temporal smoothing: reinforce frames whose immediate neighbors also match
        float[] smoothed = rawScores.clone();
        for (List<Integer> idxs : byVideo.values()) {
            idxs.sort(Comparator.comparingLong(i -> candidates.get(i).timestampMs()));
            for (int pos = 0; pos < idxs.size(); pos++) {
                int cur = idxs.get(pos);
                long curTs = candidates.get(cur).timestampMs();
                float neighborSum = 0f;
                int neighborCount = 0;

                if (pos > 0) {
                    int prev = idxs.get(pos - 1);
                    if (curTs - candidates.get(prev).timestampMs() <= TEMPORAL_WINDOW_MS) {
                        neighborSum += rawScores[prev];
                        neighborCount++;
                    }
                }
                if (pos + 1 < idxs.size()) {
                    int next = idxs.get(pos + 1);
                    if (candidates.get(next).timestampMs() - curTs <= TEMPORAL_WINDOW_MS) {
                        neighborSum += rawScores[next];
                        neighborCount++;
                    }
                }
                if (neighborCount > 0) {
                    smoothed[cur] = 0.65f * rawScores[cur] + 0.35f * (neighborSum / neighborCount);
                }
            }
        }

        // 2. Sort descending by smoothed score
        List<Integer> order = new ArrayList<>(n);
        for (int i = 0; i < n; i++) order.add(i);
        order.sort((a, b) -> Float.compare(smoothed[b], smoothed[a]));

        // 3. Temporal NMS: return distinct moments instead of duplicate frames from the same shot
        List<SearchResult> out = new ArrayList<>(Math.min(topK, n));
        for (int idx : order) {
            if (out.size() >= topK) break;
            FrameRecord r = candidates.get(idx);
            boolean tooClose = out.stream().anyMatch(prev ->
                    prev.videoUri().equals(r.videoUri())
                            && Math.abs(prev.timestampMs() - r.timestampMs()) <= TEMPORAL_WINDOW_MS);
            if (!tooClose) {
                out.add(new SearchResult(r.frameId(), r.videoUri(), r.timestampMs(), smoothed[idx]));
            }
        }
        return out;
    }

    private List<SearchResult> fuseWithRrf(List<SearchResult> visualResults,
                                           List<TranscriptHit> transcriptHits,
                                           int topK) {
        record MutableHit(String frameId, String videoUri, long timestampMs, float[] score) {}

        List<MutableHit> fused = new ArrayList<>(visualResults.size());
        for (SearchResult vr : visualResults) {
            fused.add(new MutableHit(vr.frameId(), vr.videoUri(), vr.timestampMs(), new float[]{vr.score()}));
        }

        for (int i = 0; i < transcriptHits.size(); i++) {
            TranscriptHit th = transcriptHits.get(i);
            if (th.score() < MIN_ASR_BOOST_SCORE) continue;

            float boost = Math.min(MAX_ASR_COSINE_BOOST, MAX_ASR_COSINE_BOOST * th.score());
            MutableHit bestMatch = null;
            long bestDist = Long.MAX_VALUE;

            for (MutableHit candidate : fused) {
                if (!candidate.videoUri().equals(th.videoUri())) continue;
                long ts = candidate.timestampMs();
                if (ts >= th.startMs() - TEMPORAL_WINDOW_MS && ts <= th.endMs() + TEMPORAL_WINDOW_MS) {
                    long dist = Math.abs(ts - ((th.startMs() + th.endMs()) / 2));
                    if (dist < bestDist) {
                        bestDist = dist;
                        bestMatch = candidate;
                    }
                }
            }

            if (bestMatch != null) {
                bestMatch.score()[0] += boost;
            }
            if (i < 3) {
                log.info("ASR boost [{} {}ms-{}ms] score={} text=\"{}\"",
                        th.videoUri(), th.startMs(), th.endMs(), th.score(), th.text());
            }
        }

        fused.sort((a, b) -> Float.compare(b.score()[0], a.score()[0]));
        List<SearchResult> out = new ArrayList<>(Math.min(topK, fused.size()));
        for (MutableHit h : fused) {
            if (out.size() >= topK) break;
            out.add(new SearchResult(h.frameId(), h.videoUri(), h.timestampMs(), h.score()[0]));
        }
        return out;
    }

    private static boolean isZeroVector(float[] v) {
        for (float x : v) {
            if (x != 0.0f) return false;
        }
        return true;
    }

    private static float[] l2Normalize(float[] v) {
        float norm = 0f;
        for (float x : v) norm += x * x;
        float inv = (norm > 1e-12f) ? (float) (1.0 / Math.sqrt(norm)) : 1.0f;
        float[] out = new float[v.length];
        for (int i = 0; i < v.length; i++) out[i] = v[i] * inv;
        return out;
    }

    public record SearchResponse(
            List<SearchResult> results,
            long encoderLatencyMs,
            long storageRetrievalMs,
            long s3AndDdbApiCalls,
            long bytesTransferred,
            int cacheHits,
            int cacheMisses,
            int candidatesScanned
    ) {}
}
