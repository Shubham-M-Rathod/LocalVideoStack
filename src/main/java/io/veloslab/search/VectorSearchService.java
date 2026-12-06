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
import java.util.List;
import java.util.Optional;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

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

    public VectorSearchService(EmbeddingEngine embeddingEngine,
                               Sq8Quantizer quantizer,
                               DynamoDbManifestRepository manifestRepo,
                               OffHeapSlabCache slabCache,
                               StorageAdapter storage,
                               SlabSerializer slabSerializer,
                               SimdReranker reranker) {
        this.embeddingEngine = embeddingEngine;
        this.quantizer = quantizer;
        this.manifestRepo = manifestRepo;
        this.slabCache = slabCache;
        this.storage = storage;
        this.slabSerializer = slabSerializer;
        this.reranker = reranker;
    }

    public SearchResponse searchByText(String queryText, int topK, int nprobe) {
        long t0 = System.nanoTime();
        float[] queryVec = encodeTextOrFallback(queryText);
        long encoderMs = (System.nanoTime() - t0) / 1_000_000L;
        return executeSearch(queryVec, topK, nprobe, encoderMs);
    }

    public SearchResponse searchByVector(float[] queryVec, int topK, int nprobe) {
        return executeSearch(l2Normalize(queryVec), topK, nprobe, 0L);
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

    private SearchResponse executeSearch(float[] queryVec, int topK, int nprobe, long encoderMs) {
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
        List<SearchResult> results = rankCandidates(queryVec, candidates, topK);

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
        float[][] vectors = new float[candidates.size()][];
        for (int i = 0; i < candidates.size(); i++) {
            vectors[i] = quantizer.dequantize(candidates.get(i).sq8Vector());
        }
        int[] ranked = reranker.rank(queryVec, vectors);
        int limit = Math.min(topK, ranked.length);
        List<SearchResult> out = new ArrayList<>(limit);
        for (int i = 0; i < limit; i++) {
            int idx = ranked[i];
            FrameRecord r = candidates.get(idx);
            float score = reranker.dotProduct(queryVec, vectors[idx]);
            out.add(new SearchResult(r.frameId(), r.videoUri(), r.timestampMs(), score));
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
