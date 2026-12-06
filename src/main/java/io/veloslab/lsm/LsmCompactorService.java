package io.veloslab.lsm;

import io.veloslab.cache.OffHeapSlabCache;
import io.veloslab.config.VeloSlabProperties;
import io.veloslab.model.ClusterManifest;
import io.veloslab.model.FrameRecord;
import io.veloslab.model.RetiredSlab;
import io.veloslab.model.SlabLevel;
import io.veloslab.model.SlabPointer;
import io.veloslab.slab.SlabSerializer;
import io.veloslab.storage.StorageAdapter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;
import software.amazon.awssdk.services.sqs.model.Message;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicReference;

/**
 * FR-05: Two-level LSM compactor ({@code L0 -> L1}) and MVCC grace-period
 * garbage collector.
 *
 * <p>Polls {@code compaction-queue} for WAL batch jobs, writes Zstd-compressed
 * {@code .vslab} L0 objects to sharded S3 buckets, merges {@code >= 4} L0 slabs
 * into a timestamp-sorted L1 slab with optimistic manifest swap, and deletes
 * superseded L0 slabs only after {@code veloslab.lsm.gc-grace-ms} expires.
 */
@Service
public class LsmCompactorService {

    private static final Logger log = LoggerFactory.getLogger(LsmCompactorService.class);
    private static final int MAX_LOCK_RETRIES = 8;

    private final StorageAdapter storage;
    private final DynamoDbManifestRepository manifestRepo;
    private final SlabSerializer slabSerializer;
    private final OffHeapSlabCache slabCache;
    private final VeloSlabProperties props;

    private final AtomicReference<String> cachedQueueUrl = new AtomicReference<>();
    private final Set<Integer> clustersWithRetiredSlabs = ConcurrentHashMap.newKeySet();

    public LsmCompactorService(StorageAdapter storage,
                               DynamoDbManifestRepository manifestRepo,
                               SlabSerializer slabSerializer,
                               OffHeapSlabCache slabCache,
                               VeloSlabProperties props) {
        this.storage = storage;
        this.manifestRepo = manifestRepo;
        this.slabSerializer = slabSerializer;
        this.slabCache = slabCache;
        this.props = props;
    }

    // -------------------------------------------------------------------------
    // Scheduled & explicit triggers
    // -------------------------------------------------------------------------

    @Scheduled(fixedDelay = 1000)
    public void scheduledPoll() {
        try {
            drainCompactionQueue();
        } catch (Exception e) {
            log.warn("Compaction poll error: {}", e.getMessage());
        }
    }

    @Scheduled(fixedDelay = 5000)
    public void scheduledGc() {
        try {
            runGarbageCollection();
        } catch (Exception e) {
            log.warn("GC error: {}", e.getMessage());
        }
    }

    /**
     * Drains all currently available SQS compaction jobs, flushing each to an
     * L0 slab and triggering L1 merge-compaction when thresholds are met.
     *
     * @return number of SQS batch jobs processed
     */
    public int drainCompactionQueue() {
        String queueUrl = resolveQueueUrl();
        int processed = 0;

        while (true) {
            List<Message> messages = storage.receiveMessages(queueUrl, 10);
            if (messages == null || messages.isEmpty()) {
                break;
            }
            for (Message msg : messages) {
                processCompactionMessage(queueUrl, msg);
                processed++;
            }
        }
        return processed;
    }

    /**
     * Deletes any {@link RetiredSlab} whose {@code deleteAfterEpochMs} has passed.
     *
     * @return number of retired S3 objects deleted
     */
    public int runGarbageCollection() {
        if (clustersWithRetiredSlabs.isEmpty()) {
            return 0;
        }
        long now = System.currentTimeMillis();
        int deletedTotal = 0;

        for (Integer clusterId : List.copyOf(clustersWithRetiredSlabs)) {
            deletedTotal += gcCluster(clusterId, now);
        }
        return deletedTotal;
    }

    // -------------------------------------------------------------------------
    // L0 Flush + L1 Merge-Compaction
    // -------------------------------------------------------------------------

    private void processCompactionMessage(String queueUrl, Message msg) {
        String body = msg.body();
        int sep = body.indexOf('|');
        if (sep <= 0) {
            log.warn("Ignoring malformed compaction SQS message: {}", body);
            storage.deleteMessage(queueUrl, msg.receiptHandle());
            return;
        }

        int clusterId = Integer.parseInt(body.substring(0, sep));
        Set<String> seqIds = new HashSet<>(List.of(body.substring(sep + 1).split(",")));

        List<Map<String, AttributeValue>> walItems = storage.query(
                DynamoDbWalWriter.WAL_TABLE,
                "cluster_id = :cid",
                Map.of(":cid", AttributeValue.builder().n(String.valueOf(clusterId)).build())
        );

        List<FrameRecord> records = new ArrayList<>();
        List<String> matchedSeqIds = new ArrayList<>();
        for (Map<String, AttributeValue> item : walItems) {
            String seqId = item.get("seq_id").s();
            if (!seqIds.contains(seqId)) {
                continue;
            }
            matchedSeqIds.add(seqId);
            byte[] thumb = item.containsKey("thumbnail_jpeg")
                    ? item.get("thumbnail_jpeg").b().asByteArray()
                    : null;
            records.add(new FrameRecord(
                    item.get("frame_id").s(),
                    item.get("video_uri").s(),
                    Long.parseLong(item.get("timestamp_ms").n()),
                    clusterId,
                    item.get("sq8_vector").b().asByteArray(),
                    thumb
            ));
        }

        if (records.isEmpty()) {
            storage.deleteMessage(queueUrl, msg.receiptHandle());
            return;
        }

        records.sort(Comparator.comparingLong(FrameRecord::timestampMs));
        SlabPointer l0Pointer = writeSlab(clusterId, SlabLevel.L0, records);
        appendL0Pointer(clusterId, l0Pointer);

        // Prune flushed WAL entries
        for (String seqId : matchedSeqIds) {
            storage.deleteItem(DynamoDbWalWriter.WAL_TABLE, Map.of(
                    "cluster_id", AttributeValue.builder().n(String.valueOf(clusterId)).build(),
                    "seq_id", AttributeValue.builder().s(seqId).build()
            ));
        }
        storage.deleteMessage(queueUrl, msg.receiptHandle());
        log.info("L0 flush complete: clusterId={} key={} records={}",
                clusterId, l0Pointer.key(), records.size());

        maybeCompactToL1(clusterId);
    }

    /**
     * Merges all active L0 slabs into a single sorted L1 slab if the cluster has
     * reached {@code veloslab.lsm.l0-compact-threshold}.
     */
    public boolean maybeCompactToL1(int clusterId) {
        int threshold = Math.max(2, props.getLsm().getL0CompactThreshold());
        ClusterManifest manifest = manifestRepo.loadOrEmpty(clusterId);
        if (manifest.activeL0Slabs().size() < threshold) {
            return false;
        }

        List<SlabPointer> targetL0s = List.copyOf(manifest.activeL0Slabs());
        List<FrameRecord> merged = downloadAndDeserializeAll(targetL0s);
        if (merged.isEmpty()) {
            return false;
        }
        merged.sort(Comparator.comparingLong(FrameRecord::timestampMs));

        SlabPointer l1Pointer = writeSlab(clusterId, SlabLevel.L1, merged);
        long deleteAfter = System.currentTimeMillis() + Math.max(0L, props.getLsm().getGcGraceMs());
        Set<String> compactedKeys = new HashSet<>();
        for (SlabPointer p : targetL0s) {
            compactedKeys.add(p.key());
        }

        for (int attempt = 0; attempt < MAX_LOCK_RETRIES; attempt++) {
            ClusterManifest current = manifestRepo.loadOrEmpty(clusterId);

            List<SlabPointer> remainingL0 = new ArrayList<>();
            List<RetiredSlab> newlyRetired = new ArrayList<>();
            for (SlabPointer p : current.activeL0Slabs()) {
                if (compactedKeys.contains(p.key())) {
                    newlyRetired.add(new RetiredSlab(p.bucket(), p.key(), deleteAfter));
                } else {
                    remainingL0.add(p);
                }
            }

            List<SlabPointer> nextL1 = new ArrayList<>(current.activeL1Slabs());
            nextL1.add(l1Pointer);

            List<RetiredSlab> nextRetired = new ArrayList<>(current.retiredSlabs());
            nextRetired.addAll(newlyRetired);

            ClusterManifest updated = new ClusterManifest(
                    clusterId,
                    current.version() + 1L,
                    List.copyOf(remainingL0),
                    List.copyOf(nextL1),
                    List.copyOf(nextRetired)
            );
            if (manifestRepo.save(updated)) {
                clustersWithRetiredSlabs.add(clusterId);
                for (RetiredSlab r : newlyRetired) {
                    slabCache.evict(r.bucket() + "/" + r.key());
                }
                log.info("L1 compaction complete: clusterId={} mergedL0={} -> l1Key={} totalRecords={}",
                        clusterId, newlyRetired.size(), l1Pointer.key(), merged.size());
                return true;
            }
        }
        throw new IllegalStateException("Failed optimistic swap during L1 compaction for clusterId=" + clusterId);
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    private SlabPointer writeSlab(int clusterId, SlabLevel level, List<FrameRecord> records) {
        try {
            byte[] slabBytes = slabSerializer.serialize(clusterId, records);
            long[] vecBounds = slabSerializer.parseVecSectionBounds(slabBytes);
            String bucket = bucketFor(clusterId);
            String key = String.format("%s/%d/%s.vslab",
                    level == SlabLevel.L0 ? "l0" : "l1", clusterId, UUID.randomUUID());
            storage.putObject(bucket, key, slabBytes);

            long minTs = Long.MAX_VALUE;
            long maxTs = Long.MIN_VALUE;
            for (FrameRecord r : records) {
                minTs = Math.min(minTs, r.timestampMs());
                maxTs = Math.max(maxTs, r.timestampMs());
            }
            return new SlabPointer(bucket, key, level, minTs, maxTs, records.size(), vecBounds[1]);
        } catch (IOException e) {
            throw new RuntimeException("Failed to serialize slab for clusterId=" + clusterId, e);
        }
    }

    private void appendL0Pointer(int clusterId, SlabPointer pointer) {
        for (int attempt = 0; attempt < MAX_LOCK_RETRIES; attempt++) {
            ClusterManifest current = manifestRepo.loadOrEmpty(clusterId);
            List<SlabPointer> nextL0 = new ArrayList<>(current.activeL0Slabs());
            nextL0.add(pointer);

            ClusterManifest updated = new ClusterManifest(
                    clusterId,
                    current.version() + 1L,
                    List.copyOf(nextL0),
                    current.activeL1Slabs(),
                    current.retiredSlabs()
            );
            if (manifestRepo.save(updated)) {
                return;
            }
        }
        throw new IllegalStateException("Failed optimistic update appending L0 slab for clusterId=" + clusterId);
    }

    private List<FrameRecord> downloadAndDeserializeAll(List<SlabPointer> slabs) {
        try (ExecutorService exec = Executors.newVirtualThreadPerTaskExecutor()) {
            List<Future<List<FrameRecord>>> futures = new ArrayList<>(slabs.size());
            for (SlabPointer p : slabs) {
                futures.add(exec.submit(() -> {
                    byte[] bytes = storage.getObject(p.bucket(), p.key());
                    return slabSerializer.deserialize(bytes);
                }));
            }
            List<FrameRecord> all = new ArrayList<>();
            for (Future<List<FrameRecord>> f : futures) {
                all.addAll(f.get());
            }
            return all;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted during parallel L0 download", e);
        } catch (ExecutionException e) {
            throw new RuntimeException("Failed downloading L0 slabs for compaction", e.getCause());
        }
    }

    private int gcCluster(int clusterId, long now) {
        for (int attempt = 0; attempt < MAX_LOCK_RETRIES; attempt++) {
            ClusterManifest current = manifestRepo.loadOrEmpty(clusterId);
            if (current.retiredSlabs().isEmpty()) {
                clustersWithRetiredSlabs.remove(clusterId);
                return 0;
            }

            List<RetiredSlab> expired = new ArrayList<>();
            List<RetiredSlab> retained = new ArrayList<>();
            for (RetiredSlab r : current.retiredSlabs()) {
                if (now >= r.deleteAfterEpochMs()) {
                    expired.add(r);
                } else {
                    retained.add(r);
                }
            }
            if (expired.isEmpty()) {
                return 0;
            }

            ClusterManifest updated = new ClusterManifest(
                    clusterId,
                    current.version() + 1L,
                    current.activeL0Slabs(),
                    current.activeL1Slabs(),
                    List.copyOf(retained)
            );
            if (manifestRepo.save(updated)) {
                for (RetiredSlab r : expired) {
                    storage.deleteObject(r.bucket(), r.key());
                    log.debug("GC deleted retired slab: {}/{}", r.bucket(), r.key());
                }
                if (retained.isEmpty()) {
                    clustersWithRetiredSlabs.remove(clusterId);
                }
                return expired.size();
            }
        }
        return 0;
    }

    private String bucketFor(int clusterId) {
        int shards = Math.max(1, props.getStorage().getShardCount());
        int shard = Math.floorMod(clusterId, shards);
        return String.format("%s-%02d", props.getStorage().getBucketPrefix(), shard);
    }

    private String resolveQueueUrl() {
        String url = cachedQueueUrl.get();
        if (url == null) {
            url = storage.getQueueUrl(props.getStorage().getSqsQueueName());
            cachedQueueUrl.compareAndSet(null, url);
        }
        return url;
    }
}
