package io.veloslab.lsm;

import io.veloslab.cache.OffHeapSlabCache;
import io.veloslab.config.VeloSlabProperties;
import io.veloslab.model.ClusterManifest;
import io.veloslab.model.FrameRecord;
import io.veloslab.model.SlabLevel;
import io.veloslab.slab.SlabSerializer;
import io.veloslab.storage.StorageAdapter;
import org.junit.jupiter.api.Test;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;
import software.amazon.awssdk.services.sqs.model.Message;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

import static org.junit.jupiter.api.Assertions.*;

class LsmCompactorTest {

    @Test
    void walFlushL0AndCompactToL1WithGraceGc() {
        VeloSlabProperties props = new VeloSlabProperties();
        props.getStorage().setShardCount(16);
        props.getStorage().setBucketPrefix("slab-bucket");
        props.getStorage().setSqsQueueName("compaction-queue");
        props.getLsm().setL0FlushThreshold(2);
        props.getLsm().setL0FlushSizeBytes(1024 * 1024);
        props.getLsm().setL0CompactThreshold(4);
        props.getLsm().setGcGraceMs(0L);
        props.getCache().setMaxDirectBytes(8 * 1024 * 1024);

        InMemoryStorageAdapter storage = new InMemoryStorageAdapter();
        DynamoDbManifestRepository manifestRepo = new DynamoDbManifestRepository(storage);
        DynamoDbWalWriter walWriter = new DynamoDbWalWriter(storage, props);
        OffHeapSlabCache cache = new OffHeapSlabCache(props);
        cache.init();
        LsmCompactorService compactor = new LsmCompactorService(
                storage, manifestRepo, new SlabSerializer(), cache, props);

        // Ingest 8 records into cluster 3 with threshold=2 => 4 WAL batches => 4 L0 slabs => 1 L1 slab
        for (int i = 0; i < 8; i++) {
            byte[] vec = new byte[512];
            Arrays.fill(vec, (byte) (i + 1));
            walWriter.ingest(new FrameRecord(
                    "f-" + i,
                    "s3://videos/demo.mp4",
                    (8 - i) * 1000L,
                    3,
                    vec,
                    null
            ));
        }

        int processed = compactor.drainCompactionQueue();
        assertEquals(4, processed);

        ClusterManifest manifest = manifestRepo.load(3);
        assertEquals(0, manifest.activeL0Slabs().size(), "All 4 L0 slabs should compact to L1");
        assertEquals(1, manifest.activeL1Slabs().size(), "Should have 1 merged L1 slab");
        assertEquals(SlabLevel.L1, manifest.activeL1Slabs().get(0).level());
        assertEquals(8, manifest.activeL1Slabs().get(0).recordCount());
        assertEquals(4, manifest.retiredSlabs().size(), "4 superseded L0 slabs should be retired");

        int deleted = compactor.runGarbageCollection();
        assertEquals(4, deleted, "Expired retired slabs should be GC'd");

        ClusterManifest afterGc = manifestRepo.load(3);
        assertTrue(afterGc.retiredSlabs().isEmpty());
        cache.close();
    }

    private static final class InMemoryStorageAdapter implements StorageAdapter {
        private final Map<String, byte[]> s3 = new ConcurrentHashMap<>();
        private final Map<String, Map<String, AttributeValue>> manifests = new ConcurrentHashMap<>();
        private final Map<String, Map<String, AttributeValue>> wal = new ConcurrentHashMap<>();
        private final Queue<Message> sqs = new ArrayDeque<>();
        private final AtomicLong calls = new AtomicLong();
        private final AtomicLong bytes = new AtomicLong();

        @Override public void putObject(String bucket, String key, byte[] data) {
            calls.incrementAndGet(); bytes.addAndGet(data.length);
            s3.put(bucket + "/" + key, data);
        }
        @Override public byte[] getObject(String bucket, String key) {
            calls.incrementAndGet();
            byte[] d = s3.get(bucket + "/" + key);
            if (d == null) throw new NoSuchElementException("Missing S3: " + bucket + "/" + key);
            bytes.addAndGet(d.length);
            return d;
        }
        @Override public byte[] getObjectRange(String bucket, String key, long start, long end) {
            byte[] full = getObject(bucket, key);
            return Arrays.copyOfRange(full, (int) start, (int) Math.min(full.length, end + 1));
        }
        @Override public void deleteObject(String bucket, String key) {
            calls.incrementAndGet();
            s3.remove(bucket + "/" + key);
        }
        @Override public void putItem(String table, Map<String, AttributeValue> item) {
            calls.incrementAndGet();
            if ("ClusterManifest".equals(table)) {
                manifests.put(item.get("cluster_id").n(), new HashMap<>(item));
            }
        }
        @Override public Map<String, AttributeValue> getItem(String table, Map<String, AttributeValue> key) {
            calls.incrementAndGet();
            if ("ClusterManifest".equals(table)) {
                return manifests.getOrDefault(key.get("cluster_id").n(), Map.of());
            }
            return Map.of();
        }
        @Override public List<Map<String, AttributeValue>> query(String table, String kce, Map<String, AttributeValue> vals) {
            calls.incrementAndGet();
            if ("WalLog".equals(table)) {
                String cid = vals.get(":cid").n();
                List<Map<String, AttributeValue>> out = new ArrayList<>();
                for (Map<String, AttributeValue> item : wal.values()) {
                    if (cid.equals(item.get("cluster_id").n())) out.add(item);
                }
                return out;
            }
            return List.of();
        }
        @Override public boolean conditionalUpdate(String table, Map<String, AttributeValue> key,
                                                   Map<String, AttributeValue> updates, String cond,
                                                   Map<String, AttributeValue> condVals) {
            calls.incrementAndGet();
            if ("ClusterManifest".equals(table)) {
                String cid = key.get("cluster_id").n();
                Map<String, AttributeValue> cur = manifests.get(cid);
                if (cur == null) return false;
                if (!cur.get("version").n().equals(condVals.get(":expected").n())) return false;
                Map<String, AttributeValue> next = new HashMap<>(cur);
                next.putAll(updates);
                manifests.put(cid, next);
                return true;
            }
            return false;
        }
        @Override public void batchWriteItems(String table, List<Map<String, AttributeValue>> items) {
            calls.incrementAndGet();
            if ("WalLog".equals(table)) {
                for (Map<String, AttributeValue> item : items) {
                    wal.put(item.get("cluster_id").n() + "#" + item.get("seq_id").s(), item);
                }
            }
        }
        @Override public void deleteItem(String table, Map<String, AttributeValue> key) {
            calls.incrementAndGet();
            if ("WalLog".equals(table)) {
                wal.remove(key.get("cluster_id").n() + "#" + key.get("seq_id").s());
            }
        }
        @Override public synchronized void sendMessage(String queueUrl, String body) {
            calls.incrementAndGet();
            String id = UUID.randomUUID().toString();
            sqs.add(Message.builder().messageId(id).receiptHandle(id).body(body).build());
        }
        @Override public synchronized List<Message> receiveMessages(String queueUrl, int max) {
            calls.incrementAndGet();
            List<Message> out = new ArrayList<>();
            while (out.size() < max && !sqs.isEmpty()) out.add(sqs.poll());
            return out;
        }
        @Override public void deleteMessage(String queueUrl, String receiptHandle) { calls.incrementAndGet(); }
        @Override public String getQueueUrl(String queueName) { return "http://local/" + queueName; }
        @Override public long bytesTransferred() { return bytes.get(); }
        @Override public long apiCallCount() { return calls.get(); }
        @Override public void resetMetrics() { calls.set(0); bytes.set(0); }
    }
}
