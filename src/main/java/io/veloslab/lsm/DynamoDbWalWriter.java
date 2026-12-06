package io.veloslab.lsm;

import io.veloslab.config.VeloSlabProperties;
import io.veloslab.model.FrameRecord;
import io.veloslab.storage.StorageAdapter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import software.amazon.awssdk.core.SdkBytes;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Thread-safe DynamoDB Write-Ahead Log (WAL) writer.
 *
 * <p>Buffers incoming {@link FrameRecord}s per {@code clusterId}. When a cluster's
 * buffer hits {@code veloslab.lsm.l0-flush-threshold} entries or
 * {@code veloslab.lsm.l0-flush-size-bytes} bytes (or on {@link #flush()}),
 * the batch is written to {@code WalLog} in 25-item DynamoDB chunks and
 * <strong>exactly 1 SQS compaction message</strong> is emitted to
 * {@code compaction-queue}.
 */
@Component
public class DynamoDbWalWriter implements WalWriter {

    private static final Logger log = LoggerFactory.getLogger(DynamoDbWalWriter.class);
    public static final String WAL_TABLE = "WalLog";
    private static final int DDB_BATCH_LIMIT = 25;

    private final StorageAdapter storage;
    private final VeloSlabProperties props;
    private final ConcurrentHashMap<Integer, ClusterBuffer> buffers = new ConcurrentHashMap<>();
    private final AtomicReference<String> cachedQueueUrl = new AtomicReference<>();

    public DynamoDbWalWriter(StorageAdapter storage, VeloSlabProperties props) {
        this.storage = storage;
        this.props = props;
    }

    @Override
    public void ingest(FrameRecord record) {
        if (record == null) {
            throw new IllegalArgumentException("FrameRecord must not be null");
        }
        ClusterBuffer buf = buffers.computeIfAbsent(record.clusterId(), k -> new ClusterBuffer());
        List<FrameRecord> toFlush = null;

        int maxCount = Math.max(1, props.getLsm().getL0FlushThreshold());
        long maxBytes = Math.max(1024L, props.getLsm().getL0FlushSizeBytes());

        synchronized (buf) {
            buf.records.add(record);
            buf.estimatedBytes += estimateSize(record);
            if (buf.records.size() >= maxCount || buf.estimatedBytes >= maxBytes) {
                toFlush = new ArrayList<>(buf.records);
                buf.records.clear();
                buf.estimatedBytes = 0L;
            }
        }

        if (toFlush != null) {
            flushBatch(record.clusterId(), toFlush);
        }
    }

    @Override
    public void flush() {
        for (Map.Entry<Integer, ClusterBuffer> entry : buffers.entrySet()) {
            int clusterId = entry.getKey();
            ClusterBuffer buf = entry.getValue();
            List<FrameRecord> toFlush = null;
            synchronized (buf) {
                if (!buf.records.isEmpty()) {
                    toFlush = new ArrayList<>(buf.records);
                    buf.records.clear();
                    buf.estimatedBytes = 0L;
                }
            }
            if (toFlush != null) {
                flushBatch(clusterId, toFlush);
            }
        }
    }

    /** Returns total buffered (unflushed) record count across all clusters. */
    public int bufferedCount() {
        int total = 0;
        for (ClusterBuffer buf : buffers.values()) {
            synchronized (buf) {
                total += buf.records.size();
            }
        }
        return total;
    }

    private void flushBatch(int clusterId, List<FrameRecord> batch) {
        List<Map<String, AttributeValue>> items = new ArrayList<>(batch.size());
        List<String> seqIds = new ArrayList<>(batch.size());

        long now = System.currentTimeMillis();
        for (int i = 0; i < batch.size(); i++) {
            FrameRecord r = batch.get(i);
            String seqId = String.format("%013d-%04d-%s", now, i, UUID.randomUUID());
            seqIds.add(seqId);

            Map<String, AttributeValue> item = new HashMap<>();
            item.put("cluster_id", AttributeValue.builder().n(String.valueOf(clusterId)).build());
            item.put("seq_id", AttributeValue.builder().s(seqId).build());
            item.put("frame_id", AttributeValue.builder().s(r.frameId()).build());
            item.put("video_uri", AttributeValue.builder().s(r.videoUri()).build());
            item.put("timestamp_ms", AttributeValue.builder().n(String.valueOf(r.timestampMs())).build());
            item.put("sq8_vector", AttributeValue.builder().b(SdkBytes.fromByteArray(r.sq8Vector())).build());
            if (r.thumbnailJpeg() != null && r.thumbnailJpeg().length > 0) {
                item.put("thumbnail_jpeg", AttributeValue.builder().b(SdkBytes.fromByteArray(r.thumbnailJpeg())).build());
            }
            items.add(item);
        }

        for (int i = 0; i < items.size(); i += DDB_BATCH_LIMIT) {
            int end = Math.min(i + DDB_BATCH_LIMIT, items.size());
            storage.batchWriteItems(WAL_TABLE, items.subList(i, end));
        }

        String queueUrl = resolveQueueUrl();
        String msg = clusterId + "|" + String.join(",", seqIds);
        storage.sendMessage(queueUrl, msg);
        log.info("Flushed WAL batch: clusterId={} records={} sqsSent=1", clusterId, batch.size());
    }

    private String resolveQueueUrl() {
        String url = cachedQueueUrl.get();
        if (url == null) {
            url = storage.getQueueUrl(props.getStorage().getSqsQueueName());
            cachedQueueUrl.compareAndSet(null, url);
        }
        return url;
    }

    private static long estimateSize(FrameRecord r) {
        long size = 512L + 64L;
        if (r.videoUri() != null) size += r.videoUri().length();
        if (r.thumbnailJpeg() != null) size += r.thumbnailJpeg().length;
        return size;
    }

    private static final class ClusterBuffer {
        final List<FrameRecord> records = new ArrayList<>();
        long estimatedBytes = 0L;
    }
}
