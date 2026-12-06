package io.veloslab.lsm;

import io.veloslab.model.ClusterManifest;
import io.veloslab.model.RetiredSlab;
import io.veloslab.model.SlabLevel;
import io.veloslab.model.SlabPointer;
import io.veloslab.storage.StorageAdapter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Repository;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;

/**
 * DynamoDB-backed implementation of {@link ManifestRepository}.
 *
 * <p>Stores one item per cluster in the {@code ClusterManifest} table
 * (partition key {@code cluster_id} as Number), using optimistic locking on
 * {@code version} via {@link StorageAdapter#conditionalUpdate}.
 */
@Repository
public class DynamoDbManifestRepository implements ManifestRepository {

    private static final Logger log = LoggerFactory.getLogger(DynamoDbManifestRepository.class);
    public static final String TABLE_NAME = "ClusterManifest";

    private final StorageAdapter storage;

    public DynamoDbManifestRepository(StorageAdapter storage) {
        this.storage = storage;
    }

    @Override
    public ClusterManifest load(int clusterId) {
        Map<String, AttributeValue> item = storage.getItem(TABLE_NAME, keyOf(clusterId));
        if (item == null || item.isEmpty()) {
            throw new NoSuchElementException("ClusterManifest not found for clusterId=" + clusterId);
        }
        return fromItem(clusterId, item);
    }

    /**
     * Load the manifest for {@code clusterId}, or return an empty version-0
     * manifest if the cluster has not been initialised yet.
     */
    public ClusterManifest loadOrEmpty(int clusterId) {
        Map<String, AttributeValue> item = storage.getItem(TABLE_NAME, keyOf(clusterId));
        if (item == null || item.isEmpty()) {
            return new ClusterManifest(clusterId, 0L, List.of(), List.of(), List.of());
        }
        return fromItem(clusterId, item);
    }

    @Override
    public boolean save(ClusterManifest manifest) {
        long newVersion = manifest.version();
        if (newVersion <= 1L) {
            Map<String, AttributeValue> item = new HashMap<>(toAttributes(manifest));
            item.put("cluster_id", AttributeValue.builder().n(String.valueOf(manifest.clusterId())).build());
            storage.putItem(TABLE_NAME, item);
            log.debug("Initialized ClusterManifest clusterId={} version={}", manifest.clusterId(), newVersion);
            return true;
        }

        long expectedVersion = newVersion - 1L;
        boolean ok = storage.conditionalUpdate(
                TABLE_NAME,
                keyOf(manifest.clusterId()),
                toAttributes(manifest),
                "version = :expected",
                Map.of(":expected", AttributeValue.builder().n(String.valueOf(expectedVersion)).build())
        );
        if (!ok) {
            log.warn("Optimistic lock conflict saving ClusterManifest clusterId={} expectedVersion={}",
                    manifest.clusterId(), expectedVersion);
        }
        return ok;
    }

    // -------------------------------------------------------------------------
    // Mapping helpers
    // -------------------------------------------------------------------------

    private static Map<String, AttributeValue> keyOf(int clusterId) {
        return Map.of("cluster_id", AttributeValue.builder().n(String.valueOf(clusterId)).build());
    }

    private static Map<String, AttributeValue> toAttributes(ClusterManifest m) {
        Map<String, AttributeValue> attrs = new HashMap<>();
        attrs.put("version", AttributeValue.builder().n(String.valueOf(m.version())).build());
        attrs.put("active_l0_slabs", AttributeValue.builder().l(
                m.activeL0Slabs().stream().map(DynamoDbManifestRepository::toSlabAttr).toList()).build());
        attrs.put("active_l1_slabs", AttributeValue.builder().l(
                m.activeL1Slabs().stream().map(DynamoDbManifestRepository::toSlabAttr).toList()).build());
        attrs.put("retired_slabs", AttributeValue.builder().l(
                m.retiredSlabs().stream().map(DynamoDbManifestRepository::toRetiredAttr).toList()).build());
        return attrs;
    }

    private static AttributeValue toSlabAttr(SlabPointer p) {
        return AttributeValue.builder().m(Map.of(
                "bucket", AttributeValue.builder().s(p.bucket()).build(),
                "key", AttributeValue.builder().s(p.key()).build(),
                "level", AttributeValue.builder().s(p.level().name()).build(),
                "min_ts", AttributeValue.builder().n(String.valueOf(p.minTimestampMs())).build(),
                "max_ts", AttributeValue.builder().n(String.valueOf(p.maxTimestampMs())).build(),
                "record_count", AttributeValue.builder().n(String.valueOf(p.recordCount())).build(),
                "vec_end_byte", AttributeValue.builder().n(String.valueOf(p.vecSectionEndByte())).build()
        )).build();
    }

    private static AttributeValue toRetiredAttr(RetiredSlab r) {
        return AttributeValue.builder().m(Map.of(
                "bucket", AttributeValue.builder().s(r.bucket()).build(),
                "key", AttributeValue.builder().s(r.key()).build(),
                "delete_after", AttributeValue.builder().n(String.valueOf(r.deleteAfterEpochMs())).build()
        )).build();
    }

    private static ClusterManifest fromItem(int clusterId, Map<String, AttributeValue> item) {
        long version = Long.parseLong(item.get("version").n());
        List<SlabPointer> l0 = parseSlabList(item.get("active_l0_slabs"));
        List<SlabPointer> l1 = parseSlabList(item.get("active_l1_slabs"));
        List<RetiredSlab> retired = parseRetiredList(item.get("retired_slabs"));
        return new ClusterManifest(clusterId, version, l0, l1, retired);
    }

    private static List<SlabPointer> parseSlabList(AttributeValue attr) {
        if (attr == null || !attr.hasL()) return List.of();
        List<SlabPointer> out = new ArrayList<>(attr.l().size());
        for (AttributeValue entry : attr.l()) {
            Map<String, AttributeValue> m = entry.m();
            out.add(new SlabPointer(
                    m.get("bucket").s(),
                    m.get("key").s(),
                    SlabLevel.valueOf(m.get("level").s()),
                    Long.parseLong(m.get("min_ts").n()),
                    Long.parseLong(m.get("max_ts").n()),
                    Integer.parseInt(m.get("record_count").n()),
                    Long.parseLong(m.get("vec_end_byte").n())
            ));
        }
        return List.copyOf(out);
    }

    private static List<RetiredSlab> parseRetiredList(AttributeValue attr) {
        if (attr == null || !attr.hasL()) return List.of();
        List<RetiredSlab> out = new ArrayList<>(attr.l().size());
        for (AttributeValue entry : attr.l()) {
            Map<String, AttributeValue> m = entry.m();
            out.add(new RetiredSlab(
                    m.get("bucket").s(),
                    m.get("key").s(),
                    Long.parseLong(m.get("delete_after").n())
            ));
        }
        return List.copyOf(out);
    }
}
