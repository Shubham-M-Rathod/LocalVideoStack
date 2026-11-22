package io.veloslab.repository;

import io.veloslab.model.CalibrationData;
import io.veloslab.storage.StorageAdapter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Repository;
import software.amazon.awssdk.core.SdkBytes;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/**
 * Repository for persisting and loading global IVF centroids and SQ8 calibration
 * data from the DynamoDB {@code GlobalCalibration} singleton table.
 */
@Repository
public class CalibrationRepository {

    private static final Logger log = LoggerFactory.getLogger(CalibrationRepository.class);
    private static final String TABLE_NAME = "GlobalCalibration";
    private static final String MODEL_ID = "mobileclip2-s0";
    private static final int DIM = 512;

    private final StorageAdapter storage;

    public CalibrationRepository(StorageAdapter storage) {
        this.storage = storage;
    }

    /**
     * Load the calibration data for MobileCLIP2-S0 from DynamoDB.
     */
    public Optional<CalibrationData> load() {
        try {
            Map<String, AttributeValue> key = Map.of(
                    "model_id", AttributeValue.builder().s(MODEL_ID).build()
            );
            Map<String, AttributeValue> item = storage.getItem(TABLE_NAME, key);
            if (item == null || item.isEmpty()) {
                log.info("No calibration record found in DynamoDB for model '{}'", MODEL_ID);
                return Optional.empty();
            }

            int kClusters = Integer.parseInt(item.get("k_clusters").n());
            long calibratedAt = Long.parseLong(item.get("calibrated_at").n());

            // Centroids blob: kClusters * DIM * 4 bytes
            byte[] centroidsBytes = item.get("centroids_blob").b().asByteArray();
            float[][] centroids = new float[kClusters][DIM];
            ByteBuffer cb = ByteBuffer.wrap(centroidsBytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int k = 0; k < kClusters; k++) {
                for (int d = 0; d < DIM; d++) {
                    centroids[k][d] = cb.getFloat();
                }
            }

            // Scale blob: DIM * 4 bytes
            byte[] scaleBytes = item.get("sq8_scale_blob").b().asByteArray();
            float[] scale = new float[DIM];
            ByteBuffer sb = ByteBuffer.wrap(scaleBytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int d = 0; d < DIM; d++) {
                scale[d] = sb.getFloat();
            }

            // Offset blob: DIM * 4 bytes
            byte[] offsetBytes = item.get("sq8_offset_blob").b().asByteArray();
            float[] offset = new float[DIM];
            ByteBuffer ob = ByteBuffer.wrap(offsetBytes).order(ByteOrder.LITTLE_ENDIAN);
            for (int d = 0; d < DIM; d++) {
                offset[d] = ob.getFloat();
            }

            log.info("Successfully loaded calibration: {} clusters, calibrated at {}", kClusters, calibratedAt);
            return Optional.of(new CalibrationData(kClusters, centroids, scale, offset, calibratedAt));
        } catch (Exception e) {
            log.warn("Failed to load calibration from DynamoDB: {}", e.getMessage());
            return Optional.empty();
        }
    }

    /**
     * Save the calibration data to DynamoDB.
     */
    public void save(CalibrationData cal) {
        int kClusters = cal.kClusters();
        int dim = cal.sq8Scale().length;

        // Centroids buffer
        ByteBuffer cb = ByteBuffer.allocate(kClusters * dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int k = 0; k < kClusters; k++) {
            for (int d = 0; d < dim; d++) {
                cb.putFloat(cal.centroids()[k][d]);
            }
        }

        // Scale buffer
        ByteBuffer sb = ByteBuffer.allocate(dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int d = 0; d < dim; d++) {
            sb.putFloat(cal.sq8Scale()[d]);
        }

        // Offset buffer
        ByteBuffer ob = ByteBuffer.allocate(dim * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int d = 0; d < dim; d++) {
            ob.putFloat(cal.sq8Offset()[d]);
        }

        Map<String, AttributeValue> item = new HashMap<>();
        item.put("model_id", AttributeValue.builder().s(MODEL_ID).build());
        item.put("k_clusters", AttributeValue.builder().n(String.valueOf(kClusters)).build());
        item.put("calibrated_at", AttributeValue.builder().n(String.valueOf(cal.calibratedAt())).build());
        item.put("centroids_blob", AttributeValue.builder().b(SdkBytes.fromByteArray(cb.array())).build());
        item.put("sq8_scale_blob", AttributeValue.builder().b(SdkBytes.fromByteArray(sb.array())).build());
        item.put("sq8_offset_blob", AttributeValue.builder().b(SdkBytes.fromByteArray(ob.array())).build());

        storage.putItem(TABLE_NAME, item);
        log.info("Saved calibration to DynamoDB for model '{}' ({} clusters)", MODEL_ID, kClusters);
    }
}
