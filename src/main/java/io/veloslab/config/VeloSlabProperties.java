package io.veloslab.config;

import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

@ConfigurationProperties(prefix = "veloslab")
@EnableConfigurationProperties(VeloSlabProperties.class)
public class VeloSlabProperties {

    private AwsProps aws = new AwsProps();
    private StorageProps storage = new StorageProps();
    private LsmProps lsm = new LsmProps();
    private CacheProps cache = new CacheProps();
    private OnnxProps onnx = new OnnxProps();
    private LatencySimProps latencySim = new LatencySimProps();

    public AwsProps getAws() { return aws; }
    public void setAws(AwsProps aws) { this.aws = aws; }

    public StorageProps getStorage() { return storage; }
    public void setStorage(StorageProps storage) { this.storage = storage; }

    public LsmProps getLsm() { return lsm; }
    public void setLsm(LsmProps lsm) { this.lsm = lsm; }

    public CacheProps getCache() { return cache; }
    public void setCache(CacheProps cache) { this.cache = cache; }

    public OnnxProps getOnnx() { return onnx; }
    public void setOnnx(OnnxProps onnx) { this.onnx = onnx; }

    public LatencySimProps getLatencySim() { return latencySim; }
    public void setLatencySim(LatencySimProps latencySim) { this.latencySim = latencySim; }

    // -------------------------------------------------------------------------
    // Nested config classes
    // -------------------------------------------------------------------------

    public static class AwsProps {
        private String endpoint;
        private String region;
        private String accessKey;
        private String secretKey;

        public String getEndpoint() { return endpoint; }
        public void setEndpoint(String endpoint) { this.endpoint = endpoint; }

        public String getRegion() { return region; }
        public void setRegion(String region) { this.region = region; }

        public String getAccessKey() { return accessKey; }
        public void setAccessKey(String accessKey) { this.accessKey = accessKey; }

        public String getSecretKey() { return secretKey; }
        public void setSecretKey(String secretKey) { this.secretKey = secretKey; }
    }

    public static class StorageProps {
        private int shardCount;
        private String bucketPrefix;
        private String sqsQueueName;

        public int getShardCount() { return shardCount; }
        public void setShardCount(int shardCount) { this.shardCount = shardCount; }

        public String getBucketPrefix() { return bucketPrefix; }
        public void setBucketPrefix(String bucketPrefix) { this.bucketPrefix = bucketPrefix; }

        public String getSqsQueueName() { return sqsQueueName; }
        public void setSqsQueueName(String sqsQueueName) { this.sqsQueueName = sqsQueueName; }
    }

    public static class LsmProps {
        private int l0FlushThreshold;
        private long l0FlushSizeBytes;
        private int l0CompactThreshold;
        private long gcGraceMs;

        public int getL0FlushThreshold() { return l0FlushThreshold; }
        public void setL0FlushThreshold(int l0FlushThreshold) { this.l0FlushThreshold = l0FlushThreshold; }

        public long getL0FlushSizeBytes() { return l0FlushSizeBytes; }
        public void setL0FlushSizeBytes(long l0FlushSizeBytes) { this.l0FlushSizeBytes = l0FlushSizeBytes; }

        public int getL0CompactThreshold() { return l0CompactThreshold; }
        public void setL0CompactThreshold(int l0CompactThreshold) { this.l0CompactThreshold = l0CompactThreshold; }

        public long getGcGraceMs() { return gcGraceMs; }
        public void setGcGraceMs(long gcGraceMs) { this.gcGraceMs = gcGraceMs; }
    }

    public static class CacheProps {
        private long maxDirectBytes;

        public long getMaxDirectBytes() { return maxDirectBytes; }
        public void setMaxDirectBytes(long maxDirectBytes) { this.maxDirectBytes = maxDirectBytes; }
    }

    public static class OnnxProps {
        private String visionModelPath;
        private String textModelPath;
        private String tokenizerPath;

        public String getVisionModelPath() { return visionModelPath; }
        public void setVisionModelPath(String visionModelPath) { this.visionModelPath = visionModelPath; }

        public String getTextModelPath() { return textModelPath; }
        public void setTextModelPath(String textModelPath) { this.textModelPath = textModelPath; }

        public String getTokenizerPath() { return tokenizerPath; }
        public void setTokenizerPath(String tokenizerPath) { this.tokenizerPath = tokenizerPath; }
    }

    public static class LatencySimProps {
        private String mode;
        private long s3BaseMs;
        private long ddbBaseMs;
        private long bandwidthBytesPerSec;

        public String getMode() { return mode; }
        public void setMode(String mode) { this.mode = mode; }

        public long getS3BaseMs() { return s3BaseMs; }
        public void setS3BaseMs(long s3BaseMs) { this.s3BaseMs = s3BaseMs; }

        public long getDdbBaseMs() { return ddbBaseMs; }
        public void setDdbBaseMs(long ddbBaseMs) { this.ddbBaseMs = ddbBaseMs; }

        public long getBandwidthBytesPerSec() { return bandwidthBytesPerSec; }
        public void setBandwidthBytesPerSec(long bandwidthBytesPerSec) { this.bandwidthBytesPerSec = bandwidthBytesPerSec; }
    }
}
