package io.veloslab.storage;

import io.veloslab.config.VeloSlabProperties;
import org.springframework.stereotype.Component;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;
import software.amazon.awssdk.services.sqs.model.Message;

import java.util.List;
import java.util.Map;

@Component
public class LatencyInjectedStorageAdapter implements StorageAdapter {

    private final DirectStorageAdapter delegate;
    private final VeloSlabProperties props;
    private final String mode;

    public LatencyInjectedStorageAdapter(DirectStorageAdapter delegate, VeloSlabProperties props) {
        this.delegate = delegate;
        this.props = props;
        this.mode = props.getLatencySim().getMode();
    }

    private void injectLatency(long bytes) {
        if (!"CLOUD_WAN".equals(mode)) return;
        long s3Ms = props.getLatencySim().getS3BaseMs()
                + (bytes * 1000L / props.getLatencySim().getBandwidthBytesPerSec())
                + (long)(Math.random() * 10); // jitter up to 10ms
        try { Thread.sleep(s3Ms); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    private void injectDdbLatency() {
        if (!"CLOUD_WAN".equals(mode)) return;
        long ddbMs = props.getLatencySim().getDdbBaseMs()
                + (long)(Math.random() * 5);
        try { Thread.sleep(ddbMs); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    // ---- S3 ----

    @Override
    public void putObject(String bucket, String key, byte[] data) {
        injectLatency(data.length);
        delegate.putObject(bucket, key, data);
    }

    @Override
    public byte[] getObject(String bucket, String key) {
        // Inject with 0 bytes before the call; actual bytes unknown upfront
        injectLatency(0);
        byte[] result = delegate.getObject(bucket, key);
        // Apply network latency for the downloaded data size
        injectLatency(result.length);
        return result;
    }

    @Override
    public byte[] getObjectRange(String bucket, String key, long start, long end) {
        long estimatedBytes = end - start + 1;
        injectLatency(estimatedBytes);
        return delegate.getObjectRange(bucket, key, start, end);
    }

    @Override
    public void deleteObject(String bucket, String key) {
        injectLatency(0);
        delegate.deleteObject(bucket, key);
    }

    // ---- DynamoDB ----

    @Override
    public void putItem(String tableName, Map<String, AttributeValue> item) {
        injectDdbLatency();
        delegate.putItem(tableName, item);
    }

    @Override
    public Map<String, AttributeValue> getItem(String tableName, Map<String, AttributeValue> key) {
        injectDdbLatency();
        return delegate.getItem(tableName, key);
    }

    @Override
    public List<Map<String, AttributeValue>> query(String tableName, String keyConditionExpression,
                                                    Map<String, AttributeValue> expressionValues) {
        injectDdbLatency();
        return delegate.query(tableName, keyConditionExpression, expressionValues);
    }

    @Override
    public boolean conditionalUpdate(String tableName,
                                      Map<String, AttributeValue> key,
                                      Map<String, AttributeValue> updates,
                                      String conditionExpression,
                                      Map<String, AttributeValue> conditionValues) {
        injectDdbLatency();
        return delegate.conditionalUpdate(tableName, key, updates, conditionExpression, conditionValues);
    }

    @Override
    public void batchWriteItems(String tableName, List<Map<String, AttributeValue>> items) {
        injectDdbLatency();
        delegate.batchWriteItems(tableName, items);
    }

    @Override
    public void deleteItem(String tableName, Map<String, AttributeValue> key) {
        injectDdbLatency();
        delegate.deleteItem(tableName, key);
    }

    // ---- SQS ----

    @Override
    public void sendMessage(String queueUrl, String messageBody) {
        injectDdbLatency();
        delegate.sendMessage(queueUrl, messageBody);
    }

    @Override
    public List<Message> receiveMessages(String queueUrl, int maxMessages) {
        injectDdbLatency();
        return delegate.receiveMessages(queueUrl, maxMessages);
    }

    @Override
    public void deleteMessage(String queueUrl, String receiptHandle) {
        injectDdbLatency();
        delegate.deleteMessage(queueUrl, receiptHandle);
    }

    @Override
    public String getQueueUrl(String queueName) {
        injectDdbLatency();
        return delegate.getQueueUrl(queueName);
    }

    // ---- Telemetry (forwarded to delegate) ----

    @Override
    public long bytesTransferred() {
        return delegate.bytesTransferred();
    }

    @Override
    public long apiCallCount() {
        return delegate.apiCallCount();
    }

    @Override
    public void resetMetrics() {
        delegate.resetMetrics();
    }
}
