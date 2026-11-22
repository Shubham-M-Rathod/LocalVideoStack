package io.veloslab.storage;

import java.util.List;
import java.util.Map;

public interface StorageAdapter {
    // S3
    void putObject(String bucket, String key, byte[] data);
    byte[] getObject(String bucket, String key);
    byte[] getObjectRange(String bucket, String key, long start, long end);
    void deleteObject(String bucket, String key);

    // DynamoDB
    void putItem(String tableName, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> item);
    Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> getItem(String tableName, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> key);
    List<Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue>> query(String tableName, String keyConditionExpression, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> expressionValues);
    boolean conditionalUpdate(String tableName, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> key, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> updates, String conditionExpression, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> conditionValues);
    void batchWriteItems(String tableName, List<Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue>> items);
    void deleteItem(String tableName, Map<String, software.amazon.awssdk.services.dynamodb.model.AttributeValue> key);

    // SQS
    void sendMessage(String queueUrl, String messageBody);
    List<software.amazon.awssdk.services.sqs.model.Message> receiveMessages(String queueUrl, int maxMessages);
    void deleteMessage(String queueUrl, String receiptHandle);
    String getQueueUrl(String queueName);

    // Telemetry
    long bytesTransferred();
    long apiCallCount();
    void resetMetrics();
}
