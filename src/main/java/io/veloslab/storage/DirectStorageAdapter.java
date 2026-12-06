package io.veloslab.storage;

import org.springframework.context.annotation.Primary;
import org.springframework.stereotype.Component;
import software.amazon.awssdk.core.ResponseInputStream;
import software.amazon.awssdk.core.sync.RequestBody;
import software.amazon.awssdk.core.sync.ResponseTransformer;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.dynamodb.model.*;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.model.*;
import software.amazon.awssdk.services.sqs.SqsClient;
import software.amazon.awssdk.services.sqs.model.*;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;

@Component
@Primary
public class DirectStorageAdapter implements StorageAdapter {

    private final S3Client s3Client;
    private final DynamoDbClient dynamoDbClient;
    private final SqsClient sqsClient;

    private final AtomicLong bytesTransferred = new AtomicLong(0);
    private final AtomicLong apiCallCount = new AtomicLong(0);

    public DirectStorageAdapter(S3Client s3Client, DynamoDbClient dynamoDbClient, SqsClient sqsClient) {
        this.s3Client = s3Client;
        this.dynamoDbClient = dynamoDbClient;
        this.sqsClient = sqsClient;
    }

    // ---- S3 ----

    @Override
    public void putObject(String bucket, String key, byte[] data) {
        apiCallCount.incrementAndGet();
        s3Client.putObject(
                PutObjectRequest.builder().bucket(bucket).key(key).build(),
                RequestBody.fromBytes(data)
        );
        bytesTransferred.addAndGet(data.length);
    }

    @Override
    public byte[] getObject(String bucket, String key) {
        apiCallCount.incrementAndGet();
        byte[] data = s3Client.getObjectAsBytes(
                GetObjectRequest.builder().bucket(bucket).key(key).build()
        ).asByteArray();
        bytesTransferred.addAndGet(data.length);
        return data;
    }

    @Override
    public byte[] getObjectRange(String bucket, String key, long start, long end) {
        apiCallCount.incrementAndGet();
        GetObjectRequest request = GetObjectRequest.builder()
                .bucket(bucket)
                .key(key)
                .range("bytes=" + start + "-" + end)
                .build();
        try (ResponseInputStream<GetObjectResponse> response = s3Client.getObject(request)) {
            byte[] data = response.readAllBytes();
            bytesTransferred.addAndGet(data.length);
            return data;
        } catch (IOException e) {
            throw new RuntimeException("Failed to read object range from S3", e);
        }
    }

    @Override
    public void deleteObject(String bucket, String key) {
        apiCallCount.incrementAndGet();
        s3Client.deleteObject(DeleteObjectRequest.builder().bucket(bucket).key(key).build());
    }

    // ---- DynamoDB ----

    @Override
    public void putItem(String tableName, Map<String, AttributeValue> item) {
        apiCallCount.incrementAndGet();
        dynamoDbClient.putItem(PutItemRequest.builder()
                .tableName(tableName)
                .item(item)
                .build());
    }

    @Override
    public Map<String, AttributeValue> getItem(String tableName, Map<String, AttributeValue> key) {
        apiCallCount.incrementAndGet();
        GetItemResponse response = dynamoDbClient.getItem(GetItemRequest.builder()
                .tableName(tableName)
                .key(key)
                .build());
        return response.item();
    }

    @Override
    public List<Map<String, AttributeValue>> query(String tableName, String keyConditionExpression,
                                                    Map<String, AttributeValue> expressionValues) {
        apiCallCount.incrementAndGet();
        QueryResponse response = dynamoDbClient.query(QueryRequest.builder()
                .tableName(tableName)
                .keyConditionExpression(keyConditionExpression)
                .expressionAttributeValues(expressionValues)
                .build());
        return response.items();
    }

    @Override
    public boolean conditionalUpdate(String tableName,
                                      Map<String, AttributeValue> key,
                                      Map<String, AttributeValue> updates,
                                      String conditionExpression,
                                      Map<String, AttributeValue> conditionValues) {
        apiCallCount.incrementAndGet();

        Map<String, String> exprNames = new java.util.HashMap<>();
        Map<String, AttributeValue> exprValues = new java.util.HashMap<>();
        if (conditionValues != null) {
            exprValues.putAll(conditionValues);
        }

        StringBuilder setExpr = new StringBuilder("SET ");
        int idx = 0;
        for (Map.Entry<String, AttributeValue> entry : updates.entrySet()) {
            if (idx > 0) setExpr.append(", ");
            String nameKey = "#attr" + idx;
            String valKey = ":upd" + idx;
            exprNames.put(nameKey, entry.getKey());
            exprValues.put(valKey, entry.getValue());
            setExpr.append(nameKey).append(" = ").append(valKey);
            idx++;
        }

        try {
            dynamoDbClient.updateItem(UpdateItemRequest.builder()
                    .tableName(tableName)
                    .key(key)
                    .updateExpression(setExpr.toString())
                    .expressionAttributeNames(exprNames)
                    .expressionAttributeValues(exprValues)
                    .conditionExpression(conditionExpression)
                    .build());
            return true;
        } catch (ConditionalCheckFailedException e) {
            return false;
        }
    }

    @Override
    public void batchWriteItems(String tableName, List<Map<String, AttributeValue>> items) {
        apiCallCount.incrementAndGet();
        List<WriteRequest> writeRequests = items.stream()
                .map(item -> WriteRequest.builder()
                        .putRequest(PutRequest.builder().item(item).build())
                        .build())
                .collect(Collectors.toList());

        dynamoDbClient.batchWriteItem(BatchWriteItemRequest.builder()
                .requestItems(Map.of(tableName, writeRequests))
                .build());
    }

    @Override
    public void deleteItem(String tableName, Map<String, AttributeValue> key) {
        apiCallCount.incrementAndGet();
        dynamoDbClient.deleteItem(DeleteItemRequest.builder()
                .tableName(tableName)
                .key(key)
                .build());
    }

    // ---- SQS ----

    @Override
    public void sendMessage(String queueUrl, String messageBody) {
        apiCallCount.incrementAndGet();
        sqsClient.sendMessage(SendMessageRequest.builder()
                .queueUrl(queueUrl)
                .messageBody(messageBody)
                .build());
    }

    @Override
    public List<software.amazon.awssdk.services.sqs.model.Message> receiveMessages(String queueUrl, int maxMessages) {
        apiCallCount.incrementAndGet();
        ReceiveMessageResponse response = sqsClient.receiveMessage(ReceiveMessageRequest.builder()
                .queueUrl(queueUrl)
                .maxNumberOfMessages(maxMessages)
                .build());
        return response.messages();
    }

    @Override
    public void deleteMessage(String queueUrl, String receiptHandle) {
        apiCallCount.incrementAndGet();
        sqsClient.deleteMessage(DeleteMessageRequest.builder()
                .queueUrl(queueUrl)
                .receiptHandle(receiptHandle)
                .build());
    }

    @Override
    public String getQueueUrl(String queueName) {
        apiCallCount.incrementAndGet();
        GetQueueUrlResponse response = sqsClient.getQueueUrl(GetQueueUrlRequest.builder()
                .queueName(queueName)
                .build());
        return response.queueUrl();
    }

    // ---- Telemetry ----

    @Override
    public long bytesTransferred() {
        return bytesTransferred.get();
    }

    @Override
    public long apiCallCount() {
        return apiCallCount.get();
    }

    @Override
    public void resetMetrics() {
        bytesTransferred.set(0);
        apiCallCount.set(0);
    }
}
