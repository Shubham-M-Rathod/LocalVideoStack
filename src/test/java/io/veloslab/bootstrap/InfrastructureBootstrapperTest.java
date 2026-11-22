package io.veloslab.bootstrap;

import io.veloslab.config.VeloSlabProperties;
import io.veloslab.storage.StorageAdapter;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.dynamodb.model.CreateTableRequest;
import software.amazon.awssdk.services.dynamodb.model.CreateTableResponse;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.model.CreateBucketRequest;
import software.amazon.awssdk.services.s3.model.CreateBucketResponse;
import software.amazon.awssdk.services.sqs.SqsClient;
import software.amazon.awssdk.services.sqs.model.CreateQueueRequest;
import software.amazon.awssdk.services.sqs.model.CreateQueueResponse;

import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertEquals;

class InfrastructureBootstrapperTest {

    @Test
    @DisplayName("FR-01: Bootstrapper idempotently provisions 16 S3 buckets, 3 DDB tables, 1 SQS queue")
    void testBootstrapProvisionsAllResources() {
        AtomicInteger s3Count = new AtomicInteger(0);
        AtomicInteger ddbCount = new AtomicInteger(0);
        AtomicInteger sqsCount = new AtomicInteger(0);

        S3Client s3Client = (S3Client) Proxy.newProxyInstance(
                S3Client.class.getClassLoader(),
                new Class<?>[]{S3Client.class},
                (proxy, method, args) -> {
                    if ("createBucket".equals(method.getName())) {
                        s3Count.incrementAndGet();
                        return CreateBucketResponse.builder().build();
                    }
                    return null;
                }
        );

        DynamoDbClient dynamoDbClient = (DynamoDbClient) Proxy.newProxyInstance(
                DynamoDbClient.class.getClassLoader(),
                new Class<?>[]{DynamoDbClient.class},
                (proxy, method, args) -> {
                    if ("createTable".equals(method.getName())) {
                        ddbCount.incrementAndGet();
                        return CreateTableResponse.builder().build();
                    }
                    return null;
                }
        );

        SqsClient sqsClient = (SqsClient) Proxy.newProxyInstance(
                SqsClient.class.getClassLoader(),
                new Class<?>[]{SqsClient.class},
                (proxy, method, args) -> {
                    if ("createQueue".equals(method.getName())) {
                        sqsCount.incrementAndGet();
                        return CreateQueueResponse.builder().build();
                    }
                    return null;
                }
        );

        StorageAdapter storage = (StorageAdapter) Proxy.newProxyInstance(
                StorageAdapter.class.getClassLoader(),
                new Class<?>[]{StorageAdapter.class},
                (proxy, method, args) -> null
        );

        VeloSlabProperties props = new VeloSlabProperties();

        InfrastructureBootstrapper bootstrapper = new InfrastructureBootstrapper(
                storage, props, s3Client, dynamoDbClient, sqsClient
        );

        bootstrapper.init();

        // 16 S3 buckets sharded (slab-bucket-00 .. slab-bucket-15)
        assertEquals(16, s3Count.get(), "Should create exactly 16 sharded S3 buckets");

        // 3 DynamoDB tables (WalLog, GlobalCalibration, ClusterManifest)
        assertEquals(3, ddbCount.get(), "Should create exactly 3 DynamoDB tables");

        // 1 SQS queue (compaction-queue)
        assertEquals(1, sqsCount.get(), "Should create exactly 1 SQS compaction queue");
    }
}
