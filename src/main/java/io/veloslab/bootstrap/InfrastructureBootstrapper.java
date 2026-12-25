package io.veloslab.bootstrap;

import io.veloslab.config.VeloSlabProperties;
import io.veloslab.storage.StorageAdapter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.dynamodb.model.*;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.model.BucketAlreadyExistsException;
import software.amazon.awssdk.services.s3.model.BucketAlreadyOwnedByYouException;
import software.amazon.awssdk.services.sqs.SqsClient;
import software.amazon.awssdk.services.sqs.model.QueueNameExistsException;

@Component
public class InfrastructureBootstrapper {

    private static final Logger log = LoggerFactory.getLogger(InfrastructureBootstrapper.class);

    private final StorageAdapter storage;
    private final VeloSlabProperties props;
    private final S3Client s3Client;
    private final DynamoDbClient dynamoDbClient;
    private final SqsClient sqsClient;

    public InfrastructureBootstrapper(StorageAdapter storage,
                                       VeloSlabProperties props,
                                       S3Client s3Client,
                                       DynamoDbClient dynamoDbClient,
                                       SqsClient sqsClient) {
        this.storage = storage;
        this.props = props;
        this.s3Client = s3Client;
        this.dynamoDbClient = dynamoDbClient;
        this.sqsClient = sqsClient;
    }

    @EventListener(ApplicationReadyEvent.class)
    public void onApplicationReady() {
        init();
    }

    public void init() {
        log.info("==================================================================");
        log.info(">>> [VeloSlab] Starting InfrastructureBootstrapper against endpoint: {}", props.getAws().getEndpoint());
        log.info("==================================================================");
        createS3Buckets();
        createDynamoDbTables();
        createSqsQueues();
        log.info(">>> [VeloSlab] Infrastructure bootstrap complete!");
    }

    private void createS3Buckets() {
        for (int i = 0; i < 16; i++) {
            String bucketName = String.format("slab-bucket-%02d", i);
            try {
                s3Client.createBucket(r -> r.bucket(bucketName));
                log.info("Created S3 bucket: {}", bucketName);
            } catch (BucketAlreadyExistsException e) {
                log.debug("S3 bucket already exists (global): {}", bucketName);
            } catch (BucketAlreadyOwnedByYouException e) {
                log.debug("S3 bucket already owned: {}", bucketName);
            } catch (Exception e) {
                log.error("Failed to connect/create S3 bucket {}: {}", bucketName, e.getMessage(), e);
            }
        }
    }

    private void createDynamoDbTables() {
        // WalLog: PK cluster_id (N), SK seq_id (S)
        createTable(
                CreateTableRequest.builder()
                        .tableName("WalLog")
                        .billingMode(BillingMode.PAY_PER_REQUEST)
                        .attributeDefinitions(
                                AttributeDefinition.builder().attributeName("cluster_id").attributeType(ScalarAttributeType.N).build(),
                                AttributeDefinition.builder().attributeName("seq_id").attributeType(ScalarAttributeType.S).build()
                        )
                        .keySchema(
                                KeySchemaElement.builder().attributeName("cluster_id").keyType(KeyType.HASH).build(),
                                KeySchemaElement.builder().attributeName("seq_id").keyType(KeyType.RANGE).build()
                        )
                        .build()
        );

        // GlobalCalibration: PK model_id (S)
        createTable(
                CreateTableRequest.builder()
                        .tableName("GlobalCalibration")
                        .billingMode(BillingMode.PAY_PER_REQUEST)
                        .attributeDefinitions(
                                AttributeDefinition.builder().attributeName("model_id").attributeType(ScalarAttributeType.S).build()
                        )
                        .keySchema(
                                KeySchemaElement.builder().attributeName("model_id").keyType(KeyType.HASH).build()
                        )
                        .build()
        );

        // ClusterManifest: PK cluster_id (N)
        createTable(
                CreateTableRequest.builder()
                        .tableName("ClusterManifest")
                        .billingMode(BillingMode.PAY_PER_REQUEST)
                        .attributeDefinitions(
                                AttributeDefinition.builder().attributeName("cluster_id").attributeType(ScalarAttributeType.N).build()
                        )
                        .keySchema(
                                KeySchemaElement.builder().attributeName("cluster_id").keyType(KeyType.HASH).build()
                        )
                        .build()
        );

        // VideoTranscripts: PK video_uri (S), SK start_ms (N)
        createTable(
                CreateTableRequest.builder()
                        .tableName("VideoTranscripts")
                        .billingMode(BillingMode.PAY_PER_REQUEST)
                        .attributeDefinitions(
                                AttributeDefinition.builder().attributeName("video_uri").attributeType(ScalarAttributeType.S).build(),
                                AttributeDefinition.builder().attributeName("start_ms").attributeType(ScalarAttributeType.N).build()
                        )
                        .keySchema(
                                KeySchemaElement.builder().attributeName("video_uri").keyType(KeyType.HASH).build(),
                                KeySchemaElement.builder().attributeName("start_ms").keyType(KeyType.RANGE).build()
                        )
                        .build()
        );
    }

    private void createTable(CreateTableRequest request) {
        try {
            dynamoDbClient.createTable(request);
            log.info("Created DynamoDB table: {}", request.tableName());
        } catch (ResourceInUseException e) {
            log.debug("DynamoDB table already exists: {}", request.tableName());
        } catch (Exception e) {
            log.error("Failed to connect/create DynamoDB table {}: {}", request.tableName(), e.getMessage());
        }
    }

    private void createSqsQueues() {
        try {
            sqsClient.createQueue(r -> r.queueName("compaction-queue"));
            log.info("Created SQS queue: compaction-queue");
        } catch (QueueNameExistsException e) {
            log.debug("SQS queue already exists: compaction-queue");
        } catch (Exception e) {
            log.error("Failed to connect/create SQS queue compaction-queue: {}", e.getMessage());
        }
    }
}
