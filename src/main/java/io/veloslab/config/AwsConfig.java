package io.veloslab.config;

import io.veloslab.config.VeloSlabProperties;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import software.amazon.awssdk.auth.credentials.AwsBasicCredentials;
import software.amazon.awssdk.auth.credentials.StaticCredentialsProvider;
import software.amazon.awssdk.http.SdkHttpClient;
import software.amazon.awssdk.http.apache.ApacheHttpClient;
import software.amazon.awssdk.regions.Region;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.S3Configuration;
import software.amazon.awssdk.services.sqs.SqsClient;

import java.net.URI;

@Configuration
public class AwsConfig {

    private final VeloSlabProperties props;

    public AwsConfig(VeloSlabProperties props) {
        this.props = props;
    }

    @Bean
    public SdkHttpClient sdkHttpClient() {
        return ApacheHttpClient.builder().build();
    }

    @Bean
    public S3Client s3Client() {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return S3Client.builder()
                .endpointOverride(URI.create(aws.getEndpoint()))
                .region(Region.of(aws.getRegion()))
                .credentialsProvider(StaticCredentialsProvider.create(
                        AwsBasicCredentials.create(key, secret)))
                .serviceConfiguration(S3Configuration.builder()
                        .pathStyleAccessEnabled(true)
                        .build())
                .build();
    }

    @Bean
    public DynamoDbClient dynamoDbClient() {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return DynamoDbClient.builder()
                .endpointOverride(URI.create(aws.getEndpoint()))
                .region(Region.of(aws.getRegion()))
                .credentialsProvider(StaticCredentialsProvider.create(
                        AwsBasicCredentials.create(key, secret)))
                .build();
    }

    @Bean
    public SqsClient sqsClient() {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return SqsClient.builder()
                .endpointOverride(URI.create(aws.getEndpoint()))
                .region(Region.of(aws.getRegion()))
                .credentialsProvider(StaticCredentialsProvider.create(
                        AwsBasicCredentials.create(key, secret)))
                .build();
    }
}
