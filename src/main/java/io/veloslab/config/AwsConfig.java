package io.veloslab.config;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import software.amazon.awssdk.auth.credentials.AwsBasicCredentials;
import software.amazon.awssdk.auth.credentials.StaticCredentialsProvider;
import software.amazon.awssdk.http.SdkHttpClient;
import software.amazon.awssdk.http.TlsTrustManagersProvider;
import software.amazon.awssdk.http.apache.ApacheHttpClient;
import software.amazon.awssdk.regions.Region;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.s3.S3Client;
import software.amazon.awssdk.services.s3.S3Configuration;
import software.amazon.awssdk.services.sqs.SqsClient;

import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;
import java.net.URI;
import java.security.cert.X509Certificate;

@Configuration
public class AwsConfig {

    private final VeloSlabProperties props;

    public AwsConfig(VeloSlabProperties props) {
        this.props = props;
    }

    /**
     * Trust manager for local emulator testing (accepts emulator's self-signed certs).
     */
    @Bean
    public SdkHttpClient sdkHttpClient() {
        TrustManager[] trustAllCerts = new TrustManager[]{
            new X509TrustManager() {
                public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
                public void checkClientTrusted(X509Certificate[] certs, String authType) {}
                public void checkServerTrusted(X509Certificate[] certs, String authType) {}
            }
        };
        TlsTrustManagersProvider trustManagersProvider = () -> trustAllCerts;

        return ApacheHttpClient.builder()
                .tlsTrustManagersProvider(trustManagersProvider)
                .build();
    }

    @Bean
    public S3Client s3Client(SdkHttpClient httpClient) {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return S3Client.builder()
                .httpClient(httpClient)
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
    public DynamoDbClient dynamoDbClient(SdkHttpClient httpClient) {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return DynamoDbClient.builder()
                .httpClient(httpClient)
                .endpointOverride(URI.create(aws.getEndpoint()))
                .region(Region.of(aws.getRegion()))
                .credentialsProvider(StaticCredentialsProvider.create(
                        AwsBasicCredentials.create(key, secret)))
                .build();
    }

    @Bean
    public SqsClient sqsClient(SdkHttpClient httpClient) {
        VeloSlabProperties.AwsProps aws = props.getAws();
        String key = aws.getAccessKey();
        String secret = aws.getSecretKey();
        return SqsClient.builder()
                .httpClient(httpClient)
                .endpointOverride(URI.create(aws.getEndpoint()))
                .region(Region.of(aws.getRegion()))
                .credentialsProvider(StaticCredentialsProvider.create(
                        AwsBasicCredentials.create(key, secret)))
                .build();
    }
}
