package io.veloslab;

import io.veloslab.bootstrap.InfrastructureBootstrapper;
import io.veloslab.cache.OffHeapSlabCache;
import io.veloslab.config.AwsConfig;
import io.veloslab.config.VeloSlabProperties;
import io.veloslab.embedding.EmbeddingEngine;
import io.veloslab.quantization.SimdReranker;
import io.veloslab.quantization.Sq8Quantizer;
import io.veloslab.repository.CalibrationRepository;
import io.veloslab.slab.SlabSerializer;
import io.veloslab.storage.DirectStorageAdapter;
import io.veloslab.storage.LatencyInjectedStorageAdapter;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Import;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
@EnableScheduling
@EnableConfigurationProperties(VeloSlabProperties.class)
@Import({
    AwsConfig.class,
    DirectStorageAdapter.class,
    LatencyInjectedStorageAdapter.class,
    OffHeapSlabCache.class,
    EmbeddingEngine.class,
    Sq8Quantizer.class,
    CalibrationRepository.class,
    SlabSerializer.class,
    SimdReranker.class,
    InfrastructureBootstrapper.class
})
public class VeloSlabApplication {
    public static void main(String[] args) {
        System.setProperty("spring.classformat.ignore", "true");
        SpringApplication.run(VeloSlabApplication.class, args);
    }
}
