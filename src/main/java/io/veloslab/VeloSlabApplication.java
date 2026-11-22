package io.veloslab;

import io.veloslab.config.VeloSlabProperties;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
@EnableScheduling
@EnableConfigurationProperties(VeloSlabProperties.class)
public class VeloSlabApplication {
    public static void main(String[] args) {
        SpringApplication.run(VeloSlabApplication.class, args);
    }
}
