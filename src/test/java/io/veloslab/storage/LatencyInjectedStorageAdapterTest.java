package io.veloslab.storage;

import io.veloslab.config.VeloSlabProperties;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.*;

class LatencyInjectedStorageAdapterTest {

    @Test
    @DisplayName("FR-07: In mode OFF, latency simulation introduces zero sleep delay")
    void modeOffExecutesWithoutDelay() {
        AtomicBoolean called = new AtomicBoolean(false);
        DirectStorageAdapter fakeDelegate = new DirectStorageAdapter(null, null, null) {
            @Override
            public void putObject(String bucket, String key, byte[] data) {
                called.set(true);
            }
        };

        VeloSlabProperties props = new VeloSlabProperties();
        props.getLatencySim().setMode("OFF");

        LatencyInjectedStorageAdapter adapter = new LatencyInjectedStorageAdapter(fakeDelegate, props);

        long start = System.currentTimeMillis();
        adapter.putObject("test-bucket", "test-key", new byte[1024]);
        long elapsed = System.currentTimeMillis() - start;

        assertTrue(called.get(), "Delegate putObject should be called");
        assertTrue(elapsed < 100, "Mode OFF should not inject noticeable delay: " + elapsed + " ms");
    }

    @Test
    @DisplayName("FR-07: In mode CLOUD_WAN, S3 delay accounts for RTT and transfer size")
    void modeCloudWanInjectsLatency() {
        AtomicBoolean called = new AtomicBoolean(false);
        DirectStorageAdapter fakeDelegate = new DirectStorageAdapter(null, null, null) {
            @Override
            public void putObject(String bucket, String key, byte[] data) {
                called.set(true);
            }
        };

        VeloSlabProperties props = new VeloSlabProperties();
        props.getLatencySim().setMode("CLOUD_WAN");
        props.getLatencySim().setS3BaseMs(25);
        props.getLatencySim().setBandwidthBytesPerSec(104857600); // 100 MB/s

        LatencyInjectedStorageAdapter adapter = new LatencyInjectedStorageAdapter(fakeDelegate, props);

        long start = System.currentTimeMillis();
        adapter.putObject("test-bucket", "test-key", new byte[1024]);
        long elapsed = System.currentTimeMillis() - start;

        assertTrue(called.get(), "Delegate putObject should be called");
        assertTrue(elapsed >= 20, "CLOUD_WAN should inject at least base latency (expected >= 20ms, got: " + elapsed + "ms)");
    }
}
