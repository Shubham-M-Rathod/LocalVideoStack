package io.veloslab.quantization;

import io.veloslab.model.CalibrationData;
import org.junit.jupiter.api.Test;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import static org.junit.jupiter.api.Assertions.*;

class Sq8QuantizerTest {

    @Test
    void quantizeDequantizeRoundTrip() {
        // Build minimal calibration
        int dims = 512;
        float[] scale = new float[dims];
        float[] offset = new float[dims];
        java.util.Arrays.fill(scale, 1.0f / 127.0f);
        java.util.Arrays.fill(offset, 0.0f);
        float[][] centroids = new float[1][dims]; // 1 cluster
        CalibrationData cal = new CalibrationData(1, centroids, scale, offset, System.currentTimeMillis());

        Sq8Quantizer quantizer = new Sq8Quantizer(null, null);
        quantizer.loadCalibration(cal);

        float[] original = new float[dims];
        Random rng = new Random(42);
        for (int i = 0; i < dims; i++) original[i] = (float) (rng.nextDouble() * 0.5 - 0.25);

        byte[] q = quantizer.quantize(original);
        float[] recovered = quantizer.dequantize(q);

        // Check dimensions
        assertEquals(dims, q.length);
        assertEquals(dims, recovered.length);
        
        // Max error should be < scale (1/127 ≈ 0.008)
        for (int i = 0; i < dims; i++) {
            float err = Math.abs(original[i] - recovered[i]);
            assertTrue(err < 0.02f, "Error too large at dim " + i + ": " + err);
        }
    }

    @Test
    void calibrateProducesValidOutput() {
        Sq8Quantizer quantizer = new Sq8Quantizer(null, null);
        List<float[]> samples = new ArrayList<>();
        Random rng = new Random(0);
        for (int i = 0; i < 2000; i++) {
            float[] v = new float[512];
            for (int d = 0; d < 512; d++) v[d] = (float) rng.nextGaussian();
            // L2 normalize
            float norm = 0; for (float x : v) norm += x*x; norm = (float)Math.sqrt(norm);
            for (int d = 0; d < 512; d++) v[d] /= norm;
            samples.add(v);
        }
        CalibrationData cal = quantizer.calibrate(samples, 64);
        assertEquals(64, cal.kClusters());
        assertEquals(512, cal.sq8Scale().length);
        assertEquals(512, cal.sq8Offset().length);
    }
}
