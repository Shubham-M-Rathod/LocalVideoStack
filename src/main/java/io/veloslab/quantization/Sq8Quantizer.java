package io.veloslab.quantization;

import io.veloslab.config.VeloSlabProperties;
import io.veloslab.model.CalibrationData;
import io.veloslab.repository.CalibrationRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.context.annotation.Lazy;
import org.springframework.stereotype.Component;

import jakarta.annotation.PostConstruct;
import java.util.*;

/**
 * Scalar 8-bit (SQ8) quantizer.
 *
 * <p>Converts 512-dim float embeddings to signed bytes using per-dimension
 * affine scale/offset calibrated on a representative sample of vectors.
 * Also runs K-means to assign cluster IDs used for bucket sharding.
 *
 * <p>Thread-safety: scale/offset/centroids are written via volatile fields
 * and updated atomically by {@link #loadCalibration}.
 */
@Component
public class Sq8Quantizer {

    private static final Logger log = LoggerFactory.getLogger(Sq8Quantizer.class);

    private static final int DIM = 512;

    private volatile float[] scale;       // [DIM]
    private volatile float[] offset;      // [DIM]
    private volatile float[][] centroids; // [K][DIM]

    private final VeloSlabProperties props;
    private final CalibrationRepository calibrationRepo;

    public Sq8Quantizer(VeloSlabProperties props,
                        @Lazy CalibrationRepository calibrationRepo) {
        this.props           = props;
        this.calibrationRepo = calibrationRepo;
    }

    @PostConstruct
    public void init() {
        try {
            Optional<CalibrationData> cal = calibrationRepo.load();
            if (cal.isPresent()) {
                loadCalibration(cal.get());
                log.info("Sq8Quantizer: calibration loaded ({} centroids)", centroids != null ? centroids.length : 0);
            } else {
                log.warn("Sq8Quantizer: no calibration data found – quantization unavailable until calibrate() is called");
            }
        } catch (Exception e) {
            log.error("Sq8Quantizer: failed to load calibration – {}", e.getMessage(), e);
        }
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /** Replace live calibration from a {@link CalibrationData} record. */
    public void loadCalibration(CalibrationData cal) {
        this.scale     = cal.sq8Scale();
        this.offset    = cal.sq8Offset();
        this.centroids = cal.centroids();
    }

    /**
     * Quantize a 512-dim float vector to signed bytes using per-dimension affine mapping.
     *
     * @throws IllegalStateException if calibration has not been loaded yet
     */
    public byte[] quantize(float[] vector) {
        float[] s = scale;
        float[] o = offset;
        if (s == null || o == null) {
            throw new IllegalStateException("Calibration not loaded");
        }
        byte[] out = new byte[DIM];
        for (int d = 0; d < DIM; d++) {
            float q = Math.round((vector[d] - o[d]) / s[d]);
            q = Math.max(-128f, Math.min(127f, q));
            out[d] = (byte) (int) q;
        }
        return out;
    }

    /**
     * Dequantize signed bytes back to float using per-dimension affine mapping.
     * {@code f[d] = sq8[d] * scale[d] + offset[d]}
     */
    public float[] dequantize(byte[] sq8) {
        float[] s = scale;
        float[] o = offset;
        if (s == null || o == null) {
            throw new IllegalStateException("Calibration not loaded");
        }
        float[] out = new float[DIM];
        for (int d = 0; d < DIM; d++) {
            out[d] = sq8[d] * s[d] + o[d];
        }
        return out;
    }

    /**
     * Return the index of the nearest centroid to {@code vector}.
     * Returns 0 if centroids have not been calibrated yet (safe no-op).
     */
    public int assignCluster(float[] vector) {
        float[][] c = centroids;
        if (c == null || c.length == 0) return 0;
        int best   = 0;
        float bestDist = Float.MAX_VALUE;
        for (int k = 0; k < c.length; k++) {
            float dist = l2DistSq(vector, c[k]);
            if (dist < bestDist) {
                bestDist = dist;
                best = k;
            }
        }
        return best;
    }

    /** Returns {@code true} if calibration scale/offset/centroids are loaded. */
    public boolean isCalibrated() {
        return scale != null && offset != null;
    }

    /**
     * Return up to {@code nprobe} nearest centroid IDs to {@code vector}, sorted closest-first.
     * Falls back to {@code [0]} if centroids have not been calibrated yet.
     */
    public int[] topNClusters(float[] vector, int nprobe) {
        float[][] c = centroids;
        if (c == null || c.length == 0) return new int[]{0};
        int count = Math.min(Math.max(1, nprobe), c.length);
        Integer[] idx = new Integer[c.length];
        float[] dists = new float[c.length];
        for (int k = 0; k < c.length; k++) {
            idx[k] = k;
            dists[k] = l2DistSq(vector, c[k]);
        }
        Arrays.sort(idx, Comparator.comparingDouble(k -> dists[k]));
        int[] out = new int[count];
        for (int i = 0; i < count; i++) out[i] = idx[i];
        return out;
    }

    /**
     * Run K-means on {@code sampleVectors} to produce scale/offset (p0.5–p99.5
     * percentile range) and {@code kClusters} centroids, then return a
     * {@link CalibrationData} record ready to be persisted.
     */
    public CalibrationData calibrate(List<float[]> sampleVectors, int kClusters) {
        int n = sampleVectors.size();
        if (n == 0) throw new IllegalArgumentException("Sample vectors must not be empty");

        // --- Per-dimension percentile scale/offset ---
        float[] calScale  = new float[DIM];
        float[] calOffset = new float[DIM];
        float[] dimBuf    = new float[n];

        for (int d = 0; d < DIM; d++) {
            for (int i = 0; i < n; i++) dimBuf[i] = sampleVectors.get(i)[d];
            Arrays.sort(dimBuf);
            float lo = percentile(dimBuf, 0.5);
            float hi = percentile(dimBuf, 99.5);
            float range = hi - lo;
            float s = (range < 1e-8f) ? 1.0f : range / 255.0f;
            calScale[d]  = s;
            calOffset[d] = lo + 128.0f * s;
        }

        // --- K-means (20 iterations) ---
        int k = Math.min(kClusters, n);
        float[][] kCentroids = initCentroids(sampleVectors, k);

        for (int iter = 0; iter < 20; iter++) {
            // Assign step
            int[] assignments = new int[n];
            for (int i = 0; i < n; i++) {
                assignments[i] = nearestCentroid(sampleVectors.get(i), kCentroids);
            }

            // Update step
            float[][] newCentroids = new float[k][DIM];
            int[]     counts       = new int[k];
            for (int i = 0; i < n; i++) {
                int c = assignments[i];
                counts[c]++;
                float[] v = sampleVectors.get(i);
                for (int d = 0; d < DIM; d++) newCentroids[c][d] += v[d];
            }
            for (int c = 0; c < k; c++) {
                if (counts[c] > 0) {
                    float normSq = 0f;
                    for (int d = 0; d < DIM; d++) {
                        newCentroids[c][d] /= counts[c];
                        normSq += newCentroids[c][d] * newCentroids[c][d];
                    }
                    float invNorm = (normSq > 1e-12f) ? (float) (1.0 / Math.sqrt(normSq)) : 1.0f;
                    for (int d = 0; d < DIM; d++) {
                        newCentroids[c][d] *= invNorm;
                    }
                } else {
                    newCentroids[c] = sampleVectors.get(new Random(42 + iter * 31L + c).nextInt(n)).clone();
                }
            }
            kCentroids = newCentroids;
        }

        return new CalibrationData(k, kCentroids, calScale, calOffset, System.currentTimeMillis());
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    private static float l2DistSq(float[] a, float[] b) {
        float sum = 0f;
        for (int d = 0; d < a.length; d++) {
            float diff = a[d] - b[d];
            sum += diff * diff;
        }
        return sum;
    }

    private static int nearestCentroid(float[] v, float[][] cents) {
        int best = 0;
        float bestDist = Float.MAX_VALUE;
        for (int k = 0; k < cents.length; k++) {
            float dist = l2DistSq(v, cents[k]);
            if (dist < bestDist) { bestDist = dist; best = k; }
        }
        return best;
    }

    /** Initialise centroids by sampling k distinct vectors from the list. */
    private static float[][] initCentroids(List<float[]> samples, int k) {
        List<float[]> shuffled = new ArrayList<>(samples);
        Collections.shuffle(shuffled, new Random(42));
        float[][] cents = new float[k][DIM];
        for (int i = 0; i < k; i++) cents[i] = shuffled.get(i).clone();
        return cents;
    }

    /**
     * Compute an interpolated percentile from a sorted array.
     * @param sorted  ascending-sorted values
     * @param pct     percentile in [0, 100]
     */
    private static float percentile(float[] sorted, double pct) {
        double idx = (pct / 100.0) * (sorted.length - 1);
        int lo  = (int) Math.floor(idx);
        int hi  = Math.min(lo + 1, sorted.length - 1);
        double frac = idx - lo;
        return (float) (sorted[lo] * (1 - frac) + sorted[hi] * frac);
    }
}
