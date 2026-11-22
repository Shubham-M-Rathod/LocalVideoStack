package io.veloslab.quantization;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;
import org.springframework.stereotype.Component;

import java.util.Arrays;

/**
 * SIMD-accelerated vector reranker backed by {@link jdk.incubator.vector.FloatVector}.
 *
 * <p>Uses the JVM's preferred SIMD lane width (SSE / AVX / NEON depending on the
 * host CPU) to compute dot products and rank candidates by cosine similarity.
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector} at compile and run time
 * (already declared in {@code pom.xml}).
 */
@Component
public class SimdReranker {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Compute the dot product of two float vectors using SIMD fused-multiply-add.
     * The vectors need not be the same length as 512; any equal-length pair works.
     */
    public float dotProduct(float[] a, float[] b) {
        int len        = a.length;
        int upperBound = SPECIES.loopBound(len);
        var acc        = FloatVector.zero(SPECIES);
        int i          = 0;

        for (; i < upperBound; i += SPECIES.length()) {
            var va = FloatVector.fromArray(SPECIES, a, i);
            var vb = FloatVector.fromArray(SPECIES, b, i);
            acc = acc.add(va.mul(vb));           // fused on hardware that supports FMA
        }

        float sum = acc.reduceLanes(VectorOperators.ADD);

        // Scalar tail for elements past the last full SIMD lane
        for (; i < len; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    /**
     * Rank {@code candidates} by dot-product similarity to {@code query}.
     *
     * <p>Returns an {@code int[]} of candidate indices sorted descending by score
     * (best match first).  Assumes L2-normalised inputs so dot product == cosine
     * similarity.
     *
     * @param query      the query embedding (512-dim, L2-normalised)
     * @param candidates the pool of candidate embeddings (each 512-dim, L2-normalised)
     * @return candidate indices sorted best-first
     */
    public int[] rank(float[] query, float[][] candidates) {
        int n       = candidates.length;
        float[] scores = new float[n];
        for (int i = 0; i < n; i++) {
            scores[i] = dotProduct(query, candidates[i]);
        }

        // Box indices and sort descending by score
        Integer[] indices = new Integer[n];
        for (int i = 0; i < n; i++) indices[i] = i;
        Arrays.sort(indices, (a, b) -> Float.compare(scores[b], scores[a]));

        return Arrays.stream(indices).mapToInt(Integer::intValue).toArray();
    }
}
