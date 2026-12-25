package io.veloslab.embedding;

import ai.onnxruntime.*;
import io.veloslab.config.VeloSlabProperties;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import jakarta.annotation.PostConstruct;
import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.awt.image.DataBufferInt;

/**
 * Loads ONNX vision and text models and produces L2-normalised 512-dim embeddings.
 * If the model files are absent the engine silently degrades to zero vectors.
 *
 * NOTE: A production deployment should replace the whitespace tokeniser stub with
 *       the DJL Hugging Face tokeniser (ai.djl.huggingface:tokenizers) and the
 *       proper CLIP vocabulary / BPE byte-pair encoder.
 */
@Component
public class EmbeddingEngine {

    private static final Logger log = LoggerFactory.getLogger(EmbeddingEngine.class);

    private static final int EMBED_DIM   = 512;
    private static final int IMG_SIZE    = 256;
    private static final int TOKEN_LEN   = 77;
    private static final long SOT_TOKEN  = 49406L;
    private static final long EOT_TOKEN  = 49407L;

    private static final int PLANE_SIZE = IMG_SIZE * IMG_SIZE;
    private static final float INV_255  = 1.0f / 255.0f;

    private OrtEnvironment env;
    private OrtSession    visionSession;   // nullable – absent if model file missing
    private OrtSession    textSession;     // nullable – absent if model file missing
    private ClipBpeTokenizer bpeTokenizer; // nullable – falls back to ASCII stub if missing

    private final VeloSlabProperties props;

    public EmbeddingEngine(VeloSlabProperties props) {
        this.props = props;
    }

    @PostConstruct
    public void init() {
        try {
            env = OrtEnvironment.getEnvironment();
        } catch (Exception e) {
            log.error("Failed to initialise OrtEnvironment – embedding disabled", e);
            return;
        }

        visionSession = loadSession(props.getOnnx().getVisionModelPath(), "vision");
        textSession   = loadSession(props.getOnnx().getTextModelPath(),   "text");
        loadTokenizer(props.getOnnx().getTokenizerPath());
    }

    private void loadTokenizer(String path) {
        if (path == null || path.isBlank()) return;
        File f = new File(path);
        if (!f.exists()) return;
        try {
            bpeTokenizer = ClipBpeTokenizer.load(f);
            log.info("Loaded CLIP BPE tokenizer from '{}'", path);
        } catch (Exception e) {
            log.warn("Could not load BPE tokenizer from '{}' ({}) – using ASCII stub", path, e.getMessage());
        }
    }

    private OrtSession loadSession(String path, String label) {
        if (path == null || path.isBlank()) {
            log.warn("ONNX {} model path not configured – {} embedding disabled", label, label);
            return null;
        }
        File f = new File(path);
        if (!f.exists()) {
            log.warn("ONNX {} model not found at '{}' – {} embedding disabled", label, path, label);
            return null;
        }
        try {
            OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
            opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
            opts.setInterOpNumThreads(1);
            int threads = Math.min(6, Math.max(4, Runtime.getRuntime().availableProcessors() / 2));
            opts.setIntraOpNumThreads(threads);
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            OrtSession session = env.createSession(f.getAbsolutePath(), opts);
            log.info("Loaded ONNX {} model from '{}' (intraOpThreads={})", label, path, threads);
            return session;
        } catch (OrtException e) {
            log.error("Failed to load ONNX {} model from '{}': {}", label, path, e.getMessage(), e);
            return null;
        }
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Embed a JPEG image to a 512-dim L2-normalised float vector.
     * Returns a zero vector when the vision model is not available.
     */
    public float[] embedImage(byte[] jpegBytes) {
        if (visionSession == null) {
            return new float[EMBED_DIM];
        }
        try {
            BufferedImage src = ImageIO.read(new ByteArrayInputStream(jpegBytes));
            if (src == null) {
                log.warn("Could not decode JPEG bytes – returning zero embedding");
                return new float[EMBED_DIM];
            }
            return embedImages(List.of(src)).get(0);
        } catch (Exception e) {
            log.error("embedImage failed: {}", e.getMessage(), e);
            return new float[EMBED_DIM];
        }
    }

    /**
     * Micro-batched image embedding ({@code batch <= 8}) accepting {@link BufferedImage}
     * directly without intermediate JPEG encode/decode overhead.
     */
    public List<float[]> embedImages(List<BufferedImage> images) {
        if (images == null || images.isEmpty()) {
            return List.of();
        }
        if (visionSession == null) {
            List<float[]> zeros = new ArrayList<>(images.size());
            for (int i = 0; i < images.size(); i++) zeros.add(new float[EMBED_DIM]);
            return zeros;
        }

        final int maxBatch = 12;
        List<float[]> allEmbeddings = new ArrayList<>(images.size());
        try {
            String inputName = visionSession.getInputInfo().keySet().iterator().next();
            for (int start = 0; start < images.size(); start += maxBatch) {
                int end = Math.min(start + maxBatch, images.size());
                int batch = end - start;
                float[] pixelData = new float[batch * 3 * IMG_SIZE * IMG_SIZE];

                for (int bIdx = 0; bIdx < batch; bIdx++) {
                    BufferedImage scaled = ensure256Rgb(images.get(start + bIdx));
                    int imgOffset = bIdx * 3 * IMG_SIZE * IMG_SIZE;
                    for (int y = 0; y < IMG_SIZE; y++) {
                        for (int x = 0; x < IMG_SIZE; x++) {
                            int rgb = scaled.getRGB(x, y);
                            int base = y * IMG_SIZE + x;
                            pixelData[imgOffset + base] = ((rgb >> 16) & 0xFF) / 255.0f;
                            pixelData[imgOffset + IMG_SIZE * IMG_SIZE + base] = ((rgb >> 8) & 0xFF) / 255.0f;
                            pixelData[imgOffset + 2 * IMG_SIZE * IMG_SIZE + base] = (rgb & 0xFF) / 255.0f;
                        }
                    }
                }

                long[] shape = {batch, 3, IMG_SIZE, IMG_SIZE};
                try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(pixelData), shape);
                     OrtSession.Result result = visionSession.run(Collections.singletonMap(inputName, tensor))) {
                    float[][] nested = (float[][]) ((OnnxTensor) result.get(0)).getValue();
                    for (int bIdx = 0; bIdx < batch; bIdx++) {
                        float[] out = new float[EMBED_DIM];
                        System.arraycopy(nested[bIdx], 0, out, 0, Math.min(nested[bIdx].length, EMBED_DIM));
                        allEmbeddings.add(l2Normalize(out));
                    }
                }
            }
            return allEmbeddings;
        } catch (Exception e) {
            log.error("embedImages batch failed: {}", e.getMessage(), e);
            List<float[]> zeros = new ArrayList<>(images.size());
            for (int i = 0; i < images.size(); i++) zeros.add(new float[EMBED_DIM]);
            return zeros;
        }
    }

    private static BufferedImage ensure256Rgb(BufferedImage src) {
        if (src.getWidth() == IMG_SIZE && src.getHeight() == IMG_SIZE
                && src.getType() == BufferedImage.TYPE_INT_RGB) {
            return src;
        }
        BufferedImage scaled = new BufferedImage(IMG_SIZE, IMG_SIZE, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = scaled.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, IMG_SIZE, IMG_SIZE, null);
        g.dispose();
        return scaled;
    }

    /**
     * Embed a text string to a 512-dim L2-normalised float vector using a minimal
     * ASCII whitespace tokeniser (77 tokens, CLIP-style SoT/EoT).
     * Returns a zero vector when the text model is not available.
     */
    public float[] embedText(String text) {
        if (textSession == null) {
            return new float[EMBED_DIM];
        }
        try {
            long[] tokens = tokenise(text);   // length = TOKEN_LEN

            // Build shape [1, 77]
            long[][] tokenIds = new long[1][TOKEN_LEN];
            System.arraycopy(tokens, 0, tokenIds[0], 0, TOKEN_LEN);

            try (OnnxTensor tensor = OnnxTensor.createTensor(env, tokenIds)) {
                String inputName = textSession.getInputInfo().keySet().iterator().next();
                Map<String, OnnxTensor> inputs = Collections.singletonMap(inputName, tensor);
                try (OrtSession.Result result = textSession.run(inputs)) {
                    float[] raw = extractFloat512(result);
                    return l2Normalize(raw);
                }
            }
        } catch (Exception e) {
            log.error("embedText failed: {}", e.getMessage(), e);
            return new float[EMBED_DIM];
        }
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    /**
     * Minimal stub tokeniser: ASCII char-code per character, truncated/padded to
     * TOKEN_LEN slots with SoT at index 0 and EoT after the last real token.
     */
    private long[] tokenise(String text) {
        if (bpeTokenizer != null) {
            return bpeTokenizer.tokenize(text);
        }
        long[] ids = new long[TOKEN_LEN];
        ids[0] = SOT_TOKEN;
        byte[] ascii = text.getBytes(java.nio.charset.StandardCharsets.US_ASCII);
        int maxContent = TOKEN_LEN - 2;  // slots 1..(TOKEN_LEN-2)
        int len = Math.min(ascii.length, maxContent);
        for (int i = 0; i < len; i++) {
            ids[i + 1] = ascii[i] & 0xFF;
        }
        ids[len + 1] = EOT_TOKEN;        // remaining slots are already 0 (pad)
        return ids;
    }

    @SuppressWarnings("unchecked")
    private float[] extractFloat512(OrtSession.Result result) throws OrtException {
        OnnxValue val = result.get(0);
        float[][] nested = (float[][]) ((OnnxTensor) val).getValue();
        float[] out = new float[EMBED_DIM];
        System.arraycopy(nested[0], 0, out, 0, Math.min(nested[0].length, EMBED_DIM));
        return out;
    }

    /**
     * L2-normalise in-place and return the same array.
     * If the norm is below 1e-8 the vector is returned unchanged to avoid NaN.
     */
    public static float[] l2Normalize(float[] v) {
        float norm = 0f;
        for (float x : v) norm += x * x;
        norm = (float) Math.sqrt(norm);
        if (norm < 1e-8f) return v;
        for (int i = 0; i < v.length; i++) v[i] /= norm;
        return v;
    }
}
