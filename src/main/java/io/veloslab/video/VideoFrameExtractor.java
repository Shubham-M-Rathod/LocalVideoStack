package io.veloslab.video;

import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.bytedeco.javacv.Frame;
import org.bytedeco.javacv.Java2DFrameConverter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Extracts timestamped {@code 256x256} keyframes from MP4/MOV/MKV video files
 * using bundled native FFmpeg ({@link FFmpegFrameGrabber}), supporting all
 * real-world codecs (H.264 High Profile, HEVC/H.265, VP9, AV1) in a single pass.
 */
@Component
public class VideoFrameExtractor {

    private static final Logger log = LoggerFactory.getLogger(VideoFrameExtractor.class);
    private static final int THUMB_SIZE = 256;

    public record ExtractedFrame(long timestampMs, byte[] jpegBytes, BufferedImage resizedImage) {}

    public record ExtractionResult(List<ExtractedFrame> frames, int skippedStaticFrames) {}

    public List<ExtractedFrame> extractFrames(Path videoFile, double fps, int maxFrames) throws IOException {
        return extractForInference(videoFile, fps, maxFrames, true, 0.0).frames();
    }

    /**
     * Single-pass sequential extraction returning {@code 256x256} {@link BufferedImage}s
     * directly for batched ONNX inference, skipping frames whose pixel difference
     * vs. the last kept frame is below {@code minDiffRatio} (e.g. {@code 0.025} = 2.5%).
     */
    public ExtractionResult extractForInference(Path videoFile,
                                                double fps,
                                                int maxFrames,
                                                boolean includeThumbnails,
                                                double minDiffRatio) throws IOException {
        double safeFps = fps > 0.0 ? fps : 0.5;
        long stepUs = Math.max(100_000L, Math.round(1_000_000.0 / safeFps));
        int limit = maxFrames > 0 ? maxFrames : 120;

        List<ExtractedFrame> frames = new ArrayList<>();
        int skipped = 0;

        try (FFmpegFrameGrabber grabber = new FFmpegFrameGrabber(videoFile.toFile());
             Java2DFrameConverter converter = new Java2DFrameConverter()) {
            grabber.setImageWidth(THUMB_SIZE);
            grabber.setImageHeight(THUMB_SIZE);
            grabber.setOption("threads", "auto");
            grabber.start();
            long nextTargetUs = 0L;
            BufferedImage prevKept = null;

            Frame frame;
            while (frames.size() < limit && (frame = grabber.grabImage()) != null) {
                long tsUs = Math.max(0L, grabber.getTimestamp());
                if (tsUs < nextTargetUs) {
                    continue;
                }
                nextTargetUs = tsUs + stepUs;

                BufferedImage raw = converter.convert(frame);
                if (raw == null) {
                    continue;
                }
                BufferedImage resized = resizeTo256(raw);

                if (prevKept != null && minDiffRatio > 0.0 && meanAbsDiffRatio(prevKept, resized) < minDiffRatio) {
                    skipped++;
                } else {
                    long tsMs = tsUs / 1000L;
                    byte[] jpeg = includeThumbnails ? encodeJpeg(resized) : null;
                    frames.add(new ExtractedFrame(tsMs, jpeg, resized));
                    prevKept = resized;
                }
            }
        } catch (Exception e) {
            throw new IOException("Failed to decode video frames from " + videoFile.getFileName() + ": " + e.getMessage(), e);
        }

        log.info("Extracted {} keyframes (skipped {} static) from {} (fps={})",
                frames.size(), skipped, videoFile.getFileName(), safeFps);
        return new ExtractionResult(frames, skipped);
    }

    private static BufferedImage resizeTo256(BufferedImage src) {
        if (src.getWidth() == THUMB_SIZE && src.getHeight() == THUMB_SIZE
                && src.getType() == BufferedImage.TYPE_INT_RGB) {
            return src;
        }
        BufferedImage scaled = new BufferedImage(THUMB_SIZE, THUMB_SIZE, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = scaled.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, THUMB_SIZE, THUMB_SIZE, null);
        g.dispose();
        return scaled;
    }

    /** Fast 16x16 grid Mean Absolute Difference normalized to [0.0, 1.0]. */
    private static double meanAbsDiffRatio(BufferedImage a, BufferedImage b) {
        long diffSum = 0;
        int samples = 0;
        for (int y = 0; y < THUMB_SIZE; y += 16) {
            for (int x = 0; x < THUMB_SIZE; x += 16) {
                int rgbA = a.getRGB(x, y);
                int rgbB = b.getRGB(x, y);
                diffSum += Math.abs(((rgbA >> 16) & 0xFF) - ((rgbB >> 16) & 0xFF));
                diffSum += Math.abs(((rgbA >> 8) & 0xFF) - ((rgbB >> 8) & 0xFF));
                diffSum += Math.abs((rgbA & 0xFF) - (rgbB & 0xFF));
                samples += 3;
            }
        }
        return diffSum / (samples * 255.0);
    }

    private static byte[] encodeJpeg(BufferedImage img) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream(8192);
        ImageIO.write(img, "jpg", out);
        return out.toByteArray();
    }
}
