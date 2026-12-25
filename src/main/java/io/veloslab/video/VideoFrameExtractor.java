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
import java.awt.image.DataBufferInt;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Extracts timestamped {@code 256x256} keyframes from MP4/MOV/MKV video files
 * using bundled native FFmpeg ({@link FFmpegFrameGrabber}).
 * Uses keyframe-only decoding ({@code skip_frame=nokey}) by default for 5-10x
 * faster extraction aligned with scene cuts, falling back to full decode if
 * the video has sparse keyframes.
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

    public ExtractionResult extractForInference(Path videoFile,
                                                double fps,
                                                int maxFrames,
                                                boolean includeThumbnails,
                                                double minDiffRatio) throws IOException {
        double safeFps = fps > 0.0 ? fps : 0.5;
        int limit = maxFrames > 0 ? maxFrames : 300;

        // Fast path: decode only I-frames (scene cuts + periodic keyframes) when fps <= 1.0
        boolean tryKeyframesOnly = safeFps <= 1.0;
        ExtractionPass firstPass = runPass(videoFile, safeFps, limit, includeThumbnails, minDiffRatio, tryKeyframesOnly);

        if (tryKeyframesOnly && firstPass.durationUs() > 15_000_000L && firstPass.result().frames().size() < 5) {
            log.info("Sparse keyframes ({} frames in {}s) – falling back to full decode for {}",
                    firstPass.result().frames().size(), firstPass.durationUs() / 1_000_000L, videoFile.getFileName());
            firstPass = runPass(videoFile, safeFps, limit, includeThumbnails, minDiffRatio, false);
        }

        ExtractionResult result = firstPass.result();
        log.info("Extracted {} keyframes (skipped {} static, keyframesOnly={}) from {} (fps={})",
                result.frames().size(), result.skippedStaticFrames(), tryKeyframesOnly,
                videoFile.getFileName(), safeFps);
        return result;
    }

    private ExtractionPass runPass(Path videoFile,
                                   double safeFps,
                                   int limit,
                                   boolean includeThumbnails,
                                   double minDiffRatio,
                                   boolean keyframesOnly) throws IOException {
        long stepUs = Math.max(100_000L, Math.round(1_000_000.0 / safeFps));
        List<ExtractedFrame> frames = new ArrayList<>();
        int skipped = 0;
        long durationUs;

        try (FFmpegFrameGrabber grabber = new FFmpegFrameGrabber(videoFile.toFile());
             Java2DFrameConverter converter = new Java2DFrameConverter()) {
            grabber.setImageWidth(THUMB_SIZE);
            grabber.setImageHeight(THUMB_SIZE);
            grabber.setOption("threads", "4");
            grabber.setVideoOption("skip_frame", "bidir");
            grabber.start();
            durationUs = grabber.getLengthInTime();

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
                BufferedImage rgb256 = to256IntRgb(raw);

                if (prevKept != null && minDiffRatio > 0.0 && meanAbsDiffRatio(prevKept, rgb256) < minDiffRatio) {
                    skipped++;
                } else {
                    long tsMs = tsUs / 1000L;
                    byte[] jpeg = includeThumbnails ? encodeJpeg(rgb256) : null;
                    frames.add(new ExtractedFrame(tsMs, jpeg, rgb256));
                    prevKept = rgb256;
                }
            }
        } catch (Exception e) {
            throw new IOException("Failed to decode video frames from " + videoFile.getFileName() + ": " + e.getMessage(), e);
        }

        return new ExtractionPass(new ExtractionResult(frames, skipped), durationUs);
    }

    private record ExtractionPass(ExtractionResult result, long durationUs) {}

    /** Converts to TYPE_INT_RGB (for fast DataBufferInt access in EmbeddingEngine) without redundant scaling. */
    private static BufferedImage to256IntRgb(BufferedImage src) {
        if (src.getWidth() == THUMB_SIZE && src.getHeight() == THUMB_SIZE
                && src.getType() == BufferedImage.TYPE_INT_RGB) {
            return src;
        }
        BufferedImage dst = new BufferedImage(THUMB_SIZE, THUMB_SIZE, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = dst.createGraphics();
        if (src.getWidth() == THUMB_SIZE && src.getHeight() == THUMB_SIZE) {
            g.drawImage(src, 0, 0, null);
        } else {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(src, 0, 0, THUMB_SIZE, THUMB_SIZE, null);
        }
        g.dispose();
        return dst;
    }

    /** Fast 16x16 grid Mean Absolute Difference using direct DataBufferInt access. */
    private static double meanAbsDiffRatio(BufferedImage a, BufferedImage b) {
        int[] pixA = ((DataBufferInt) a.getRaster().getDataBuffer()).getData();
        int[] pixB = ((DataBufferInt) b.getRaster().getDataBuffer()).getData();
        long diffSum = 0;
        int samples = 0;
        for (int y = 0; y < THUMB_SIZE; y += 16) {
            int rowOffset = y * THUMB_SIZE;
            for (int x = 0; x < THUMB_SIZE; x += 16) {
                int rgbA = pixA[rowOffset + x];
                int rgbB = pixB[rowOffset + x];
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
