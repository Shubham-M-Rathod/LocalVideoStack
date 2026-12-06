package io.veloslab.video;

import org.jcodec.api.FrameGrab;
import org.jcodec.common.io.NIOUtils;
import org.jcodec.common.io.SeekableByteChannel;
import org.jcodec.common.model.Picture;
import org.jcodec.scale.AWTUtil;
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
 * Extracts timestamped JPEG keyframes from MP4/MOV video files using pure-Java
 * JCodec decoding (no external FFmpeg binary required).
 */
@Component
public class VideoFrameExtractor {

    private static final Logger log = LoggerFactory.getLogger(VideoFrameExtractor.class);
    private static final int THUMB_SIZE = 256;

    public record ExtractedFrame(long timestampMs, byte[] jpegBytes) {}

    /**
     * Extracts frames from {@code videoFile} at the requested {@code fps} rate
     * (e.g. {@code 0.5} = 1 frame every 2 seconds), capped at {@code maxFrames}.
     */
    public List<ExtractedFrame> extractFrames(Path videoFile, double fps, int maxFrames) throws IOException {
        double safeFps = fps > 0.0 ? fps : 0.5;
        double stepSec = 1.0 / safeFps;
        int limit = maxFrames > 0 ? maxFrames : 120;

        List<ExtractedFrame> frames = new ArrayList<>();
        try (SeekableByteChannel ch = NIOUtils.readableChannel(videoFile.toFile())) {
            FrameGrab grab = FrameGrab.createFrameGrab(ch);
            double durationSec = grab.getVideoTrack().getMeta().getTotalDuration();
            if (durationSec <= 0.0) {
                durationSec = 60.0;
            }

            for (double sec = 0.0; sec < durationSec && frames.size() < limit; sec += stepSec) {
                grab.seekToSecondPrecise(sec);
                Picture pic = grab.getNativeFrame();
                if (pic == null) {
                    break;
                }
                BufferedImage img = AWTUtil.toBufferedImage(pic);
                byte[] jpeg = encodeResizedJpeg(img);
                long tsMs = Math.round(sec * 1000.0);
                frames.add(new ExtractedFrame(tsMs, jpeg));
            }
        } catch (IOException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException("Failed to decode video frames from " + videoFile.getFileName(), e);
        }

        log.info("Extracted {} keyframes from {} (fps={})", frames.size(), videoFile.getFileName(), safeFps);
        return frames;
    }

    private static byte[] encodeResizedJpeg(BufferedImage src) throws IOException {
        BufferedImage scaled = new BufferedImage(THUMB_SIZE, THUMB_SIZE, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = scaled.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(src, 0, 0, THUMB_SIZE, THUMB_SIZE, null);
        g.dispose();

        ByteArrayOutputStream out = new ByteArrayOutputStream(8192);
        ImageIO.write(scaled, "jpg", out);
        return out.toByteArray();
    }
}
