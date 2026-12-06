package io.veloslab.video;

import org.jcodec.api.awt.AWTSequenceEncoder;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class VideoFrameExtractorTest {

    @Test
    void extractsKeyframesFromMp4(@TempDir Path tempDir) throws Exception {
        Path mp4 = tempDir.resolve("sample.mp4");
        AWTSequenceEncoder encoder = AWTSequenceEncoder.createSequenceEncoder(mp4.toFile(), 2);
        for (int i = 0; i < 4; i++) {
            BufferedImage frame = new BufferedImage(64, 64, BufferedImage.TYPE_3BYTE_BGR);
            Graphics2D g = frame.createGraphics();
            g.setColor(i % 2 == 0 ? Color.RED : Color.BLUE);
            g.fillRect(0, 0, 64, 64);
            g.dispose();
            encoder.encodeImage(frame);
        }
        encoder.finish();

        VideoFrameExtractor extractor = new VideoFrameExtractor();
        List<VideoFrameExtractor.ExtractedFrame> frames = extractor.extractFrames(mp4, 1.0, 10);

        assertFalse(frames.isEmpty(), "Should extract at least one frame from MP4");
        assertTrue(frames.get(0).jpegBytes().length > 0, "Extracted frame should contain JPEG bytes");
        assertEquals(0L, frames.get(0).timestampMs());
    }
}
