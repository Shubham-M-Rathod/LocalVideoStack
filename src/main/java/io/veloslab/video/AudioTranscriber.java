package io.veloslab.video;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import org.bytedeco.javacpp.Loader;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * Extracts 16 kHz mono WAV audio via bundled FFmpeg and transcribes it using
 * whisper-cli.exe as a short-lived subprocess (zero permanent RAM overhead).
 */
@Component
public class AudioTranscriber {

    private static final Logger log = LoggerFactory.getLogger(AudioTranscriber.class);

    private static final Path WHISPER_EXE   = Path.of("models", "whisper", "whisper-cli.exe");
    private static final Path WHISPER_MODEL = Path.of("models", "whisper", "ggml-base.en-q5_1.bin");
    private static final int  THREADS       = 2; // thermal-safe cap for 8 GB laptop

    private final JsonMapper jsonMapper;

    public AudioTranscriber(JsonMapper jsonMapper) {
        this.jsonMapper = jsonMapper;
    }

    public record TranscriptSegment(long startMs, long endMs, String text) {}

    public boolean isAvailable() {
        return Files.isRegularFile(WHISPER_EXE) && Files.isRegularFile(WHISPER_MODEL);
    }

    /**
     * Transcribes the audio track of {@code videoPath} into timestamped segments.
     * Returns an empty list if Whisper is unavailable or the video has no audio track.
     */
    public List<TranscriptSegment> transcribe(Path videoPath) {
        if (!isAvailable()) {
            log.warn("Whisper CLI or model missing under models/whisper/ – skipping ASR");
            return List.of();
        }

        Path wavFile = null;
        Path outPrefix = null;
        Path jsonFile = null;
        try {
            wavFile = Files.createTempFile("veloslab-audio-", ".wav");
            outPrefix = Files.createTempFile("veloslab-asr-", "");
            Files.deleteIfExists(outPrefix); // whisper-cli appends ".json"
            jsonFile = Path.of(outPrefix.toString() + ".json");

            if (!extractWav16kMono(videoPath, wavFile)) {
                log.info("No extractable audio track in '{}' – skipping ASR", videoPath.getFileName());
                return List.of();
            }

            if (!runWhisperCli(wavFile, outPrefix) || !Files.isRegularFile(jsonFile)) {
                log.warn("whisper-cli did not produce JSON output for '{}'", videoPath.getFileName());
                return List.of();
            }

            return parseWhisperJson(jsonFile);
        } catch (Exception e) {
            log.error("Audio transcription failed for '{}': {}", videoPath.getFileName(), e.getMessage());
            return List.of();
        } finally {
            deleteQuietly(wavFile);
            deleteQuietly(outPrefix);
            deleteQuietly(jsonFile);
        }
    }

    private boolean extractWav16kMono(Path videoPath, Path wavOut) throws IOException, InterruptedException {
        String ffmpegBin = Loader.load(org.bytedeco.ffmpeg.ffmpeg.class);
        ProcessBuilder pb = new ProcessBuilder(
                ffmpegBin,
                "-y",
                "-i", videoPath.toAbsolutePath().toString(),
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                "-threads", String.valueOf(THREADS),
                wavOut.toAbsolutePath().toString()
        );
        pb.redirectOutput(ProcessBuilder.Redirect.DISCARD);
        pb.redirectError(ProcessBuilder.Redirect.DISCARD);

        Process proc = pb.start();
        boolean finished = proc.waitFor(120, TimeUnit.SECONDS);
        if (!finished) {
            proc.destroyForcibly();
            return false;
        }
        return proc.exitValue() == 0 && Files.size(wavOut) > 44; // > WAV header size
    }

    private boolean runWhisperCli(Path wavFile, Path outPrefix) throws IOException, InterruptedException {
        ProcessBuilder pb = new ProcessBuilder(
                WHISPER_EXE.toAbsolutePath().toString(),
                "-m", WHISPER_MODEL.toAbsolutePath().toString(),
                "-f", wavFile.toAbsolutePath().toString(),
                "-t", String.valueOf(THREADS),
                "-mc", "0",
                "-bs", "1",
                "-bo", "1",
                "-sns",
                "-nth", "0.75",
                "-np",
                "-oj",
                "-of", outPrefix.toAbsolutePath().toString()
        );
        pb.redirectOutput(ProcessBuilder.Redirect.DISCARD);
        pb.redirectError(ProcessBuilder.Redirect.DISCARD);

        Process proc = pb.start();
        boolean finished = proc.waitFor(300, TimeUnit.SECONDS);
        if (!finished) {
            proc.destroyForcibly();
            return false;
        }
        return proc.exitValue() == 0;
    }

    private List<TranscriptSegment> parseWhisperJson(Path jsonFile) {
        WhisperOutput output = jsonMapper.readValue(jsonFile.toFile(), WhisperOutput.class);
        if (output == null || output.transcription() == null) {
            return List.of();
        }

        List<TranscriptSegment> segments = new ArrayList<>();
        String prevText = "";
        long prevStartMs = -1;
        for (WhisperEntry entry : output.transcription()) {
            if (entry.text() == null || entry.offsets() == null) continue;
            String cleaned = entry.text().trim();
            long startMs = entry.offsets().from();
            if (cleaned.length() < 3 || isNonSpeechTag(cleaned) || cleaned.equalsIgnoreCase(prevText) || startMs == prevStartMs) continue;
            prevText = cleaned;
            prevStartMs = startMs;
            segments.add(new TranscriptSegment(startMs, entry.offsets().to(), cleaned));
        }
        log.info("ASR extracted {} segments (sample: {})",
                segments.size(),
                segments.stream().limit(3).map(TranscriptSegment::text).toList());
        return segments;
    }

    private static boolean isNonSpeechTag(String text) {
        return (text.startsWith("[") && text.endsWith("]"))
                || (text.startsWith("(") && text.endsWith(")"));
    }

    private static void deleteQuietly(Path p) {
        if (p == null) return;
        try {
            Files.deleteIfExists(p);
        } catch (IOException ignored) {
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    private record WhisperOutput(List<WhisperEntry> transcription) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    private record WhisperEntry(WhisperOffsets offsets, String text) {}

    @JsonIgnoreProperties(ignoreUnknown = true)
    private record WhisperOffsets(long from, long to) {}
}