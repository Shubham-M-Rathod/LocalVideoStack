package io.veloslab.repository;

import io.veloslab.video.AudioTranscriber.TranscriptSegment;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Repository;
import software.amazon.awssdk.services.dynamodb.DynamoDbClient;
import software.amazon.awssdk.services.dynamodb.model.AttributeValue;
import software.amazon.awssdk.services.dynamodb.model.BatchWriteItemRequest;
import software.amazon.awssdk.services.dynamodb.model.DeleteRequest;
import software.amazon.awssdk.services.dynamodb.model.PutRequest;
import software.amazon.awssdk.services.dynamodb.model.ScanRequest;
import software.amazon.awssdk.services.dynamodb.model.ScanResponse;
import software.amazon.awssdk.services.dynamodb.model.WriteRequest;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Stores and searches timestamped Whisper transcript segments in DynamoDB (VideoTranscripts).
 */
@Repository
public class TranscriptRepository {

    public static final String TABLE_NAME = "VideoTranscripts";

    private static final Logger log = LoggerFactory.getLogger(TranscriptRepository.class);
    private static final int DDB_BATCH_LIMIT = 25;

    private static final Set<String> STOP_WORDS = Set.of(
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with"
    );

    private final DynamoDbClient dynamoDbClient;

    public TranscriptRepository(DynamoDbClient dynamoDbClient) {
        this.dynamoDbClient = dynamoDbClient;
    }

    public record TranscriptHit(
            String videoUri,
            long startMs,
            long endMs,
            String text,
            float score
    ) {}

    /**
     * Batch-writes all transcript segments for a video into DynamoDB.
     */
    public int saveSegments(String videoUri, List<TranscriptSegment> segments) {
        if (segments == null || segments.isEmpty()) {
            return 0;
        }

        int saved = 0;
        for (int i = 0; i < segments.size(); i += DDB_BATCH_LIMIT) {
            int end = Math.min(i + DDB_BATCH_LIMIT, segments.size());
            List<WriteRequest> batch = new ArrayList<>(end - i);

            for (int j = i; j < end; j++) {
                TranscriptSegment seg = segments.get(j);
                Map<String, AttributeValue> item = Map.of(
                        "video_uri", AttributeValue.builder().s(videoUri).build(),
                        "start_ms", AttributeValue.builder().n(String.valueOf(seg.startMs())).build(),
                        "end_ms", AttributeValue.builder().n(String.valueOf(seg.endMs())).build(),
                        "text", AttributeValue.builder().s(seg.text()).build()
                );
                batch.add(WriteRequest.builder()
                        .putRequest(PutRequest.builder().item(item).build())
                        .build());
            }

            dynamoDbClient.batchWriteItem(BatchWriteItemRequest.builder()
                    .requestItems(Map.of(TABLE_NAME, batch))
                    .build());
            saved += batch.size();
        }
        return saved;
    }

    /**
     * Searches stored transcript segments using normalized token overlap,
     * prefix matching, and exact-phrase boost.
     */
    public List<TranscriptHit> search(String query, int topK) {
        List<String> queryTokens = tokenize(query);
        if (queryTokens.isEmpty() || topK <= 0) {
            return List.of();
        }

        String normalizedPhrase = String.join(" ", queryTokens);
        List<TranscriptHit> hits = new ArrayList<>();
        Map<String, AttributeValue> lastKey = null;

        try {
            do {
                ScanRequest.Builder req = ScanRequest.builder().tableName(TABLE_NAME);
                if (lastKey != null && !lastKey.isEmpty()) {
                    req.exclusiveStartKey(lastKey);
                }
                ScanResponse resp = dynamoDbClient.scan(req.build());

                for (Map<String, AttributeValue> item : resp.items()) {
                    String text = item.get("text") != null ? item.get("text").s() : "";
                    float score = scoreSegment(text, queryTokens, normalizedPhrase);
                    if (score > 0f) {
                        hits.add(new TranscriptHit(
                                item.get("video_uri").s(),
                                Long.parseLong(item.get("start_ms").n()),
                                Long.parseLong(item.get("end_ms").n()),
                                text,
                                score
                        ));
                    }
                }
                lastKey = resp.lastEvaluatedKey();
            } while (lastKey != null && !lastKey.isEmpty());
        } catch (Exception e) {
            log.warn("Transcript search skipped ({}): {}", TABLE_NAME, e.getMessage());
            return List.of();
        }

        hits.sort(Comparator.comparingDouble(TranscriptHit::score).reversed());
        return hits.size() > topK ? hits.subList(0, topK) : hits;
    }

    /**
     * Deletes all rows from VideoTranscripts (used by DELETE /api/v1/reset).
     */
    public int deleteAll() {
        int deleted = 0;
        Map<String, AttributeValue> lastKey = null;

        try {
            do {
                ScanRequest.Builder req = ScanRequest.builder()
                        .tableName(TABLE_NAME)
                        .projectionExpression("video_uri, start_ms");
                if (lastKey != null && !lastKey.isEmpty()) {
                    req.exclusiveStartKey(lastKey);
                }
                ScanResponse resp = dynamoDbClient.scan(req.build());
                List<Map<String, AttributeValue>> items = resp.items();

                for (int i = 0; i < items.size(); i += DDB_BATCH_LIMIT) {
                    int end = Math.min(i + DDB_BATCH_LIMIT, items.size());
                    List<WriteRequest> batch = new ArrayList<>(end - i);
                    for (int j = i; j < end; j++) {
                        Map<String, AttributeValue> item = items.get(j);
                        batch.add(WriteRequest.builder()
                                .deleteRequest(DeleteRequest.builder()
                                        .key(Map.of(
                                                "video_uri", item.get("video_uri"),
                                                "start_ms", item.get("start_ms")
                                        ))
                                        .build())
                                .build());
                    }
                    dynamoDbClient.batchWriteItem(BatchWriteItemRequest.builder()
                            .requestItems(Map.of(TABLE_NAME, batch))
                            .build());
                    deleted += batch.size();
                }
                lastKey = resp.lastEvaluatedKey();
            } while (lastKey != null && !lastKey.isEmpty());
        } catch (Exception e) {
            log.warn("Failed clearing {}: {}", TABLE_NAME, e.getMessage());
        }
        return deleted;
    }

    private static float scoreSegment(String text, List<String> queryTokens, String normalizedPhrase) {
        if (text == null || text.isBlank()) return 0f;

        String lower = text.toLowerCase(Locale.ROOT);
        List<String> segTokens = tokenizeRaw(lower);
        if (segTokens.isEmpty()) return 0f;

        float matched = 0f;
        for (String qTok : queryTokens) {
            float best = 0f;
            for (String sTok : segTokens) {
                if (sTok.equals(qTok)) {
                    best = 1.0f;
                    break;
                }
                if (qTok.length() >= 4 && sTok.length() >= 4
                        && (sTok.startsWith(qTok) || qTok.startsWith(sTok))) {
                    best = Math.max(best, 0.7f);
                }
            }
            matched += best;
        }

        if (matched <= 0f) return 0f;

        float score = matched / queryTokens.size();
        if (queryTokens.size() > 1 && lower.contains(normalizedPhrase)) {
            score += 0.5f;
        }
        return score;
    }

    private static List<String> tokenize(String text) {
        List<String> raw = tokenizeRaw(text == null ? "" : text.toLowerCase(Locale.ROOT));
        Set<String> filtered = new LinkedHashSet<>();
        for (String tok : raw) {
            if (tok.length() >= 2 && !STOP_WORDS.contains(tok)) {
                filtered.add(tok);
            }
        }
        // Fallback if query consisted entirely of stop words
        if (filtered.isEmpty()) {
            filtered.addAll(raw);
        }
        return new ArrayList<>(filtered);
    }

    private static List<String> tokenizeRaw(String lowerText) {
        String[] parts = lowerText.split("[^a-z0-9]+");
        List<String> out = new ArrayList<>(parts.length);
        for (String p : parts) {
            if (!p.isEmpty()) out.add(p);
        }
        return out;
    }
}