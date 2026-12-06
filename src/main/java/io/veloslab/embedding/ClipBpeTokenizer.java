package io.veloslab.embedding;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java CLIP byte-level BPE tokenizer matching {@code open_clip.tokenizer.SimpleTokenizer}.
 */
public class ClipBpeTokenizer {

    private static final Pattern TOKEN_PATTERN = Pattern.compile(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+",
            Pattern.CASE_INSENSITIVE
    );

    private final long sotTokenId;
    private final long eotTokenId;
    private final int contextLength;
    private final Map<String, Integer> encoder;
    private final Map<String, Integer> bpeRanks;
    private final String[] byteEncoder;

    private ClipBpeTokenizer(long sotTokenId,
                             long eotTokenId,
                             int contextLength,
                             Map<String, Integer> encoder,
                             Map<String, Integer> bpeRanks) {
        this.sotTokenId = sotTokenId;
        this.eotTokenId = eotTokenId;
        this.contextLength = contextLength;
        this.encoder = encoder;
        this.bpeRanks = bpeRanks;
        this.byteEncoder = buildByteEncoder();
    }

    public static ClipBpeTokenizer load(File jsonFile) {
        ObjectMapper mapper = new ObjectMapper();
        JsonNode root = mapper.readTree(jsonFile);
        JsonNode encNode = root.get("encoder");
        JsonNode mergesNode = root.get("merges");
        if (encNode == null || mergesNode == null || !encNode.isObject() || !mergesNode.isArray()) {
            throw new IllegalArgumentException("tokenizer.json does not contain CLIP BPE encoder/merges");
        }

        long sot = root.has("sot_token_id") ? root.get("sot_token_id").asLong() : 49406L;
        long eot = root.has("eot_token_id") ? root.get("eot_token_id").asLong() : 49407L;
        int ctx = root.has("context_length") ? root.get("context_length").asInt() : 77;

        Map<String, Integer> encoder = new HashMap<>(encNode.size() * 2);
        for (var entry : encNode.properties()) {
            encoder.put(entry.getKey(), entry.getValue().asInt());
        }

        Map<String, Integer> bpeRanks = new HashMap<>(mergesNode.size() * 2);
        int rank = 0;
        for (JsonNode m : mergesNode) {
            bpeRanks.put(m.asString(), rank++);
        }

        return new ClipBpeTokenizer(sot, eot, ctx, encoder, bpeRanks);
    }

    public long[] tokenize(String text) {
        long[] ids = new long[contextLength];
        ids[0] = sotTokenId;
        int pos = 1;

        String cleaned = text == null ? "" : text.trim().replaceAll("\\s+", " ").toLowerCase(Locale.ROOT);
        Matcher matcher = TOKEN_PATTERN.matcher(cleaned);
        while (matcher.find() && pos < contextLength - 1) {
            String rawToken = matcher.group();
            byte[] utf8 = rawToken.getBytes(StandardCharsets.UTF_8);
            StringBuilder encoded = new StringBuilder(utf8.length);
            for (byte b : utf8) {
                encoded.append(byteEncoder[b & 0xFF]);
            }
            for (String bpeToken : bpe(encoded.toString())) {
                Integer id = encoder.get(bpeToken);
                if (id != null && pos < contextLength - 1) {
                    ids[pos++] = id;
                }
            }
        }
        ids[pos] = eotTokenId;
        return ids;
    }

    private List<String> bpe(String token) {
        if (token.isEmpty()) return List.of();
        List<String> word = new ArrayList<>(token.length());
        for (int i = 0; i < token.length(); i++) {
            String ch = String.valueOf(token.charAt(i));
            word.add(i == token.length() - 1 ? ch + "</w>" : ch);
        }
        if (word.size() == 1) return word;

        while (word.size() > 1) {
            String bestPair = null;
            int bestRank = Integer.MAX_VALUE;
            for (int i = 0; i < word.size() - 1; i++) {
                String pair = word.get(i) + " " + word.get(i + 1);
                Integer rank = bpeRanks.get(pair);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestPair = pair;
                }
            }
            if (bestPair == null) break;

            int sp = bestPair.indexOf(' ');
            String first = bestPair.substring(0, sp);
            String second = bestPair.substring(sp + 1);

            List<String> next = new ArrayList<>(word.size());
            int i = 0;
            while (i < word.size()) {
                if (i < word.size() - 1 && word.get(i).equals(first) && word.get(i + 1).equals(second)) {
                    next.add(first + second);
                    i += 2;
                } else {
                    next.add(word.get(i));
                    i += 1;
                }
            }
            word = next;
        }
        return word;
    }

    private static String[] buildByteEncoder() {
        String[] table = new String[256];
        boolean[] present = new boolean[256];
        for (int b = '!'; b <= '~'; b++) {
            table[b] = String.valueOf((char) b);
            present[b] = true;
        }
        for (int b = 0xA1; b <= 0xAC; b++) {
            table[b] = String.valueOf((char) b);
            present[b] = true;
        }
        for (int b = 0xAE; b <= 0xFF; b++) {
            table[b] = String.valueOf((char) b);
            present[b] = true;
        }
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            if (!present[b]) {
                table[b] = String.valueOf((char) (256 + extra));
                extra++;
            }
        }
        return table;
    }
}
