package io.veloslab.model;

public record SearchResult(
    String frameId,
    String videoUri,
    long timestampMs,
    float score
) {}
