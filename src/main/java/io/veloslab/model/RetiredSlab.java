package io.veloslab.model;

public record RetiredSlab(
    String bucket,
    String key,
    long deleteAfterEpochMs
) {}
