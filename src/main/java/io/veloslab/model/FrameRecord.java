package io.veloslab.model;

public record FrameRecord(
    String frameId,       // UUID string
    String videoUri,
    long timestampMs,
    int clusterId,
    byte[] sq8Vector,     // int8[512] stored as byte[512]
    byte[] thumbnailJpeg  // nullable, <= 10 KB
) {}
