package io.veloslab.model;

public record SlabPointer(
    String bucket,
    String key,
    SlabLevel level,     // L0 or L1
    long minTimestampMs,
    long maxTimestampMs,
    int recordCount,
    long vecSectionEndByte
) {}
