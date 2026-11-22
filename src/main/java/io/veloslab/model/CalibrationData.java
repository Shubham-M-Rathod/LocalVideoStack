package io.veloslab.model;

/** Holds global IVF + SQ8 calibration. All arrays are dimension-indexed [dim=0..511]. */
public record CalibrationData(
    int kClusters,
    float[][] centroids,   // [kClusters][512]
    float[] sq8Scale,      // [512]
    float[] sq8Offset,     // [512]
    long calibratedAt
) {}
