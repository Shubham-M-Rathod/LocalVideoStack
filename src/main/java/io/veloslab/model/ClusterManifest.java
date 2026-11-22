package io.veloslab.model;

import java.util.List;

public record ClusterManifest(
    int clusterId,
    long version,
    List<SlabPointer> activeL0Slabs,
    List<SlabPointer> activeL1Slabs,
    List<RetiredSlab> retiredSlabs
) {}
