package io.veloslab.lsm;

import io.veloslab.model.ClusterManifest;

/**
 * Repository for loading and persisting {@link ClusterManifest} records stored
 * in DynamoDB (one item per cluster).  Implementations are provided by the LSM
 * builder agent; this interface lets the search layer compile independently.
 */
public interface ManifestRepository {

    /**
     * Load the current manifest for the given cluster.
     *
     * @param clusterId the cluster whose manifest to fetch
     * @return the manifest, never {@code null}
     * @throws java.util.NoSuchElementException if the cluster has not been initialised
     */
    ClusterManifest load(int clusterId);

    /**
     * Persist (replace) a manifest for the given cluster using an optimistic
     * conditional write on {@link ClusterManifest#version()}.
     *
     * @param manifest the updated manifest to store
     * @return {@code true} if the write succeeded; {@code false} on version conflict
     */
    boolean save(ClusterManifest manifest);
}
