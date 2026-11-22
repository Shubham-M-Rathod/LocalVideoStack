package io.veloslab.lsm;

import io.veloslab.model.FrameRecord;

/**
 * Write-Ahead Log writer.  Accepts ingested {@link FrameRecord} objects, buffers
 * them in an in-memory WAL, and flushes to L0 slabs on the configured thresholds
 * ({@code veloslab.lsm.l0-flush-threshold} / {@code veloslab.lsm.l0-flush-size-bytes}).
 *
 * <p>Thread-safe; concurrent callers may call {@link #ingest} without external
 * synchronisation.
 */
public interface WalWriter {

    /**
     * Append a frame record to the WAL.  The call returns as soon as the record is
     * durably buffered; actual S3 / DynamoDB writes happen asynchronously.
     *
     * @param record the ingested frame record (must not be {@code null})
     */
    void ingest(FrameRecord record);

    /**
     * Force an immediate flush of all buffered entries to a new L0 slab regardless
     * of the configured thresholds.  Blocks until the flush completes.
     */
    void flush();
}
