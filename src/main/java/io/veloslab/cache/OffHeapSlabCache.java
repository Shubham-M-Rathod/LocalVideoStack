package io.veloslab.cache;

import io.veloslab.config.VeloSlabProperties;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Comparator;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Off-heap slab cache backed by {@link java.lang.foreign.MemorySegment} and a
 * shared {@link java.lang.foreign.Arena}.
 *
 * <p>All slab bytes are allocated outside the JVM heap, keeping GC pressure low
 * even when hundreds of MB of vector data are cached.  The cache is bounded by
 * {@code veloslab.cache.max-direct-bytes}; when that limit is approached the
 * oldest entries (by {@code lastAccessMs}) are evicted to make room.
 *
 * <p>Thread-safe.  Requires Java 21+ (stable FFM API).
 */
@Component
public class OffHeapSlabCache {

    private static final Logger log = LoggerFactory.getLogger(OffHeapSlabCache.class);

    // Shared arena – all segments are released when the arena is closed.
    private final Arena arena = Arena.ofShared();

    private long maxBytes;
    private final ConcurrentHashMap<String, CachedEntry> entries = new ConcurrentHashMap<>();
    private final AtomicLong usedBytes = new AtomicLong(0);

    private final VeloSlabProperties props;

    public OffHeapSlabCache(VeloSlabProperties props) {
        this.props = props;
    }

    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------

    @PostConstruct
    public void init() {
        this.maxBytes = props.getCache().getMaxDirectBytes();
        log.info("OffHeapSlabCache initialised – maxBytes={} ({} MB)",
                maxBytes, maxBytes / (1024 * 1024));
    }

    @PreDestroy
    public void close() {
        try {
            arena.close();
            log.info("OffHeapSlabCache arena closed – released all off-heap segments");
        } catch (Exception e) {
            log.warn("Error closing off-heap arena", e);
        }
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Store {@code data} under {@code key}.  If the cache is full, the oldest
     * entries (by last-access time) are evicted until there is enough space.
     *
     * @param key  cache key (e.g. {@code "bucket/slab-key"})
     * @param data bytes to cache; copied into off-heap memory
     */
    public void put(String key, byte[] data) {
        if (data == null || data.length == 0) return;

        // Evict oldest entries until we have room.
        while (usedBytes.get() + data.length > maxBytes) {
            evictOldest();
            // Guard against pathological case where a single entry is larger than maxBytes.
            if (usedBytes.get() == 0) break;
        }

        // Allocate off-heap and copy.
        MemorySegment seg = arena.allocate(data.length);
        MemorySegment.copy(MemorySegment.ofArray(data), 0, seg, 0, data.length);

        CachedEntry entry = new CachedEntry(seg, data.length, System.currentTimeMillis());
        CachedEntry prev = entries.put(key, entry);
        if (prev != null) {
            // Replace – release old accounting (segment freed on arena close).
            usedBytes.addAndGet(-prev.sizeBytes());
        }
        usedBytes.addAndGet(data.length);
        log.debug("Cache PUT key={} size={} usedBytes={}", key, data.length, usedBytes.get());
    }

    /**
     * Retrieve bytes stored under {@code key}, updating the access timestamp.
     *
     * @param key cache key
     * @return the cached bytes, or {@link Optional#empty()} on a miss
     */
    public Optional<byte[]> get(String key) {
        CachedEntry entry = entries.get(key);
        if (entry == null) return Optional.empty();

        // Refresh access time (replace with updated entry).
        CachedEntry refreshed = new CachedEntry(entry.segment(), entry.sizeBytes(), System.currentTimeMillis());
        entries.replace(key, entry, refreshed); // best-effort; harmless race

        // Copy off-heap back to a Java byte[].
        byte[] out = new byte[(int) entry.sizeBytes()];
        MemorySegment.copy(entry.segment(), 0, MemorySegment.ofArray(out), 0, out.length);
        return Optional.of(out);
    }

    /**
     * Explicitly evict a single entry.
     * The underlying off-heap segment is not freed immediately (it will be released
     * when the shared arena is closed); only the accounting is updated.
     *
     * @param key cache key to evict
     */
    public void evict(String key) {
        CachedEntry removed = entries.remove(key);
        if (removed != null) {
            usedBytes.addAndGet(-removed.sizeBytes());
            log.debug("Cache EVICT key={} freed={} usedBytes={}", key, removed.sizeBytes(), usedBytes.get());
        }
    }

    /**
     * @return the number of bytes currently occupied in off-heap memory.
     */
    public long usedBytes() {
        return usedBytes.get();
    }

    // -------------------------------------------------------------------------
    // Internal
    // -------------------------------------------------------------------------

    /** Evict the entry with the smallest {@code lastAccessMs} (oldest). */
    private void evictOldest() {
        entries.entrySet().stream()
                .min(Comparator.comparingLong(e -> e.getValue().lastAccessMs()))
                .map(e -> e.getKey())
                .ifPresent(this::evict);
    }

    // -------------------------------------------------------------------------
    // Value types
    // -------------------------------------------------------------------------

    /**
     * An immutable snapshot of one cached slab entry.
     *
     * @param segment      the off-heap {@link MemorySegment} holding the raw bytes
     * @param sizeBytes    number of bytes in {@code segment}
     * @param lastAccessMs epoch-ms of the most recent {@link #get} (or {@link #put})
     */
    record CachedEntry(MemorySegment segment, long sizeBytes, long lastAccessMs) {}
}
