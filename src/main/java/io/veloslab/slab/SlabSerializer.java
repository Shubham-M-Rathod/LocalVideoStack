package io.veloslab.slab;

import com.github.luben.zstd.Zstd;
import io.veloslab.model.FrameRecord;
import org.springframework.stereotype.Component;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.CRC32C;

/**
 * Serialises / deserialises the .vslab binary slab format.
 *
 * <pre>
 * HEADER (32 bytes):
 *   [Magic: 4B "VSLB"] [Version: 2B = 1] [Flags: 2B, Zstd=1]
 *   [ClusterID: 4B] [RecordCount: 4B] [DirectoryOffset: 8B]
 *   [CRC32C: 4B] [vecCompLen: 4B]   ← "reserved" field repurposed to store
 *                                       the compressed vector section length
 *                                       so parseVecSectionBounds is O(1)
 *
 * VECTOR SECTION  : Zstd-compressed block of int8[512] * N (512 B per record raw)
 * METADATA SECTION: Zstd-compressed block:
 *   per record — frame_id(2B len, UTF-8), video_uri(2B len, UTF-8),
 *                timestamp_ms(8B long), thumb_len(4B int), thumb_jpeg(bytes)
 * DIRECTORY (16 bytes * N):
 *   vec_offset(4B), payload_offset(4B), payload_len(4B), timestamp_lo(4B)
 * </pre>
 */
@Component
public class SlabSerializer {

    private static final byte[] MAGIC       = {'V', 'S', 'L', 'B'};
    private static final short  VERSION     = 1;
    private static final short  FLAGS_ZSTD  = 1;
    private static final int    HEADER_SIZE = 32;
    private static final int    VEC_DIM     = 512;
    private static final int    DIR_ENTRY   = 16;

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Builds a complete .vslab byte array for the given cluster and records.
     */
    public byte[] serialize(int clusterId, List<FrameRecord> records) throws IOException {
        int n = records.size();

        // --- Raw vector block -----------------------------------------------
        byte[] rawVecs = new byte[(long) n * VEC_DIM > Integer.MAX_VALUE
                ? Integer.MAX_VALUE : n * VEC_DIM];
        for (int i = 0; i < n; i++) {
            byte[] v = records.get(i).sq8Vector();
            int len  = Math.min(v != null ? v.length : 0, VEC_DIM);
            if (v != null) System.arraycopy(v, 0, rawVecs, i * VEC_DIM, len);
        }
        byte[] compVecs = Zstd.compress(rawVecs);
        int vecCompLen  = compVecs.length;

        // --- Raw metadata block ---------------------------------------------
        byte[] rawMeta  = buildRawMeta(records);
        byte[] compMeta = Zstd.compress(rawMeta);

        // --- Directory ------------------------------------------------------
        int[] payloadOffsets = new int[n];
        int[] payloadLens    = new int[n];
        computeMetaOffsets(records, payloadOffsets, payloadLens);

        ByteArrayOutputStream dirBuf = new ByteArrayOutputStream(n * DIR_ENTRY);
        DataOutputStream dirDos      = new DataOutputStream(dirBuf);
        for (int i = 0; i < n; i++) {
            dirDos.writeInt(i * VEC_DIM);
            dirDos.writeInt(payloadOffsets[i]);
            dirDos.writeInt(payloadLens[i]);
            dirDos.writeInt((int) (records.get(i).timestampMs() & 0xFFFFFFFFL));
        }
        dirDos.flush();
        byte[] directory = dirBuf.toByteArray();

        // --- Layout ---------------------------------------------------------
        long dirOffset = (long) HEADER_SIZE + vecCompLen + compMeta.length;

        // --- CRC32C over body -----------------------------------------------
        CRC32C crc = new CRC32C();
        crc.update(compVecs);
        crc.update(compMeta);
        crc.update(directory);
        int crcValue = (int) crc.getValue();

        // --- Header ---------------------------------------------------------
        ByteBuffer hdr = ByteBuffer.allocate(HEADER_SIZE).order(ByteOrder.BIG_ENDIAN);
        hdr.put(MAGIC);
        hdr.putShort(VERSION);
        hdr.putShort(FLAGS_ZSTD);
        hdr.putInt(clusterId);
        hdr.putInt(n);
        hdr.putLong(dirOffset);
        hdr.putInt(crcValue);
        hdr.putInt(vecCompLen);  // "reserved" field — stores vec compressed length

        // --- Assemble -------------------------------------------------------
        ByteArrayOutputStream out = new ByteArrayOutputStream(
                HEADER_SIZE + vecCompLen + compMeta.length + directory.length);
        out.write(hdr.array());
        out.write(compVecs);
        out.write(compMeta);
        out.write(directory);
        return out.toByteArray();
    }

    /**
     * Fully deserialises a .vslab byte array into a list of FrameRecords.
     */
    public List<FrameRecord> deserialize(byte[] slabBytes) throws IOException {
        ByteBuffer hdr = ByteBuffer.wrap(slabBytes, 0, HEADER_SIZE).order(ByteOrder.BIG_ENDIAN);

        byte[] magic = new byte[4];
        hdr.get(magic);                   // magic
        hdr.getShort();                   // version
        hdr.getShort();                   // flags
        int  clusterId  = hdr.getInt();
        int  n          = hdr.getInt();
        long dirOffset  = hdr.getLong();
        hdr.getInt();                     // crc (skip)
        int  vecCompLen = hdr.getInt();   // "reserved" = vecCompLen

        // Vector section: [HEADER_SIZE, HEADER_SIZE + vecCompLen)
        int vecStart = HEADER_SIZE;
        int vecEnd   = vecStart + vecCompLen;

        // Metadata section: [vecEnd, dirOffset)
        int metaStart = vecEnd;
        int metaEnd   = (int) dirOffset;

        // Decompress
        byte[] rawVecs = Zstd.decompress(slice(slabBytes, vecStart, vecEnd), n * VEC_DIM);
        byte[] rawMeta = Zstd.decompress(slice(slabBytes, metaStart, metaEnd),
                (metaEnd - metaStart) * 8 + 1024);  // generous upper bound

        // Parse metadata
        DataInputStream metaDis = new DataInputStream(new ByteArrayInputStream(rawMeta));
        List<FrameRecord> records = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            String frameId  = readLenPrefixedString(metaDis);
            String videoUri = readLenPrefixedString(metaDis);
            long   tsMs     = metaDis.readLong();
            int    thumbLen = metaDis.readInt();
            byte[] thumb    = null;
            if (thumbLen > 0) {
                thumb = new byte[thumbLen];
                metaDis.readFully(thumb);
            }
            byte[] vec = new byte[VEC_DIM];
            System.arraycopy(rawVecs, i * VEC_DIM, vec, 0, VEC_DIM);
            records.add(new FrameRecord(frameId, videoUri, tsMs, clusterId, vec, thumb));
        }
        return records;
    }

    /**
     * Returns {@code [vecStart, vecEnd]} byte offsets in the slab.
     * Used by the ANN search layer for byte-range S3 fetches.
     */
    public long[] parseVecSectionBounds(byte[] slabBytes) {
        ByteBuffer hdr = ByteBuffer.wrap(slabBytes, 0, HEADER_SIZE).order(ByteOrder.BIG_ENDIAN);
        hdr.position(28);                   // jump to vecCompLen field
        int vecCompLen = hdr.getInt();
        return new long[]{HEADER_SIZE, (long) HEADER_SIZE + vecCompLen};
    }

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------

    private byte[] buildRawMeta(List<FrameRecord> records) throws IOException {
        ByteArrayOutputStream buf = new ByteArrayOutputStream();
        DataOutputStream dos      = new DataOutputStream(buf);
        for (FrameRecord r : records) {
            writeLenPrefixedString(dos, r.frameId());
            writeLenPrefixedString(dos, r.videoUri());
            dos.writeLong(r.timestampMs());
            byte[] thumb = r.thumbnailJpeg();
            if (thumb != null && thumb.length > 0) {
                dos.writeInt(thumb.length);
                dos.write(thumb);
            } else {
                dos.writeInt(0);
            }
        }
        dos.flush();
        return buf.toByteArray();
    }

    private void computeMetaOffsets(List<FrameRecord> records,
                                    int[] offsets, int[] lens) {
        int cursor = 0;
        for (int i = 0; i < records.size(); i++) {
            FrameRecord r   = records.get(i);
            offsets[i]      = cursor;
            int len         = 0;
            len += 2 + r.frameId().getBytes(StandardCharsets.UTF_8).length;
            len += 2 + r.videoUri().getBytes(StandardCharsets.UTF_8).length;
            len += 8;  // timestampMs
            len += 4;  // thumbLen field
            if (r.thumbnailJpeg() != null) len += r.thumbnailJpeg().length;
            lens[i]  = len;
            cursor  += len;
        }
    }

    private static void writeLenPrefixedString(DataOutputStream dos, String s) throws IOException {
        byte[] bytes = (s != null ? s : "").getBytes(StandardCharsets.UTF_8);
        dos.writeShort(bytes.length);
        dos.write(bytes);
    }

    private static String readLenPrefixedString(DataInputStream dis) throws IOException {
        int len   = dis.readShort() & 0xFFFF;
        byte[] b  = new byte[len];
        dis.readFully(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    private static byte[] slice(byte[] src, int from, int to) {
        byte[] out = new byte[to - from];
        System.arraycopy(src, from, out, 0, to - from);
        return out;
    }
}
