package io.veloslab.slab;

import io.veloslab.model.FrameRecord;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.List;
import java.util.UUID;
import static org.junit.jupiter.api.Assertions.*;

class SlabSerializerTest {

    @Test
    void roundTripSerializeDeserialize() throws IOException {
        SlabSerializer serializer = new SlabSerializer();
        
        List<FrameRecord> records = List.of(
            new FrameRecord(UUID.randomUUID().toString(), "s3://test/video1.mp4", 1000L, 0, new byte[512], null),
            new FrameRecord(UUID.randomUUID().toString(), "s3://test/video2.mp4", 2000L, 0, new byte[512], null)
        );
        
        byte[] slabBytes = serializer.serialize(0, records);
        assertNotNull(slabBytes);
        assertTrue(slabBytes.length > 32, "Slab must have at least a header");
        
        List<FrameRecord> deserialized = serializer.deserialize(slabBytes);
        assertEquals(records.size(), deserialized.size());
        assertEquals(records.get(0).frameId(), deserialized.get(0).frameId());
        assertEquals(records.get(1).videoUri(), deserialized.get(1).videoUri());
        assertEquals(records.get(0).timestampMs(), deserialized.get(0).timestampMs());
    }
    
    @Test
    void slabHeaderMagic() throws IOException {
        SlabSerializer serializer = new SlabSerializer();
        byte[] slab = serializer.serialize(5, List.of(
            new FrameRecord("test-id", "s3://v/x.mp4", 999L, 5, new byte[512], null)
        ));
        // Check magic bytes "VSLB"
        assertEquals('V', (char) slab[0]);
        assertEquals('S', (char) slab[1]);
        assertEquals('L', (char) slab[2]);
        assertEquals('B', (char) slab[3]);
    }
}
