package net.vulkanmod.render.vertex.format;

public abstract class I32_SNorm {
    private static final float NORM_INV = 1.0f / 127.0f;

    public static int packNormal(float x, float y, float z) {
        int ix = Math.round(Math.max(-1.0f, Math.min(1.0f, x)) * 127.0f);
        int iy = Math.round(Math.max(-1.0f, Math.min(1.0f, y)) * 127.0f);
        int iz = Math.round(Math.max(-1.0f, Math.min(1.0f, z)) * 127.0f);

        return (ix & 0xFF) | ((iy & 0xFF) << 8) | ((iz & 0xFF) << 16);
    }

    public static int packNormal(int x, int y, int z) {
        return (x & 0xFF) | (y & 0xFF) << 8|  (z & 0xFF) << 16;
    }

    public static float unpackX(int i) {
        return (byte)(i & 0xFF) * NORM_INV;
    }

    public static float unpackY(int i) {
        return (byte)((i >> 8) & 0xFF) * NORM_INV;
    }

    public static float unpackZ(int i) {
        return (byte)((i >> 16) & 0xFF) * NORM_INV;
    }
}
