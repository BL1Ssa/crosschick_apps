package com.crosschick.freshness.ml

import android.content.res.AssetManager
import android.graphics.Bitmap
import java.nio.ByteBuffer

/** Deklarasi fungsi native (implementasi di src/main/cpp/freshness_jni.cpp). */
internal object FreshnessNative {
    init {
        System.loadLibrary("freshness_jni")
    }

    // Indeks FloatArray hasil classifyBitmap/classifyFrame — WAJIB sinkron dengan enum `Out` di freshness_jni.cpp.
    const val OUT_PREPROCESS_MS = 0
    const val OUT_INFERENCE_MS = 1
    const val OUT_HAS_TIME = 2
    const val OUT_STORAGE_H = 3
    const val OUT_IS_FRESH = 4
    const val OUT_P_SPOILED = 5
    const val OUT_CONFIDENCE = 6
    const val OUT_CONFIDENCE_LEVEL = 7
    const val OUT_STATUS = 8
    const val OUT_PERCENT_LO = 9
    const val OUT_PERCENT_HI = 10
    const val OUT_REMAINING_LO = 11
    const val OUT_REMAINING_HI = 12
    const val OUT_QUALITY_FLAGS = 13
    const val OUT_MEAT_FRACTION = 14
    const val OUT_MEAN_LUMA = 15
    const val OUT_CLIPPED_FRACTION = 16
    const val OUT_BLUR_VARIANCE = 17
    const val OUT_CLASS_INDEX = 18
    const val OUT_HAS_GATE = 19
    const val OUT_CHICKEN_LOGIT = 20
    const val OUT_GATE_MS = 21
    /** Probabilitas selalu di ekor array (panjang = jumlah kelas). */
    const val OUT_PROBABILITIES = 22

    // Bit flag kualitas — sinkron dengan enum QualityFlag di freshness_scorer.h.
    const val QUALITY_TOO_DARK = 1
    const val QUALITY_TOO_BRIGHT = 2
    const val QUALITY_BLURRY = 4
    const val QUALITY_NOT_MEAT = 8
    const val QUALITY_NOT_CHICKEN = 16

    /** Panjang FloatArray configure() — urutan didefinisikan di [Calibration.toNativeConfig]. */
    const val CFG_COUNT = 15

    external fun create(assetManager: AssetManager, modelAsset: String, numThreads: Int): Long

    external fun configure(handle: Long, config: FloatArray)

    /** Gerbang "bukan ayam" (model kedua, handle terpisah). Operasi berat → panggil dari background thread. */
    external fun createGate(assetManager: AssetManager, modelAsset: String, numThreads: Int): Long

    external fun destroyGate(gateHandle: Long)

    /** Bitmap wajib ARGB_8888. side <= 0 → center-crop. [gateHandle] 0 → tanpa gerbang. */
    external fun classifyBitmap(
        handle: Long, gateHandle: Long, bitmap: Bitmap, x0: Int, y0: Int, side: Int, rotation: Int,
    ): FloatArray

    /** Frame CameraX RGBA_8888: [rgba] = ByteBuffer direct plane[0]. Selalu TANPA gerbang (performa live). */
    external fun classifyFrame(
        handle: Long, rgba: ByteBuffer, width: Int, height: Int, rowStride: Int,
        x0: Int, y0: Int, side: Int, rotation: Int,
    ): FloatArray

    external fun numClasses(handle: Long): Int

    external fun hasStorageOutput(handle: Long): Boolean

    external fun destroy(handle: Long)
}
