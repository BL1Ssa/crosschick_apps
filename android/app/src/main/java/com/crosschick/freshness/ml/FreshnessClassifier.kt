package com.crosschick.freshness.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import java.io.FileNotFoundException
import java.nio.ByteBuffer

/**
 * Wrapper Kotlin untuk inference C++ (TensorFlow Lite) MobileNetV4-Conv-Small R224 + FreshnessScorer.
 * Semua proses berjalan offline di perangkat. Panggil [close] saat tidak dipakai (lihat [FreshnessRepository]).
 */
class FreshnessClassifier private constructor(
    private var handle: Long,
    val labels: List<String>,
    val calibration: Calibration,
    val hasStorageOutput: Boolean,
) : AutoCloseable {

    /** Galeri / foto dari layar live. [crop] null → center-crop (alur galeri). */
    @Synchronized
    fun classify(bitmap: Bitmap, crop: CropSpec? = null): FreshnessResult {
        check(handle != 0L) { "Classifier sudah ditutup" }
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap
        else bitmap.copy(Bitmap.Config.ARGB_8888, false)
        val raw = FreshnessNative.classifyBitmap(
            handle, argb, crop?.x0 ?: 0, crop?.y0 ?: 0, crop?.side ?: 0, crop?.rotationDegrees ?: 0,
        )
        return parse(raw)
    }

    /** Frame CameraX (ImageAnalysis RGBA_8888, plane[0]). */
    @Synchronized
    fun classifyFrame(rgba: ByteBuffer, width: Int, height: Int, rowStride: Int, crop: CropSpec): FreshnessResult {
        check(handle != 0L) { "Classifier sudah ditutup" }
        val raw = FreshnessNative.classifyFrame(
            handle, rgba, width, height, rowStride, crop.x0, crop.y0, crop.side, crop.rotationDegrees,
        )
        return parse(raw)
    }

    private fun parse(raw: FloatArray): FreshnessResult {
        val n = raw.size - FreshnessNative.OUT_PROBABILITIES
        val hasTime = raw[FreshnessNative.OUT_HAS_TIME] > 0.5f
        val flags = raw[FreshnessNative.OUT_QUALITY_FLAGS].toInt()
        val classIndex = raw[FreshnessNative.OUT_CLASS_INDEX].toInt()
        return FreshnessResult(
            classIndex = classIndex,
            label = labelAt(classIndex),
            isFresh = raw[FreshnessNative.OUT_IS_FRESH] > 0.5f,
            pSpoiled = raw[FreshnessNative.OUT_P_SPOILED],
            confidence = raw[FreshnessNative.OUT_CONFIDENCE],
            confidenceLevel = ConfidenceLevel.entries[raw[FreshnessNative.OUT_CONFIDENCE_LEVEL].toInt().coerceIn(0, 2)],
            status = SafetyStatus.entries[
                raw[FreshnessNative.OUT_STATUS].toInt().coerceIn(0, SafetyStatus.entries.lastIndex)
            ],
            storageHours = if (hasTime) raw[FreshnessNative.OUT_STORAGE_H] else null,
            percentRange = if (hasTime) raw[FreshnessNative.OUT_PERCENT_LO]..raw[FreshnessNative.OUT_PERCENT_HI] else null,
            remainingHoursRange = if (hasTime) {
                raw[FreshnessNative.OUT_REMAINING_LO]..raw[FreshnessNative.OUT_REMAINING_HI]
            } else {
                null
            },
            probabilities = (0 until n).map { labelAt(it) to raw[FreshnessNative.OUT_PROBABILITIES + it] },
            quality = QualityHints(
                tooDark = flags and FreshnessNative.QUALITY_TOO_DARK != 0,
                tooBright = flags and FreshnessNative.QUALITY_TOO_BRIGHT != 0,
                blurry = flags and FreshnessNative.QUALITY_BLURRY != 0,
                notMeat = flags and FreshnessNative.QUALITY_NOT_MEAT != 0,
                meatFraction = raw[FreshnessNative.OUT_MEAT_FRACTION],
                meanLuma = raw[FreshnessNative.OUT_MEAN_LUMA],
                clippedFraction = raw[FreshnessNative.OUT_CLIPPED_FRACTION],
                blurVariance = raw[FreshnessNative.OUT_BLUR_VARIANCE],
            ),
            preprocessMs = raw[FreshnessNative.OUT_PREPROCESS_MS],
            inferenceMs = raw[FreshnessNative.OUT_INFERENCE_MS],
        )
    }

    private fun labelAt(i: Int) = labels.getOrElse(i) { "class_$i" }

    @Synchronized
    override fun close() {
        if (handle != 0L) {
            FreshnessNative.destroy(handle)
            handle = 0L
        }
    }

    companion object {
        private const val TAG = "FreshnessClassifier"
        const val MODEL_ASSET = "freshness_model.tflite"
        const val LABELS_ASSET = "labels.txt"
        const val CALIBRATION_ASSET = "calibration.json"
        private val SPOILED_LABELS = listOf("tidak_segar", "busuk")

        /** Operasi berat (membaca & menyiapkan model) → panggil dari background thread. */
        fun create(
            context: Context,
            modelAsset: String = MODEL_ASSET,
            labelsAsset: String = LABELS_ASSET,
            calibrationAsset: String = CALIBRATION_ASSET,
            numThreads: Int = 4,
        ): FreshnessClassifier {
            val labels = context.assets.open(labelsAsset).bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
            val calibration = try {
                Calibration.parse(context.assets.open(calibrationAsset).bufferedReader().use { it.readText() })
            } catch (e: FileNotFoundException) {
                Log.w(TAG, "$calibrationAsset tidak ada, memakai kalibrasi bawaan", e)
                Calibration.DEFAULT
            }
            val handle = FreshnessNative.create(context.assets, modelAsset, numThreads)
            val numClasses = FreshnessNative.numClasses(handle)
            if (numClasses != labels.size) {
                FreshnessNative.destroy(handle)
                throw IllegalStateException(
                    "Jumlah label ($labelsAsset: ${labels.size}) tidak sama dengan output model ($numClasses)"
                )
            }
            val spoiledIndex = labels.indexOfFirst { it in SPOILED_LABELS }
            FreshnessNative.configure(handle, calibration.toNativeConfig(spoiledIndex))
            return FreshnessClassifier(handle, labels, calibration, FreshnessNative.hasStorageOutput(handle))
        }
    }
}
