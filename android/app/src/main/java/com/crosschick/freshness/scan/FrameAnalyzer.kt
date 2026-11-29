package com.crosschick.freshness.scan

import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import com.crosschick.freshness.ml.FreshnessClassifier
import com.crosschick.freshness.ml.FreshnessResult

/**
 * ImageAnalysis.Analyzer: menilai area kotak panduan pada frame RGBA_8888.
 * - Throttle ≤ 1000/[minIntervalMs] penilaian per detik (hemat baterai & panas; label cukup diperbarui ±10×/detik).
 * - Setiap ImageProxy SELALU ditutup (bila tidak, CameraX berhenti mengirim frame).
 */
class FrameAnalyzer(
    private val classifier: () -> FreshnessClassifier?,
    private val onResult: (FreshnessResult, Long) -> Unit,
    private val onError: (Throwable) -> Unit,
    private val minIntervalMs: Long = 100L,
) : ImageAnalysis.Analyzer {

    private var lastRunMs = 0L

    override fun analyze(image: ImageProxy) {
        image.use { img ->
            val c = classifier() ?: return
            val now = SystemClock.elapsedRealtime()
            if (now - lastRunMs < minIntervalMs) return
            lastRunMs = now
            val plane = img.planes[0]
            val rect = img.cropRect
            val crop = GuideGeometry.cropForBuffer(
                rect.left, rect.top, rect.width(), rect.height(),
                img.width, img.height, img.imageInfo.rotationDegrees,
            )
            try {
                onResult(c.classifyFrame(plane.buffer, img.width, img.height, plane.rowStride, crop), now)
            } catch (e: RuntimeException) {
                onError(e)
            }
        }
    }
}
