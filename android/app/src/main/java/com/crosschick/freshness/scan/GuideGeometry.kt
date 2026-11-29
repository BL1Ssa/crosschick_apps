package com.crosschick.freshness.scan

import com.crosschick.freshness.ml.CropSpec
import kotlin.math.roundToInt

/**
 * Geometri kotak panduan: persegi di tengah area yang terlihat, sisi = [GUIDE_FRACTION] × sisi pendek.
 * Fungsi murni (tanpa kelas Android) agar dapat diuji unit.
 *
 * Layar dan buffer kamera memakai kotak yang SAMA karena CameraX ViewPort membuat `ImageProxy.cropRect` = area yang
 * terlihat di PreviewView. Rotasi buffer di sekitar pusatnya tidak mengubah pusat kotak maupun sisi pendek area,
 * sehingga kotak di buffer cukup dihitung dari cropRect; rotasi diterapkan oleh C++ saat menulis input model.
 */
object GuideGeometry {
    const val GUIDE_FRACTION = 0.70f

    data class Box(val left: Float, val top: Float, val size: Float) {
        val right: Float get() = left + size
        val bottom: Float get() = top + size
    }

    /** Kotak panduan di koordinat view (piksel). */
    fun boxInView(viewWidth: Int, viewHeight: Int, fraction: Float = GUIDE_FRACTION): Box {
        val size = fraction * minOf(viewWidth, viewHeight)
        return Box((viewWidth - size) / 2f, (viewHeight - size) / 2f, size)
    }

    /**
     * Kotak panduan di koordinat buffer.
     * @param cropLeft/cropTop/cropWidth/cropHeight `ImageProxy.cropRect` (area terlihat, sebelum rotasi)
     * @param rotationDegrees `ImageProxy.imageInfo.rotationDegrees`
     */
    fun cropForBuffer(
        cropLeft: Int, cropTop: Int, cropWidth: Int, cropHeight: Int,
        bufferWidth: Int, bufferHeight: Int, rotationDegrees: Int,
        fraction: Float = GUIDE_FRACTION,
    ): CropSpec {
        val maxSide = minOf(bufferWidth, bufferHeight)
        val side = (fraction * minOf(cropWidth, cropHeight)).roundToInt().coerceIn(1, maxSide)
        val cx = cropLeft + cropWidth / 2f
        val cy = cropTop + cropHeight / 2f
        val x0 = (cx - side / 2f).roundToInt().coerceIn(0, bufferWidth - side)
        val y0 = (cy - side / 2f).roundToInt().coerceIn(0, bufferHeight - side)
        return CropSpec(x0, y0, side, ((rotationDegrees % 360) + 360) % 360)
    }
}
