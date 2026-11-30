package com.crosschick.freshness.util

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import com.crosschick.freshness.ml.CropSpec
import java.io.File
import kotlin.math.max

object ImageUtils {

    private const val TEMP_DIR = "scan"

    /** Sisi minimum hasil decode area kotak (≈ skala ROI training: ROI img1024 ±600–770 px → 224). */
    private const val REGION_MIN_SIDE = 512

    /**
     * Foto ImageCapture (JPEG di memori) → Bitmap HANYA area [crop], diputar tegak.
     * Memakai BitmapRegionDecoder + inSampleSize agar foto 12 MP tidak di-decode utuh (hemat RAM).
     */
    fun decodeJpegRegion(image: ImageProxy, crop: CropSpec): Bitmap {
        val buffer = image.planes[0].buffer.duplicate().apply { rewind() }
        val bytes = ByteArray(buffer.remaining()).also { buffer.get(it) }
        val decoder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            BitmapRegionDecoder.newInstance(bytes, 0, bytes.size)
        } else {
            legacyRegionDecoder(bytes)
        } ?: throw IllegalArgumentException("JPEG tidak dapat dibaca")
        try {
            var sample = 1
            while (crop.side / (sample * 2) >= REGION_MIN_SIDE) sample *= 2
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val rect = Rect(crop.x0, crop.y0, crop.x0 + crop.side, crop.y0 + crop.side)
            val region = decoder.decodeRegion(rect, opts) ?: throw IllegalStateException("Area foto gagal di-decode")
            if (crop.rotationDegrees == 0) return region
            val matrix = Matrix().apply { postRotate(crop.rotationDegrees.toFloat()) }
            return Bitmap.createBitmap(region, 0, 0, region.width, region.height, matrix, true)
        } finally {
            decoder.recycle()
        }
    }

    @Suppress("DEPRECATION")
    private fun legacyRegionDecoder(bytes: ByteArray): BitmapRegionDecoder? =
        BitmapRegionDecoder.newInstance(bytes, 0, bytes.size, false)

    /** Simpan sementara (lossless) di cache aplikasi; dihapus setelah halaman detail ditutup. */
    fun saveTempPng(cacheDir: File, bitmap: Bitmap): File {
        val dir = File(cacheDir, TEMP_DIR).apply { mkdirs() }
        val file = File(dir, "capture_${System.currentTimeMillis()}.png")
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        return file
    }

    /** Potongan persegi di tengah (= area yang dinilai C++ CenterCrop). Bitmap yang sudah persegi dikembalikan apa adanya. */
    fun centerSquare(src: Bitmap): Bitmap {
        if (src.width == src.height) return src
        val side = minOf(src.width, src.height)
        return Bitmap.createBitmap(src, (src.width - side) / 2, (src.height - side) / 2, side, side)
    }

    /** Hapus sisa foto sementara kamera live (foto riwayat disimpan terpisah di filesDir/history). */
    fun clearTemp(cacheDir: File) {
        File(cacheDir, TEMP_DIR).listFiles()?.forEach { it.delete() }
    }

    /** Decode Uri -> Bitmap ARGB_8888 (software), orientasi EXIF dikoreksi, sisi terpanjang <= [maxSide]. */
    fun loadBitmap(context: Context, uri: Uri, maxSide: Int = 1024): Bitmap {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            return ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val longest = max(info.size.width, info.size.height)
                if (longest > maxSide) {
                    val scale = maxSide.toFloat() / longest
                    decoder.setTargetSize(
                        (info.size.width * scale).toInt().coerceAtLeast(1),
                        (info.size.height * scale).toInt().coerceAtLeast(1),
                    )
                }
            }
        }

        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSide) sample *= 2

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bitmap = resolver.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalArgumentException("Gambar tidak dapat dibaca")

        val rotation = resolver.openInputStream(uri)?.use { ExifInterface(it).rotationDegrees } ?: 0
        if (rotation == 0) return bitmap
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }
}
