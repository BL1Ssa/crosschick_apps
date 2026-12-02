package com.crosschick.freshness.history

import android.content.Context
import android.graphics.Bitmap
import com.crosschick.freshness.ml.FreshnessResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

/**
 * Riwayat scan offline: baris di SQLite ([ScanHistoryDb]) + foto JPEG di filesDir/history.
 * Data tidak pernah keluar dari perangkat (tanpa INTERNET; allowBackup=false). Semua fungsi berjalan di Dispatchers.IO.
 */
object HistoryRepository {

    /**
     * Model yang menilai (dicatat per baris untuk pelaporan). Perbarui bila model di assets diganti.
     * Format: <model kesegaran>-<kuantisasi>-<SHA-256 8 hex> + gerbang "bukan ayam" (fitur, FPR, kuantisasi, hash).
     */
    const val MODEL_VERSION = "A2_market_final-fp16-7d031dd6+gate-ImageNet1280-fpr5-fp16-18315011"

    private const val DIR = "history"
    private const val PHOTO_MAX_SIDE = 512
    private const val JPEG_QUALITY = 90

    @Volatile
    private var db: ScanHistoryDb? = null

    private fun db(context: Context): ScanHistoryDb =
        db ?: synchronized(this) { db ?: ScanHistoryDb(context.applicationContext).also { db = it } }

    private fun photoDir(context: Context) = File(context.filesDir, DIR).apply { mkdirs() }

    /** Simpan foto (area yang dinilai) + hasil. Bila gagal menulis baris, file foto ikut dihapus. */
    suspend fun save(context: Context, photo: Bitmap, result: FreshnessResult, createdAt: Long): ScanRecord =
        withContext(Dispatchers.IO) {
            val file = File(photoDir(context), "scan_$createdAt.jpg")
            val scaled = scaleDown(photo, PHOTO_MAX_SIDE)
            FileOutputStream(file).use { scaled.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it) }
            if (scaled !== photo) scaled.recycle()
            val record = ScanRecord(
                id = 0,
                createdAt = createdAt,
                photoPath = file.absolutePath,
                freshnessClass = result.label,
                status = result.status,
                confidence = result.confidence,
                confidenceLevel = result.confidenceLevel,
                percentRange = result.percentRange,
                remainingHoursRange = result.remainingHoursRange,
                modelVersion = MODEL_VERSION,
            )
            try {
                record.copy(id = db(context).insert(record))
            } catch (e: Exception) {
                file.delete()
                throw e
            }
        }

    suspend fun latest(context: Context, limit: Int): List<ScanRecord> =
        withContext(Dispatchers.IO) { db(context).query(limit) }

    suspend fun all(context: Context): List<ScanRecord> = withContext(Dispatchers.IO) { db(context).query(null) }

    suspend fun get(context: Context, id: Long): ScanRecord? = withContext(Dispatchers.IO) { db(context).get(id) }

    suspend fun delete(context: Context, record: ScanRecord) = withContext(Dispatchers.IO) {
        db(context).delete(record.id)
        File(record.photoPath).delete()
    }

    /** Hapus semua baris + semua foto riwayat. */
    suspend fun deleteAll(context: Context) = withContext(Dispatchers.IO) {
        db(context).deleteAll()
        photoDir(context).listFiles()?.forEach { it.delete() }
    }

    private fun scaleDown(src: Bitmap, maxSide: Int): Bitmap {
        val longest = maxOf(src.width, src.height)
        if (longest <= maxSide) return src
        val s = maxSide.toFloat() / longest
        return Bitmap.createScaledBitmap(src, (src.width * s).toInt().coerceAtLeast(1), (src.height * s).toInt().coerceAtLeast(1), true)
    }
}
