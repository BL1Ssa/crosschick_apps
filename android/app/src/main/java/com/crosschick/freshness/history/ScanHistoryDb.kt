package com.crosschick.freshness.history

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.SafetyStatus

/**
 * SQLite lokal (1 tabel). Foto TIDAK disimpan sebagai BLOB (batas jendela kursor Android ±2 MB) — hanya path file.
 * Semua pemanggilan harus dari thread latar (lihat [HistoryRepository]).
 */
internal class ScanHistoryDb(context: Context) : SQLiteOpenHelper(context, NAME, null, VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE $TABLE (
                $ID INTEGER PRIMARY KEY AUTOINCREMENT,
                $CREATED_AT INTEGER NOT NULL,
                $PHOTO_PATH TEXT NOT NULL,
                $FRESHNESS_CLASS TEXT NOT NULL,
                $STATUS TEXT NOT NULL,
                $CONFIDENCE REAL NOT NULL,
                $CONFIDENCE_LEVEL TEXT NOT NULL,
                $PERCENT_LO REAL,
                $PERCENT_HI REAL,
                $REMAINING_LO_H REAL,
                $REMAINING_HI_H REAL,
                $MODEL_VERSION TEXT NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_${TABLE}_created ON $TABLE($CREATED_AT DESC)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Versi 1: belum ada migrasi. Tambahkan langkah ALTER TABLE di sini bila skema berubah (jangan DROP data).
    }

    fun insert(r: ScanRecord): Long = writableDatabase.insertOrThrow(TABLE, null, ContentValues().apply {
        put(CREATED_AT, r.createdAt)
        put(PHOTO_PATH, r.photoPath)
        put(FRESHNESS_CLASS, r.freshnessClass)
        put(STATUS, r.status.name)
        put(CONFIDENCE, r.confidence)
        put(CONFIDENCE_LEVEL, r.confidenceLevel.name)
        put(PERCENT_LO, r.percentRange?.start)
        put(PERCENT_HI, r.percentRange?.endInclusive)
        put(REMAINING_LO_H, r.remainingHoursRange?.start)
        put(REMAINING_HI_H, r.remainingHoursRange?.endInclusive)
        put(MODEL_VERSION, r.modelVersion)
    })

    fun query(limit: Int?): List<ScanRecord> =
        readableDatabase.query(TABLE, null, null, null, null, null, "$CREATED_AT DESC, $ID DESC", limit?.toString())
            .use { c -> buildList { while (c.moveToNext()) add(c.toRecord()) } }

    fun get(id: Long): ScanRecord? =
        readableDatabase.query(TABLE, null, "$ID = ?", arrayOf(id.toString()), null, null, null)
            .use { c -> if (c.moveToFirst()) c.toRecord() else null }

    fun delete(id: Long): Int = writableDatabase.delete(TABLE, "$ID = ?", arrayOf(id.toString()))

    fun deleteAll(): Int = writableDatabase.delete(TABLE, null, null)

    private fun Cursor.toRecord(): ScanRecord {
        fun float(col: String): Float? = getColumnIndexOrThrow(col).let { if (isNull(it)) null else getFloat(it) }
        fun range(lo: String, hi: String): ClosedFloatingPointRange<Float>? {
            val a = float(lo)
            val b = float(hi)
            return if (a != null && b != null) a..b else null
        }
        return ScanRecord(
            id = getLong(getColumnIndexOrThrow(ID)),
            createdAt = getLong(getColumnIndexOrThrow(CREATED_AT)),
            photoPath = getString(getColumnIndexOrThrow(PHOTO_PATH)),
            freshnessClass = getString(getColumnIndexOrThrow(FRESHNESS_CLASS)),
            status = enumOr(getString(getColumnIndexOrThrow(STATUS)), SafetyStatus.UNCERTAIN),
            confidence = getFloat(getColumnIndexOrThrow(CONFIDENCE)),
            confidenceLevel = enumOr(getString(getColumnIndexOrThrow(CONFIDENCE_LEVEL)), ConfidenceLevel.LOW),
            percentRange = range(PERCENT_LO, PERCENT_HI),
            remainingHoursRange = range(REMAINING_LO_H, REMAINING_HI_H),
            modelVersion = getString(getColumnIndexOrThrow(MODEL_VERSION)),
        )
    }

    private inline fun <reified E : Enum<E>> enumOr(name: String?, fallback: E): E =
        runCatching { enumValueOf<E>(name ?: "") }.getOrDefault(fallback)

    companion object {
        const val NAME = "crosschick.db"
        const val VERSION = 1
        const val TABLE = "scan_history"
        const val ID = "id"
        const val CREATED_AT = "created_at"
        const val PHOTO_PATH = "photo_path"
        const val FRESHNESS_CLASS = "freshness_class"
        const val STATUS = "status"
        const val CONFIDENCE = "confidence"
        const val CONFIDENCE_LEVEL = "confidence_level"
        const val PERCENT_LO = "percent_lo"
        const val PERCENT_HI = "percent_hi"
        const val REMAINING_LO_H = "remaining_lo_h"
        const val REMAINING_HI_H = "remaining_hi_h"
        const val MODEL_VERSION = "model_version"
    }
}
