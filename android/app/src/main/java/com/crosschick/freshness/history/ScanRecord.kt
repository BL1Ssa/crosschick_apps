package com.crosschick.freshness.history

import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.SafetyStatus

/** Satu baris tabel `scan_history`: hasil scan yang tersimpan HANYA di perangkat. */
data class ScanRecord(
    val id: Long,
    val createdAt: Long,
    /** File JPEG area yang dinilai, di penyimpanan internal aplikasi (filesDir/history). */
    val photoPath: String,
    /** Label kelas model: "segar" / "tidak_segar". */
    val freshnessClass: String,
    val status: SafetyStatus,
    val confidence: Float,
    val confidenceLevel: ConfidenceLevel,
    val percentRange: ClosedFloatingPointRange<Float>?,
    val remainingHoursRange: ClosedFloatingPointRange<Float>?,
    val modelVersion: String,
)
