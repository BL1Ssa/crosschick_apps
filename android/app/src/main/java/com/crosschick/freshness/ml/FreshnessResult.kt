package com.crosschick.freshness.ml

/** Area persegi yang dinilai, dalam koordinat buffer; [rotationDegrees] = rotasi searah jarum jam agar tegak. */
data class CropSpec(val x0: Int, val y0: Int, val side: Int, val rotationDegrees: Int = 0)

enum class ConfidenceLevel { LOW, MEDIUM, HIGH }

enum class SafetyStatus {
    /** Segar, kedua head konsisten, keyakinan cukup. */
    OK,

    /** Kelas tidak segar → persen 0, sisa 0 jam, tidak disarankan dikonsumsi. */
    NOT_RECOMMENDED,

    /** Segar tetapi keyakinan rendah atau perkiraan waktu sudah melewati onset (dua head bertentangan). */
    UNCERTAIN,

    /**
     * Kotak tidak berisi cukup piksel berwarna daging → TANPA vonis, persen, jam; tidak disimpan ke riwayat.
     * Model hanya mengenal 2 kelas daging, jadi benda lain tetap diberi "segar" dengan keyakinan tinggi.
     * Nilai ditambahkan di akhir: urutan = kode status C++ (SafetyStatus di freshness_scorer.h).
     */
    NOT_MEAT,
}

/** Petunjuk kualitas foto. Gelap/silau/buram hanya petunjuk; [notMeat] membuat status [SafetyStatus.NOT_MEAT]. */
data class QualityHints(
    val tooDark: Boolean,
    val tooBright: Boolean,
    val blurry: Boolean,
    val notMeat: Boolean,
    val meatFraction: Float,
    val meanLuma: Float,
    val clippedFraction: Float,
    val blurVariance: Float,
) {
    val any: Boolean get() = tooDark || tooBright || blurry || notMeat
}

/**
 * Hasil satu penilaian. `confidence` = keyakinan model pada kelas, BUKAN persentase kesegaran.
 * Persentase & sisa jam berupa rentang (t̂ ± ketidakpastian) dari C++ FreshnessScorer + calibration.json.
 */
data class FreshnessResult(
    val classIndex: Int,
    val label: String,
    val isFresh: Boolean,
    val pSpoiled: Float,
    val confidence: Float,
    val confidenceLevel: ConfidenceLevel,
    val status: SafetyStatus,
    /** Perkiraan lama simpan t̂ (jam); null bila model tidak punya output waktu. */
    val storageHours: Float?,
    val percentRange: ClosedFloatingPointRange<Float>?,
    val remainingHoursRange: ClosedFloatingPointRange<Float>?,
    /** Pasangan (label, probabilitas) sesuai urutan labels.txt. */
    val probabilities: List<Pair<String, Float>>,
    val quality: QualityHints,
    val preprocessMs: Float,
    val inferenceMs: Float,
)
