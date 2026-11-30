package com.crosschick.freshness.ml

import org.json.JSONObject

/**
 * Isi assets/calibration.json (ditulis training/export_tflite.py). Mengubah nilai di sini tidak butuh retrain.
 * - onset_h: awal "tidak segar" (jam) → persen = 100·clip(1 − t̂/onset_h), sisa = max(0, onset_h − t̂)
 * - display: ketidakpastian rentang tampilan & ambang tingkat keyakinan
 * - quality_gate: ambang petunjuk kualitas (training/calibrate_quality_gate.py)
 */
data class Calibration(
    val onsetH: Float,
    val uncertaintyH: Float,
    val confidenceHigh: Float,
    val confidenceMid: Float,
    val minMeatFraction: Float,
    val minMeanLuma: Float,
    val maxMeanLuma: Float,
    val maxClippedFraction: Float,
    val minBlurVariance: Float,
    val meatHueMaxDeg: Float,
    val meatHueWrapMinDeg: Float,
    val meatSMin: Float,
    val meatVMin: Float,
) {
    /** Urutan WAJIB sinkron dengan enum `Cfg` di freshness_jni.cpp. */
    fun toNativeConfig(spoiledIndex: Int): FloatArray = floatArrayOf(
        onsetH, uncertaintyH, confidenceHigh, confidenceMid, spoiledIndex.toFloat(),
        minMeatFraction, minMeanLuma, maxMeanLuma, maxClippedFraction, minBlurVariance,
        meatHueMaxDeg, meatHueWrapMinDeg, meatSMin, meatVMin,
    ).also { check(it.size == FreshnessNative.CFG_COUNT) }

    fun levelFor(confidence: Float): ConfidenceLevel = when {
        confidence >= confidenceHigh -> ConfidenceLevel.HIGH
        confidence >= confidenceMid -> ConfidenceLevel.MEDIUM
        else -> ConfidenceLevel.LOW
    }

    companion object {
        /** Nilai cadangan bila calibration.json tidak ada (sama dengan default C++ ScorerConfig/MeatRule). */
        val DEFAULT = Calibration(
            onsetH = 10.01f, uncertaintyH = 2.0f, confidenceHigh = 0.80f, confidenceMid = 0.65f,
            minMeatFraction = 0.40f, minMeanLuma = 40f, maxMeanLuma = 235f, maxClippedFraction = 0.25f,
            minBlurVariance = 20f, meatHueMaxDeg = 50f, meatHueWrapMinDeg = 320f, meatSMin = 0.12f, meatVMin = 0.25f,
        )

        fun parse(json: String): Calibration {
            val root = JSONObject(json)
            val display = root.optJSONObject("display")
            val gate = root.optJSONObject("quality_gate")
            fun JSONObject?.f(key: String, fallback: Float): Float =
                this?.optDouble(key, fallback.toDouble())?.toFloat() ?: fallback
            val d = DEFAULT
            return Calibration(
                onsetH = root.f("onset_h", d.onsetH),
                uncertaintyH = display.f("uncertainty_h", d.uncertaintyH),
                confidenceHigh = display.f("confidence_high", d.confidenceHigh),
                confidenceMid = display.f("confidence_mid", d.confidenceMid),
                minMeatFraction = gate.f("min_meat_fraction", d.minMeatFraction),
                minMeanLuma = gate.f("min_mean_luma", d.minMeanLuma),
                maxMeanLuma = gate.f("max_mean_luma", d.maxMeanLuma),
                maxClippedFraction = gate.f("max_clipped_fraction", d.maxClippedFraction),
                minBlurVariance = gate.f("min_blur_variance", d.minBlurVariance),
                meatHueMaxDeg = gate.f("meat_hue_max_deg", d.meatHueMaxDeg),
                meatHueWrapMinDeg = gate.f("meat_hue_wrap_min_deg", d.meatHueWrapMinDeg),
                meatSMin = gate.f("meat_s_min", d.meatSMin),
                meatVMin = gate.f("meat_v_min", d.meatVMin),
            )
        }
    }
}
