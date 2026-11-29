package com.crosschick.freshness.scan

/**
 * Menstabilkan label kamera live agar tidak berkedip.
 * - EMA probabilitas tidak segar & t̂ (bobot [alpha] untuk frame terbaru).
 * - Warm-up [warmupFrames] frame pertama: belum ada keputusan ("Mengukur…").
 * - Hysteresis: berpindah ke tidak segar bila EMA > [enterSpoiled], kembali segar bila EMA < [exitSpoiled].
 * Tidak thread-safe: panggil dari satu thread (thread analisis kamera).
 */
class LabelSmoother(
    private val alpha: Float = 0.3f,
    private val enterSpoiled: Float = 0.60f,
    private val exitSpoiled: Float = 0.40f,
    private val warmupFrames: Int = 8,
) {
    data class State(
        val ready: Boolean,
        val spoiled: Boolean,
        val pSpoiled: Float,
        val storageHours: Float?,
        val frames: Int,
    )

    private var emaP = 0f
    private var emaT: Float? = null
    private var spoiled = false
    private var frames = 0

    fun reset() {
        emaP = 0f
        emaT = null
        spoiled = false
        frames = 0
    }

    fun update(pSpoiled: Float, storageHours: Float?): State {
        emaP = if (frames == 0) pSpoiled else alpha * pSpoiled + (1f - alpha) * emaP
        val prevT = emaT
        emaT = when {
            storageHours == null -> prevT
            prevT == null -> storageHours
            else -> alpha * storageHours + (1f - alpha) * prevT
        }
        frames++
        if (frames == warmupFrames) {
            spoiled = emaP >= 0.5f
        } else if (frames > warmupFrames) {
            if (!spoiled && emaP > enterSpoiled) spoiled = true
            else if (spoiled && emaP < exitSpoiled) spoiled = false
        }
        return State(frames >= warmupFrames, spoiled, emaP, emaT, frames)
    }
}
