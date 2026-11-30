package com.crosschick.freshness.scan

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.FreshnessClassifier
import com.crosschick.freshness.ml.FreshnessRepository
import com.crosschick.freshness.ml.FreshnessResult
import com.crosschick.freshness.ml.QualityHints
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class LiveUiState(
    val modelReady: Boolean = false,
    val error: String? = null,
    /** null = masih mengukur (warm-up); true/false = label stabil. */
    val isFresh: Boolean? = null,
    /** Kotak tidak berisi daging (sudah dihaluskan) → chip "Bukan daging", tanpa vonis kesegaran. */
    val notMeat: Boolean = false,
    val confidenceLevel: ConfidenceLevel = ConfidenceLevel.LOW,
    val quality: QualityHints? = null,
    val inferenceMs: Float = 0f,
    val ratePerSecond: Float = 0f,
)

/**
 * State kamera live. Model dipegang [FreshnessRepository] (tidak dimuat ulang saat rotasi).
 * [onFrameResult] dipanggil dari thread analisis kamera; smoother hanya disentuh thread itu.
 */
class LiveScanViewModel(app: Application) : AndroidViewModel(app) {

    private val _state = MutableStateFlow(LiveUiState())
    val state: StateFlow<LiveUiState> = _state.asStateFlow()

    @Volatile
    var classifier: FreshnessClassifier? = null
        private set

    private val smoother = LabelSmoother()

    @Volatile
    private var resetRequested = false
    private var lastFrameMs = 0L
    private var rate = 0f

    init {
        viewModelScope.launch {
            try {
                classifier = FreshnessRepository.get(app)
                _state.update { it.copy(modelReady = true, error = null) }
            } catch (e: Exception) {
                _state.update { it.copy(error = e.message ?: e.javaClass.simpleName) }
            }
        }
    }

    /** Mulai mengukur ulang (mis. kembali dari halaman detail). Aman dipanggil dari main thread. */
    fun requestReset() {
        resetRequested = true
        _state.update { it.copy(isFresh = null, notMeat = false) }
    }

    fun onFrameResult(result: FreshnessResult, timeMs: Long) {
        if (resetRequested) {
            resetRequested = false
            smoother.reset()
            lastFrameMs = 0L
        }
        if (lastFrameMs > 0L) {
            val dt = (timeMs - lastFrameMs).coerceAtLeast(1L)
            val inst = 1000f / dt
            rate = if (rate == 0f) inst else 0.2f * inst + 0.8f * rate
        }
        lastFrameMs = timeMs
        val s = smoother.update(result.pSpoiled, result.storageHours, result.quality.notMeat)
        val calibration = classifier?.calibration
        val confidence = maxOf(s.pSpoiled, 1f - s.pSpoiled)
        _state.update {
            it.copy(
                isFresh = if (s.ready) !s.spoiled else null,
                notMeat = s.ready && s.notMeat,
                confidenceLevel = calibration?.levelFor(confidence) ?: ConfidenceLevel.LOW,
                quality = result.quality,
                inferenceMs = result.inferenceMs,
                ratePerSecond = rate,
            )
        }
    }
}
