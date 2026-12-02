package com.crosschick.freshness.result

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.crosschick.freshness.history.HistoryRepository
import com.crosschick.freshness.history.ScanRecord
import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.FreshnessRepository
import com.crosschick.freshness.ml.FreshnessResult
import com.crosschick.freshness.ml.QualityHints
import com.crosschick.freshness.ml.SafetyStatus
import com.crosschick.freshness.util.ImageUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Data yang ditampilkan halaman hasil — sama untuk hasil baru maupun dari riwayat. */
data class ResultDisplay(
    val createdAt: Long,
    val status: SafetyStatus,
    val confidenceLevel: ConfidenceLevel,
    val percentRange: ClosedFloatingPointRange<Float>?,
    val remainingHoursRange: ClosedFloatingPointRange<Float>?,
    /** null untuk hasil dari riwayat (tidak disimpan). */
    val quality: QualityHints?,
    val preprocessMs: Float?,
    val inferenceMs: Float?,
    /** Waktu gerbang "bukan ayam" (ms); null bila tidak dijalankan atau hasil dari riwayat. */
    val gateMs: Float? = null,
) {
    companion object {
        fun from(r: FreshnessResult, createdAt: Long) = ResultDisplay(
            createdAt, r.status, r.confidenceLevel, r.percentRange, r.remainingHoursRange, r.quality,
            r.preprocessMs, r.inferenceMs, r.gateMs,
        )

        fun from(r: ScanRecord) = ResultDisplay(
            r.createdAt, r.status, r.confidenceLevel, r.percentRange, r.remainingHoursRange, null, null, null,
        )
    }
}

sealed interface ResultUiState {
    data object Loading : ResultUiState

    data class Success(
        val bitmap: Bitmap?,
        val display: ResultDisplay,
        /** Baris riwayat terkait (hasil baru yang tersimpan, atau yang sedang dilihat dari riwayat). */
        val record: ScanRecord?,
        val fromHistory: Boolean,
        /** Pesan bila hasil baru gagal disimpan ke riwayat (hasil tetap ditampilkan). */
        val saveError: String? = null,
        /** true = sengaja tidak disimpan (status NOT_MEAT: tidak ada vonis untuk dicatat). */
        val skippedSave: Boolean = false,
    ) : ResultUiState

    data class Error(val message: String) : ResultUiState
}

/**
 * Menilai satu foto (area kotak dari kamera live, atau foto galeri yang di-center-crop) lalu menyimpannya ke riwayat
 * offline; atau menampilkan satu baris riwayat tanpa menjalankan model. Bertahan saat rotasi (load hanya sekali).
 */
class ResultViewModel(app: Application) : AndroidViewModel(app) {

    private val _state = MutableStateFlow<ResultUiState>(ResultUiState.Loading)
    val state: StateFlow<ResultUiState> = _state.asStateFlow()
    private var started = false

    fun load(capturePath: String?, galleryUri: Uri?, historyId: Long?) {
        if (started) return
        started = true
        viewModelScope.launch {
            _state.value = try {
                if (historyId != null) loadHistory(historyId) else classifyAndSave(capturePath, galleryUri)
            } catch (e: Exception) {
                ResultUiState.Error(e.message ?: e.javaClass.simpleName)
            }
        }
    }

    private suspend fun classifyAndSave(capturePath: String?, galleryUri: Uri?): ResultUiState {
        val app = getApplication<Application>()
        // Menunggu gerbang "bukan ayam" juga siap: foto tidak boleh dinilai tanpa gerbang (lihat FreshnessRepository).
        val classifier = FreshnessRepository.getForPhoto(app)
        val createdAt = System.currentTimeMillis()
        val (photo, result) = withContext(Dispatchers.Default) {
            val bmp = when {
                capturePath != null -> BitmapFactory.decodeFile(
                    capturePath,
                    BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 },
                ) ?: error("Foto tidak dapat dibaca")
                galleryUri != null -> ImageUtils.loadBitmap(app, galleryUri)
                else -> error("Sumber foto kosong")
            }
            // Foto live sudah berupa area kotak (persegi); foto galeri → center-crop = area yang dinilai model.
            val square = ImageUtils.centerSquare(bmp)
            square to classifier.classify(bmp)
        }
        val display = ResultDisplay.from(result, createdAt)
        if (result.status == SafetyStatus.NOT_MEAT) {
            return ResultUiState.Success(photo, display, null, fromHistory = false, skippedSave = true)
        }
        return try {
            val record = HistoryRepository.save(app, photo, result, createdAt)
            ResultUiState.Success(photo, display, record, fromHistory = false)
        } catch (e: Exception) {
            ResultUiState.Success(photo, display, null, fromHistory = false, saveError = e.message ?: e.javaClass.simpleName)
        }
    }

    private suspend fun loadHistory(id: Long): ResultUiState {
        val app = getApplication<Application>()
        val record = HistoryRepository.get(app, id) ?: return ResultUiState.Error(MISSING)
        val bmp = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(record.photoPath) }
        return ResultUiState.Success(bmp, ResultDisplay.from(record), record, fromHistory = true)
    }

    /** Hapus baris riwayat yang sedang dilihat. */
    fun delete(onDone: () -> Unit) {
        val s = _state.value as? ResultUiState.Success ?: return
        val record = s.record ?: return
        viewModelScope.launch {
            HistoryRepository.delete(getApplication(), record)
            onDone()
        }
    }

    companion object {
        /** Penanda pesan "riwayat tidak ditemukan" (diterjemahkan di Activity). */
        const val MISSING = "__missing__"
    }
}
