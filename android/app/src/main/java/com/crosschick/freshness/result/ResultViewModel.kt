package com.crosschick.freshness.result

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.crosschick.freshness.ml.FreshnessRepository
import com.crosschick.freshness.ml.FreshnessResult
import com.crosschick.freshness.util.ImageUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface ResultUiState {
    data object Loading : ResultUiState
    data class Success(val bitmap: Bitmap, val result: FreshnessResult) : ResultUiState
    data class Error(val message: String) : ResultUiState
}

/** Menilai satu foto (area kotak dari layar live, atau foto galeri yang di-center-crop). Bertahan saat rotasi. */
class ResultViewModel(app: Application) : AndroidViewModel(app) {

    private val _state = MutableStateFlow<ResultUiState>(ResultUiState.Loading)
    val state: StateFlow<ResultUiState> = _state.asStateFlow()
    private var started = false

    fun load(capturePath: String?, galleryUri: Uri?) {
        if (started) return
        started = true
        viewModelScope.launch {
            _state.value = try {
                val app = getApplication<Application>()
                val classifier = FreshnessRepository.get(app)
                val (bitmap, result) = withContext(Dispatchers.Default) {
                    val bmp = when {
                        capturePath != null -> BitmapFactory.decodeFile(
                            capturePath,
                            BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 },
                        ) ?: error("Foto tidak dapat dibaca")
                        galleryUri != null -> ImageUtils.loadBitmap(app, galleryUri)
                        else -> error("Sumber foto kosong")
                    }
                    // Foto dari layar live sudah berupa area kotak (persegi) → center-crop = seluruh area kotak.
                    bmp to classifier.classify(bmp)
                }
                ResultUiState.Success(bitmap, result)
            } catch (e: Exception) {
                ResultUiState.Error(e.message ?: e.javaClass.simpleName)
            }
        }
    }
}
