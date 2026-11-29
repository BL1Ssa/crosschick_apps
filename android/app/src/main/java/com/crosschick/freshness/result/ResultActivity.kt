package com.crosschick.freshness.result

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.isVisible
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.crosschick.freshness.MainActivity
import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ActivityResultBinding
import com.crosschick.freshness.ml.SafetyStatus
import com.crosschick.freshness.ui.FreshnessUi
import kotlinx.coroutines.launch
import java.io.File

/**
 * Halaman detail: kelas (teks + ikon), status keselamatan, rentang persentase kesegaran, rentang sisa jam di suhu
 * ruang, tingkat keyakinan, petunjuk kualitas, dan disclaimer. Angka persen & jam = perkiraan kasar (calibration.json).
 */
class ResultActivity : AppCompatActivity() {

    private lateinit var binding: ActivityResultBinding
    private val viewModel: ResultViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        binding = ActivityResultBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)

        binding.btnRetry.setOnClickListener { finish() }
        binding.btnDone.setOnClickListener {
            startActivity(
                Intent(this, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            )
            finish()
        }

        viewModel.load(intent.getStringExtra(EXTRA_CAPTURE_PATH), intent.data)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) { viewModel.state.collect(::render) }
        }
    }

    override fun onDestroy() {
        // Privasi: foto sementara dari layar live dihapus begitu halaman ini benar-benar ditutup.
        if (isFinishing) intent.getStringExtra(EXTRA_CAPTURE_PATH)?.let { File(it).delete() }
        super.onDestroy()
    }

    private fun render(state: ResultUiState) {
        binding.progress.isVisible = state is ResultUiState.Loading
        binding.groupResult.isVisible = state is ResultUiState.Success
        binding.txtError.isVisible = state is ResultUiState.Error
        when (state) {
            ResultUiState.Loading -> Unit
            is ResultUiState.Error -> binding.txtError.text = getString(R.string.classify_failed, state.message)
            is ResultUiState.Success -> show(state)
        }
    }

    private fun show(state: ResultUiState.Success) {
        val r = state.result
        binding.imageResult.setImageBitmap(state.bitmap)

        val style = FreshnessUi.chipStyle(r.isFresh)
        FreshnessUi.applyChip(binding.txtChip, style, getString(style.text))
        binding.txtStatus.setText(
            when (r.status) {
                SafetyStatus.OK -> R.string.status_ok
                SafetyStatus.NOT_RECOMMENDED -> R.string.status_not_recommended
                SafetyStatus.UNCERTAIN -> R.string.status_uncertain
            }
        )

        val percent = r.percentRange
        val remaining = r.remainingHoursRange
        binding.txtPercent.isVisible = percent != null
        binding.txtRemaining.isVisible = remaining != null
        binding.txtRoughNote.isVisible = percent != null
        if (percent != null) {
            binding.txtPercent.text = getString(R.string.detail_percent, FreshnessUi.formatPercentRange(percent))
        }
        if (remaining != null) {
            binding.txtRemaining.text = if (r.status == SafetyStatus.NOT_RECOMMENDED) {
                getString(R.string.detail_remaining_zero)
            } else {
                getString(R.string.detail_remaining, FreshnessUi.formatHoursRange(remaining))
            }
        }
        binding.txtConfidence.text = getString(
            R.string.detail_confidence, getString(FreshnessUi.levelText(r.confidenceLevel)),
        )

        val hints = FreshnessUi.allQualityHints(this, r.quality)
        binding.txtQuality.isVisible = hints.isNotEmpty()
        binding.txtQuality.text = hints.joinToString("\n") { "• $it" }
        binding.txtTiming.text = getString(R.string.result_timing, r.preprocessMs, r.inferenceMs)
    }

    companion object {
        private const val EXTRA_CAPTURE_PATH = "capture_path"

        fun forCapture(context: Context, file: File): Intent =
            Intent(context, ResultActivity::class.java).putExtra(EXTRA_CAPTURE_PATH, file.absolutePath)

        fun forGallery(context: Context, uri: Uri): Intent =
            Intent(context, ResultActivity::class.java)
                .setData(uri)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }
}
