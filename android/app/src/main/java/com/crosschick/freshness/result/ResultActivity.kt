package com.crosschick.freshness.result

import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Bundle
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.viewModels
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.core.view.isVisible
import androidx.core.view.updateLayoutParams
import androidx.core.widget.TextViewCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.crosschick.freshness.MainActivity
import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ActivityResultBinding
import com.crosschick.freshness.databinding.ItemDetailRowBinding
import com.crosschick.freshness.history.ThumbnailLoader
import com.crosschick.freshness.ml.SafetyStatus
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.crosschick.freshness.ui.FreshnessUi.Verdict
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.launch
import java.io.File

/**
 * 06 Hasil deteksi: badge (teks + ikon), putusan, cincin & skala dengan RENTANG persen, sisa jam di suhu ruang
 * (perkiraan kasar), keyakinan, petunjuk kualitas, disclaimer. Hasil baru otomatis tersimpan ke riwayat offline.
 */
class ResultActivity : BaseActivity() {

    override val darkSystemBars = true

    private lateinit var binding: ActivityResultBinding
    private val viewModel: ResultViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityResultBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.closeBar, top = true, bottom = false)
        FreshnessUi.applySystemBarPadding(binding.sheet, top = false, bottom = true)
        binding.btnClose.setOnClickListener { finish() }

        val historyId = intent.getLongExtra(EXTRA_HISTORY_ID, -1L).takeIf { it > 0 }
        viewModel.load(intent.getStringExtra(EXTRA_CAPTURE_PATH), intent.data, historyId)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) { viewModel.state.collect(::render) }
        }
    }

    override fun onDestroy() {
        // Foto sementara kamera live dihapus begitu halaman ini ditutup (salinan riwayat ada di filesDir/history).
        if (isFinishing) intent.getStringExtra(EXTRA_CAPTURE_PATH)?.let { File(it).delete() }
        super.onDestroy()
    }

    private fun render(state: ResultUiState) {
        binding.progress.isVisible = state is ResultUiState.Loading
        binding.groupResult.isVisible = state is ResultUiState.Success
        binding.txtError.isVisible = state is ResultUiState.Error
        when (state) {
            ResultUiState.Loading -> setButtons(fromHistory = false, enabled = false)
            is ResultUiState.Error -> {
                binding.txtError.text = if (state.message == ResultViewModel.MISSING) {
                    getString(R.string.history_missing)
                } else {
                    getString(R.string.classify_failed, state.message)
                }
                setButtons(fromHistory = intent.hasExtra(EXTRA_HISTORY_ID), enabled = true)
            }
            is ResultUiState.Success -> show(state)
        }
    }

    private fun show(s: ResultUiState.Success) {
        val d = s.display
        if (s.bitmap != null) binding.imageResult.setImageBitmap(s.bitmap)
        val verdict = FreshnessUi.verdictOf(d.status)
        val style = FreshnessUi.style(verdict)
        val statusColor = FreshnessUi.color(this, style.colorAttr)
        FreshnessUi.applyChip(binding.txtChip, style, getString(style.text))
        binding.txtSubtitle.text = getString(
            R.string.result_subtitle, FreshnessUi.formatWhen(this, d.createdAt), getString(R.string.meat_generic),
        )

        // Putusan
        val (title, body) = when (verdict) {
            Verdict.FRESH -> R.string.verdict_fresh_title to R.string.verdict_fresh_body
            Verdict.SPOILED -> R.string.verdict_spoiled_title to R.string.verdict_spoiled_body
            Verdict.UNCERTAIN -> R.string.verdict_uncertain_title to R.string.verdict_uncertain_body
            Verdict.NOT_MEAT -> R.string.verdict_not_meat_title to R.string.verdict_not_meat_body
        }
        binding.txtVerdictTitle.setText(title)
        binding.txtVerdictTitle.setCompoundDrawablesRelativeWithIntrinsicBounds(style.icon, 0, 0, 0)
        TextViewCompat.setCompoundDrawableTintList(binding.txtVerdictTitle, ColorStateList.valueOf(statusColor))
        binding.txtVerdictBody.setText(body)

        // Persen: tidak layak → 0; tanpa output waktu → "—"
        val pct = when {
            d.status == SafetyStatus.NOT_RECOMMENDED -> 0f..0f
            else -> d.percentRange
        }
        val pctText = pct?.let { FreshnessUi.formatPercentRange(it) }
        binding.txtRingValue.text = pctText?.let { getString(R.string.value_percent, it) } ?: getString(R.string.value_none)
        binding.progressRing.setIndicatorColor(statusColor)
        binding.progressRing.setProgressCompat(pct?.let { Math.round((it.start + it.endInclusive) / 2f) } ?: 0, false)
        binding.ring.contentDescription = pctText?.let { getString(R.string.scale_desc, it) }
        if (pct != null) {
            binding.rangeBar.setRange(pct.start, pct.endInclusive, statusColor)
            binding.rangeBar.contentDescription = getString(R.string.scale_desc, pctText)
        } else {
            binding.rangeBar.clearRange()
        }

        // Detail
        val remaining = when {
            d.status == SafetyStatus.NOT_RECOMMENDED -> 0f..0f
            else -> d.remainingHoursRange
        }
        row(binding.rowPercent, R.drawable.ic_percent, R.string.row_percent,
            pctText?.let { getString(R.string.value_percent, it) } ?: getString(R.string.value_none))
        row(binding.rowRemaining, R.drawable.ic_thermometer, R.string.row_remaining,
            remaining?.let { getString(R.string.value_hours, FreshnessUi.formatHoursRange(it)) } ?: getString(R.string.value_none))
        row(binding.rowConfidence, R.drawable.ic_info, R.string.row_confidence, getString(FreshnessUi.levelTitle(d.confidenceLevel)))
        binding.txtRoughNote.isVisible = remaining != null || pct != null

        // Bukan daging: tanpa angka sama sekali (cincin, skala, persen, jam, keyakinan) agar tidak memberi kesan
        // ada penilaian kesegaran. Vonis + instruksi foto ulang sudah ada di txtVerdictBody.
        val notMeat = verdict == Verdict.NOT_MEAT
        for (v in listOf(binding.ring, binding.txtScaleTitle, binding.rangeBar, binding.scaleLabels, binding.detailCard)) {
            v.isVisible = !notMeat
        }
        binding.verdictBlock.updateLayoutParams<ViewGroup.MarginLayoutParams> {
            marginStart = if (notMeat) 0 else (18 * resources.displayMetrics.density).toInt()  // = layout 18dp
        }
        if (notMeat) binding.txtRoughNote.isVisible = false

        // Petunjuk kualitas (hanya hasil baru). "Bukan daging" sudah menjadi vonis → tidak diulang di sini.
        val hints = d.quality
            ?.let { q -> FreshnessUi.allQualityHints(this, if (notMeat) q.copy(notMeat = false, notChicken = false) else q) }
            .orEmpty()
        binding.txtQuality.isVisible = hints.isNotEmpty()
        binding.txtQuality.text = hints.joinToString("\n")

        binding.txtSaved.isVisible = !s.fromHistory
        binding.txtSaved.text = when {
            s.skippedSave -> getString(R.string.not_saved_not_meat)
            s.saveError != null -> getString(R.string.save_failed, s.saveError)
            else -> getString(R.string.saved_to_history)
        }
        binding.txtTiming.isVisible = d.preprocessMs != null && d.inferenceMs != null
        if (d.preprocessMs != null && d.inferenceMs != null) {
            binding.txtTiming.text = if (d.gateMs != null) {
                getString(R.string.result_timing_gate, d.preprocessMs, d.inferenceMs, d.gateMs)
            } else {
                getString(R.string.result_timing, d.preprocessMs, d.inferenceMs)
            }
        }
        setButtons(s.fromHistory, enabled = true)
    }

    private fun row(r: ItemDetailRowBinding, @DrawableRes icon: Int, @StringRes label: Int, value: String) {
        r.icon.setImageResource(icon)
        r.label.setText(label)
        r.value.text = value
        r.row.contentDescription = "${getString(label)}: $value"
    }

    private fun setButtons(fromHistory: Boolean, enabled: Boolean) {
        binding.btnPrimary.isEnabled = enabled
        binding.btnSecondary.isEnabled = enabled
        if (fromHistory) {
            binding.btnSecondary.setText(R.string.btn_delete)
            binding.btnSecondary.setTextColor(FreshnessUi.color(this, R.attr.colorStatusSpoiled))
            binding.btnSecondary.setOnClickListener { confirmDelete() }
            binding.btnPrimary.setText(R.string.btn_close)
            binding.btnPrimary.setOnClickListener { finish() }
        } else {
            binding.btnSecondary.setText(R.string.btn_scan_again)
            binding.btnSecondary.setOnClickListener { finish() }  // kembali ke kamera live
            binding.btnPrimary.setText(R.string.btn_done)
            binding.btnPrimary.setOnClickListener {
                startActivity(
                    Intent(this, MainActivity::class.java)
                        .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                )
                finish()
            }
        }
    }

    private fun confirmDelete() {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.confirm_delete_title)
            .setMessage(R.string.confirm_delete_body)
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_delete) { _, _ ->
                (viewModel.state.value as? ResultUiState.Success)?.record?.let { ThumbnailLoader.evict(it.photoPath) }
                viewModel.delete {
                    Toast.makeText(this, R.string.deleted, Toast.LENGTH_SHORT).show()
                    finish()
                }
            }
            .show()
    }

    companion object {
        private const val EXTRA_CAPTURE_PATH = "capture_path"
        private const val EXTRA_HISTORY_ID = "history_id"

        fun forCapture(context: Context, file: File): Intent =
            Intent(context, ResultActivity::class.java).putExtra(EXTRA_CAPTURE_PATH, file.absolutePath)

        fun forGallery(context: Context, uri: Uri): Intent =
            Intent(context, ResultActivity::class.java)
                .setData(uri)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)

        fun forHistory(context: Context, id: Long): Intent =
            Intent(context, ResultActivity::class.java).putExtra(EXTRA_HISTORY_ID, id)
    }
}
