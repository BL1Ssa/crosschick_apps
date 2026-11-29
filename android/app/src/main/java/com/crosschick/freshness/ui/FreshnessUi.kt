package com.crosschick.freshness.ui

import android.content.Context
import android.content.res.ColorStateList
import android.view.View
import android.widget.TextView
import androidx.annotation.ColorRes
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.crosschick.freshness.R
import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.QualityHints
import java.util.Locale

/**
 * Tampilan hasil yang konsisten untuk layar live & halaman detail.
 * Aksesibilitas (pengguna buta warna): hasil SELALU berupa teks + ikon; warna hanya penanda tambahan, dengan pasangan
 * biru/oranye tua yang dapat dibedakan pada buta warna merah-hijau (kontras teks putih ≥ 4,5:1).
 */
object FreshnessUi {
    private val ID = Locale.forLanguageTag("id-ID")

    data class ChipStyle(@StringRes val text: Int, @DrawableRes val icon: Int, @ColorRes val color: Int)

    fun chipStyle(isFresh: Boolean?): ChipStyle = when (isFresh) {
        true -> ChipStyle(R.string.label_fresh, R.drawable.ic_check_circle, R.color.status_fresh)
        false -> ChipStyle(R.string.label_spoiled, R.drawable.ic_warning, R.color.status_spoiled)
        null -> ChipStyle(R.string.label_measuring, R.drawable.ic_hourglass, R.color.status_measuring)
    }

    /** Hanya memperbarui view bila gaya/teks berubah (dipanggil ±10×/detik dari layar live). */
    fun applyChip(view: TextView, style: ChipStyle, text: String) {
        if (view.text.toString() != text) view.text = text
        if (view.tag != style) {
            view.tag = style
            view.setCompoundDrawablesRelativeWithIntrinsicBounds(style.icon, 0, 0, 0)
            view.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(view.context, style.color))
        }
    }

    @StringRes
    fun levelText(level: ConfidenceLevel): Int = when (level) {
        ConfidenceLevel.HIGH -> R.string.confidence_high
        ConfidenceLevel.MEDIUM -> R.string.confidence_medium
        ConfidenceLevel.LOW -> R.string.confidence_low
    }

    /** Petunjuk kualitas terpenting (satu kalimat) atau null bila foto baik. */
    fun qualityHint(context: Context, q: QualityHints?): String? = when {
        q == null -> null
        q.notMeat -> context.getString(R.string.hint_not_meat)
        q.tooDark -> context.getString(R.string.hint_too_dark)
        q.tooBright -> context.getString(R.string.hint_too_bright)
        q.blurry -> context.getString(R.string.hint_blurry)
        else -> null
    }

    fun allQualityHints(context: Context, q: QualityHints): List<String> = buildList {
        if (q.notMeat) add(context.getString(R.string.hint_not_meat))
        if (q.tooDark) add(context.getString(R.string.hint_too_dark))
        if (q.tooBright) add(context.getString(R.string.hint_too_bright))
        if (q.blurry) add(context.getString(R.string.hint_blurry))
    }

    /** "60–80" atau "70" bila batas bawah = atas (dibulatkan). */
    fun formatPercentRange(range: ClosedFloatingPointRange<Float>): String {
        val lo = Math.round(range.start)
        val hi = Math.round(range.endInclusive)
        return if (lo == hi) "$lo" else "$lo–$hi"
    }

    /** Jam: 1 desimal di bawah 3 jam, bilangan bulat di atasnya. */
    fun formatHoursRange(range: ClosedFloatingPointRange<Float>): String {
        fun f(h: Float) = if (h < 3f) String.format(ID, "%.1f", h) else Math.round(h).toString()
        val lo = f(range.start)
        val hi = f(range.endInclusive)
        return if (lo == hi) lo else "$lo–$hi"
    }

    /** Menambahkan inset system bar ke padding awal view (edge-to-edge sejak targetSdk 35). */
    fun applySystemBarPadding(view: View, top: Boolean = true, bottom: Boolean = true) {
        val start = view.paddingStart
        val end = view.paddingEnd
        val t = view.paddingTop
        val b = view.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(view) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.updatePadding(
                left = start + bars.left,
                right = end + bars.right,
                top = if (top) t + bars.top else t,
                bottom = if (bottom) b + bars.bottom else b,
            )
            insets
        }
    }
}
