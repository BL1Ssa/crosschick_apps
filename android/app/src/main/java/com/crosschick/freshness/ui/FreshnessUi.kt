package com.crosschick.freshness.ui

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.text.format.DateUtils
import android.view.View
import android.widget.TextView
import androidx.annotation.AttrRes
import androidx.annotation.DrawableRes
import androidx.annotation.StringRes
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.core.widget.TextViewCompat
import com.crosschick.freshness.R
import com.crosschick.freshness.ml.ConfidenceLevel
import com.crosschick.freshness.ml.QualityHints
import com.crosschick.freshness.ml.SafetyStatus
import com.google.android.material.color.MaterialColors
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

/**
 * Tampilan hasil yang konsisten untuk kamera live, halaman hasil, Beranda, dan Riwayat.
 * Aksesibilitas (pengguna buta warna parsial): hasil SELALU teks + ikon; warna (dari tema Deuteranopia/Protanopia)
 * hanya penanda tambahan. Hanya 2 tingkat kesegaran (segar / tidak layak) + status "tidak pasti" dari FreshnessScorer.
 */
object FreshnessUi {
    private val ID = Locale.forLanguageTag("id-ID")

    /** Putusan yang ditampilkan ke pengguna (badge, warna kotak, cincin). */
    enum class Verdict { FRESH, SPOILED, UNCERTAIN, NOT_MEAT }

    data class ChipStyle(@StringRes val text: Int, @DrawableRes val icon: Int, @AttrRes val colorAttr: Int)

    fun verdictOf(status: SafetyStatus): Verdict = when (status) {
        SafetyStatus.OK -> Verdict.FRESH
        SafetyStatus.NOT_RECOMMENDED -> Verdict.SPOILED
        SafetyStatus.UNCERTAIN -> Verdict.UNCERTAIN
        SafetyStatus.NOT_MEAT -> Verdict.NOT_MEAT
    }

    fun style(verdict: Verdict): ChipStyle = when (verdict) {
        Verdict.FRESH -> ChipStyle(R.string.label_fresh, R.drawable.ic_check_circle, R.attr.colorStatusFresh)
        Verdict.SPOILED -> ChipStyle(R.string.label_spoiled, R.drawable.ic_warning, R.attr.colorStatusSpoiled)
        Verdict.UNCERTAIN -> ChipStyle(R.string.label_uncertain, R.drawable.ic_hourglass, R.attr.colorStatusUncertain)
        Verdict.NOT_MEAT -> ChipStyle(R.string.label_not_meat, R.drawable.ic_image, R.attr.colorStatusUncertain)
    }

    /** Label kamera live: null = masih mengukur; [notMeat] (sudah dihaluskan) didahulukan. */
    fun chipStyle(isFresh: Boolean?, notMeat: Boolean = false): ChipStyle = when {
        isFresh == null -> ChipStyle(R.string.label_measuring, R.drawable.ic_hourglass, R.attr.colorStatusUncertain)
        notMeat -> style(Verdict.NOT_MEAT)
        isFresh -> style(Verdict.FRESH)
        else -> style(Verdict.SPOILED)
    }

    fun color(context: Context, @AttrRes attr: Int): Int = MaterialColors.getColor(context, attr, Color.DKGRAY)

    /** Hanya memperbarui view bila gaya/teks berubah (dipanggil ±10×/detik dari layar live). */
    fun applyChip(view: TextView, style: ChipStyle, text: String) {
        if (view.text.toString() != text) view.text = text
        if (view.tag != style) {
            view.tag = style
            view.setCompoundDrawablesRelativeWithIntrinsicBounds(style.icon, 0, 0, 0)
            TextViewCompat.setCompoundDrawableTintList(view, ColorStateList.valueOf(Color.WHITE))
            view.backgroundTintList = ColorStateList.valueOf(color(view.context, style.colorAttr))
        }
    }

    @StringRes
    fun levelText(level: ConfidenceLevel): Int = when (level) {
        ConfidenceLevel.HIGH -> R.string.confidence_high
        ConfidenceLevel.MEDIUM -> R.string.confidence_medium
        ConfidenceLevel.LOW -> R.string.confidence_low
    }

    @StringRes
    fun levelTitle(level: ConfidenceLevel): Int = when (level) {
        ConfidenceLevel.HIGH -> R.string.level_high
        ConfidenceLevel.MEDIUM -> R.string.level_medium
        ConfidenceLevel.LOW -> R.string.level_low
    }

    /**
     * Petunjuk kualitas terpenting (satu kalimat) atau null bila foto baik.
     * [notMeat] = keputusan "bukan daging" (di kamera live: versi yang sudah dihaluskan, bukan flag per frame).
     */
    fun qualityHint(
        context: Context,
        q: QualityHints?,
        notMeat: Boolean = q?.notMeat == true || q?.notChicken == true,
    ): String? = when {
        q == null -> null
        notMeat -> context.getString(R.string.hint_not_meat)
        q.tooDark -> context.getString(R.string.hint_too_dark)
        q.tooBright -> context.getString(R.string.hint_too_bright)
        q.blurry -> context.getString(R.string.hint_blurry)
        else -> null
    }

    fun allQualityHints(context: Context, q: QualityHints): List<String> = buildList {
        if (q.notMeat || q.notChicken) add(context.getString(R.string.hint_not_meat))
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

    /** "Hari ini · 08.15", "Kemarin · 18.40", atau "24 Nov · 07.05". */
    fun formatWhen(context: Context, epochMs: Long): String {
        val time = SimpleDateFormat("HH.mm", ID).format(Date(epochMs))
        val day = when {
            DateUtils.isToday(epochMs) -> context.getString(R.string.when_today)
            DateUtils.isToday(epochMs + DateUtils.DAY_IN_MILLIS) -> context.getString(R.string.when_yesterday)
            else -> SimpleDateFormat("d MMM", ID).format(Date(epochMs))
        }
        return "$day · $time"
    }

    /** "KAMIS, 26 NOVEMBER" untuk kepala Beranda. */
    fun formatHeaderDate(epochMs: Long): String =
        SimpleDateFormat("EEEE, d MMMM", ID).format(Date(epochMs)).uppercase(ID)

    @StringRes
    fun greeting(epochMs: Long): Int {
        val hour = Calendar.getInstance().apply { timeInMillis = epochMs }.get(Calendar.HOUR_OF_DAY)
        return when (hour) {
            in 4..10 -> R.string.greeting_morning
            in 11..14 -> R.string.greeting_noon
            in 15..17 -> R.string.greeting_afternoon
            else -> R.string.greeting_night
        }
    }

    /** Menambahkan inset system bar ke padding awal view (edge-to-edge). */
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
