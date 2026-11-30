package com.crosschick.freshness.history

import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ItemHistoryBinding
import com.crosschick.freshness.ml.SafetyStatus
import com.crosschick.freshness.ui.FreshnessUi
import kotlinx.coroutines.CoroutineScope

/** Mengisi satu kartu riwayat (dipakai Beranda dan layar Riwayat). */
object HistoryItemBinder {

    fun bind(b: ItemHistoryBinding, r: ScanRecord, scope: CoroutineScope) {
        val ctx = b.root.context
        val verdict = FreshnessUi.verdictOf(r.status)
        val style = FreshnessUi.style(verdict)
        val label = ctx.getString(style.text)
        FreshnessUi.applyChip(b.txtBadge, style, label)
        val whenText = FreshnessUi.formatWhen(ctx, r.createdAt)
        b.txtWhen.text = whenText
        val percent = percentText(r)
        b.txtPercent.text = ctx.getString(R.string.value_percent, percent)
        b.card.contentDescription =
            ctx.getString(R.string.history_item_desc, ctx.getString(R.string.meat_generic), whenText, label, percent)
        ThumbnailLoader.load(scope, b.imgThumb, r.photoPath)
    }

    /** Rentang persen; "0" untuk tidak layak; "—" bila model tidak punya output waktu. */
    fun percentText(r: ScanRecord): String = when {
        r.status == SafetyStatus.NOT_RECOMMENDED -> "0"
        r.percentRange != null -> FreshnessUi.formatPercentRange(r.percentRange)
        else -> "—"
    }
}
