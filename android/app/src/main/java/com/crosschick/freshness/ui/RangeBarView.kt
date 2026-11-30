package com.crosschick.freshness.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import com.crosschick.freshness.R

/**
 * Skala kesegaran 0–100%: lintasan abu + rentang perkiraan berwarna + penanda di titik tengah.
 * Sengaja TANPA pita/ambang buatan ("kurang segar"): model hanya punya 2 kelas, angka = perkiraan kasar.
 */
class RangeBarView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val density = resources.displayMetrics.density
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.bg_grouped)
    }
    private val rangePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val markerFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE }
    private val markerStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
        color = ContextCompat.getColor(context, R.color.label_primary)
    }
    private val rect = RectF()

    private var lo = 0f
    private var hi = 0f
    private var hasRange = false

    /** Rentang dalam persen (0–100). */
    fun setRange(lowPercent: Float, highPercent: Float, color: Int) {
        lo = lowPercent.coerceIn(0f, 100f)
        hi = highPercent.coerceIn(lo, 100f)
        rangePaint.color = color
        hasRange = true
        invalidate()
    }

    fun clearRange() {
        hasRange = false
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val h = resolveSize((24 * density).toInt(), heightMeasureSpec)
        super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(h, MeasureSpec.EXACTLY))
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val marker = 9f * density
        val left = paddingLeft + marker
        val right = width - paddingRight - marker
        val cy = height / 2f
        val half = 4f * density
        rect.set(left, cy - half, right, cy + half)
        canvas.drawRoundRect(rect, half, half, trackPaint)
        if (!hasRange) return
        val span = right - left
        val x0 = left + span * lo / 100f
        val x1 = maxOf(left + span * hi / 100f, x0 + 2 * half)
        rect.set(x0, cy - half, x1.coerceAtMost(right), cy + half)
        canvas.drawRoundRect(rect, half, half, rangePaint)
        val mx = left + span * (lo + hi) / 200f
        canvas.drawCircle(mx, cy, marker - markerStroke.strokeWidth / 2, markerFill)
        canvas.drawCircle(mx, cy, marker - markerStroke.strokeWidth / 2, markerStroke)
    }
}
