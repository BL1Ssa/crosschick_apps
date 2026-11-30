package com.crosschick.freshness.scan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/**
 * Overlay kamera live: area di luar kotak panduan digelapkan dan kotak diberi bingkai.
 * Warna bingkai hanya penanda sekunder; label teks + ikon ada di chip terpisah (aksesibilitas buta warna).
 */
class GuideOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    /** Dipanggil setiap ukuran view berubah, dengan kotak panduan di koordinat view. */
    var onGuideRectChanged: ((RectF) -> Unit)? = null

    val guideRect = RectF()

    private val density = resources.displayMetrics.density
    private val dimPaint = Paint().apply { color = Color.argb(150, 0, 0, 0) }
    private val framePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 4f * density
        color = Color.WHITE
    }

    var frameColor: Int
        get() = framePaint.color
        set(value) {
            if (framePaint.color != value) {
                framePaint.color = value
                invalidate()
            }
        }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        val box = GuideGeometry.boxInView(w, h)
        guideRect.set(box.left, box.top, box.right, box.bottom)
        onGuideRectChanged?.invoke(RectF(guideRect))
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        val r = guideRect
        canvas.drawRect(0f, 0f, w, r.top, dimPaint)
        canvas.drawRect(0f, r.bottom, w, h, dimPaint)
        canvas.drawRect(0f, r.top, r.left, r.bottom, dimPaint)
        canvas.drawRect(r.right, r.top, w, r.bottom, dimPaint)
        val radius = 20f * density  // sudut membulat sesuai kotak fokus di desain
        canvas.drawRoundRect(r, radius, radius, framePaint)
    }
}
