package com.crosschick.freshness.history

import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.LruCache
import android.widget.ImageView
import androidx.core.content.ContextCompat
import com.crosschick.freshness.R
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Memuat thumbnail foto riwayat di thread latar + cache memori kecil. Placeholder = ikon paha ayam. */
object ThumbnailLoader {
    private const val TARGET_PX = 160
    private val cache = object : LruCache<String, Bitmap>(4 * 1024 * 1024) {
        override fun sizeOf(key: String, value: Bitmap) = value.byteCount
    }

    fun load(scope: CoroutineScope, view: ImageView, path: String) {
        view.tag = path
        cache.get(path)?.let {
            showBitmap(view, it)
            return
        }
        showPlaceholder(view)
        scope.launch {
            val bmp = withContext(Dispatchers.IO) { decode(path) } ?: return@launch
            cache.put(path, bmp)
            if (view.tag == path) showBitmap(view, bmp)
        }
    }

    fun evict(path: String) {
        cache.remove(path)
    }

    private fun showBitmap(view: ImageView, bmp: Bitmap) {
        view.imageTintList = null
        view.scaleType = ImageView.ScaleType.CENTER_CROP
        view.setImageBitmap(bmp)
    }

    private fun showPlaceholder(view: ImageView) {
        view.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(view.context, R.color.label_tertiary))
        view.scaleType = ImageView.ScaleType.CENTER
        view.setImageResource(R.drawable.ic_drumstick)
    }

    private fun decode(path: String): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        if (bounds.outWidth <= 0) return null
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= TARGET_PX) sample *= 2
        return BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample })
    }
}
