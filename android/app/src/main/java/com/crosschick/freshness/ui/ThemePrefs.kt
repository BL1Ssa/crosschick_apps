package com.crosschick.freshness.ui

import android.content.Context
import androidx.annotation.StyleRes
import androidx.core.content.edit
import com.crosschick.freshness.R

/** Pilihan pengguna yang disimpan di perangkat: tema buta warna & status onboarding. */
object ThemePrefs {

    enum class Palette(@StyleRes val themeRes: Int) {
        DEUTAN(R.style.Theme_CrossChick_Deutan),
        PROTAN(R.style.Theme_CrossChick_Protan),
    }

    private const val FILE = "crosschick_prefs"
    private const val KEY_PALETTE = "palette"
    private const val KEY_ONBOARDED = "onboarded"

    private fun prefs(context: Context) = context.applicationContext.getSharedPreferences(FILE, Context.MODE_PRIVATE)

    fun palette(context: Context): Palette =
        runCatching { Palette.valueOf(prefs(context).getString(KEY_PALETTE, null) ?: Palette.DEUTAN.name) }
            .getOrDefault(Palette.DEUTAN)

    fun setPalette(context: Context, palette: Palette) = prefs(context).edit { putString(KEY_PALETTE, palette.name) }

    fun isOnboarded(context: Context): Boolean = prefs(context).getBoolean(KEY_ONBOARDED, false)

    fun setOnboarded(context: Context) = prefs(context).edit { putBoolean(KEY_ONBOARDED, true) }
}
