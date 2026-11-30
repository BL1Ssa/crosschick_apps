package com.crosschick.freshness.ui

import android.graphics.Color
import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity

/**
 * Dasar semua layar: memasang tema buta warna pilihan pengguna SEBELUM super.onCreate (agar warna status benar) dan
 * menyalakan edge-to-edge (wajib sejak targetSdk 35). Bila tema diganti di layar lain, layar ini dibuat ulang.
 */
abstract class BaseActivity : AppCompatActivity() {

    /** true untuk layar berlatar gelap (kamera): ikon status bar putih. */
    protected open val darkSystemBars: Boolean = false

    private var appliedPalette: ThemePrefs.Palette? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        val palette = ThemePrefs.palette(this)
        appliedPalette = palette
        setTheme(palette.themeRes)
        if (darkSystemBars) {
            enableEdgeToEdge(
                statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
                navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            )
        } else {
            enableEdgeToEdge(
                statusBarStyle = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT),
                navigationBarStyle = SystemBarStyle.light(Color.TRANSPARENT, NAV_DARK_SCRIM),
            )
        }
        super.onCreate(savedInstanceState)
    }

    override fun onResume() {
        super.onResume()
        if (appliedPalette != null && appliedPalette != ThemePrefs.palette(this)) recreate()
    }

    private companion object {
        val NAV_DARK_SCRIM = Color.argb(0x80, 0x1B, 0x1B, 0x1B)
    }
}
