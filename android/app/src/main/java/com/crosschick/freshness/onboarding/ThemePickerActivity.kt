package com.crosschick.freshness.onboarding

import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.os.Bundle
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import com.crosschick.freshness.MainActivity
import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ActivityThemePickerBinding
import com.crosschick.freshness.databinding.ItemThemeOptionBinding
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.crosschick.freshness.ui.ThemePrefs
import com.crosschick.freshness.ui.ThemePrefs.Palette

/**
 * 03 Pilih tema. Dipakai saat onboarding (tombol "Mulai" → Beranda) dan dari chip tema di Beranda (tombol "Simpan").
 * Pilihan disimpan di perangkat; layar lain dibuat ulang otomatis oleh BaseActivity bila tema berubah.
 */
class ThemePickerActivity : BaseActivity() {

    private lateinit var binding: ActivityThemePickerBinding
    private var selected: Palette = Palette.DEUTAN
    private val onboarding: Boolean get() = intent.getBooleanExtra(EXTRA_ONBOARDING, false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityThemePickerBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)

        selected = savedInstanceState?.getString(STATE_SELECTED)?.let { Palette.valueOf(it) } ?: ThemePrefs.palette(this)
        setupOption(binding.optionDeutan, Palette.DEUTAN, R.string.theme_deutan, R.color.deutan_fresh, R.color.deutan_spoiled)
        setupOption(binding.optionProtan, Palette.PROTAN, R.string.theme_protan, R.color.protan_fresh, R.color.protan_spoiled)
        render()

        binding.btnBack.isVisible = !onboarding
        binding.btnBack.setOnClickListener { finish() }
        binding.btnConfirm.setText(if (onboarding) R.string.btn_start else R.string.btn_save)
        binding.btnConfirm.setOnClickListener { confirm() }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_SELECTED, selected.name)
    }

    private fun setupOption(o: ItemThemeOptionBinding, palette: Palette, name: Int, fresh: Int, spoiled: Int) {
        o.txtName.setText(name)
        o.dotFresh.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this, fresh))
        o.dotSpoiled.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this, spoiled))
        o.card.setOnClickListener {
            selected = palette
            render()  // isSelected + contentDescription baru → dibacakan TalkBack
        }
    }

    private fun render() {
        for ((o, p) in listOf(binding.optionDeutan to Palette.DEUTAN, binding.optionProtan to Palette.PROTAN)) {
            val isSel = p == selected
            o.card.isSelected = isSel
            o.radio.isSelected = isSel
            o.card.contentDescription = buildString {
                append(o.txtName.text)
                append(". ")
                append(getString(R.string.theme_sample))
                if (isSel) append(". ").append(getString(R.string.theme_selected, o.txtName.text))
            }
        }
    }

    private fun confirm() {
        ThemePrefs.setPalette(this, selected)
        if (onboarding) {
            ThemePrefs.setOnboarded(this)
            startActivity(
                Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
            )
        }
        finish()
    }

    companion object {
        private const val EXTRA_ONBOARDING = "onboarding"
        private const val STATE_SELECTED = "selected"

        fun forOnboarding(context: Context): Intent =
            Intent(context, ThemePickerActivity::class.java).putExtra(EXTRA_ONBOARDING, true)

        fun forChange(context: Context): Intent = Intent(context, ThemePickerActivity::class.java)
    }
}
