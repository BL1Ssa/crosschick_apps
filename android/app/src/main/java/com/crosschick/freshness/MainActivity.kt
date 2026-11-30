package com.crosschick.freshness

import android.content.Intent
import android.os.Bundle
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import com.crosschick.freshness.databinding.ActivityMainBinding
import com.crosschick.freshness.databinding.ItemHistoryBinding
import com.crosschick.freshness.history.HistoryActivity
import com.crosschick.freshness.history.HistoryItemBinder
import com.crosschick.freshness.history.HistoryRepository
import com.crosschick.freshness.ml.FreshnessRepository
import com.crosschick.freshness.onboarding.ThemePickerActivity
import com.crosschick.freshness.onboarding.WelcomeActivity
import com.crosschick.freshness.result.ResultActivity
import com.crosschick.freshness.scan.LiveScanActivity
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.crosschick.freshness.ui.ThemePrefs
import com.crosschick.freshness.util.ImageUtils
import kotlinx.coroutines.launch

/** 04 Beranda: sapaan, chip tema, 3 riwayat terbaru, tombol Scan. Pertama kali dibuka → onboarding. */
class MainActivity : BaseActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (!ThemePrefs.isOnboarded(this)) {
            startActivity(Intent(this, WelcomeActivity::class.java))
            finish()
            return
        }
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)
        ImageUtils.clearTemp(cacheDir)  // sisa foto sementara dari sesi sebelumnya (mis. aplikasi ditutup paksa)

        val themeName = getString(
            if (ThemePrefs.palette(this) == ThemePrefs.Palette.PROTAN) R.string.theme_protan_short else R.string.theme_deutan_short
        )
        binding.chipTheme.text = themeName
        binding.chipTheme.contentDescription = getString(R.string.theme_chip_desc, themeName)
        binding.chipTheme.setOnClickListener { startActivity(ThemePickerActivity.forChange(this)) }
        binding.btnScan.setOnClickListener { startActivity(Intent(this, LiveScanActivity::class.java)) }
        binding.btnSeeAll.setOnClickListener { startActivity(Intent(this, HistoryActivity::class.java)) }
        preloadModel()
    }

    override fun onResume() {
        super.onResume()
        if (!::binding.isInitialized) return
        val now = System.currentTimeMillis()
        binding.txtDate.text = FreshnessUi.formatHeaderDate(now)
        binding.txtGreeting.setText(FreshnessUi.greeting(now))
        loadHistory()
    }

    private fun loadHistory() {
        lifecycleScope.launch {
            val items = runCatching { HistoryRepository.latest(this@MainActivity, HOME_HISTORY_COUNT) }.getOrDefault(emptyList())
            val list = binding.historyList
            list.removeAllViews()
            for (r in items) {
                val item = ItemHistoryBinding.inflate(layoutInflater, list, false)
                HistoryItemBinder.bind(item, r, lifecycleScope)
                item.card.setOnClickListener { startActivity(ResultActivity.forHistory(this@MainActivity, r.id)) }
                list.addView(item.root)
            }
            binding.txtEmpty.isVisible = items.isEmpty()
            binding.btnSeeAll.isVisible = items.isNotEmpty()
        }
    }

    /** Model dimuat lebih awal agar kamera langsung siap; error ditampilkan di Beranda. */
    private fun preloadModel() {
        lifecycleScope.launch {
            try {
                FreshnessRepository.get(applicationContext)
                binding.txtModelStatus.isVisible = false
            } catch (e: Exception) {
                binding.txtModelStatus.text = getString(R.string.model_failed, e.message)
                binding.txtModelStatus.isVisible = true
            }
        }
    }

    private companion object {
        const val HOME_HISTORY_COUNT = 3
    }
}
