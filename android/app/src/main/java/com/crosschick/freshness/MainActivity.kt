package com.crosschick.freshness

import android.content.Intent
import android.os.Bundle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.crosschick.freshness.databinding.ActivityMainBinding
import com.crosschick.freshness.ml.FreshnessRepository
import com.crosschick.freshness.result.ResultActivity
import com.crosschick.freshness.scan.LiveScanActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.crosschick.freshness.util.ImageUtils
import kotlinx.coroutines.launch

/** Layar awal: Pindai Live (utama) dan Pilih dari Galeri (cadangan). Model dimuat lebih awal di latar belakang. */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    private val pickImage = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { startActivity(ResultActivity.forGallery(this, it)) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)
        ImageUtils.clearTemp(cacheDir)  // sisa foto sementara dari sesi sebelumnya (mis. aplikasi ditutup paksa)

        binding.btnLive.setOnClickListener { startActivity(Intent(this, LiveScanActivity::class.java)) }
        binding.btnGallery.setOnClickListener {
            pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        loadModel()
    }

    private fun loadModel() {
        lifecycleScope.launch {
            try {
                val c = FreshnessRepository.get(applicationContext)
                binding.txtStatus.text = getString(R.string.model_ready, c.labels.size)
                binding.btnLive.isEnabled = true
                binding.btnGallery.isEnabled = true
            } catch (e: Exception) {
                binding.txtStatus.text = getString(R.string.model_failed, e.message)
            }
        }
    }
}
