package com.crosschick.freshness.onboarding

import android.os.Bundle
import com.crosschick.freshness.databinding.ActivityWelcomeBinding
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi

/** 02 Selamat datang — hanya saat aplikasi pertama kali dibuka. */
class WelcomeActivity : BaseActivity() {

    override val darkSystemBars = true

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val binding = ActivityWelcomeBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)
        binding.btnContinue.setOnClickListener { startActivity(ThemePickerActivity.forOnboarding(this)) }
    }
}
