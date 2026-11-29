package com.crosschick.freshness.ml

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Satu instance model untuk seluruh aplikasi (layar utama, kamera live, halaman detail) → model hanya dimuat sekali
 * dan tidak dimuat ulang saat rotasi/config change. Hidup selama proses aplikasi.
 */
object FreshnessRepository {
    private val mutex = Mutex()

    @Volatile
    private var classifier: FreshnessClassifier? = null

    suspend fun get(context: Context): FreshnessClassifier {
        classifier?.let { return it }
        return mutex.withLock {
            classifier ?: withContext(Dispatchers.IO) {
                FreshnessClassifier.create(context.applicationContext)
            }.also { classifier = it }
        }
    }
}
