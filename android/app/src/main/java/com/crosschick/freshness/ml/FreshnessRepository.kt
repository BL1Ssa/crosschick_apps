package com.crosschick.freshness.ml

import android.content.Context
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * Satu instance model untuk seluruh aplikasi (layar utama, kamera live, halaman detail) → model hanya dimuat sekali
 * dan tidak dimuat ulang saat rotasi/config change. Hidup selama proses aplikasi.
 *
 * Gerbang "bukan ayam" (model kedua) dimuat di LATAR BELAKANG setelah model kesegaran siap, agar waktu siap kamera
 * live tidak bertambah. Kamera live memakai [get] (tanpa gerbang); foto/galeri memakai [getForPhoto] yang menunggu
 * gerbang selesai dimuat — foto pertama tidak boleh lolos tanpa gerbang.
 */
object FreshnessRepository {
    private const val TAG = "FreshnessRepository"
    private val mutex = Mutex()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    @Volatile
    private var classifier: FreshnessClassifier? = null

    /** Selesai = gerbang aktif (true) / kalibrasi tanpa gerbang (false); gagal = error dilempar saat await. */
    @Volatile
    private var gateLoad: Deferred<Boolean>? = null

    suspend fun get(context: Context): FreshnessClassifier {
        classifier?.let { return it }
        return mutex.withLock {
            classifier ?: withContext(Dispatchers.IO) {
                FreshnessClassifier.create(context.applicationContext)
            }.also { c ->
                val app = context.applicationContext
                // gateLoad ditulis SEBELUM classifier agar pembaca yang melihat classifier juga melihat gateLoad.
                gateLoad = scope.async {
                    try {
                        c.attachGate(app).also { Log.i(TAG, if (it) "Gerbang bukan-ayam aktif" else "Tanpa gerbang") }
                    } catch (e: Exception) {
                        Log.e(TAG, "Gerbang bukan-ayam gagal dimuat", e)
                        throw e
                    }
                }
                classifier = c
            }
        }
    }

    /** Untuk foto/galeri: model kesegaran + gerbang (bila dikonfigurasi) sudah siap. Gerbang gagal → exception. */
    suspend fun getForPhoto(context: Context): FreshnessClassifier {
        val c = get(context)
        checkNotNull(gateLoad) { "Status gerbang belum diinisialisasi" }.await()
        return c
    }
}
