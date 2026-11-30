package com.crosschick.freshness.scan

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.RectF
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.widget.Toast
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ActivityLiveScanBinding
import com.crosschick.freshness.result.ResultActivity
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.crosschick.freshness.util.ImageUtils
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Kamera live: pengguna meletakkan 1 potong daging di kotak panduan; label kesegaran (teks + ikon) diperbarui terus.
 * Tombol foto → foto resolusi penuh, hanya area kotak yang di-decode → halaman detail (persen & sisa jam).
 * Frame tidak pernah disimpan; foto detail hanya disimpan sementara di cache dan dihapus setelah dilihat.
 */
class LiveScanActivity : BaseActivity() {

    override val darkSystemBars = true

    private lateinit var binding: ActivityLiveScanBinding
    private val viewModel: LiveScanViewModel by viewModels()
    private lateinit var cameraExecutor: ExecutorService
    private var imageCapture: ImageCapture? = null
    private var capturing = false

    private val requestPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else showPermissionPanel(true)
        }

    /** Cadangan: foto dari galeri → halaman hasil (center-crop). */
    private val pickImage = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        uri?.let { startActivity(ResultActivity.forGallery(this, it)) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityLiveScanBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.topBar, top = true, bottom = false)
        FreshnessUi.applySystemBarPadding(binding.bottomBar, top = false, bottom = true)
        cameraExecutor = Executors.newSingleThreadExecutor()

        binding.btnBack.setOnClickListener { finish() }
        binding.btnPermissionBack.setOnClickListener { finish() }
        binding.btnGrant.setOnClickListener { requestPermission.launch(Manifest.permission.CAMERA) }
        binding.btnCapture.setOnClickListener { capture() }
        binding.btnGallery.setOnClickListener { openGallery() }
        binding.btnPermissionGallery.setOnClickListener { openGallery() }
        binding.guideOverlay.onGuideRectChanged = ::positionLabels

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) { viewModel.state.collect(::render) }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermission.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.requestReset()  // mulai mengukur ulang setiap layar ini tampil lagi
    }

    override fun onDestroy() {
        cameraExecutor.shutdown()
        super.onDestroy()
    }

    private fun startCamera() {
        showPermissionPanel(false)
        binding.previewView.post { bindCamera() }  // ViewPort butuh PreviewView yang sudah ter-layout
    }

    private fun bindCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = try {
                future.get()
            } catch (e: Exception) {
                showCameraError(e)
                return@addListener
            }
            val viewPort = binding.previewView.viewPort
            if (viewPort == null) {
                binding.previewView.post { bindCamera() }
                return@addListener
            }
            val ratio43 = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build()
            val preview = Preview.Builder().setResolutionSelector(ratio43).build()
            preview.setSurfaceProvider(binding.previewView.surfaceProvider)

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(ANALYSIS_SIZE, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                        )
                        .build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(
                cameraExecutor,
                FrameAnalyzer(
                    classifier = { viewModel.classifier },
                    onResult = viewModel::onFrameResult,
                    onError = { Log.w(TAG, "Analisis frame gagal", it) },
                ),
            )
            val capture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .setResolutionSelector(ratio43)
                .build()

            // ViewPort: Preview, Analysis, dan Capture berbagi area terlihat yang sama (ImageProxy.cropRect).
            val group = UseCaseGroup.Builder()
                .setViewPort(viewPort)
                .addUseCase(preview)
                .addUseCase(analysis)
                .addUseCase(capture)
                .build()
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, group)
                imageCapture = capture
            } catch (e: Exception) {
                showCameraError(e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun capture() {
        val c = imageCapture ?: return
        if (capturing) return
        capturing = true
        binding.btnCapture.isEnabled = false
        binding.progressCapture.isVisible = true
        c.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val file = runCatching {
                    image.use { img ->
                        val r = img.cropRect
                        val crop = GuideGeometry.cropForBuffer(
                            r.left, r.top, r.width(), r.height(), img.width, img.height,
                            img.imageInfo.rotationDegrees,
                        )
                        ImageUtils.saveTempPng(cacheDir, ImageUtils.decodeJpegRegion(img, crop))
                    }
                }.onFailure { Log.w(TAG, "Gagal memproses foto", it) }.getOrNull()
                runOnUiThread { onCaptureDone(file) }
            }

            override fun onError(exception: ImageCaptureException) {
                Log.w(TAG, "Pengambilan foto gagal", exception)
                runOnUiThread { onCaptureDone(null) }
            }
        })
    }

    private fun onCaptureDone(file: File?) {
        capturing = false
        binding.progressCapture.isVisible = false
        binding.btnCapture.isEnabled = viewModel.state.value.modelReady
        if (file != null) {
            startActivity(ResultActivity.forCapture(this, file))
        } else {
            Toast.makeText(this, R.string.capture_failed, Toast.LENGTH_LONG).show()
        }
    }

    private fun render(s: LiveUiState) {
        val chip = binding.txtChip
        when {
            s.error != null -> FreshnessUi.applyChip(
                chip, FreshnessUi.chipStyle(null), getString(R.string.model_failed, s.error),
            )
            !s.modelReady -> FreshnessUi.applyChip(chip, FreshnessUi.chipStyle(null), getString(R.string.loading_model))
            s.isFresh == null -> FreshnessUi.applyChip(
                chip, FreshnessUi.chipStyle(null), getString(R.string.label_measuring),
            )
            s.notMeat -> {
                // Tanpa tingkat keyakinan: keyakinan model tidak bermakna untuk benda yang bukan daging.
                val style = FreshnessUi.chipStyle(s.isFresh, notMeat = true)
                FreshnessUi.applyChip(chip, style, getString(style.text))
            }
            else -> {
                val style = FreshnessUi.chipStyle(s.isFresh)
                val text = getString(R.string.chip_live, getString(style.text), getString(FreshnessUi.levelText(s.confidenceLevel)))
                FreshnessUi.applyChip(chip, style, text)
            }
        }
        binding.guideOverlay.frameColor = when {
            s.isFresh == null || s.notMeat -> Color.WHITE
            s.isFresh -> FreshnessUi.color(this, R.attr.colorStatusFresh)
            else -> FreshnessUi.color(this, R.attr.colorStatusSpoiled)
        }
        val hint = FreshnessUi.qualityHint(this, s.quality, notMeat = s.notMeat)
            ?: getString(if (s.isFresh == null) R.string.hint_place_meat else R.string.hint_tap_capture)
        if (binding.txtHint.text.toString() != hint) binding.txtHint.text = hint
        binding.txtPerf.text = if (s.ratePerSecond > 0f) {
            getString(R.string.perf_live, s.inferenceMs, s.ratePerSecond)
        } else {
            ""
        }
        binding.btnCapture.isEnabled = s.modelReady && !capturing
    }

    /** Chip label menempel tepat di atas kotak (gaya label kotak di desain). */
    private fun positionLabels(rect: RectF) {
        val gap = 8f * resources.displayMetrics.density
        binding.txtChip.post { binding.txtChip.y = (rect.top - binding.txtChip.height - gap).coerceAtLeast(0f) }
    }

    private fun openGallery() {
        pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    private fun showPermissionPanel(show: Boolean) {
        binding.permissionPanel.isVisible = show
    }

    private fun showCameraError(e: Exception) {
        Log.e(TAG, "Kamera gagal dibuka", e)
        Toast.makeText(this, getString(R.string.camera_failed, e.message), Toast.LENGTH_LONG).show()
    }

    private companion object {
        const val TAG = "LiveScan"
        /** Resolusi analisis (orientasi sensor). Kotak 70% × 480 ≈ 336 px → diperkecil ke 224. */
        val ANALYSIS_SIZE = Size(640, 480)
    }
}
