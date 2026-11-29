#pragma once

// Operasi gambar tanpa dependensi TensorFlow Lite: crop persegi + rotasi + resize bilinear dan statistik
// kualitas pada crop. Dipakai FreshnessClassifier (CLI desktop & Android) dan dapat diuji terpisah.
// Rumus statistik HARUS identik dengan training/calibrate_quality_gate.py (train = serve).

#include <cstdint>

namespace crosschick {

enum class PixelFormat { kRGB, kRGBA, kBGR, kBGRA };

// Tampilan (non-owning) ke buffer gambar 8-bit interleaved.
struct ImageView {
  const uint8_t* data = nullptr;
  int width = 0;
  int height = 0;
  int row_stride_bytes = 0;  // 0 = width * channel
  PixelFormat format = PixelFormat::kRGB;
};

// Area persegi yang dinilai, dalam koordinat buffer (sebelum rotasi).
// rotation_degrees = rotasi searah jarum jam agar crop menjadi tegak (= ImageProxy.imageInfo.rotationDegrees
// CameraX). Nilai yang sah: 0, 90, 180, 270.
struct CropSpec {
  int x0 = 0;
  int y0 = 0;
  int side = 0;
  int rotation_degrees = 0;
};

// Aturan piksel "mirip daging" (HSV): hue merah–kuning, cukup jenuh, tidak terlalu gelap.
// Nilai default dikalibrasi ulang oleh training/calibrate_quality_gate.py → calibration.json.
struct MeatRule {
  float hue_max_deg = 50.f;       // hue ∈ [0, hue_max] ...
  float hue_wrap_min_deg = 320.f;  // ... atau [hue_wrap_min, 360)
  float s_min = 0.12f;             // saturasi HSV minimum (0..1)
  float v_min = 0.25f;             // value HSV minimum (0..1)
};

// Statistik kualitas pada crop RGB (sesudah resize ke ukuran input model).
struct QualityStats {
  float mean_luma = 0.f;         // rerata luma BT.601 (0..255)
  float clipped_fraction = 0.f;  // fraksi piksel dengan max(R,G,B) >= 250
  float blur_variance = 0.f;     // variansi Laplacian 4-tetangga pada luma (piksel interior)
  float meat_fraction = 0.f;     // fraksi piksel yang memenuhi MeatRule
};

int Channels(PixelFormat format);

// Center-crop persegi terbesar (pembulatan sama dengan training: x0 = (W - side) / 2).
CropSpec CenterCrop(const ImageView& image);

// true bila crop berada di dalam gambar dan rotasinya sah.
bool IsValidCrop(const ImageView& image, const CropSpec& crop);

// Crop persegi → bilinear half-pixel centers → rotasi ke posisi tegak. Output HWC float RGB 0..255,
// ukuran out_size x out_size. Untuk rotasi 0 hasilnya identik dengan tf.image.crop_to_bounding_box +
// tf.image.resize(bilinear, antialias=False) yang dipakai saat training.
void CropResizeRgb(const ImageView& image, const CropSpec& crop, int out_size, float* dst_rgb);

QualityStats ComputeQualityStats(const float* rgb, int width, int height, const MeatRule& rule);

}  // namespace crosschick
