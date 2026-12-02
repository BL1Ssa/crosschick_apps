#pragma once

// Mengubah keluaran model (kelas + t̂ jam + statistik kualitas) menjadi informasi untuk pengguna:
// tingkat keyakinan, rentang persentase kesegaran, rentang sisa jam di suhu ruang, status keselamatan, dan
// petunjuk kualitas foto. Semua ambang berasal dari calibration.json (ubah kalibrasi tanpa retrain).
//   persen    = 100 * clip(1 - t / onset_h, 0, 1)
//   sisa jam  = max(0, onset_h - t)
// Rentang dihitung dari t̂ ± uncertainty_h (ketidakpastian; dipersempit setelah uji lapangan).

#include <cstdint>
#include <limits>

#include "crosschick/chicken_gate.h"
#include "crosschick/freshness_classifier.h"

namespace crosschick {

struct ScorerConfig {
  float onset_h = 10.01f;            // awal "tidak segar" (jam) — calibration.json
  float uncertainty_h = 2.0f;        // ± jam untuk rentang tampilan
  float confidence_high = 0.80f;     // max prob >= ini → keyakinan tinggi
  float confidence_mid = 0.65f;      // max prob >= ini → keyakinan sedang (di bawahnya rendah)
  int spoiled_index = 1;             // indeks kelas tidak_segar (urutan labels.txt)
  float min_meat_fraction = 0.40f;   // di bawah ini → status kNotMeat (hasil diblokir)
  float min_mean_luma = 40.f;        // di bawah ini → terlalu gelap
  float max_mean_luma = 235.f;       // di atas ini → terlalu terang
  float max_clipped_fraction = 0.25f;  // di atas ini → terlalu terang (banyak piksel terpotong)
  float min_blur_variance = 20.f;    // di bawah ini → buram
  // Gerbang "bukan ayam": chicken_logit < ambang ini → kNotMeat. Hanya berlaku bila hasil gerbang diberikan ke
  // Assess(). Default -inf = tidak pernah menolak (calibration.json tanpa blok "gate").
  float gate_min_logit = -std::numeric_limits<float>::infinity();
};

enum class ConfidenceLevel : int { kLow = 0, kMedium = 1, kHigh = 2 };

enum class SafetyStatus : int {
  kOk = 0,              // segar, kedua head konsisten, keyakinan cukup
  kNotRecommended = 1,  // kelas tidak_segar → persen 0, sisa 0 jam, tidak disarankan dikonsumsi
  kUncertain = 2,       // segar tetapi keyakinan rendah atau t̂ >= onset_h (dua head bertentangan)
  // Kotak bukan daging ayam mentah → tanpa vonis. Model hanya mengenal 2 kelas daging, jadi benda lain tetap
  // dipaksa "segar"/"tidak segar" dengan keyakinan tinggi (uji 29 Nov: mouse 94% "segar"). Dicek PALING AWAL.
  // Dua penyebab: (1) aturan warna (meat_fraction < min_meat_fraction) → kQualityNotMeat; (2) gerbang ChickenGate
  // (chicken_logit < gate_min_logit, hanya foto/galeri) → kQualityNotChicken. Aturan warna saja meloloskan benda
  // berwarna mirip daging (kulit tangan, kayu); gerbang menutup sebagian besar, tetapi daging lain (sapi, seafood)
  // masih bisa lolos (training/runs/G1_gate).
  kNotMeat = 3,
};

enum QualityFlag : uint32_t {
  kQualityTooDark = 1u << 0,
  kQualityTooBright = 1u << 1,
  kQualityBlurry = 1u << 2,
  kQualityNotMeat = 1u << 3,
  kQualityNotChicken = 1u << 4,  // gerbang ChickenGate menolak (bit baru ditambahkan di akhir)
};

struct Assessment {
  bool is_fresh = false;
  float p_spoiled = 0.f;
  float confidence = 0.f;
  ConfidenceLevel confidence_level = ConfidenceLevel::kLow;
  SafetyStatus status = SafetyStatus::kUncertain;
  bool has_time = false;        // false → rentang tidak ditampilkan (model tanpa output waktu)
  float storage_h = 0.f;        // t̂ dibatasi >= 0
  float percent_lo = 0.f;
  float percent_hi = 0.f;
  float remaining_lo_h = 0.f;
  float remaining_hi_h = 0.f;
  uint32_t quality_flags = 0;
  bool has_gate = false;        // true bila Assess() menerima hasil gerbang
  float chicken_logit = 0.f;    // hanya bermakna bila has_gate
};

class FreshnessScorer {
 public:
  FreshnessScorer() = default;
  explicit FreshnessScorer(const ScorerConfig& config) : config_(config) {}

  void set_config(const ScorerConfig& config) { config_ = config; }
  const ScorerConfig& config() const { return config_; }

  // `gate` = hasil ChickenGate untuk crop yang sama; nullptr = tanpa gerbang (kamera live).
  Assessment Assess(const Classification& c, const GateResult* gate = nullptr) const;

  static float PercentFromHours(float hours, float onset_h);

 private:
  ScorerConfig config_;
};

}  // namespace crosschick
