// CLI uji model di desktop (Windows/Linux/macOS), 100% offline. Memakai kode inferensi yang sama dengan aplikasi.
//
//   classify_image <model.tflite> <labels.txt> <gambar> [--threads N] [--bench N]
//                  [--roi x,y,side] [--rotation 0|90|180|270] [--calibration calibration.json]
//                  [--gate chicken_gate.tflite]
//
// Catatan: stb_image tidak menerapkan orientasi EXIF. Pakai gambar yang sudah tegak (mis. dataset/interim/img1024)
// atau isi --rotation. Tanpa --roi gambar di-center-crop (sama dengan alur galeri aplikasi).
// --gate menjalankan gerbang "bukan ayam" seperti alur foto/galeri aplikasi; ambang `gate_min_logit` dibaca dari
// --calibration (tanpa ambang → gerbang tidak pernah menolak, logit tetap dicetak).

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "crosschick/chicken_gate.h"
#include "crosschick/freshness_classifier.h"
#include "crosschick/freshness_scorer.h"

namespace {

// Pembaca JSON minimal untuk calibration.json: mencari `"key": <angka>` (nama kunci dibuat unik di file).
bool ReadJsonNumber(const std::string& text, const char* key, float* out) {
  const std::string needle = std::string("\"") + key + "\"";
  size_t p = text.find(needle);
  if (p == std::string::npos) return false;
  p = text.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  char* end = nullptr;
  const float v = std::strtof(text.c_str() + p + 1, &end);
  if (end == text.c_str() + p + 1) return false;
  *out = v;
  return true;
}

bool LoadCalibration(const std::string& path, crosschick::ScorerConfig* cfg, crosschick::MeatRule* rule) {
  std::ifstream f(path);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string t = ss.str();
  ReadJsonNumber(t, "onset_h", &cfg->onset_h);
  ReadJsonNumber(t, "uncertainty_h", &cfg->uncertainty_h);
  ReadJsonNumber(t, "confidence_high", &cfg->confidence_high);
  ReadJsonNumber(t, "confidence_mid", &cfg->confidence_mid);
  ReadJsonNumber(t, "min_meat_fraction", &cfg->min_meat_fraction);
  ReadJsonNumber(t, "min_mean_luma", &cfg->min_mean_luma);
  ReadJsonNumber(t, "max_mean_luma", &cfg->max_mean_luma);
  ReadJsonNumber(t, "max_clipped_fraction", &cfg->max_clipped_fraction);
  ReadJsonNumber(t, "min_blur_variance", &cfg->min_blur_variance);
  ReadJsonNumber(t, "meat_hue_max_deg", &rule->hue_max_deg);
  ReadJsonNumber(t, "meat_hue_wrap_min_deg", &rule->hue_wrap_min_deg);
  ReadJsonNumber(t, "meat_s_min", &rule->s_min);
  ReadJsonNumber(t, "meat_v_min", &rule->v_min);
  ReadJsonNumber(t, "gate_min_logit", &cfg->gate_min_logit);
  return true;
}

const char* LevelName(crosschick::ConfidenceLevel l) {
  switch (l) {
    case crosschick::ConfidenceLevel::kHigh: return "tinggi";
    case crosschick::ConfidenceLevel::kMedium: return "sedang";
    default: return "rendah";
  }
}

const char* StatusName(crosschick::SafetyStatus s) {
  switch (s) {
    case crosschick::SafetyStatus::kOk: return "OK";
    case crosschick::SafetyStatus::kNotRecommended: return "TIDAK DISARANKAN DIKONSUMSI";
    case crosschick::SafetyStatus::kNotMeat: return "BUKAN DAGING AYAM (tanpa vonis)";
    default: return "TIDAK PASTI";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "Usage: %s <model.tflite> <labels.txt> <image> [--threads N] [--bench N] "
                 "[--roi x,y,side] [--rotation deg] [--calibration file.json] [--gate gate.tflite]\n",
                 argv[0]);
    return 1;
  }
  crosschick::ClassifierOptions options;
  crosschick::ScorerConfig scorer_cfg;
  crosschick::MeatRule meat_rule;
  crosschick::CropSpec crop;
  bool use_roi = false;
  int rotation = 0;
  int bench = 0;
  const char* gate_path = nullptr;
  for (int i = 4; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--threads") == 0) options.num_threads = std::atoi(argv[i + 1]);
    if (std::strcmp(argv[i], "--gate") == 0) gate_path = argv[i + 1];
    if (std::strcmp(argv[i], "--bench") == 0) bench = std::atoi(argv[i + 1]);
    if (std::strcmp(argv[i], "--rotation") == 0) rotation = std::atoi(argv[i + 1]);
    if (std::strcmp(argv[i], "--roi") == 0) {
      use_roi = std::sscanf(argv[i + 1], "%d,%d,%d", &crop.x0, &crop.y0, &crop.side) == 3;
    }
    if (std::strcmp(argv[i], "--calibration") == 0 &&
        !LoadCalibration(argv[i + 1], &scorer_cfg, &meat_rule)) {
      std::fprintf(stderr, "Gagal membaca kalibrasi: %s\n", argv[i + 1]);
      return 1;
    }
  }

  std::string error;
  auto classifier = crosschick::FreshnessClassifier::CreateFromFile(argv[1], options, &error);
  if (!classifier) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return 1;
  }
  const auto labels = crosschick::LoadLabels(argv[2]);
  classifier->SetLabels(labels);
  classifier->SetMeatRule(meat_rule);
  for (size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] == "tidak_segar") scorer_cfg.spoiled_index = static_cast<int>(i);
  }
  const crosschick::FreshnessScorer scorer(scorer_cfg);

  std::unique_ptr<crosschick::ChickenGate> gate;
  if (gate_path) {
    gate = crosschick::ChickenGate::CreateFromFile(gate_path, options, &error);
    if (!gate) {
      std::fprintf(stderr, "Error gerbang: %s\n", error.c_str());
      return 1;
    }
  }

  int w = 0, h = 0, c = 0;
  stbi_uc* pixels = stbi_load(argv[3], &w, &h, &c, 3);
  if (!pixels) {
    std::fprintf(stderr, "Gagal membaca gambar: %s\n", argv[3]);
    return 1;
  }

  crosschick::ImageView view{pixels, w, h, 0, crosschick::PixelFormat::kRGB};
  if (!use_roi) crop = crosschick::CenterCrop(view);
  crop.rotation_degrees = rotation;
  crosschick::Classification result;
  if (!classifier->Classify(view, crop, &result, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    stbi_image_free(pixels);
    return 1;
  }
  crosschick::GateResult gate_result;
  if (gate && !gate->Score(view, crop, &gate_result, &error)) {
    std::fprintf(stderr, "Error gerbang: %s\n", error.c_str());
    stbi_image_free(pixels);
    return 1;
  }
  const crosschick::Assessment a = scorer.Assess(result, gate ? &gate_result : nullptr);

  std::vector<int> order(result.probabilities.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int x, int y) { return result.probabilities[x] > result.probabilities[y]; });

  std::printf("Gambar     : %s (%dx%d) | crop x=%d y=%d sisi=%d rotasi=%d\n", argv[3], w, h, crop.x0, crop.y0,
              crop.side, crop.rotation_degrees);
  std::printf("Prediksi   : %s (keyakinan %.2f%%, %s)\n", result.label.c_str(), result.confidence * 100.f,
              LevelName(a.confidence_level));
  for (int i : order) {
    const std::string name = i < static_cast<int>(labels.size()) ? labels[i] : std::to_string(i);
    std::printf("  - %-20s %6.2f%%\n", name.c_str(), result.probabilities[i] * 100.f);
  }
  if (a.has_time) {
    std::printf("t_hat      : %.2f jam (onset_h %.2f, +/- %.1f jam)\n", result.storage_h, scorer_cfg.onset_h,
                scorer_cfg.uncertainty_h);
    std::printf("Kesegaran  : %.0f-%.0f%% | sisa di suhu ruang: %.1f-%.1f jam\n", a.percent_lo, a.percent_hi,
                a.remaining_lo_h, a.remaining_hi_h);
  }
  if (a.has_gate) {
    std::printf("Gerbang    : chicken_logit %.5f (ambang %.5f) -> %s | %.2f ms\n", a.chicken_logit,
                scorer_cfg.gate_min_logit,
                (a.quality_flags & crosschick::kQualityNotChicken) ? "DITOLAK" : "lolos",
                gate_result.preprocess_ms + gate_result.inference_ms);
  }
  std::printf("Status     : %s\n", StatusName(a.status));
  std::printf("Kualitas   : luma %.1f | terpotong %.3f | blur %.1f | daging %.3f | flag 0x%X\n",
              result.quality.mean_luma, result.quality.clipped_fraction, result.quality.blur_variance,
              result.quality.meat_fraction, a.quality_flags);
  std::printf("Preprocess : %.2f ms | Inference: %.2f ms\n", result.preprocess_ms, result.inference_ms);

  if (bench > 0) {
    double total = 0.0;
    for (int i = 0; i < bench; ++i) {
      classifier->Classify(view, crop, &result, nullptr);
      total += result.preprocess_ms + result.inference_ms;
    }
    std::printf("Benchmark  : %d run, rata-rata %.2f ms\n", bench, total / bench);
    if (gate) {
      double gate_total = 0.0;
      for (int i = 0; i < bench; ++i) {
        gate->Score(view, crop, &gate_result, nullptr);
        gate_total += gate_result.preprocess_ms + gate_result.inference_ms;
      }
      std::printf("Bench gate : %d run, rata-rata %.2f ms\n", bench, gate_total / bench);
    }
  }

  stbi_image_free(pixels);
  return 0;
}
