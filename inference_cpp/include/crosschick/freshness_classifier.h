#pragma once

// Inference offline kesegaran daging ayam: MobileNetV4-Conv-Small R224
// menggunakan TensorFlow Lite (LiteRT) C++ API dari Google.
//
// Model v1.0 (training/export_tflite.py) memiliki signature `serve`:
//   input  `image`            [1, 224, 224, 3] float32 RGB 0..255 (normalisasi ImageNet ada di dalam model)
//   output `freshness_class`  [1, N] softmax, urutan = labels.txt
//   output `storage_h`        [1, 1] perkiraan lama simpan t̂ (jam)
// Output diambil PER NAMA. Model lama tanpa signature (1 output) tetap didukung (storage_h = NaN).

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "crosschick/image_ops.h"

namespace crosschick {

struct ClassifierOptions {
  int num_threads = 4;
};

struct Classification {
  int class_index = -1;
  std::string label;
  float confidence = 0.f;
  std::vector<float> probabilities;
  bool has_storage = false;   // true bila model punya output storage_h
  float storage_h = 0.f;      // t̂ (jam); hanya bermakna bila has_storage
  QualityStats quality;       // statistik crop 224 yang dilihat model
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
};

class FreshnessClassifier {
 public:
  // Mengembalikan nullptr bila gagal; detail error ditulis ke `error` (opsional).
  static std::unique_ptr<FreshnessClassifier> CreateFromFile(
      const std::string& model_path, const ClassifierOptions& options,
      std::string* error = nullptr);

  static std::unique_ptr<FreshnessClassifier> CreateFromBuffer(
      std::vector<char> model_data, const ClassifierOptions& options,
      std::string* error = nullptr);

  ~FreshnessClassifier();
  FreshnessClassifier(const FreshnessClassifier&) = delete;
  FreshnessClassifier& operator=(const FreshnessClassifier&) = delete;

  void SetLabels(std::vector<std::string> labels);
  void SetMeatRule(const MeatRule& rule);

  // Center-crop 1:1 -> resize bilinear ke 224x224 -> invoke (galeri / CLI tanpa ROI).
  bool Classify(const ImageView& image, Classification* result,
                std::string* error = nullptr);

  // Crop persegi `crop` (koordinat buffer + rotasi ke posisi tegak) -> 224x224 -> invoke (kamera live).
  // Thread-safe (diserialisasi dengan mutex internal).
  bool Classify(const ImageView& image, const CropSpec& crop, Classification* result,
                std::string* error = nullptr);

  int input_width() const;
  int input_height() const;
  int num_classes() const;
  bool has_storage_output() const;

 private:
  FreshnessClassifier();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Membaca labels.txt (satu label per baris, urutan = indeks output model).
std::vector<std::string> LoadLabels(const std::string& path);

}  // namespace crosschick
