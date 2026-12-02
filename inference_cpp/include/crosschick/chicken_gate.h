#pragma once

// Gerbang "bukan ayam" (is_chicken) = model TFLite KEDUA, terpisah dari model kesegaran.
// Isi model: backbone MobileNetV4-Conv-Small dengan bobot ImageNet-1k timm ASLI (beku, tidak di-fine-tune ke ayam
// India) + Dense(1). Dilatih training/train_gate.py (fitur ImageNet_1280), diekspor training/export_gate_tflite.py.
//   signature `serve`: input `image` [1, 224, 224, 3] float32 RGB 0..255 (normalisasi ImageNet di dalam model)
//                      output `chicken_logit` [1, 1] LOGIT, bukan probabilitas (ambang ≈ p 0,002–0,012 berada di
//                      bawah resolusi output sigmoid int8)
// Preprocessing sama persis dengan FreshnessClassifier (CropResizeRgb). Kelas ini hanya menghitung logit;
// keputusan tolak/lolos ada di FreshnessScorer (ambang gate_min_logit dari calibration.json).
// Hanya dipakai untuk foto/galeri; kamera live tidak menjalankan gerbang (biaya ±1 inferensi model penuh).

#include <memory>
#include <string>
#include <vector>

#include "crosschick/freshness_classifier.h"
#include "crosschick/image_ops.h"

namespace crosschick {

struct GateResult {
  float logit = 0.f;           // chicken_logit; makin besar = makin mirip daging ayam mentah
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
};

class ChickenGate {
 public:
  // Mengembalikan nullptr bila gagal; detail error ditulis ke `error` (opsional).
  static std::unique_ptr<ChickenGate> CreateFromFile(const std::string& model_path,
                                                     const ClassifierOptions& options,
                                                     std::string* error = nullptr);

  static std::unique_ptr<ChickenGate> CreateFromBuffer(std::vector<char> model_data,
                                                       const ClassifierOptions& options,
                                                       std::string* error = nullptr);

  ~ChickenGate();
  ChickenGate(const ChickenGate&) = delete;
  ChickenGate& operator=(const ChickenGate&) = delete;

  // Crop persegi `crop` -> resize bilinear ke ukuran input -> invoke. Thread-safe (mutex internal).
  bool Score(const ImageView& image, const CropSpec& crop, GateResult* result, std::string* error = nullptr);

  int input_size() const;

 private:
  ChickenGate();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace crosschick
