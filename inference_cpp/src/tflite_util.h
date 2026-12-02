#pragma once

// Helper internal (bukan API publik) yang dipakai bersama FreshnessClassifier dan ChickenGate.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "tensorflow/lite/c/common.h"

namespace crosschick {
namespace internal {

using Clock = std::chrono::steady_clock;

inline double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void SetError(std::string* error, std::string msg) {
  if (error) *error = std::move(msg);
}

template <typename T>
T Quantize(float v, float scale, int zero_point) {
  const float q = std::round(v / scale) + static_cast<float>(zero_point);
  const float lo = static_cast<float>(std::numeric_limits<T>::min());
  const float hi = static_cast<float>(std::numeric_limits<T>::max());
  return static_cast<T>(std::clamp(q, lo, hi));
}

inline bool SupportedType(TfLiteType t) {
  return t == kTfLiteFloat32 || t == kTfLiteUInt8 || t == kTfLiteInt8;
}

// Nilai elemen ke-i sebuah tensor output (didekuantisasi bila uint8/int8).
inline float ReadOutput(const TfLiteTensor* t, int i) {
  switch (t->type) {
    case kTfLiteUInt8: return (t->data.uint8[i] - t->params.zero_point) * t->params.scale;
    case kTfLiteInt8: return (t->data.int8[i] - t->params.zero_point) * t->params.scale;
    default: return t->data.f[i];
  }
}

inline int LastDim(const TfLiteTensor* t) { return t->dims->data[t->dims->size - 1]; }

// Menulis crop RGB float 0..255 ke tensor input (float32, atau dikuantisasi untuk model uint8/int8).
inline bool WriteInput(const std::vector<float>& rgb, TfLiteTensor* in) {
  const size_t n = rgb.size();
  switch (in->type) {
    case kTfLiteFloat32:
      std::copy(rgb.begin(), rgb.end(), in->data.f);
      return true;
    case kTfLiteUInt8:
      for (size_t i = 0; i < n; ++i) {
        in->data.uint8[i] = Quantize<uint8_t>(rgb[i], in->params.scale, in->params.zero_point);
      }
      return true;
    case kTfLiteInt8:
      for (size_t i = 0; i < n; ++i) {
        in->data.int8[i] = Quantize<int8_t>(rgb[i], in->params.scale, in->params.zero_point);
      }
      return true;
    default:
      return false;
  }
}

inline bool ReadFileBytes(const std::string& path, std::vector<char>* out, std::string* error) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    SetError(error, "Tidak dapat membuka model: " + path);
    return false;
  }
  const std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(size));
  if (!file.read(out->data(), size)) {
    SetError(error, "Gagal membaca model: " + path);
    return false;
  }
  return true;
}

}  // namespace internal
}  // namespace crosschick
