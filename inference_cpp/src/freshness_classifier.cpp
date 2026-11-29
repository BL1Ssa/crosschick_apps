#include "crosschick/freshness_classifier.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <utility>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/signature_runner.h"

namespace crosschick {
namespace {

using Clock = std::chrono::steady_clock;

constexpr char kSignature[] = "serve";
constexpr char kInputName[] = "image";
constexpr char kOutputClass[] = "freshness_class";
constexpr char kOutputTime[] = "storage_h";

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void SetError(std::string* error, std::string msg) {
  if (error) *error = std::move(msg);
}

template <typename T>
T Quantize(float v, float scale, int zero_point) {
  const float q = std::round(v / scale) + static_cast<float>(zero_point);
  const float lo = static_cast<float>(std::numeric_limits<T>::min());
  const float hi = static_cast<float>(std::numeric_limits<T>::max());
  return static_cast<T>(std::clamp(q, lo, hi));
}

bool SupportedType(TfLiteType t) {
  return t == kTfLiteFloat32 || t == kTfLiteUInt8 || t == kTfLiteInt8;
}

// Nilai elemen ke-i sebuah tensor output (didekuantisasi bila uint8/int8).
float ReadOutput(const TfLiteTensor* t, int i) {
  switch (t->type) {
    case kTfLiteUInt8: return (t->data.uint8[i] - t->params.zero_point) * t->params.scale;
    case kTfLiteInt8: return (t->data.int8[i] - t->params.zero_point) * t->params.scale;
    default: return t->data.f[i];
  }
}

int LastDim(const TfLiteTensor* t) { return t->dims->data[t->dims->size - 1]; }

}  // namespace

struct FreshnessClassifier::Impl {
  std::vector<char> model_data;  // harus hidup selama model dipakai
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::SignatureRunner* runner = nullptr;  // milik interpreter; null untuk model lama tanpa signature
  TfLiteTensor* input = nullptr;
  const TfLiteTensor* out_class = nullptr;
  const TfLiteTensor* out_time = nullptr;     // null untuk model lama 1 output
  std::vector<std::string> labels;
  std::vector<float> scratch;  // crop RGB float (ukuran in_w*in_h*3)
  MeatRule meat_rule;
  std::mutex mutex;
  int in_w = 0, in_h = 0, num_classes = 0;

  TfLiteStatus Invoke() { return runner ? runner->Invoke() : interpreter->Invoke(); }
};

FreshnessClassifier::FreshnessClassifier() : impl_(std::make_unique<Impl>()) {}
FreshnessClassifier::~FreshnessClassifier() = default;

std::unique_ptr<FreshnessClassifier> FreshnessClassifier::CreateFromFile(
    const std::string& model_path, const ClassifierOptions& options, std::string* error) {
  std::ifstream file(model_path, std::ios::binary | std::ios::ate);
  if (!file) {
    SetError(error, "Tidak dapat membuka model: " + model_path);
    return nullptr;
  }
  const std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> data(static_cast<size_t>(size));
  if (!file.read(data.data(), size)) {
    SetError(error, "Gagal membaca model: " + model_path);
    return nullptr;
  }
  return CreateFromBuffer(std::move(data), options, error);
}

std::unique_ptr<FreshnessClassifier> FreshnessClassifier::CreateFromBuffer(
    std::vector<char> model_data, const ClassifierOptions& options, std::string* error) {
  std::unique_ptr<FreshnessClassifier> self(new FreshnessClassifier());
  Impl& d = *self->impl_;
  d.model_data = std::move(model_data);

  // Verifikasi flatbuffer sebelum dipakai (model bisa berasal dari file tak tepercaya).
  d.model = tflite::FlatBufferModel::VerifyAndBuildFromBuffer(d.model_data.data(),
                                                              d.model_data.size());
  if (!d.model) {
    SetError(error, "File .tflite tidak valid / rusak");
    return nullptr;
  }

  // BuiltinOpResolver otomatis menerapkan delegate XNNPACK (CPU teroptimasi).
  tflite::ops::builtin::BuiltinOpResolver resolver;
  tflite::InterpreterBuilder builder(*d.model, resolver);
  builder.SetNumThreads(std::max(1, options.num_threads));
  if (builder(&d.interpreter) != kTfLiteOk || !d.interpreter) {
    SetError(error, "Gagal membuat tflite::Interpreter");
    return nullptr;
  }

  bool has_signature = false;
  for (const std::string* key : d.interpreter->signature_keys()) {
    if (key && *key == kSignature) has_signature = true;
  }

  if (has_signature) {
    // Model v1.0: output diambil per nama signature, bukan per indeks.
    d.runner = d.interpreter->GetSignatureRunner(kSignature);
    if (!d.runner || d.runner->AllocateTensors() != kTfLiteOk) {
      SetError(error, "AllocateTensors (signature serve) gagal");
      return nullptr;
    }
    d.input = d.runner->input_tensor(kInputName);
    d.out_class = d.runner->output_tensor(kOutputClass);
    d.out_time = d.runner->output_tensor(kOutputTime);
    if (!d.input || !d.out_class) {
      SetError(error, "Signature 'serve' harus punya input 'image' dan output 'freshness_class'");
      return nullptr;
    }
  } else {
    // Model lama: tepat 1 input & 1 output (tanpa perkiraan lama simpan).
    if (d.interpreter->inputs().size() != 1 || d.interpreter->outputs().size() != 1) {
      SetError(error, "Model tanpa signature 'serve' harus memiliki tepat 1 input dan 1 output");
      return nullptr;
    }
    const int input_idx = d.interpreter->inputs()[0];
    const TfLiteTensor* in = d.interpreter->tensor(input_idx);
    if (in->dims->size == 4 && in->dims->data[0] != 1) {
      d.interpreter->ResizeInputTensor(input_idx, {1, in->dims->data[1], in->dims->data[2], 3});
    }
    if (d.interpreter->AllocateTensors() != kTfLiteOk) {
      SetError(error, "AllocateTensors gagal");
      return nullptr;
    }
    d.input = d.interpreter->input_tensor(0);
    d.out_class = d.interpreter->output_tensor(0);
  }

  if (d.input->dims->size != 4 || d.input->dims->data[3] != 3) {
    SetError(error, "Input model harus berbentuk [1, H, W, 3]");
    return nullptr;
  }
  if (d.input->dims->data[1] != d.input->dims->data[2]) {
    SetError(error, "Input model harus persegi (H = W)");
    return nullptr;
  }
  if (!SupportedType(d.input->type)) {
    SetError(error, "Tipe input model tidak didukung (float32/uint8/int8)");
    return nullptr;
  }
  if (!SupportedType(d.out_class->type) || (d.out_time && !SupportedType(d.out_time->type))) {
    SetError(error, "Tipe output model tidak didukung");
    return nullptr;
  }
  d.in_h = d.input->dims->data[1];
  d.in_w = d.input->dims->data[2];
  d.num_classes = LastDim(d.out_class);
  d.scratch.resize(static_cast<size_t>(d.in_w) * d.in_h * 3);
  return self;
}

void FreshnessClassifier::SetLabels(std::vector<std::string> labels) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->labels = std::move(labels);
}

void FreshnessClassifier::SetMeatRule(const MeatRule& rule) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->meat_rule = rule;
}

int FreshnessClassifier::input_width() const { return impl_->in_w; }
int FreshnessClassifier::input_height() const { return impl_->in_h; }
int FreshnessClassifier::num_classes() const { return impl_->num_classes; }
bool FreshnessClassifier::has_storage_output() const { return impl_->out_time != nullptr; }

bool FreshnessClassifier::Classify(const ImageView& image, Classification* result,
                                   std::string* error) {
  return Classify(image, CenterCrop(image), result, error);
}

bool FreshnessClassifier::Classify(const ImageView& image, const CropSpec& crop,
                                   Classification* result, std::string* error) {
  if (!result) {
    SetError(error, "result null");
    return false;
  }
  const int ch = Channels(image.format);
  if (!image.data || image.width <= 0 || image.height <= 0 ||
      (image.row_stride_bytes != 0 && image.row_stride_bytes < image.width * ch)) {
    SetError(error, "ImageView tidak valid");
    return false;
  }
  if (!IsValidCrop(image, crop)) {
    SetError(error, "Area crop di luar gambar atau rotasi tidak sah");
    return false;
  }

  std::lock_guard<std::mutex> lock(impl_->mutex);
  Impl& d = *impl_;
  TfLiteTensor* in = d.input;
  const int n = d.in_w * d.in_h;

  // Model sudah berisi Rescaling + normalisasi ImageNet -> cukup kirim RGB 0..255.
  auto t0 = Clock::now();
  CropResizeRgb(image, crop, d.in_w, d.scratch.data());
  switch (in->type) {
    case kTfLiteFloat32:
      std::copy(d.scratch.begin(), d.scratch.end(), in->data.f);
      break;
    case kTfLiteUInt8: {
      const float s = in->params.scale;
      const int zp = in->params.zero_point;
      for (int i = 0; i < n * 3; ++i) in->data.uint8[i] = Quantize<uint8_t>(d.scratch[i], s, zp);
      break;
    }
    case kTfLiteInt8: {
      const float s = in->params.scale;
      const int zp = in->params.zero_point;
      for (int i = 0; i < n * 3; ++i) in->data.int8[i] = Quantize<int8_t>(d.scratch[i], s, zp);
      break;
    }
    default:
      SetError(error, "Tipe input tidak didukung");
      return false;
  }
  result->quality = ComputeQualityStats(d.scratch.data(), d.in_w, d.in_h, d.meat_rule);
  result->preprocess_ms = ElapsedMs(t0);

  t0 = Clock::now();
  if (d.Invoke() != kTfLiteOk) {
    SetError(error, "Interpreter::Invoke gagal");
    return false;
  }
  result->inference_ms = ElapsedMs(t0);

  result->probabilities.resize(d.num_classes);
  for (int i = 0; i < d.num_classes; ++i) result->probabilities[i] = ReadOutput(d.out_class, i);
  result->has_storage = d.out_time != nullptr;
  result->storage_h = d.out_time ? ReadOutput(d.out_time, 0) : std::numeric_limits<float>::quiet_NaN();

  const auto best = std::max_element(result->probabilities.begin(), result->probabilities.end());
  result->class_index = static_cast<int>(best - result->probabilities.begin());
  result->confidence = *best;
  result->label = result->class_index < static_cast<int>(d.labels.size())
                      ? d.labels[result->class_index]
                      : "class_" + std::to_string(result->class_index);
  return true;
}

std::vector<std::string> LoadLabels(const std::string& path) {
  std::vector<std::string> labels;
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (!line.empty()) labels.push_back(line);
  }
  return labels;
}

}  // namespace crosschick
