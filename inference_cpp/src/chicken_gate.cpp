#include "crosschick/chicken_gate.h"

#include <algorithm>
#include <mutex>
#include <utility>

#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/interpreter_builder.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/signature_runner.h"
#include "tflite_util.h"

namespace crosschick {
namespace {

using internal::Clock;
using internal::ElapsedMs;
using internal::SetError;
using internal::SupportedType;

constexpr char kSignature[] = "serve";
constexpr char kInputName[] = "image";
constexpr char kOutputLogit[] = "chicken_logit";

}  // namespace

struct ChickenGate::Impl {
  std::vector<char> model_data;  // harus hidup selama model dipakai
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::SignatureRunner* runner = nullptr;  // milik interpreter
  TfLiteTensor* input = nullptr;
  const TfLiteTensor* out_logit = nullptr;
  std::vector<float> scratch;  // crop RGB float (ukuran size*size*3)
  std::mutex mutex;
  int size = 0;
};

ChickenGate::ChickenGate() : impl_(std::make_unique<Impl>()) {}
ChickenGate::~ChickenGate() = default;

std::unique_ptr<ChickenGate> ChickenGate::CreateFromFile(const std::string& model_path,
                                                         const ClassifierOptions& options, std::string* error) {
  std::vector<char> data;
  if (!internal::ReadFileBytes(model_path, &data, error)) return nullptr;
  return CreateFromBuffer(std::move(data), options, error);
}

std::unique_ptr<ChickenGate> ChickenGate::CreateFromBuffer(std::vector<char> model_data,
                                                           const ClassifierOptions& options, std::string* error) {
  std::unique_ptr<ChickenGate> self(new ChickenGate());
  Impl& d = *self->impl_;
  d.model_data = std::move(model_data);

  d.model = tflite::FlatBufferModel::VerifyAndBuildFromBuffer(d.model_data.data(), d.model_data.size());
  if (!d.model) {
    SetError(error, "File .tflite gerbang tidak valid / rusak");
    return nullptr;
  }
  tflite::ops::builtin::BuiltinOpResolver resolver;  // XNNPACK otomatis
  tflite::InterpreterBuilder builder(*d.model, resolver);
  builder.SetNumThreads(std::max(1, options.num_threads));
  if (builder(&d.interpreter) != kTfLiteOk || !d.interpreter) {
    SetError(error, "Gagal membuat tflite::Interpreter gerbang");
    return nullptr;
  }

  // Gerbang hanya mendukung model baru: signature `serve`, output diambil per nama.
  d.runner = d.interpreter->GetSignatureRunner(kSignature);
  if (!d.runner || d.runner->AllocateTensors() != kTfLiteOk) {
    SetError(error, "Model gerbang harus punya signature 'serve' (AllocateTensors gagal)");
    return nullptr;
  }
  d.input = d.runner->input_tensor(kInputName);
  d.out_logit = d.runner->output_tensor(kOutputLogit);
  if (!d.input || !d.out_logit) {
    SetError(error, "Signature 'serve' gerbang harus punya input 'image' dan output 'chicken_logit'");
    return nullptr;
  }
  if (d.input->dims->size != 4 || d.input->dims->data[3] != 3 ||
      d.input->dims->data[1] != d.input->dims->data[2]) {
    SetError(error, "Input model gerbang harus berbentuk [1, S, S, 3]");
    return nullptr;
  }
  if (!SupportedType(d.input->type) || !SupportedType(d.out_logit->type)) {
    SetError(error, "Tipe tensor model gerbang tidak didukung (float32/uint8/int8)");
    return nullptr;
  }
  if (internal::LastDim(d.out_logit) != 1) {
    SetError(error, "Output 'chicken_logit' harus berisi tepat 1 nilai");
    return nullptr;
  }
  d.size = d.input->dims->data[1];
  d.scratch.resize(static_cast<size_t>(d.size) * d.size * 3);
  return self;
}

int ChickenGate::input_size() const { return impl_->size; }

bool ChickenGate::Score(const ImageView& image, const CropSpec& crop, GateResult* result, std::string* error) {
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
  auto t0 = Clock::now();
  CropResizeRgb(image, crop, d.size, d.scratch.data());
  if (!internal::WriteInput(d.scratch, d.input)) {
    SetError(error, "Tipe input gerbang tidak didukung");
    return false;
  }
  result->preprocess_ms = ElapsedMs(t0);

  t0 = Clock::now();
  if (d.runner->Invoke() != kTfLiteOk) {
    SetError(error, "Invoke model gerbang gagal");
    return false;
  }
  result->inference_ms = ElapsedMs(t0);
  result->logit = internal::ReadOutput(d.out_logit, 0);
  return true;
}

}  // namespace crosschick
