// JNI bridge: Kotlin (com.crosschick.freshness.ml.FreshnessNative) <-> C++ FreshnessClassifier + FreshnessScorer
// (+ ChickenGate opsional).
//
// Handle Java (long) menunjuk ke `Engine` (classifier + scorer). Gerbang "bukan ayam" punya handle TERPISAH
// (createGate → ChickenGate*) agar bisa dimuat di latar belakang tanpa mengunci classifier yang sedang dipakai
// kamera live. Hasil klasifikasi dikembalikan sebagai FloatArray dengan tata letak indeks tetap `Out` di bawah;
// konstanta yang sama ada di FreshnessNative.kt (jaga tetap sinkron).

#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>

#include <memory>
#include <string>
#include <vector>

#include "crosschick/chicken_gate.h"
#include "crosschick/freshness_classifier.h"
#include "crosschick/freshness_scorer.h"

#define LOG_TAG "CrossChickJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

using crosschick::Assessment;
using crosschick::ChickenGate;
using crosschick::Classification;
using crosschick::CropSpec;
using crosschick::FreshnessClassifier;
using crosschick::FreshnessScorer;
using crosschick::GateResult;
using crosschick::ImageView;

namespace {

struct Engine {
  std::unique_ptr<FreshnessClassifier> classifier;
  FreshnessScorer scorer;
};

// Tata letak FloatArray hasil classifyBitmap / classifyFrame (sinkron dengan FreshnessNative.kt).
enum Out : int {
  kPreprocessMs = 0,
  kInferenceMs,
  kHasTime,
  kStorageH,
  kIsFresh,
  kPSpoiled,
  kConfidence,
  kConfidenceLevel,
  kStatus,
  kPercentLo,
  kPercentHi,
  kRemainingLo,
  kRemainingHi,
  kQualityFlags,
  kMeatFraction,
  kMeanLuma,
  kClippedFraction,
  kBlurVariance,
  kClassIndex,
  // Gerbang (2 Des 2026). Disisipkan SEBELUM kProbabilities karena probabilitas panjangnya bervariasi dan harus
  // tetap di ekor array; indeks ini tidak pernah disimpan (hanya dibaca saat runtime), jadi aman digeser.
  kHasGate,
  kChickenLogit,
  kGateMs,         // pra-proses + inferensi gerbang
  kProbabilities,  // p0..pN-1 mulai indeks ini
};

// Urutan FloatArray configure() (sinkron dengan FreshnessClassifier.kt).
enum Cfg : int {
  kOnsetH = 0,
  kUncertaintyH,
  kConfidenceHigh,
  kConfidenceMid,
  kSpoiledIndex,
  kMinMeatFraction,
  kMinMeanLuma,
  kMaxMeanLuma,
  kMaxClippedFraction,
  kMinBlurVariance,
  kHueMaxDeg,
  kHueWrapMinDeg,
  kSMin,
  kVMin,
  kGateMinLogit,   // -inf = gerbang tidak pernah menolak
  kCfgCount,
};

void ThrowJava(JNIEnv* env, const char* exception_class, const std::string& msg) {
  jclass cls = env->FindClass(exception_class);
  if (cls) env->ThrowNew(cls, msg.c_str());
}

Engine* FromHandle(JNIEnv* env, jlong handle) {
  auto* e = reinterpret_cast<Engine*>(handle);
  if (!e) ThrowJava(env, "java/lang/IllegalStateException", "Classifier sudah ditutup");
  return e;
}

CropSpec MakeCrop(const ImageView& view, jint x0, jint y0, jint side, jint rotation) {
  CropSpec crop = side > 0 ? CropSpec{x0, y0, side, 0} : crosschick::CenterCrop(view);
  crop.rotation_degrees = rotation;
  return crop;
}

// Membaca seluruh asset (AASSET_MODE_BUFFER). false → exception Java sudah dilempar.
bool ReadAsset(JNIEnv* env, jobject asset_manager, jstring asset_name_j, std::string* name, std::vector<char>* out) {
  AAssetManager* mgr = AAssetManager_fromJava(env, asset_manager);
  const char* path = env->GetStringUTFChars(asset_name_j, nullptr);
  *name = path;
  env->ReleaseStringUTFChars(asset_name_j, path);

  AAsset* asset = mgr ? AAssetManager_open(mgr, name->c_str(), AASSET_MODE_BUFFER) : nullptr;
  if (!asset) {
    ThrowJava(env, "java/io/FileNotFoundException", "Asset tidak ditemukan: " + *name);
    return false;
  }
  const off64_t size = AAsset_getLength64(asset);
  out->resize(static_cast<size_t>(size));
  const int read = AAsset_read(asset, out->data(), out->size());
  AAsset_close(asset);
  if (read != size) {
    ThrowJava(env, "java/io/IOException", "Gagal membaca asset: " + *name);
    return false;
  }
  return true;
}

jfloatArray Pack(JNIEnv* env, const Classification& c, const Assessment& a, const GateResult* g) {
  std::vector<float> out(kProbabilities + c.probabilities.size(), 0.f);
  out[kPreprocessMs] = static_cast<float>(c.preprocess_ms);
  out[kInferenceMs] = static_cast<float>(c.inference_ms);
  out[kHasTime] = a.has_time ? 1.f : 0.f;
  out[kStorageH] = a.storage_h;
  out[kIsFresh] = a.is_fresh ? 1.f : 0.f;
  out[kPSpoiled] = a.p_spoiled;
  out[kConfidence] = a.confidence;
  out[kConfidenceLevel] = static_cast<float>(static_cast<int>(a.confidence_level));
  out[kStatus] = static_cast<float>(static_cast<int>(a.status));
  out[kPercentLo] = a.percent_lo;
  out[kPercentHi] = a.percent_hi;
  out[kRemainingLo] = a.remaining_lo_h;
  out[kRemainingHi] = a.remaining_hi_h;
  out[kQualityFlags] = static_cast<float>(a.quality_flags);
  out[kMeatFraction] = c.quality.meat_fraction;
  out[kMeanLuma] = c.quality.mean_luma;
  out[kClippedFraction] = c.quality.clipped_fraction;
  out[kBlurVariance] = c.quality.blur_variance;
  out[kClassIndex] = static_cast<float>(c.class_index);
  out[kHasGate] = a.has_gate ? 1.f : 0.f;
  out[kChickenLogit] = a.chicken_logit;
  out[kGateMs] = g ? static_cast<float>(g->preprocess_ms + g->inference_ms) : 0.f;
  for (size_t i = 0; i < c.probabilities.size(); ++i) out[kProbabilities + i] = c.probabilities[i];

  jfloatArray arr = env->NewFloatArray(static_cast<jsize>(out.size()));
  if (arr) env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(out.size()), out.data());
  return arr;
}

// `gate` null → tanpa gerbang (kamera live). Kedua model menilai crop yang sama.
jfloatArray Run(JNIEnv* env, Engine* e, ChickenGate* gate, const ImageView& view, const CropSpec& crop) {
  Classification result;
  std::string error;
  if (!e->classifier->Classify(view, crop, &result, &error)) {
    ThrowJava(env, "java/lang/RuntimeException", error);
    return nullptr;
  }
  GateResult g;
  if (gate && !gate->Score(view, crop, &g, &error)) {
    ThrowJava(env, "java/lang/RuntimeException", error);
    return nullptr;
  }
  const GateResult* gp = gate ? &g : nullptr;
  return Pack(env, result, e->scorer.Assess(result, gp), gp);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_create(JNIEnv* env, jobject /*thiz*/,
                                                       jobject asset_manager,
                                                       jstring model_asset,
                                                       jint num_threads) {
  std::string asset_name;
  std::vector<char> data;
  if (!ReadAsset(env, asset_manager, model_asset, &asset_name, &data)) return 0;

  crosschick::ClassifierOptions options;
  options.num_threads = num_threads;
  std::string error;
  auto engine = std::make_unique<Engine>();
  engine->classifier = FreshnessClassifier::CreateFromBuffer(std::move(data), options, &error);
  if (!engine->classifier) {
    ThrowJava(env, "java/lang/RuntimeException", error);
    return 0;
  }
  LOGI("Model dimuat: input %dx%d, %d kelas, output waktu %s, %d thread",
       engine->classifier->input_width(), engine->classifier->input_height(),
       engine->classifier->num_classes(), engine->classifier->has_storage_output() ? "ya" : "tidak",
       num_threads);
  return reinterpret_cast<jlong>(engine.release());
}

extern "C" JNIEXPORT void JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_configure(JNIEnv* env, jobject /*thiz*/, jlong handle,
                                                          jfloatArray config) {
  Engine* e = FromHandle(env, handle);
  if (!e) return;
  if (!config || env->GetArrayLength(config) != kCfgCount) {
    ThrowJava(env, "java/lang/IllegalArgumentException", "Panjang konfigurasi harus " + std::to_string(kCfgCount));
    return;
  }
  float v[kCfgCount];
  env->GetFloatArrayRegion(config, 0, kCfgCount, v);
  crosschick::ScorerConfig cfg;
  cfg.onset_h = v[kOnsetH];
  cfg.uncertainty_h = v[kUncertaintyH];
  cfg.confidence_high = v[kConfidenceHigh];
  cfg.confidence_mid = v[kConfidenceMid];
  cfg.spoiled_index = static_cast<int>(v[kSpoiledIndex]);
  cfg.min_meat_fraction = v[kMinMeatFraction];
  cfg.min_mean_luma = v[kMinMeanLuma];
  cfg.max_mean_luma = v[kMaxMeanLuma];
  cfg.max_clipped_fraction = v[kMaxClippedFraction];
  cfg.min_blur_variance = v[kMinBlurVariance];
  cfg.gate_min_logit = v[kGateMinLogit];
  e->scorer.set_config(cfg);

  crosschick::MeatRule rule;
  rule.hue_max_deg = v[kHueMaxDeg];
  rule.hue_wrap_min_deg = v[kHueWrapMinDeg];
  rule.s_min = v[kSMin];
  rule.v_min = v[kVMin];
  e->classifier->SetMeatRule(rule);
}

// Gerbang "bukan ayam" (model kedua). Handle terpisah dari Engine; ditutup dengan destroyGate.
extern "C" JNIEXPORT jlong JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_createGate(JNIEnv* env, jobject /*thiz*/, jobject asset_manager,
                                                           jstring model_asset, jint num_threads) {
  std::string asset_name;
  std::vector<char> data;
  if (!ReadAsset(env, asset_manager, model_asset, &asset_name, &data)) return 0;

  crosschick::ClassifierOptions options;
  options.num_threads = num_threads;
  std::string error;
  auto gate = ChickenGate::CreateFromBuffer(std::move(data), options, &error);
  if (!gate) {
    ThrowJava(env, "java/lang/RuntimeException", error + " (" + asset_name + ")");
    return 0;
  }
  LOGI("Gerbang dimuat: %s, input %d, %d thread", asset_name.c_str(), gate->input_size(), num_threads);
  return reinterpret_cast<jlong>(gate.release());
}

extern "C" JNIEXPORT void JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_destroyGate(JNIEnv* /*env*/, jobject /*thiz*/, jlong gate_handle) {
  delete reinterpret_cast<ChickenGate*>(gate_handle);
}

// Bitmap ARGB_8888 (galeri / foto dari layar live). side <= 0 → center-crop. gate_handle 0 → tanpa gerbang.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_classifyBitmap(JNIEnv* env, jobject /*thiz*/, jlong handle,
                                                               jlong gate_handle, jobject bitmap, jint x0,
                                                               jint y0, jint side, jint rotation) {
  Engine* e = FromHandle(env, handle);
  if (!e) return nullptr;
  auto* gate = reinterpret_cast<ChickenGate*>(gate_handle);

  AndroidBitmapInfo info;
  if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
      info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
    ThrowJava(env, "java/lang/IllegalArgumentException", "Bitmap harus ARGB_8888");
    return nullptr;
  }
  void* pixels = nullptr;
  if (AndroidBitmap_lockPixels(env, bitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS) {
    ThrowJava(env, "java/lang/IllegalStateException", "Gagal mengunci pixel bitmap");
    return nullptr;
  }
  // ARGB_8888 Android tersimpan di memori sebagai byte R,G,B,A.
  const ImageView view{static_cast<const uint8_t*>(pixels), static_cast<int>(info.width),
                       static_cast<int>(info.height), static_cast<int>(info.stride),
                       crosschick::PixelFormat::kRGBA};
  jfloatArray out = Run(env, e, gate, view, MakeCrop(view, x0, y0, side, rotation));
  AndroidBitmap_unlockPixels(env, bitmap);
  return out;
}

// Frame kamera CameraX (ImageAnalysis OUTPUT_IMAGE_FORMAT_RGBA_8888): ByteBuffer direct plane[0].
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_classifyFrame(JNIEnv* env, jobject /*thiz*/, jlong handle,
                                                              jobject rgba_buffer, jint width, jint height,
                                                              jint row_stride, jint x0, jint y0, jint side,
                                                              jint rotation) {
  Engine* e = FromHandle(env, handle);
  if (!e) return nullptr;
  auto* data = static_cast<const uint8_t*>(env->GetDirectBufferAddress(rgba_buffer));
  const jlong capacity = env->GetDirectBufferCapacity(rgba_buffer);
  const jlong needed = static_cast<jlong>(row_stride) * (height - 1) + static_cast<jlong>(width) * 4;
  if (!data || width <= 0 || height <= 0 || row_stride < width * 4 || capacity < needed) {
    ThrowJava(env, "java/lang/IllegalArgumentException", "Buffer frame RGBA tidak valid");
    return nullptr;
  }
  const ImageView view{data, width, height, row_stride, crosschick::PixelFormat::kRGBA};
  // Kamera live: TANPA gerbang (keputusan developer 2 Des 2026: performa live tidak boleh turun).
  return Run(env, e, nullptr, view, MakeCrop(view, x0, y0, side, rotation));
}

extern "C" JNIEXPORT jint JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_numClasses(JNIEnv* env, jobject /*thiz*/, jlong handle) {
  Engine* e = FromHandle(env, handle);
  return e ? e->classifier->num_classes() : 0;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_hasStorageOutput(JNIEnv* env, jobject /*thiz*/, jlong handle) {
  Engine* e = FromHandle(env, handle);
  return (e && e->classifier->has_storage_output()) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_crosschick_freshness_ml_FreshnessNative_destroy(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
  delete reinterpret_cast<Engine*>(handle);
}
