#include "crosschick/freshness_scorer.h"

#include <algorithm>
#include <cmath>

namespace crosschick {

float FreshnessScorer::PercentFromHours(float hours, float onset_h) {
  if (onset_h <= 0.f) return 0.f;
  return 100.f * std::clamp(1.f - hours / onset_h, 0.f, 1.f);
}

Assessment FreshnessScorer::Assess(const Classification& c, const GateResult* gate) const {
  const ScorerConfig& k = config_;
  Assessment a;

  const int n = static_cast<int>(c.probabilities.size());
  const bool spoiled_ok = k.spoiled_index >= 0 && k.spoiled_index < n;
  a.p_spoiled = spoiled_ok ? c.probabilities[k.spoiled_index] : 0.f;
  a.is_fresh = c.class_index != k.spoiled_index;
  a.confidence = c.confidence;
  a.confidence_level = c.confidence >= k.confidence_high  ? ConfidenceLevel::kHigh
                       : c.confidence >= k.confidence_mid ? ConfidenceLevel::kMedium
                                                          : ConfidenceLevel::kLow;

  // Petunjuk kualitas. Gelap/silau/buram hanya petunjuk; "bukan daging" memblokir hasil (lihat status di bawah).
  const QualityStats& q = c.quality;
  if (q.mean_luma < k.min_mean_luma) a.quality_flags |= kQualityTooDark;
  if (q.mean_luma > k.max_mean_luma || q.clipped_fraction > k.max_clipped_fraction) {
    a.quality_flags |= kQualityTooBright;
  }
  if (q.blur_variance < k.min_blur_variance) a.quality_flags |= kQualityBlurry;
  if (q.meat_fraction < k.min_meat_fraction) a.quality_flags |= kQualityNotMeat;
  if (gate) {
    a.has_gate = true;
    a.chicken_logit = gate->logit;
    // Ditulis "!(>=)" agar logit NaN (model rusak) ikut DITOLAK: gagal-tertutup, bukan lolos diam-diam.
    if (!(gate->logit >= k.gate_min_logit)) a.quality_flags |= kQualityNotChicken;
  }

  // Rentang persen & sisa jam dari t̂ ± uncertainty_h.
  a.has_time = c.has_storage && std::isfinite(c.storage_h);
  if (a.has_time) {
    a.storage_h = std::max(0.f, c.storage_h);
    const float t_lo = std::max(0.f, a.storage_h - k.uncertainty_h);
    const float t_hi = a.storage_h + k.uncertainty_h;
    a.percent_lo = PercentFromHours(t_hi, k.onset_h);
    a.percent_hi = PercentFromHours(t_lo, k.onset_h);
    a.remaining_lo_h = std::max(0.f, k.onset_h - t_hi);
    a.remaining_hi_h = std::max(0.f, k.onset_h - t_lo);
  }

  // Aturan keselamatan: bila ragu, jangan memberi kesan aman. "Bukan daging" (warna ATAU gerbang) dicek paling awal:
  // tanpa vonis.
  if (a.quality_flags & (kQualityNotMeat | kQualityNotChicken)) {
    a.status = SafetyStatus::kNotMeat;
  } else if (!a.is_fresh) {
    a.status = SafetyStatus::kNotRecommended;
    a.percent_lo = a.percent_hi = 0.f;
    a.remaining_lo_h = a.remaining_hi_h = 0.f;
  } else if (a.confidence_level == ConfidenceLevel::kLow || (a.has_time && a.storage_h >= k.onset_h)) {
    a.status = SafetyStatus::kUncertain;
  } else {
    a.status = SafetyStatus::kOk;
  }
  return a;
}

}  // namespace crosschick
