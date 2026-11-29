#include "crosschick/image_ops.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace crosschick {
namespace {

bool IsBgr(PixelFormat f) { return f == PixelFormat::kBGR || f == PixelFormat::kBGRA; }

int NormalizeRotation(int degrees) { return ((degrees % 360) + 360) % 360; }

}  // namespace

int Channels(PixelFormat f) {
  return (f == PixelFormat::kRGBA || f == PixelFormat::kBGRA) ? 4 : 3;
}

CropSpec CenterCrop(const ImageView& image) {
  CropSpec c;
  c.side = std::min(image.width, image.height);
  c.x0 = (image.width - c.side) / 2;
  c.y0 = (image.height - c.side) / 2;
  return c;
}

bool IsValidCrop(const ImageView& image, const CropSpec& crop) {
  const int rot = NormalizeRotation(crop.rotation_degrees);
  return crop.side > 0 && crop.x0 >= 0 && crop.y0 >= 0 && crop.x0 + crop.side <= image.width &&
         crop.y0 + crop.side <= image.height && (rot == 0 || rot == 90 || rot == 180 || rot == 270);
}

void CropResizeRgb(const ImageView& img, const CropSpec& crop, int out_size, float* dst) {
  const int ch = Channels(img.format);
  const int stride = img.row_stride_bytes > 0 ? img.row_stride_bytes : img.width * ch;
  const bool bgr = IsBgr(img.format);
  const int side = crop.side;
  const float scale = static_cast<float>(side) / out_size;
  const float max_c = side - 1.f;
  const int rot = NormalizeRotation(crop.rotation_degrees);

  for (int oy = 0; oy < out_size; ++oy) {
    // Koordinat sumber (half-pixel centers) di ruang crop yang sudah tegak.
    const float fv = std::clamp((oy + 0.5f) * scale - 0.5f, 0.f, max_c);
    for (int ox = 0; ox < out_size; ++ox) {
      const float fu = std::clamp((ox + 0.5f) * scale - 0.5f, 0.f, max_c);
      // Ruang tegak (u, v) → ruang buffer (x, y). Buffer perlu diputar `rot` derajat searah jarum jam.
      float fx = fu;
      float fy = fv;
      switch (rot) {
        case 90: fx = fv; fy = max_c - fu; break;
        case 180: fx = max_c - fu; fy = max_c - fv; break;
        case 270: fx = max_c - fv; fy = fu; break;
        default: break;
      }
      const int x_lo = static_cast<int>(fx);
      const int x_hi = std::min(x_lo + 1, side - 1);
      const float wx = fx - x_lo;
      const int y_lo = static_cast<int>(fy);
      const int y_hi = std::min(y_lo + 1, side - 1);
      const float wy = fy - y_lo;

      const uint8_t* row_lo = img.data + static_cast<size_t>(crop.y0 + y_lo) * stride;
      const uint8_t* row_hi = img.data + static_cast<size_t>(crop.y0 + y_hi) * stride;
      const uint8_t* p00 = row_lo + static_cast<size_t>(crop.x0 + x_lo) * ch;
      const uint8_t* p01 = row_lo + static_cast<size_t>(crop.x0 + x_hi) * ch;
      const uint8_t* p10 = row_hi + static_cast<size_t>(crop.x0 + x_lo) * ch;
      const uint8_t* p11 = row_hi + static_cast<size_t>(crop.x0 + x_hi) * ch;

      float rgb[3];
      for (int c = 0; c < 3; ++c) {
        const float top = p00[c] + (p01[c] - p00[c]) * wx;
        const float bot = p10[c] + (p11[c] - p10[c]) * wx;
        rgb[c] = top + (bot - top) * wy;
      }
      if (bgr) std::swap(rgb[0], rgb[2]);
      float* o = dst + (static_cast<size_t>(oy) * out_size + ox) * 3;
      o[0] = rgb[0];
      o[1] = rgb[1];
      o[2] = rgb[2];
    }
  }
}

QualityStats ComputeQualityStats(const float* rgb, int width, int height, const MeatRule& rule) {
  QualityStats s;
  const int n = width * height;
  if (n <= 0) return s;
  std::vector<float> luma(static_cast<size_t>(n));
  double sum_luma = 0.0;
  int clipped = 0;
  int meat = 0;
  for (int i = 0; i < n; ++i) {
    const float r = rgb[i * 3 + 0];
    const float g = rgb[i * 3 + 1];
    const float b = rgb[i * 3 + 2];
    const float y = 0.299f * r + 0.587f * g + 0.114f * b;
    luma[static_cast<size_t>(i)] = y;
    sum_luma += y;
    const float mx = std::max({r, g, b});
    const float mn = std::min({r, g, b});
    if (mx >= 250.f) ++clipped;
    const float v = mx / 255.f;
    const float sat = mx > 0.f ? (mx - mn) / mx : 0.f;
    float hue = 0.f;
    const float d = mx - mn;
    if (d > 0.f) {
      if (mx == r) {
        hue = 60.f * ((g - b) / d);
      } else if (mx == g) {
        hue = 60.f * ((b - r) / d + 2.f);
      } else {
        hue = 60.f * ((r - g) / d + 4.f);
      }
      if (hue < 0.f) hue += 360.f;
    }
    const bool hue_ok = d > 0.f && (hue <= rule.hue_max_deg || hue >= rule.hue_wrap_min_deg);
    if (hue_ok && sat >= rule.s_min && v >= rule.v_min) ++meat;
  }
  s.mean_luma = static_cast<float>(sum_luma / n);
  s.clipped_fraction = static_cast<float>(clipped) / n;
  s.meat_fraction = static_cast<float>(meat) / n;

  // Variansi Laplacian 4-tetangga pada piksel interior (tanpa padding).
  double sum = 0.0;
  double sum_sq = 0.0;
  int count = 0;
  for (int yy = 1; yy < height - 1; ++yy) {
    for (int xx = 1; xx < width - 1; ++xx) {
      const size_t c = static_cast<size_t>(yy) * width + xx;
      const double lap = static_cast<double>(luma[c - width]) + luma[c + width] + luma[c - 1] + luma[c + 1] -
                         4.0 * luma[c];
      sum += lap;
      sum_sq += lap * lap;
      ++count;
    }
  }
  if (count > 0) {
    const double mean = sum / count;
    s.blur_variance = static_cast<float>(sum_sq / count - mean * mean);
  }
  return s;
}

}  // namespace crosschick
