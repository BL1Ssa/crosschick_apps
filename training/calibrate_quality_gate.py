"""Kalibrasi ambang petunjuk kualitas foto untuk aplikasi (kamera live & halaman detail).

    training/.venv/Scripts/python.exe training/calibrate_quality_gate.py

Statistik dihitung pada crop ROI 224×224 (mode `roi` = kotak panduan aplikasi) dengan rumus IDENTIK dengan
C++ `ComputeQualityStats` (inference_cpp/src/image_ops.cpp):
  - luma BT.601 rerata, fraksi piksel terpotong (max(R,G,B) >= 250), variansi Laplacian 4-tetangga (interior),
  - fraksi piksel "mirip daging": hue ∈ [0, hue_max] ∪ [hue_wrap_min, 360), S >= s_min, V >= v_min (HSV).

Langkah:
  1. Ambang piksel daging (s_min, v_min) dipilih dengan Youden J (TPR − FPR) terhadap masker preprocessing
     (`dataset/interim/mask/`) pada sampel piksel ROI; rentang hue ditetapkan di muka (merah–kuning).
  2. Ambang petunjuk = persentil foto latih: min_meat_fraction & min_mean_luma & min_blur_variance = P2,
     max_mean_luma & max_clipped_fraction = P98. Artinya: petunjuk muncul bila foto lebih ekstrem daripada 98%
     data latih. Gelap/silau/buram = PETUNJUK, bukan pemblokir hasil (keputusan developer 28 Nov 2026).
  3. KECUALI min_meat_fraction (keputusan developer 29 Nov 2026): di bawah ambang ini aplikasi MEMBLOKIR hasil
     (status "bukan daging", C++ SafetyStatus::kNotMeat), sehingga nilainya ditetapkan tetap (MIN_MEAT_FRACTION),
     bukan persentil data latih (data latih difoto dari jauh: median 0,37 → persentil terlalu longgar).
Keluaran: dataset/quality_gate.json (dibaca export_tflite.py → calibration.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HUE_MAX_DEG = 50.0        # merah → kuning (daging pucat, merah muda, kekuningan)
HUE_WRAP_MIN_DEG = 320.0  # merah muda/magenta (daging di bawah lampu kemerahan)
S_GRID = np.round(np.arange(0.04, 0.42, 0.02), 2)
V_GRID = np.round(np.arange(0.10, 0.52, 0.04), 2)
PIXELS_PER_IMAGE = 3000
LOW_P, HIGH_P = 2.0, 98.0
# Batas aman: data latih sangat seragam (kertas putih terang, luma P2–P98 = 123–180), sehingga persentil murni akan
# memberi petunjuk "terlalu gelap" pada foto normal di alas gelap (meja kayu pasar). Ambang akhir = persentil data,
# tetapi tidak lebih ketat dari batas fisik berikut → petunjuk hanya untuk kondisi yang jelas buruk.
SAFE_MIN_LUMA = 60.0       # luma rerata < 60 (±23% kecerahan) = gelap
SAFE_MAX_LUMA = 220.0      # luma rerata > 220 = terlalu terang
SAFE_MAX_CLIPPED = 0.10    # > 10% piksel terpotong = silau/pantulan
SAFE_MIN_BLUR = 20.0       # variansi Laplacian < 20 = buram
SAFE_MIN_MEAT = 0.15       # (lama, 28 Nov) batas atas persentil — tidak dipakai lagi untuk ambang akhir
# Ambang "bukan daging" yang MEMBLOKIR hasil (29 Nov 2026). Dasar (fakta): uji A31 benda bukan daging → mouse 0,105
# & 0,154, keyboard 0,384 (semua diberi "segar" oleh model); 42 foto ayam pasar (3 cara potong, 126 crop) → min 0,283,
# median 0,909, hanya 3/126 (2,4%) < 0,40. Hanya aturan warna: benda berwarna mirip daging tetap lolos.
# Kalibrasi ulang dengan foto A31 uji lapangan (daging & bukan daging).
MIN_MEAT_FRACTION = 0.40


def hsv(rgb: np.ndarray):
    """rgb float 0..255 (..., 3) → (hue derajat, saturasi 0..1, value 0..1, delta). Rumus = C++."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    v = mx / 255.0
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0.0)
    safe = np.where(d > 0, d, 1)
    h = np.where(mx == r, 60.0 * ((g - b) / safe),
                 np.where(mx == g, 60.0 * ((b - r) / safe + 2.0), 60.0 * ((r - g) / safe + 4.0)))
    h = np.where(h < 0, h + 360.0, h)
    return h, s, v, d


def meat_like(rgb: np.ndarray, s_min: float, v_min: float,
              hue_max: float = HUE_MAX_DEG, hue_wrap_min: float = HUE_WRAP_MIN_DEG) -> np.ndarray:
    h, s, v, d = hsv(rgb)
    return (d > 0) & ((h <= hue_max) | (h >= hue_wrap_min)) & (s >= s_min) & (v >= v_min)


def quality_stats(rgb: np.ndarray, s_min: float, v_min: float) -> dict:
    """Statistik satu crop (H, W, 3) float 0..255 — rumus identik dengan C++ ComputeQualityStats."""
    rgb = rgb.astype(np.float64)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    lap = y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:] - 4.0 * y[1:-1, 1:-1]
    return {
        "mean_luma": float(y.mean()),
        "clipped_fraction": float((rgb.max(axis=-1) >= 250).mean()),
        "blur_variance": float(lap.var()),
        "meat_fraction": float(meat_like(rgb, s_min, v_min).mean()),
    }


def roi_pairs(recs):
    """Generator (crop RGB 224, masker 224 bool) dengan crop ROI persis seperti mode evaluasi `roi`."""
    import tensorflow as tf

    import data_manifest as dm

    ds = dm.make_dataset(recs, mode="roi", batch_size=32)
    masks = tf.data.Dataset.from_tensor_slices({
        "mask": np.array([r["mask_path"] for r in recs]),
        "roi": np.array([r["roi"] for r in recs], dtype=np.int32)})

    def mask_map(d):
        m = tf.cast(tf.io.decode_png(tf.io.read_file(d["mask"]), channels=1) > 0, tf.float32)
        x0, y0, side = d["roi"][0], d["roi"][1], d["roi"][2]
        m = tf.image.crop_to_bounding_box(m, y0, x0, side, side)
        return tf.image.resize(m, [224, 224], method="bilinear", antialias=False)[..., 0] >= 0.5

    masks = masks.map(mask_map, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    for (x, _, _), m in zip(ds, masks):
        for img, mk in zip(x.numpy(), m.numpy()):
            yield img, mk


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import keras_backend
    keras_backend.use("tensorflow")
    import config
    import data_manifest as dm

    ds_dir = Path(args.dataset_dir) if args.dataset_dir else config.DATASET_DIR
    out = Path(args.out) if args.out else ds_dir / "quality_gate.json"
    recs = dm.load_records(ds_dir)
    rng = np.random.default_rng(args.seed)

    # Lintasan 1: sampel piksel berlabel masker (tanpa menyimpan semua crop → hemat RAM).
    pix_rgb, pix_lab, n_crops = [], [], 0
    for img, mk in roi_pairs(recs):
        n_crops += 1
        idx = rng.choice(img.shape[0] * img.shape[1], PIXELS_PER_IMAGE, replace=False)
        pix_rgb.append(img.reshape(-1, 3)[idx])
        pix_lab.append(mk.reshape(-1)[idx])
    pix_rgb = np.concatenate(pix_rgb)
    pix_lab = np.concatenate(pix_lab)
    print(f"Crop ROI: {n_crops} | sampel piksel: {len(pix_lab)} (daging {pix_lab.mean():.1%})")

    # 1) Ambang piksel daging (Youden J) — hue tetap, cari s_min & v_min.
    best = None
    for s_min in S_GRID:
        for v_min in V_GRID:
            pred = meat_like(pix_rgb, s_min, v_min)
            tpr = (pred & pix_lab).sum() / max(pix_lab.sum(), 1)
            fpr = (pred & ~pix_lab).sum() / max((~pix_lab).sum(), 1)
            j = tpr - fpr
            if best is None or j > best[0]:
                best = (j, float(s_min), float(v_min), float(tpr), float(fpr))
    j, s_min, v_min, tpr, fpr = best
    print(f"Aturan piksel daging: s_min={s_min:.2f} v_min={v_min:.2f} | TPR {tpr:.3f} FPR {fpr:.3f} J {j:.3f}")

    # 2) Lintasan 2: statistik per crop dengan aturan terpilih → ambang persentil.
    stats = [quality_stats(img, s_min, v_min) for img, _ in roi_pairs(recs)]
    arr = {k: np.array([s[k] for s in stats]) for k in stats[0]}
    pct = lambda k, p: float(np.percentile(arr[k], p))  # noqa: E731
    gate = {
        "meat_hue_max_deg": HUE_MAX_DEG,
        "meat_hue_wrap_min_deg": HUE_WRAP_MIN_DEG,
        "meat_s_min": round(s_min, 3),
        "meat_v_min": round(v_min, 3),
        "min_meat_fraction": MIN_MEAT_FRACTION,  # tetap, bukan persentil — lihat komentar MIN_MEAT_FRACTION
        "min_mean_luma": round(min(pct("mean_luma", LOW_P), SAFE_MIN_LUMA), 2),
        "max_mean_luma": round(max(pct("mean_luma", HIGH_P), SAFE_MAX_LUMA), 2),
        "max_clipped_fraction": round(max(pct("clipped_fraction", HIGH_P), SAFE_MAX_CLIPPED), 4),
        "min_blur_variance": round(min(pct("blur_variance", LOW_P), SAFE_MIN_BLUR), 2),
    }
    summary = {k: {"p2": round(float(np.percentile(v, 2)), 4), "median": round(float(np.median(v)), 4),
                   "p98": round(float(np.percentile(v, 98)), 4)} for k, v in arr.items()}
    doc = {
        "version": 1,
        "method": "training/calibrate_quality_gate.py — crop ROI 224 seluruh foto latih; ambang = persentil "
                  f"{LOW_P:g}/{HIGH_P:g} dibatasi batas aman fisik (data latih seragam); aturan piksel daging = "
                  "Youden J terhadap masker preprocessing. min_meat_fraction tetap (pemblokir 'bukan daging', "
                  "29 Nov 2026). Kalibrasi ulang dengan foto A31 uji lapangan.",
        "safe_bounds": {"min_mean_luma": SAFE_MIN_LUMA, "max_mean_luma": SAFE_MAX_LUMA,
                        "max_clipped_fraction": SAFE_MAX_CLIPPED, "min_blur_variance": SAFE_MIN_BLUR},
        "fixed": {"min_meat_fraction": MIN_MEAT_FRACTION},
        "n_crops": n_crops,
        "pixel_rule": {"tpr": round(tpr, 4), "fpr": round(fpr, 4), "youden_j": round(j, 4)},
        "quality_gate": gate,
        "summary": summary,
    }
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(gate, indent=1))
    print(f"Ditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
